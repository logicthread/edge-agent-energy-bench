"""Known-input checks for split isolation, strict prompting/grading and energy math."""

from __future__ import annotations

import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.config_study.backend import thinking_evidence
from harness.config_study.energy import task_energy
from harness.config_study.execution import TaskEnd, Trajectory, Worker, absolute_deadline
from harness.config_study.records import (
    digest,
    file_hash,
    read_jsonl,
    selected_tasks,
    task_runtime,
    template_kwargs,
    validate_config,
)
from harness.config_study.reporting import summarize_split, timeout_projection, timing_projection
from harness.config_study.runner import thermal

ROOT = Path(__file__).resolve().parents[1]


def attempt(task, split="single_turn_200", success=True, energy=2):
    return {
        "task_id": task,
        "split": split,
        "success": success,
        "failure": None if success else "wrong_call",
        "category": "simple_python",
        "task_latency_s": 3,
        "energy": {"valid": energy is not None, "raw_j": energy},
    }


class SplitReportingTests(unittest.TestCase):
    def test_timeout_projection_caps_each_attempt_before_averaging(self):
        latencies = {"dev_single_turn_20": [10, 190], "dev_multi_turn_20": [200]}
        r = timeout_projection(
            latencies, overhead_s=600, task_timeout_s=100, multi_turn_timeout_s=150
        )
        self.assertEqual(r["single_turn_only"]["projected_s"], 11600)
        self.assertEqual(r["both_splits"]["projected_s"], 19100)
        self.assertEqual(r["both_splits"]["budget_with_margin_s"], 24830)
        self.assertEqual(
            r["separate_split_components"]["dev_multi_turn_20"]["evaluation_tasks"], 50
        )
        self.assertEqual(latencies["dev_single_turn_20"], [10, 190])
        with self.assertRaises(ValueError):
            timeout_projection(latencies, 600, float("nan"))

    def test_timing_extrapolation_weights_splits_without_pooling_means(self):
        reports = {
            "dev_single_turn_20": {
                "latency_s": {"n": 2, "mean": 3},
                "complete_independent_acquisition": True,
            },
            "dev_multi_turn_20": {
                "latency_s": {"n": 1, "mean": 10},
                "complete_independent_acquisition": True,
            },
        }
        r = timing_projection(reports, loaded_run_elapsed_s=916)
        self.assertEqual(r["observed_loaded_run_overhead_s"], 900)
        self.assertEqual(r["projected_configuration_s"], 2000)
        self.assertEqual(r["budget_with_planning_margin_s"], 2600)
        reports["dev_multi_turn_20"]["eligible_for_configuration_comparison"] = False
        self.assertFalse(timing_projection(reports, 916)["available"])

    def test_rejects_pooled_single_and_multi_metrics(self):
        rows = [attempt("a"), attempt("b", "multi_turn_100")]
        with self.assertRaisesRegex(ValueError, "separately"):
            summarize_split(rows, ["a", "b"])

    def test_failed_attempt_energy_is_in_cost_per_success(self):
        report = summarize_split(
            [attempt("a", energy=3), attempt("b", success=False, energy=9)], ["a", "b"]
        )
        self.assertEqual(report["raw_j_per_success"], 12)
        self.assertEqual(report["raw_task_energy_j"]["mean"], 6)

    def test_incomplete_or_missing_energy_has_no_total_cost_per_success(self):
        for rows in ([attempt("a")], [attempt("a"), attempt("b", energy=None)]):
            with self.subTest(rows=rows):
                report = summarize_split(rows, ["a", "b"])
                self.assertIsNone(report["raw_j_per_success"])
                self.assertFalse(report["energy_coverage_complete"])

    def test_zero_success_undefined(self):
        report = summarize_split([attempt("a", success=False)], ["a"])
        self.assertIsNone(report["raw_j_per_success"])
        self.assertEqual(report["success_rate_scheduled"], 0)

    def test_duplicate_or_foreign_tasks_rejected(self):
        for rows in ([attempt("a"), attempt("a")], [attempt("foreign")]):
            with self.assertRaises(ValueError):
                summarize_split(rows, ["a"])

    def test_memory_is_single_acquisition_peak(self):
        memory = {"lifetime_peak_bytes": 100, "scope": "process phys_footprint"}
        r = summarize_split([attempt("a"), attempt("b")], ["a", "b"], memory)
        self.assertEqual(r["configuration_memory"], memory)
        self.assertNotIn("memory_p90", r)


class EnergyTests(unittest.TestCase):
    def test_tiny_timestamp_overlap_clipped_once_and_gap_never_filled(self):
        samples = [
            {"_epoch": 1.0, "_dt": 1.0, "_pstr": 5.0},
            {"_epoch": 1.999, "_dt": 1.0, "_pstr": 5.0},
            {"_epoch": 3.0, "_dt": 1.0, "_pstr": 5.0},
        ]
        r = task_energy(samples, 0, 3, lag=0)
        self.assertTrue(r["valid"])
        self.assertAlmostEqual(r["overlap_clipped_s"], 0.001)
        self.assertAlmostEqual(r["largest_gap_s"], 0.001)
        self.assertAlmostEqual(r["raw_j"], 5 * 2.999)

    def test_excess_cumulative_adjustment_remains_invalid(self):
        rows = [
            {"_epoch": 0.01, "_dt": 0.01, "_pstr": 5.0},
            {"_epoch": 0.019, "_dt": 0.01, "_pstr": 5.0},
        ]
        r = task_energy(rows, 0, 0.019, lag=0)
        self.assertFalse(r["valid"])
        self.assertIsNone(r["raw_j"])
        self.assertIn("excessive", r["reason"])

    def test_lag_shifted_exact_interval_math(self):
        rows = [{"_epoch": float(t), "_dt": 1.0, "_pstr": 5.0} for t in range(1, 11)]
        r = task_energy(rows, 2, 4, lag=2)
        self.assertTrue(r["valid"])
        self.assertEqual(r["raw_j"], 10)
        self.assertEqual(r["temporal_coverage_fraction"], 1)
        self.assertIsNone(r["above_idle_j"])

    def test_missing_sample_never_filled(self):
        rows = [{"_epoch": float(t), "_dt": 1.0, "_pstr": 5.0} for t in (1, 2, 4)]
        r = task_energy(rows, 0, 4, lag=0)
        self.assertFalse(r["valid"])
        self.assertIsNone(r["raw_j"])
        self.assertEqual(r["largest_gap_s"], 1)

    def test_overlapping_or_invalid_samples_rejected(self):
        for rows in (
            [{"_epoch": 1.0, "_dt": 1.0, "_pstr": 0.0}],
            [{"_epoch": 1.0, "_dt": 1.0, "_pstr": 3.0}, {"_epoch": 1.5, "_dt": 1.0, "_pstr": 3.0}],
        ):
            self.assertFalse(task_energy(rows, 0, 2, lag=0)["valid"])


class AdmissionTests(unittest.TestCase):
    def test_prompt_lookup_speculation_requires_explicit_bounded_recipe(self):
        config = json.loads(
            (ROOT / "configs/config-study/m4b-lfm25-qad-q4-dev-250.json").read_text()
        )
        config["runtime"]["speculation"] = "ngram-simple"
        with self.assertRaisesRegex(ValueError, "prompt-lookup"):
            validate_config(config)
        config["runtime"]["speculation_parameters"] = {"size_n": 3, "size_m": 4, "min_hits": 1}
        validate_config(config)
        config["runtime"]["speculation_parameters"]["synthetic_acceptance"] = True
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_single_turn_scope_never_schedules_multi_turn_or_allows_arbitrary_eval_ids(self):
        tasks = selected_tasks("evaluation", workload="single_turn")
        self.assertEqual({s: len(v) for s, v in tasks.items()}, {"single_turn_200": 200})
        tasks = selected_tasks("dev", ["edge1-dst-003"], "single_turn")
        self.assertEqual({s: len(v) for s, v in tasks.items()}, {"dev_single_turn_20": 1})
        with self.assertRaises(ValueError):
            selected_tasks("evaluation", ["edge1-st-001"], "single_turn")
        with self.assertRaises(ValueError):
            selected_tasks("dev", ["edge1-dmt-002"], "single_turn")

    def test_native_thinking_evidence_respects_model_specific_template_contract(self):
        qwen = {
            "True": "<|im_start|>assistant\n",
            "False": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        }
        self.assertTrue(thinking_evidence(qwen, "qwen3-8b")["verified"])
        ignored = {"True": "assistant<think>", "False": "assistant<think>"}
        self.assertFalse(thinking_evidence(ignored, "nemotron3-nano-4b")["verified"])
        self.assertTrue(thinking_evidence(ignored, "lfm25-2.6b", "always_on")["verified"])
        self.assertFalse(thinking_evidence(qwen, "unknown")["verified"])

    def test_evaluation_rejects_unfrozen_configs_changed_settings_and_changed_evidence(self):
        config = json.loads(
            (ROOT / "configs/config-study/m4b-nemotron-q4-dev-250.json").read_text()
        )
        config["stage"] = "evaluation"
        with self.assertRaisesRegex(ValueError, "frozen development selection"):
            validate_config(config)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "benchmarks/edge_bfcl_250/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("fixture manifest")
            evidence = root / "admission.json"
            evidence.write_text("fixture admission")
            config["selection_manifest"] = "selection.json"
            selection = {
                "status": "frozen_for_evaluation",
                "selected_config_sha256": digest(config),
                "dataset_manifest_sha256": file_hash(manifest),
                "operator_launch_authorization": "test fixture authorization",
                "development_evidence_sha256": {"admission.json": file_hash(evidence)},
                "all_runtime_checks_verified": True,
                "warmup_stable": True,
            }
            (root / "selection.json").write_text(json.dumps(selection))
            with patch("harness.config_study.records.ROOT", root):
                validate_config(config)
                bad = copy.deepcopy(config)
                bad["runtime"]["context"] = 8192
                with self.assertRaisesRegex(ValueError, "differs from its frozen"):
                    validate_config(bad)
                evidence.write_text("changed")
                with self.assertRaisesRegex(ValueError, "admission evidence changed"):
                    validate_config(config)

    def test_reasoning_only_model_cannot_claim_a_native_off_switch(self):
        config = json.loads(
            (ROOT / "configs/config-study/m4b-lfm25-qad-q4-dev-250.json").read_text()
        )
        validate_config(config)
        self.assertEqual(template_kwargs(config["runtime"]), {})
        config["runtime"]["thinking"] = False
        with self.assertRaisesRegex(ValueError, "no native thinking-off"):
            validate_config(config)

    def test_separate_task_deadlines_and_physical_evaluation_schedule(self):
        config = json.loads(
            (ROOT / "configs/config-study/m4b-nemotron-q4-dev-250.json").read_text()
        )
        validate_config(config)
        self.assertEqual(task_runtime(config["runtime"], "single_turn")["task_timeout_s"], 100)
        self.assertEqual(task_runtime(config["runtime"], "multi_turn")["task_timeout_s"], 150)
        self.assertEqual(config["runtime"]["task_timeout_s"], 100)
        self.assertEqual(
            {s: len(v) for s, v in selected_tasks("evaluation").items()},
            {"single_turn_200": 200, "multi_turn_50": 50},
        )
        bad = copy.deepcopy(config)
        bad["runtime"]["task_timeout_s_by_kind"]["multi_turn"] = float("nan")
        with self.assertRaises(ValueError):
            validate_config(bad)

    @unittest.skipUnless(
        (ROOT / ".venv-bfcl/bin/python").exists(), "Pinned BFCL environment absent"
    )
    def test_numeric_attempt_uid_executes_real_simulator_tools(self):
        pairs = selected_tasks("dev", ["edge1-dmt-002"])["dev_multi_turn_20"]
        item = pairs[0][0]["item"]
        with tempfile.TemporaryDirectory() as directory:
            worker = Worker(
                str(ROOT / ".venv-bfcl/bin/python"), Path(directory) / "worker.log", ROOT
            )
            try:
                uid = "123-uuid-starting-with-digits"
                worker.call(op="mt_start", uid=uid, item=item)
                result = worker.call(
                    op="mt_exec",
                    uid=uid,
                    item=item,
                    calls=[{"id": "c1", "name": "ls", "arguments": {}}],
                )
                self.assertEqual(len(result["results"]), 1)
                self.assertNotIn("Error during execution", result["results"][0])
                record, answer = pairs[0]
                common = {
                    "op": "mt_score",
                    "item": item,
                    "category": record["source_category"],
                    "functions": record["functions"],
                    "missed_function": record.get("missed_function_docs") or {},
                    "ground_truth": answer["ground_truth"],
                }
                wrong = worker.call(
                    **common, uid="123-wrong", decoded=[[["ls()"]] for _ in item["question"]]
                )
                self.assertFalse(wrong["valid"])
                gold = worker.call(
                    **common,
                    uid="123-gold",
                    decoded=[[calls] if calls else [] for calls in answer["ground_truth"]],
                )
                self.assertTrue(gold["valid"])
            finally:
                worker.close()

    def test_thermal_query_uses_existing_sensor_keys_and_rejects_nan(self):
        import subprocess

        with patch("harness.config_study.runner.subprocess.run") as query:
            query.return_value = subprocess.CompletedProcess(
                [], 0, "therm=0 tmax=40.00 tmean=35.00 pstr=3.00", ""
            )
            self.assertEqual(thermal()["tmax"], 40)
            self.assertEqual(
                query.call_args.kwargs["env"]["CALIB_TKEYS"],
                (ROOT / "tools/energy_calib/tkeys.txt").read_text().strip(),
            )
            query.return_value.stdout = "therm=0 tmax=nan tmean=nan pstr=3.00"
            with self.assertRaises(TaskEnd) as exc:
                thermal()
            self.assertEqual(exc.exception.failure, "sensor_anomaly")
            self.assertIn("tmax=nan", exc.exception.detail)

    def test_explicit_splits_and_no_evaluation_subsetting(self):
        tasks = selected_tasks("dev")
        self.assertEqual(
            {k: len(v) for k, v in tasks.items()},
            {"dev_single_turn_20": 20, "dev_multi_turn_20": 20},
        )
        with self.assertRaises(ValueError):
            selected_tasks("evaluation", ["edge1-st-001"])
        with self.assertRaises(ValueError):
            selected_tasks("legacy")

    def test_no_mmap_and_no_undefined_transforms(self):
        config = json.loads(
            (ROOT / "configs/config-study/m4b-nemotron-q4-dev-250.json").read_text()
        )
        validate_config(config)
        for key, val in (
            ("load_mode", "mmap"),
            ("flash_attention", "auto"),
            ("speculation", "draft-simple"),
        ):
            bad = copy.deepcopy(config)
            bad["runtime"][key] = val
            with self.assertRaises(ValueError):
                validate_config(bad)
        bad = copy.deepcopy(config)
        bad["hesitation_transform"] = {"invented": True}
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_torn_record_not_silently_discarded(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "attempts.jsonl"
            p.write_text('{"task":"complete"}\n{"partial":')
            with self.assertRaises(json.JSONDecodeError):
                read_jsonl(p)

    def test_deadline_includes_blocking_wait(self):
        with self.assertRaises(TaskEnd) as exc:
            with absolute_deadline(0.02):
                time.sleep(0.2)
        self.assertEqual(exc.exception.failure, "timeout")


class FakeWorker:
    def __init__(self):
        self.requests = []

    def call(self, **req):
        self.requests.append(req)
        if req["op"] == "tools":
            return {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": f["name"],
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                    for f in req["functions"]
                ],
                "name_map": {},
            }
        if req["op"] == "mt_score":
            return {
                "valid": True,
                "state_response": {"valid": True},
                "irrelevance": {"valid": True},
            }
        return {}


class FakeServer:
    def __init__(self, content):
        self.content = content
        self.requests = []

    def chat(self, messages, tools, kwargs, **_):
        self.requests.append(
            copy.deepcopy({"messages": messages, "tools": tools, "kwargs": kwargs})
        )
        value = self.content.pop(0)
        return {
            "content": value,
            "reasoning": "",
            "server_calls": [],
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "timings": {},
            "t_send": 1.0,
            "t_end": 2.0,
            "t_first_token": 1.1,
            "t_first_answer": 1.1,
            "tok_times": [1.1, 1.5],
            "tok_counts": [1, 1],
            "tok_kinds": ["a", "a"],
        }


class SafeExecutionTests(unittest.TestCase):
    def test_stream_deadline_is_task_timeout_instead_of_runtime_failure(self):
        server = FakeServer([])
        with patch.object(
            server, "chat", side_effect=TimeoutError("Absolute call deadline reached")
        ):
            t = Trajectory(server, FakeWorker(), self.runtime(), lambda _: None)
            with self.assertRaises(TaskEnd) as exc:
                t.step([{"role": "user", "content": "fixture"}], [], 0)
            self.assertEqual(exc.exception.failure, "timeout")

    def runtime(self):
        return {
            "thinking": True,
            "context": 16384,
            "task_timeout_s": 2,
            "max_tool_steps_per_turn": 20,
        }

    def test_parse_failure_never_passes_abstention(self):
        record = {
            "kind": "single_turn",
            "scoring": "bfcl_irrelevance",
            "item": {"question": [[{"role": "user", "content": "Question"}]], "function": []},
        }
        for output in ("<tool_call>broken</tool_call>", ""):
            with self.subTest(output=output):
                t = Trajectory(FakeServer([output]), FakeWorker(), self.runtime(), lambda _: None)
                with self.assertRaises(TaskEnd) as exc:
                    t.run(record, {}, "uid")
                self.assertEqual(exc.exception.failure, "parse_error")
        t = Trajectory(
            FakeServer(["No suitable tool."]), FakeWorker(), self.runtime(), lambda _: None
        )
        self.assertTrue(t.run(record, {}, "uid")["success"])

    def test_hidden_state_future_turns_and_empty_restore(self):
        record = {
            "task_id": "PRIVATE_ID",
            "source_id": "PRIVATE_SOURCE",
            "source_category": "miss_func",
            "kind": "multi_turn",
            "item": {
                "id": "PRIVATE_SIM_ID",
                "initial_config": {"secret": "PRIVATE_STATE"},
                "question": [
                    [
                        {"role": "system", "content": "SYSTEM_KEEP"},
                        {"role": "user", "content": "FIRST"},
                    ],
                    [],
                    [{"role": "user", "content": "FUTURE_USER"}],
                ],
            },
            "functions": [{"name": "available"}],
            "missed_function_docs": {"1": [{"name": "restored"}]},
        }
        worker = FakeWorker()
        server = FakeServer(["Need another function.", "Restored.", "Done."])
        trajectory = Trajectory(server, worker, self.runtime(), lambda _: None)
        self.assertTrue(
            trajectory.run(record, {"ground_truth": ["PRIVATE_GOLD"]}, "uid")["success"]
        )
        for request in server.requests:
            rendered = json.dumps(request)
            self.assertFalse(
                any(
                    s in rendered
                    for s in (
                        "PRIVATE_ID",
                        "PRIVATE_SOURCE",
                        "PRIVATE_STATE",
                        "PRIVATE_SIM_ID",
                        "PRIVATE_GOLD",
                    )
                )
            )
        self.assertNotIn("FUTURE_USER", json.dumps(server.requests[:2]))
        self.assertEqual(server.requests[0]["messages"][0]["content"], "SYSTEM_KEEP")
        self.assertEqual(sum(m["role"] == "user" for m in server.requests[1]["messages"]), 1)
        self.assertEqual(
            [x["function"]["name"] for x in server.requests[1]["tools"]], ["available", "restored"]
        )
        self.assertIn("FUTURE_USER", json.dumps(server.requests[2]))
        self.assertEqual(worker.requests[-1]["op"], "mt_score")
