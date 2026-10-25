"""Independently audit collected heldout metrics using Python's standard library.

Reads canonical campaign JSONL, acquisition CSVs and retained specifications;
never imports the measurement/analyzer code, loads a model or accesses a device.
Writes a JSON audit and exits nonzero if any consistency check fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

MEMORY_FIELDS = (
    "allocator_peak_bytes",
    "allocator_peak_reserved_bytes",
    "nvml_sampled_process_peak_bytes",
)


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def comparison_identity(row):
    config = row["configuration"]
    ppl = row["quality"]["ppl"]
    fields = (
        "model",
        "device",
        "runtime",
        "workload",
        "quality_protocol",
        "source_digest",
        "data_sha256",
    )
    return {key: config.get(key) for key in fields} | {
        "campaign": row["campaign"],
        "token_ids_sha256": ppl["token_ids_sha256"],
        "scored_tokens": ppl["scored_tokens"],
    }


class Audit:
    def __init__(self, session):
        self.session = Path(session).resolve()
        self.failures = []
        self.inputs = {}
        self.checks = 0
        self.rows = []
        self.optional_missing = []

    def read(self, path):
        self.inputs[str(path.relative_to(self.session))] = file_hash(path)
        return json.loads(path.read_text())

    def check(self, condition, record, field, expected=None, actual=None):
        self.checks += 1
        if not condition:
            self.failures.append(
                {"record": record, "field": field, "expected": expected, "actual": actual}
            )

    def equal(self, actual, expected, record, field):
        self.check(actual == expected, record, field, expected, actual)

    def close(self, actual, expected, record, field):
        try:
            valid = not isinstance(actual, bool) and math.isfinite(float(actual))
            valid = valid and math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-10)
        except (TypeError, ValueError):
            valid = False
        self.check(valid, record, field, expected, actual)

    def peak(self, memory, record, phase):
        values = [memory.get(key) for key in MEMORY_FIELDS]
        valid = not memory.get("skipped") and all(number(v) and v >= 0 for v in values)
        self.check(valid, record, phase + ".memory_fields", "three nonnegative byte peaks", values)
        return max(values) / 2**30 if valid else None

    def audit_arc(self, row, record):
        arc = row["quality"]["arc"]
        items = arc["items"]
        self.check(bool(items), record, "arc.items", "nonempty", len(items))
        if not items:
            return
        ids = [item["id"] for item in items]
        self.equal(len(set(ids)), len(ids), record, "arc.unique_item_ids")
        self.equal(arc["item_ids_sha256"], canonical_hash(ids), record, "arc.item_ids_sha256")
        for flag, prediction, metric in (
            ("correct", "prediction", "acc"),
            ("correct_norm", "prediction_norm", "acc_norm"),
        ):
            for index, item in enumerate(items):
                self.check(type(item.get(flag)) is bool, record, f"arc.items[{index}].{flag}.type")
                self.equal(
                    item[flag],
                    item[prediction] == item["target"],
                    record,
                    f"arc.items[{index}].{flag}.prediction_matches_target",
                )
            self.close(
                arc[metric], sum(item[flag] for item in items) / len(items), record, "arc." + metric
            )
        self.check(bool(arc.get("choice_token_ids_sha256")), record, "arc.choice_token_ids_sha256")

    def check_spec(self, row, campaign_dir, plan, expected_source):
        record = row["study_job_id"]
        config = row["configuration"]
        spec_path = campaign_dir / "jobs" / record / "spec.json"
        if not spec_path.is_file():
            self.optional_missing.append(str(spec_path.relative_to(self.session)))
            return
        spec = self.read(spec_path)
        self.equal(row["task_id"], spec["task_id"], record, "spec.task_id")
        self.equal(config["source_digest"], spec["source_digest"], record, "spec.source_digest")
        if expected_source:
            self.equal(config["source_digest"], expected_source, record, "workflow.source_digest")
        for key in ("workload", "evaluation_stage", "execution_mode"):
            self.equal(config[key], spec[key], record, "spec." + key)
        for key in ("sha256", "split"):
            self.equal(config["corpus"][key], spec["corpus_" + key], record, "spec.corpus." + key)
        expected_corpus = {
            "path": spec["corpus_path"],
            "sha256": spec["corpus_sha256"],
            "split": spec["corpus_split"],
        }
        self.equal(config["corpus"], expected_corpus, record, "spec.corpus_identity")
        expected_data = {
            "corpus": expected_corpus,
            "arc_data_sha256": spec["data"]["sha256"],
            "allow_shared_calibration": False,
            "allowed_foreign_pid_births": {},
        }
        self.equal(config["data_sha256"], canonical_hash(expected_data), record, "spec.data_sha256")
        for key in ("weights_sha256", "tokenizer_sha256", "revision"):
            self.equal(config["model"][key], spec["artifact"][key], record, "spec.model." + key)
        for key, value in spec["config"]["quality"].items():
            self.equal(config["quality_protocol"].get(key), value, record, "spec.quality." + key)
        self.equal(
            len(row["measurements"]), spec["config"]["repeats"], record, "spec.performance_repeats"
        )
        self.equal(row["max_vram_gib"], spec["max_vram_gib"], record, "spec.max_vram_gib")
        for key in ("id", "keep_modules", "policy_id"):
            self.equal(
                config["recipe"].get(key), spec["recipe"].get(key), record, "spec.recipe." + key
            )
        if plan is not None:
            jobs = [job for job in plan["jobs"] if job["id"] == record]
            self.equal(len(jobs), 1, record, "frozen_plan.unique_job")
            if len(jobs) == 1:
                job = jobs[0]
                self.equal(spec["recipe"], job["recipe"], record, "frozen_plan.recipe")
                self.equal(spec["workload"], job["workload"], record, "frozen_plan.workload")
                self.equal(config["model"]["id"], job["model"], record, "frozen_plan.model")
                self.equal(
                    spec["max_vram_gib"], job["max_vram_gib"], record, "frozen_plan.max_vram_gib"
                )
                for key, value in job["quality"].items():
                    self.equal(
                        spec["config"]["quality"].get(key),
                        value,
                        record,
                        "frozen_plan.quality." + key,
                    )

    def campaign_metadata(self, directory, rows):
        campaign = directory.name
        path = self.session / "plans" / (campaign + ".json")
        plan = self.read(path) if path.is_file() else None
        if plan is not None:
            freeze_path = path.with_suffix(path.suffix + ".freeze.json")
            if freeze_path.is_file():
                freeze = self.read(freeze_path)
                self.equal(freeze["plan_sha256"], file_hash(path), campaign, "freeze.plan_sha256")
                self.equal(freeze["bytes"], path.stat().st_size, campaign, "freeze.bytes")
                self.equal(
                    freeze["policy_set_sha256"],
                    canonical_hash([j["recipe"] for j in plan["jobs"]]),
                    campaign,
                    "freeze.policy_set_sha256",
                )
                self.equal(
                    freeze["heldout_quality_used_for_selection"],
                    False,
                    campaign,
                    "freeze.heldout_selection",
                )
            else:
                self.optional_missing.append(str(freeze_path.relative_to(self.session)))
            self.equal(
                plan["selection_uses_heldout_test"], False, campaign, "plan.heldout_selection"
            )
            campaign_plan = directory / "plan.json"
            if campaign_plan.is_file():
                self.equal(
                    self.read(campaign_plan), plan, campaign, "campaign_plan.equals_frozen_plan"
                )
        else:
            self.optional_missing.append(str(path.relative_to(self.session)))
        launcher_path = directory / "launcher.json"
        if launcher_path.is_file():
            launcher = self.read(launcher_path)
            if plan is not None:
                self.equal(
                    launcher["plan_sha256"], file_hash(path), campaign, "launcher.plan_sha256"
                )
            for row in rows:
                for key in ("source_digest", "runtime"):
                    self.equal(
                        row["configuration"][key],
                        launcher[key],
                        row["study_job_id"],
                        "launcher." + key,
                    )
        return plan

    def audit_row(self, row, table, baseline, campaign_dir, plan, expected_source):
        record = row["study_job_id"]
        config = row["configuration"]
        recipe = config["recipe"]
        for field in ("cleanup_verified", "energy_isolated", "quality_batch_verified"):
            self.equal(row[field], True, record, "raw." + field)
        self.equal(row["status"], "complete", record, "raw.status")
        self.equal(row["evaluation_stage"], "heldout", record, "raw.stage")
        self.equal(config["corpus"]["split"], "test", record, "raw.corpus_split")
        if "allow_shared_calibration" in config:
            self.equal(
                config["allow_shared_calibration"], False, record, "raw.shared_calibration_disabled"
            )
            self.equal(
                config.get("allowed_foreign_pid_births"),
                {},
                record,
                "raw.allowed_foreign_pids_empty",
            )
        self.equal(
            config["quality_protocol"]["batch_size"],
            config["workload"]["batch_size"],
            record,
            "raw.quality_batch",
        )
        self.equal(row["configuration_id"], canonical_hash(config), record, "raw.configuration_id")
        applied = row["applied_policy"]
        self.equal(applied["verified"], True, record, "raw.policy_verified")
        self.equal(applied["policy_hash"], config["applied_policy_hash"], record, "raw.policy_hash")
        self.equal(
            applied["module_class_dtype_hash"],
            canonical_hash(applied["linear_module_inventory"]),
            record,
            "raw.module_inventory_hash",
        )
        self.equal(
            sorted(applied["requested_keep_modules"]),
            sorted(recipe["keep_modules"]),
            record,
            "raw.kept_modules",
        )
        self.equal(applied["policy_id"], recipe["policy_id"], record, "raw.policy_id")
        self.check_spec(row, campaign_dir, plan, expected_source)
        identity = comparison_identity(row)
        self.equal(
            table["comparison_group"], canonical_hash(identity), record, "csv.comparison_group"
        )
        if baseline is not None:
            self.equal(
                identity, comparison_identity(baseline), record, "baseline.raw_protocol_identity"
            )
            for key in ("item_ids_sha256", "choice_token_ids_sha256", "protocol"):
                self.equal(
                    row["quality"]["arc"][key],
                    baseline["quality"]["arc"][key],
                    record,
                    "baseline.arc." + key,
                )
        for field, expected in {
            "status": row["status"],
            "evaluation_stage": row["evaluation_stage"],
            "model_id": config["model"]["id"],
            "source_digest": config["source_digest"],
            "recipe": recipe["id"],
            "policy_id": recipe["policy_id"],
            "same_checkpoint_baseline_status": "matched"
            if baseline is not None
            else "missing_or_ambiguous",
        }.items():
            self.equal(table.get(field), expected, record, "csv." + field)
        self.equal(
            json.loads(table["kept_blocks"]),
            sorted(recipe["keep_modules"]),
            record,
            "csv.kept_blocks",
        )
        for field in ("cleanup_verified", "policy_verified", "quality_batch_matches_workload"):
            self.equal(table.get(field, "").lower(), "true", record, "csv." + field)

        ppl = row["quality"]["ppl"]
        scored = ppl["scored_tokens"]
        self.check(number(scored) and scored > 0, record, "raw.scored_tokens")
        nll = ppl["nll_sum"] / scored
        self.close(ppl["nll"], nll, record, "raw.nll_from_total")
        self.close(ppl["ppl"], math.exp(nll), record, "raw.ppl_from_exp_nll")
        if "blocks" in ppl:
            self.equal(
                sum(block["tokens"] for block in ppl["blocks"]),
                scored,
                record,
                "raw.ppl_block_tokens",
            )
            self.close(
                sum(block["nll_sum"] for block in ppl["blocks"]),
                ppl["nll_sum"],
                record,
                "raw.ppl_block_nll_sum",
            )
        measurements = row["measurements"]
        self.check(bool(measurements), record, "raw.performance_requests")
        self.equal(row["energy_probe"]["available"], True, record, "raw.energy_probe_available")
        for index, item in enumerate(measurements):
            self.equal(
                item["total_energy"]["valid"], True, record, f"raw.request[{index}].energy_valid"
            )
            for field, value in (
                ("energy_j", item["total_energy"]["raw_j"]),
                ("output_tokens", item["output_tokens"]),
                ("request_s", item["request_s"]),
            ):
                self.check(number(value) and value > 0, record, f"raw.request[{index}].{field}")
        metrics = {
            "nll": nll,
            "ppl": math.exp(nll),
            "scored_tokens": scored,
            "performance_requests": len(measurements),
            "request_GPU_J_per_output_token": sum(m["total_energy"]["raw_j"] for m in measurements)
            / sum(m["output_tokens"] for m in measurements),
            "request_p50_ms": statistics.median(m["request_s"] for m in measurements) * 1000,
            "actual_admission_cap_GiB": row["max_vram_gib"],
            "observed_whole_worker_peak_GiB": self.peak(row["memory"], record, "whole_worker"),
        }
        for phase, name in (
            ("performance", "generation"),
            ("load", "load"),
            ("ppl", "ppl"),
            ("arc", "arc"),
        ):
            metrics[f"observed_{name}_peak_GiB"] = self.peak(
                row["phase_memory"][phase], record, phase
            )
        if baseline is not None:
            reference_ppl = baseline["quality"]["ppl"]
            reference_nll = reference_ppl["nll_sum"] / reference_ppl["scored_tokens"]
            metrics["delta_NLL_vs_same_checkpoint_BF16"] = nll - reference_nll
            metrics["delta_PPL_vs_same_checkpoint_BF16"] = math.exp(nll) - math.exp(reference_nll)
        for field, expected in metrics.items():
            if expected is not None:
                self.close(table.get(field), expected, record, "csv." + field)
        self.audit_arc(row, record)
        self.rows.append(
            {
                "campaign": row["campaign"],
                "study_job_id": record,
                "metrics": metrics,
                "arc_items": len(row["quality"]["arc"]["items"]),
            }
        )

    def run(self):
        workflow = self.session / "workflow-config.json"
        config = self.read(workflow) if workflow.is_file() else {}
        expected_source = config.get("source_digest", config.get("expected_source"))
        tables = sorted((self.session / "analysis").glob("*/heldout/acquisitions.csv"))
        self.check(bool(tables), "session", "heldout_tables_exist")
        seen = set()
        for path in tables:
            self.inputs[str(path.relative_to(self.session))] = file_hash(path)
            with path.open(newline="") as handle:
                csv_rows = [r for r in csv.DictReader(handle) if r["evaluation_stage"] == "heldout"]
            by_campaign = defaultdict(list)
            for table in csv_rows:
                key = (table["campaign"], table["study_job_id"])
                self.check(key not in seen, str(key), "csv.unique_acquisition")
                seen.add(key)
                if Path(key[0]).name != key[0] or Path(key[1]).name != key[1]:
                    self.check(False, str(key), "safe_campaign_and_job_paths")
                    continue
                by_campaign[key[0]].append(table)
            for campaign, table_rows in by_campaign.items():
                directory = self.session / "campaigns" / campaign
                raw_path = directory / "results.jsonl"
                self.inputs[str(raw_path.relative_to(self.session))] = file_hash(raw_path)
                raw = [
                    json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()
                ]
                raw = [row for row in raw if row["evaluation_stage"] == "heldout"]
                self.equal(
                    len({r["study_job_id"] for r in raw}),
                    len(raw),
                    campaign,
                    "raw.unique_acquisitions",
                )
                self.equal(
                    sorted(r["study_job_id"] for r in raw),
                    sorted(r["study_job_id"] for r in table_rows),
                    campaign,
                    "csv.raw_roster",
                )
                metadata = path.parent / "analysis.json"
                if metadata.is_file():
                    self.equal(
                        self.read(metadata)["results_sha256"],
                        file_hash(raw_path),
                        campaign,
                        "analysis.raw_sha256",
                    )
                plan = self.campaign_metadata(directory, raw)
                references = defaultdict(list)
                for row in raw:
                    if row["configuration"]["recipe"]["id"] == "bf16" and not row["configuration"][
                        "recipe"
                    ].get("keep_modules"):
                        references[canonical_hash(comparison_identity(row))].append(row)
                raw_lookup = {r["study_job_id"]: r for r in raw}
                for table in table_rows:
                    record = table["study_job_id"]
                    try:
                        row = raw_lookup[record]
                        baseline = references[canonical_hash(comparison_identity(row))]
                        self.equal(len(baseline), 1, record, "baseline.unique_fresh_bf16")
                        self.audit_row(
                            row,
                            table,
                            baseline[0] if len(baseline) == 1 else None,
                            directory,
                            plan,
                            expected_source,
                        )
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                        ZeroDivisionError,
                        OverflowError,
                    ) as exc:
                        self.check(
                            False,
                            record,
                            "schema_or_calculation",
                            "valid complete raw record",
                            repr(exc),
                        )
        return {
            "status": "passed" if not self.failures else "failed",
            "session": str(self.session),
            "heldout_rows": len(self.rows),
            "checks": self.checks,
            "failures": self.failures,
            "optional_inputs_missing": sorted(set(self.optional_missing)),
            "inputs": self.inputs,
            "independently_recomputed": self.rows,
            "scope": "Artifact consistency only; no hardware execution, external energy calibration, or statistical significance claim",
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = Audit(args.session).run()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {
            "status": "failed",
            "session": str(args.session),
            "failures": [{"field": "audit_input", "actual": repr(exc)}],
        }
    result["audit_script_sha256"] = file_hash(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({key: result.get(key) for key in ("status", "heldout_rows", "checks")}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
