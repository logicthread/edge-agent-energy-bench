"""Raw-energy and fixed-denominator checks for collected task analysis."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_agentic_uniform.py"
SPEC = importlib.util.spec_from_file_location("agentic_analysis", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AnalysisTests(unittest.TestCase):
    def setup_run(self, directory, records):
        metadata = {
            "task_order": ["formatting_01", "formatting_02", "workspace_01", "multi_turn_01"],
            "model_repo": "fixture/model",
            "recipe": "bf16",
            "execution_mode": "quiet",
            "energy_measurement_mode": "amplified_fresh_request_block",
            "dataset_sha256": "dataset",
            "script_sha256": "source",
            "model_revision": "revision",
        }
        directory = Path(directory)
        (directory / "run.json").write_text(json.dumps(metadata))
        (directory / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        return directory

    def record(self, valid=False):
        return {
            "task_id": "formatting_01",
            "category": "formatting",
            "success": True,
            "output_tokens": 3,
            "energy": {
                "valid": valid,
                "joules": 2,
                "block_counter_before_mj": 1000,
                "block_counter_after_mj": 5000,
                "block_requests": 2,
                "repeated_output_identical": True,
                "repeat_output_token_counts": [3, 3],
                "repeat_matches_primary": [True, True],
            },
        }

    def test_partial_accuracy_keeps_scheduled_denominator_and_invalid_energy_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, rows = MODULE.inspect_run(self.setup_run(directory, [self.record()]))
        self.assertEqual(summary["accuracy_percent"], 25)
        self.assertEqual(rows[0]["scheduled_category_tasks"], 2)
        self.assertIsNone(rows[0]["gpu_j"])
        self.assertEqual(rows[0]["raw_gpu_j"], 2)
        self.assertIsNone(summary["amortized_gpu_j_per_success"])

    def test_unscored_initialization_failure_is_not_zero_percent_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, rows = MODULE.inspect_run(self.setup_run(directory, []))
        self.assertIsNone(summary["accuracy_percent"])
        self.assertEqual(summary["status"], "unscored_initialization_failure")
        self.assertEqual(rows, [])

    def test_amplified_energy_must_agree_with_counters_and_repeat_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, rows = MODULE.inspect_run(self.setup_run(directory, [self.record(True)]))
            self.assertEqual(rows[0]["gpu_j"], 2)
            self.assertEqual(summary["energy_coverage_percent"], 25)
            for key, bad_value in [
                ("joules", 3),
                ("repeat_output_token_counts", [3, 4]),
                ("block_requests", True),
                ("repeated_output_identical", False),
            ]:
                record = copy.deepcopy(self.record(True))
                record["energy"][key] = bad_value
                with self.assertRaises(ValueError):
                    MODULE.inspect_run(self.setup_run(directory, [record]))

    def test_precision_comparisons_require_matching_protocol_and_pair_task_outcomes(self):
        baseline = {
            "complete": True,
            "attempted": 2,
            "recipe": "bf16",
            "acquisition": "base",
            "comparison_protocol_sha256": "same",
            "model": "fixture/model",
            "cohort": "quiet/1s",
            "accuracy_percent": 100,
            "peak_observed_process_gib": 6,
        }
        quant = dict(
            baseline,
            recipe="nf4",
            acquisition="quant",
            accuracy_percent=50,
            peak_observed_process_gib=3,
        )
        rows = [
            {
                "acquisition": "base",
                "task_id": "a",
                "success": True,
                "energy_valid": True,
                "gpu_j": 2,
                "latency_ms": 100,
            },
            {
                "acquisition": "base",
                "task_id": "b",
                "success": True,
                "energy_valid": True,
                "gpu_j": 4,
                "latency_ms": 200,
            },
            {
                "acquisition": "quant",
                "task_id": "a",
                "success": True,
                "energy_valid": True,
                "gpu_j": 3,
                "latency_ms": 200,
            },
            {
                "acquisition": "quant",
                "task_id": "b",
                "success": False,
                "energy_valid": True,
                "gpu_j": 5,
                "latency_ms": 400,
            },
        ]
        pairs = MODULE.paired_comparisons([baseline, quant], rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["bf16_only_correct"], pairs[0]["nf4_only_correct"]), (1, 0))
        self.assertEqual(pairs[0]["accuracy_change_percentage_points"], -50)
        self.assertAlmostEqual(pairs[0]["nf4_over_bf16_energy_ratio"], 4 / 3)
        self.assertEqual(pairs[0]["nf4_over_bf16_latency_ratio"], 2)
        quant["comparison_protocol_sha256"] = "different-window-or-source"
        self.assertEqual(MODULE.paired_comparisons([baseline, quant], rows), [])


if __name__ == "__main__":
    unittest.main()
