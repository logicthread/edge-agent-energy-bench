"""Check that long-window accounting never disguises missing individual-task energy."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from harness.phase1.rtx_reporting import pareto_flags, sequence_energy, summarize
from scripts.analyze_phase1_rtx import load_archives


def rows():
    return [
        {
            "task_id": "a",
            "success": True,
            "t_start": 1.0,
            "t_end": 1.05,
            "task_latency_s": 0.05,
            "foreign_pids": [],
            "energy": {"before_mj": 1000, "after_mj": 1000, "valid": False, "joules": None},
        },
        {
            "task_id": "b",
            "success": False,
            "failure": "wrong_call",
            "t_start": 1.1,
            "t_end": 2.0,
            "task_latency_s": 0.9,
            "foreign_pids": [],
            "energy": {"before_mj": 1500, "after_mj": 5000, "valid": True, "joules": 3.5},
        },
    ]


class TestSequenceEnergy(unittest.TestCase):
    def test_missing_memory_is_not_zero_and_empty_schedule_is_incomplete(self):
        result = summarize([], [], {})
        self.assertFalse(result["complete"])
        self.assertIsNone(result["accuracy_percent"])
        self.assertIsNone(result["peak_gpu_process_gib"])
        self.assertFalse(result["sequence_energy_valid"])

    def test_sequence_includes_gaps_but_does_not_impute_short_task_energy(self):
        data = rows()
        result = sequence_energy(data, ["a", "b"], {})
        self.assertTrue(result["valid"])
        self.assertEqual(result["joules"], 4.0)
        self.assertEqual(result["joules_per_scheduled_task"], 2.0)
        self.assertEqual(result["joules_per_success"], 4.0)
        self.assertIsNone(data[0]["energy"]["joules"])
        summary = summarize(data, ["a", "b"], {})
        self.assertEqual(summary["accuracy_percent"], 50.0)
        self.assertEqual(summary["sum_valid_task_gpu_j"], 3.5)
        self.assertEqual(summary["task_energy_coverage_percent"], 50.0)

    def test_partial_and_mismatched_task_sets_cannot_be_complete_points(self):
        for expected in [["a", "b", "c"], ["a", "c"], ["a", "a"]]:
            self.assertFalse(sequence_energy(rows(), expected, {})["valid"])
            self.assertIsNone(summarize(rows(), expected, {})["accuracy_percent"])

    def test_counter_resets_and_foreign_work_invalidate_sequence(self):
        for mode in ["counter", "foreign", "overlap", "missing"]:
            data = rows()
            if mode == "counter":
                data[1]["energy"]["before_mj"] = 900
            elif mode == "foreign":
                data[0]["foreign_pids"] = [99]
            elif mode == "overlap":
                data[1]["t_start"] = 1.04
            else:
                data[0]["energy"]["before_mj"] = None
            self.assertFalse(sequence_energy(data, ["a", "b"], {})["valid"])
        self.assertFalse(
            sequence_energy(rows(), ["a", "b"], {"sampler_errors": ["NVMLError"]})["valid"]
        )

    def test_zero_success_has_no_joules_per_success(self):
        data = rows()
        data[0]["success"] = False
        self.assertIsNone(sequence_energy(data, ["a", "b"], {})["joules_per_success"])


class TestPareto(unittest.TestCase):
    def test_accuracy_is_maximized_costs_minimized_and_partial_points_excluded(self):
        base = {
            "complete": True,
            "sequence_energy_valid": True,
            "accuracy_percent": 50,
            "sequence_gpu_j_per_task": 10,
            "mean_task_latency_s": 2,
            "peak_gpu_process_gib": 3,
        }
        points = [
            base,
            {**base, "accuracy_percent": 40},
            {**base, "sequence_gpu_j_per_task": 5},
            {**base, "complete": False},
            {**base, "sequence_energy_valid": False},
            {**base, "accuracy_percent": 60, "sequence_gpu_j_per_task": 20},
        ]
        self.assertEqual(pareto_flags(points), [False, False, True, None, None, True])


class TestVerifiedArchives(unittest.TestCase):
    def write_archive(self, folder, name, prefix, data, raw_suffix=""):
        path = folder / name
        meta = {"source_config_id": "m4-gguf-test", "subset": "subset_150", "started_epoch": 1.0}
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(prefix + "/run.json", json.dumps(meta))
            archive.writestr(
                prefix + "/attempts.jsonl",
                "".join(json.dumps(row) + "\n" for row in data) + raw_suffix,
            )
        receipt_path = folder / "LOCAL_BACKUP_RECEIPTS.json"
        receipts = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        receipts[name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        receipt_path.write_text(json.dumps(receipts))

    def test_final_archive_does_not_duplicate_configuration_acquisition(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_archive(folder, "config.zip", "rtx-test", rows())
            self.write_archive(folder, "final.zip", "results/session-01/rtx-test", rows())
            points, inputs = load_archives(folder)
            self.assertEqual(len(points), 1)
            self.assertEqual(len(points[0]["rows"]), 2)
            self.assertEqual(len(inputs), 2)

    def test_conflicting_acquisition_copies_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_archive(folder, "config.zip", "rtx-test", rows())
            changed = rows()
            changed[0]["success"] = False
            self.write_archive(folder, "final.zip", "results/session-01/rtx-test", changed)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                load_archives(folder)

    def test_changed_archive_is_rejected_before_results_are_loaded(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_archive(folder, "config.zip", "rtx-test", rows())
            with (folder / "config.zip").open("ab") as stream:
                stream.write(b"unexpected change")
            with self.assertRaisesRegex(ValueError, "differs"):
                load_archives(folder)

    def test_torn_final_record_preserves_prior_rows_and_marks_infrastructure_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_archive(folder, "config.zip", "rtx-test", rows()[:1], raw_suffix="{")
            points, _ = load_archives(folder)
            self.assertEqual(len(points[0]["rows"]), 1)
            self.assertIn("truncated", points[0]["meta"]["infrastructure_error"])


if __name__ == "__main__":
    unittest.main()
