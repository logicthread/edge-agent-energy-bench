"""CPU checks for CUDA collection math and frozen-task selection."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts import run_phase1_rtx as collector


class TestEnergyAccounting(unittest.TestCase):
    def test_counter_millijoules_convert_to_joules(self):
        record = collector.energy_record(1000, 3500, 1.0, set())
        self.assertTrue(record["valid"])
        self.assertEqual(record["joules"], 2.5)

    def test_unreliable_or_contaminated_windows_have_no_energy_value(self):
        for before, after, elapsed, foreign in [
            (None, 3500, 1.0, set()),
            (1000, None, 1.0, set()),
            (1000, 1000, 1.0, set()),
            (3500, 1000, 1.0, set()),
            (1000, 3500, 0.05, set()),
            (1000, 3500, 1.0, {42}),
        ]:
            with self.subTest(before=before, after=after, elapsed=elapsed, foreign=foreign):
                record = collector.energy_record(before, after, elapsed, foreign)
                self.assertFalse(record["valid"])
                self.assertIsNone(record["joules"])

    def test_incomplete_energy_cannot_be_reported_as_total_per_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            rows = [
                {
                    "task_id": "a",
                    "success": True,
                    "task_latency_s": 1.0,
                    "energy": collector.energy_record(0, 2000, 1.0, set()),
                },
                {
                    "task_id": "b",
                    "success": False,
                    "task_latency_s": 3.0,
                    "energy": collector.energy_record(2000, 6000, 3.0, set()),
                },
            ]
            path = folder / "attempts.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            summary = collector.write_summary(folder, 3)
            self.assertFalse(summary["complete"])
            self.assertIsNone(summary["amortized_gpu_j_per_success"])
            self.assertEqual(summary["total_valid_task_gpu_j"], 6.0)
            self.assertAlmostEqual(summary["accuracy_percent_over_scheduled"], 100 / 3)
            summary = collector.write_summary(folder, 2)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["amortized_gpu_j_per_success"], 6.0)
            rows[1]["energy"] = collector.energy_record(6000, 6000, 3.0, set())
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            summary = collector.write_summary(folder, 2)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["valid_energy_attempts"], 1)
            self.assertIsNone(summary["amortized_gpu_j_per_success"])


class TestTransferAccounting(unittest.TestCase):
    def test_transfer_overlap_and_open_intervals(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "transfers.jsonl"
            self.assertIsNone(collector.transfer_overlap(path, 5, 6))
            events = [
                {"event": "start", "transfer_id": "a", "epoch": 10},
                {"event": "end", "transfer_id": "a", "epoch": 20},
                {"event": "start", "transfer_id": "b", "epoch": 30},
            ]
            path.write_text("".join(json.dumps(event) + "\n" for event in events))
            self.assertFalse(collector.transfer_overlap(path, 5, 6))
            self.assertTrue(collector.transfer_overlap(path, 15, 18))
            self.assertFalse(collector.transfer_overlap(path, 21, 29))
            self.assertTrue(collector.transfer_overlap(path, 35, 36))


class TestFrozenCases(unittest.TestCase):
    def test_exact_subset_has_unique_ids_and_matching_gold(self):
        cases = collector.load_cases("subset_150")
        self.assertEqual(len(cases), 150)
        self.assertEqual(len({record["task_id"] for _, record, _ in cases}), 150)
        self.assertEqual(sum(record["kind"] == "single_turn" for _, record, _ in cases), 100)
        self.assertEqual(sum(record["source"] == "tau2_bench" for _, record, _ in cases), 20)
        self.assertEqual(sum(record["scoring"] == "bfcl_irrelevance" for _, record, _ in cases), 15)
        for _, record, gold in cases:
            self.assertEqual(record["task_id"], gold["task_id"])


if __name__ == "__main__":
    unittest.main()
