"""Known-input checks for the smaller physical workload and its provenance."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from benchmarks.edge_bfcl_250.build import build
from benchmarks.edge_bfcl_250.dataset import HERE, load_split, verify_hashes
from benchmarks.edge_bfcl_250.validate import validate


class TestEdgeBfcl250(unittest.TestCase):
    def test_physical_composition_unchanged_payloads_and_isolation(self):
        result = validate()
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["evaluation_tasks"], 250)
        self.assertEqual(result["checked_task_count"], 290)
        self.assertEqual(result["historically_unused_evaluation_multi_scenarios"], 20)
        self.assertEqual(len(load_split("single_turn_200")), 200)
        pairs = load_split("multi_turn_50", include_answers=True)
        self.assertEqual(len(pairs), 50)
        self.assertNotIn("ground_truth", pairs[0][0])
        self.assertIn("ground_truth", pairs[0][1])
        self.assertEqual(
            verify_hashes()["sets"]["multi_turn_50"]["categories"],
            {"base": 17, "miss_func": 17, "miss_param": 16},
        )
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            load_split("multi_turn_100")

    def test_metadata_selection_rebuild_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as temporary:
            build(temporary)
            for name in [*verify_hashes()["files_sha256"], "manifest.json"]:
                self.assertEqual(
                    (HERE / name).read_bytes(), (Path(temporary) / name).read_bytes(), name
                )
            with self.assertRaises(FileExistsError):
                build(temporary)

    def test_tampering_rejected_and_altered_gold_detected_even_if_rehashed(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "dataset"
            shutil.copytree(HERE, target, ignore=shutil.ignore_patterns("__pycache__"))
            path = target / "answers/multi_turn_50.jsonl"
            rows = path.read_text().splitlines()
            record = json.loads(rows[0])
            record["ground_truth"][0] = ["incorrect_function()"]
            rows[0] = json.dumps(record)
            path.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_split("multi_turn_50", target)
            manifest = json.loads((target / "manifest.json").read_text())
            manifest["files_sha256"]["answers/multi_turn_50.jsonl"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            (target / "manifest.json").write_text(json.dumps(manifest))
            result = validate(target)
            self.assertFalse(result["valid"])
            self.assertTrue(any("Changed parent payload" in e for e in result["errors"]))


if __name__ == "__main__":
    unittest.main()
