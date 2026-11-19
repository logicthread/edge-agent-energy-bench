"""CPU checks for the replacement BFCL subset and safe model-input boundary."""

import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from benchmarks.edge_bfcl_300.build import (
    HERE,
    SETS,
    build,
    load_jsonl,
    static_errors,
    user_turn_count,
)
from benchmarks.edge_bfcl_300.dataset import load_split, prompt_for_turn, verify_hashes
from benchmarks.edge_bfcl_300.validate import validate

ROOT = HERE.parents[1]
ARCHIVE = ROOT / "artifacts/rtx-session-20261027/bfcl_eval-2026.3.23.tar.gz"


class TestEdgeBfcl300(unittest.TestCase):
    def test_frozen_composition_and_isolation(self):
        result = validate()
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["evaluation_tasks"], 300)
        self.assertEqual(result["checked_task_count"], 340)
        self.assertEqual(result["old_source_id_overlap"], 0)
        self.assertEqual(result["new_distinct_multi_scenarios"], 120)
        self.assertEqual(result["historical_scenario_overlap_by_set"]["multi_turn_100"], 60)

    def test_offline_sources_and_actual_multi_turns(self):
        for split, (kind, _, _) in SETS.items():
            for record in load_split(split):
                self.assertEqual(record["source"], "bfcl_v4")
                self.assertGreaterEqual(user_turn_count(record), 2 if kind == "multi_turn" else 1)
                if kind == "single_turn":
                    messages = [m for t in record["item"]["question"] for m in t]
                    self.assertEqual(sum(m["role"] == "user" for m in messages), 1)
                    self.assertFalse(any(m["role"] == "assistant" for m in messages))
                    self.assertLessEqual(
                        sum(len(m["content"].encode()) for m in messages if m["role"] == "user"),
                        800,
                    )

    def test_explicit_loader_keeps_answers_separate(self):
        records = load_split("single_turn_200")
        pairs = load_split("single_turn_200", include_answers=True)
        self.assertEqual(len(records), 200)
        self.assertNotIn("ground_truth", records[0])
        self.assertIn("ground_truth", pairs[0][1])
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            load_split("multi_turn_200")

    def test_current_turn_hides_future_and_held_tools(self):
        record = {
            "item": {
                "question": [
                    [{"role": "user", "content": "Now"}],
                    [{"role": "user", "content": "FUTURE_SECRET"}],
                ],
                "initial_config": {"private": "HIDDEN_STATE"},
            },
            "functions": [{"name": "available"}],
            "missed_function_docs": {"1": [{"name": "deferred"}]},
            "ground_truth": "GOLD_SECRET",
        }
        original = copy.deepcopy(record)
        first = prompt_for_turn(record)
        self.assertEqual(set(first), {"messages", "functions"})
        self.assertNotIn("SECRET", json.dumps(first))
        self.assertNotIn("HIDDEN_STATE", json.dumps(first))
        self.assertEqual([f["name"] for f in first["functions"]], ["available"])
        self.assertEqual(
            [f["name"] for f in prompt_for_turn(record, 1)["functions"]], ["available", "deferred"]
        )
        first["messages"][0]["content"] = "modified"
        first["functions"][0]["name"] = "modified"
        self.assertEqual(record, original)
        with self.assertRaises(ValueError):
            prompt_for_turn(record, 2)

    def test_multi_turn_must_contain_multiple_user_turns(self):
        record, gold = load_split("multi_turn_100", include_answers=True)[0]
        record, gold = copy.deepcopy(record), copy.deepcopy(gold)
        record["item"]["question"] = record["item"]["question"][:1]
        gold["ground_truth"] = gold["ground_truth"][:1]
        self.assertIn(
            "multi-turn requires at least two scripted user turns", static_errors(record, gold)
        )

    def test_tampered_prompt_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "benchmark"
            shutil.copytree(HERE, target, ignore=shutil.ignore_patterns("__pycache__"))
            with (target / "single_turn_200.jsonl").open("ab") as handle:
                handle.write(b"\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_split("single_turn_200", target)

    def test_repeated_scenario_variant_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "benchmark"
            shutil.copytree(HERE, target, ignore=shutil.ignore_patterns("__pycache__"))
            name = "dev_multi_turn_20"
            final = load_jsonl(target / "multi_turn_100.jsonl")[0]
            rows = load_jsonl(target / f"{name}.jsonl")
            answers = load_jsonl(target / "answers" / f"{name}.jsonl")
            replacement = final["source_id"].rsplit("_", 1)[1]
            rows[0]["source_id"] = rows[0]["source_id"].rsplit("_", 1)[0] + "_" + replacement
            rows[0]["item"]["id"] = rows[0]["source_id"]
            answers[0]["source_id"] = rows[0]["source_id"]
            manifest = json.loads((target / "manifest.json").read_text())
            for relative, data in [(f"{name}.jsonl", rows), (f"answers/{name}.jsonl", answers)]:
                content = "".join(json.dumps(row) + "\n" for row in data).encode()
                (target / relative).write_bytes(content)
                manifest["files_sha256"][relative] = hashlib.sha256(content).hexdigest()
            (target / "manifest.json").write_text(json.dumps(manifest))
            result = validate(target)
            self.assertFalse(result["valid"])
            self.assertTrue(
                any("underlying scenario repeated" in error for error in result["errors"])
            )

    @unittest.skipUnless(ARCHIVE.exists(), "Pinned BFCL archive not cached locally")
    def test_byte_identical_rebuild_and_bad_source_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            build(ARCHIVE, target)
            manifest = verify_hashes()
            for relative in [*manifest["files_sha256"], "manifest.json"]:
                self.assertEqual(
                    (target / relative).read_bytes(), (HERE / relative).read_bytes(), relative
                )
            invalid = target / "bad-source.tar.gz"
            invalid.write_bytes(b"incorrect source")
            with self.assertRaisesRegex(ValueError, "archive checksum mismatch"):
                build(invalid, target)


if __name__ == "__main__":
    unittest.main()
