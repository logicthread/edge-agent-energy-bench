"""Phase 1 task sets: frozen files match the manifest, sets are disjoint, gold is statically consistent.
Run: python3 -m unittest tests.test_phase1_tasks"""
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(ROOT, "benchmarks", "phase1")
sys.path.insert(0, P1)
import build  # noqa: E402
import validate  # noqa: E402

UPSTREAM = os.path.join(ROOT, "work", "upstream")


def load(name):
    return [json.loads(line) for line in open(os.path.join(P1, name)) if line.strip()]


class TestPhase1Sets(unittest.TestCase):
    def test_static_validation(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            ok = validate.main(UPSTREAM if os.path.isdir(UPSTREAM) else None)
        self.assertTrue(ok, buf.getvalue())

    def test_composition(self):
        st = load("single_turn_200.jsonl")
        mt = load("multi_turn_200.jsonl")
        want = {c: nf for c, nf, _ in build.SINGLE_QUOTAS}
        got = {}
        for r in st:
            got[r["source_category"]] = got.get(r["source_category"], 0) + 1
        self.assertEqual(got, want)
        self.assertEqual(sum(r["source"] == "tau2_bench" for r in mt), build.TELECOM_FINAL)
        self.assertEqual(sum(r["source"] == "bfcl_v4" for r in mt), sum(nf for _, nf, _ in build.MULTI_BFCL_QUOTAS))

    def test_live_group_cap(self):
        st = load("single_turn_200.jsonl")
        for cat in ("live_simple", "live_multiple", "live_irrelevance"):
            groups = [build.live_group(r["source_id"]) for r in st if r["source_category"] == cat]
            self.assertEqual(len(groups), len(set(groups)), cat)

    def test_round_robin_spreads(self):
        import random
        out = build.round_robin({"a": [1, 2, 3, 4], "b": [5], "c": [6, 7]}, 5, random.Random(0))
        self.assertEqual(len(out), 5)
        self.assertEqual(len(set(out)), 5)
        self.assertTrue({5, 6, 7} & set(out[:3]) and 5 in out)

    @unittest.skipUnless(os.path.isdir(UPSTREAM), "upstream sources not fetched (work/upstream)")
    def test_rebuild_is_byte_identical(self):
        before = json.load(open(os.path.join(P1, "manifest.json")))["files_sha256"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            build.main(UPSTREAM)
        after = json.load(open(os.path.join(P1, "manifest.json")))["files_sha256"]
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
