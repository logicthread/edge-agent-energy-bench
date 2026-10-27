"""Phase 1 runner: tool-call parsing, latency math, queue order. Run: python3 -m unittest tests.test_phase1_runner"""
import os
import unittest

from harness.phase1 import toolcalls as T
from harness.phase1.metrics import call_metrics, pct, per_token_latencies
from harness.phase1 import runner as R

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "required": ["city"],
    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
                   "tags": {"type": "array"}, "opts": {"type": "object"}}}}}]


class TestToolCalls(unittest.TestCase):
    def test_lfm_pythonic(self):
        ex = T.extract([], "<|tool_call_start|>[get_weather(city='Paris', days=3)]<|tool_call_end|>", TOOLS)
        self.assertEqual(ex["source"], "text:lfm_pythonic")
        self.assertEqual(ex["calls"][0]["arguments"], {"city": "Paris", "days": 3})

    def test_granite_xml_coerced(self):
        txt = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n" \
              "<parameter=metric>\ntrue\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>"
        ex = T.extract([], txt, TOOLS)
        self.assertEqual(ex["source"], "text:granite_xml")
        self.assertEqual(ex["calls"][0]["arguments"], {"city": "Paris", "days": 3, "metric": True, "tags": ["a", "b"]})
        self.assertEqual(T.validate(ex["calls"][0], TOOLS), [])

    def test_minicpm_xml_cdata(self):
        txt = '<function name="get_weather"><param name="city"><![CDATA[New\nYork & co]]></param><param name="days">2</param></function>'
        ex = T.extract([], txt, TOOLS)
        self.assertEqual(ex["source"], "text:minicpm_xml")
        self.assertEqual(ex["calls"][0]["arguments"], {"city": "New\nYork & co", "days": 2})

    def test_hermes_json(self):
        ex = T.extract([], '<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>', TOOLS)
        self.assertEqual(ex["calls"][0]["arguments"], {"city": "Rome"})

    def test_server_calls_preferred_and_bad_json_flagged(self):
        ex = T.extract([{"id": "1", "name": "get_weather", "arguments": '{"city": "Oslo"}'},
                        {"id": "2", "name": "get_weather", "arguments": "{bad"}], "ignored", TOOLS)
        self.assertEqual(ex["source"], "server")
        self.assertEqual(len(ex["calls"]), 1)
        self.assertEqual(len(ex["malformed"]), 1)

    def test_unparseable_markup_is_malformed(self):
        ex = T.extract([], "<tool_call>not a call</tool_call>", TOOLS)
        self.assertEqual(ex["calls"], [])
        self.assertTrue(ex["malformed"])

    def test_validate_flags_problems(self):
        errs = T.validate({"name": "get_weather", "arguments": {"days": "3", "zzz": 1}}, TOOLS)
        self.assertIn("missing required city", errs)
        self.assertIn("unknown parameter zzz", errs)
        self.assertIn("days: expected integer", errs)
        self.assertEqual(T.validate({"name": "nope", "arguments": {}}, TOOLS), ["unknown function nope"])

    def test_split_reasoning(self):
        self.assertEqual(T.split_reasoning("<think>plan</think>answer"), ("plan", "answer"))
        self.assertEqual(T.split_reasoning("plan only</think>x"), ("plan only", "x"))
        self.assertEqual(T.split_reasoning("<think>never closed"), ("never closed", ""))


class TestMetrics(unittest.TestCase):
    def test_pct(self):
        self.assertEqual(pct([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(pct([5], 90), 5)
        self.assertIsNone(pct([], 50))

    def test_per_token_latency_splits_batched_chunks(self):
        # chunks at t=0 (ttft), 0.1 (1 tok), 0.4 (3 toks): gaps 0.1, then 0.1 x3
        lat = per_token_latencies([0.0, 0.1, 0.4], [1, 1, 3])
        self.assertEqual(len(lat), 4)
        for x in lat:
            self.assertAlmostEqual(x, 0.1)

    def test_call_metrics(self):
        res = {"t_send": 10.0, "t_end": 12.0, "t_first_token": 10.5, "t_first_answer": 11.0,
               "tok_times": [10.5, 10.6, 10.7, 10.8], "tok_counts": [1, 1, 1, 1], "tok_kinds": ["r", "r", "a", "a"],
               "usage": {"prompt_tokens": 100, "completion_tokens": 4}, "finish_reason": "stop",
               "timings": {"prompt_n": 100, "prompt_ms": 500.0, "predicted_ms": 400.0}}
        m = call_metrics(res, 16384)
        self.assertAlmostEqual(m["ttft_s"], 0.5)
        self.assertAlmostEqual(m["ttfa_s"], 1.0)
        self.assertEqual(m["reasoning_tokens"], 2)
        self.assertEqual(m["answer_tokens"], 2)
        self.assertAlmostEqual(m["prefill_tok_s"], 200.0)
        self.assertAlmostEqual(m["decode_tok_s"], 10.0)
        self.assertAlmostEqual(m["itl_mean_ms"], 100.0, places=3)
        self.assertFalse(m["truncated"])


class TestQueue(unittest.TestCase):
    def test_order_bitwidth_then_mlx_thinking_off_first(self):
        q = R.queue(passes=2)
        if not q:
            self.skipTest("no staged configs")
        p1 = [x for x in q if x["pass"] == 1]
        fam = [x["config"]["family"] for x in p1]
        rt = [x["config"]["runtime"] for x in p1]
        first_mlx = next((i for i, r in enumerate(rt) if r.startswith("mlx")), len(rt))
        self.assertTrue(all(r.startswith("mlx") for r in rt[first_mlx:]))
        bits = [0 if "INT4" in f else 1 if "INT8" in f else 2 for f in fam[:first_mlx]]
        self.assertEqual(bits, sorted(bits))
        for a, b in zip(p1, p1[1:]):
            if a["config"]["id"] == b["config"]["id"]:
                self.assertEqual((a["mode"], b["mode"]), ("off", "on"))
        self.assertEqual(len(q), 2 * len(p1))
        self.assertEqual(len({x["key"] for x in q}), len(q))
        self.assertTrue(all(x["mode"] == "on" for x in q if x["config"]["model"] == "lfm25-2.6b"))

    def test_tasks_order_and_counts(self):
        t = R.tasks_for("final")
        self.assertEqual(len(t), 400)
        kinds = [r["scoring"] for _, r, _ in t]
        self.assertEqual(kinds[:200].count("tau2_reward_basis") + kinds[:200].count("bfcl_multi_turn_state_and_response"), 0)
        self.assertEqual(kinds[-50:], ["tau2_reward_basis"] * 50)


if __name__ == "__main__":
    unittest.main()


class TestSubset(unittest.TestCase):
    def test_subset_frozen_and_composed(self):
        import json
        import sys
        sys.path.insert(0, os.path.join(R.ROOT, "benchmarks", "phase1"))
        import make_subset
        frozen = json.load(open(os.path.join(R.BENCH, "subset_150.json")))
        rebuilt = make_subset.make()
        self.assertEqual(rebuilt["task_ids_sha256"], frozen["task_ids_sha256"])
        t = R.tasks_for("final", "subset_150")
        self.assertEqual(len(t), 150)
        kinds = [("telecom" if r["source"] == "tau2_bench" else "single" if r["kind"] == "single_turn" else "multi") for _, r, _ in t]
        self.assertEqual((kinds.count("single"), kinds.count("multi"), kinds.count("telecom")), (100, 30, 20))
        irr = sum(r["scoring"] == "bfcl_irrelevance" for _, r, _ in t)
        self.assertEqual(irr, 15)

    def test_queue_modes_and_configs(self):
        ids = ["m4-gguf-minicpm5-q4_k_m", "m4-gguf-lfm25-qad-q4_0", "m4-gguf-granite42-q4_k_m",
               "m4-gguf-minicpm5-q8_0", "m4-gguf-lfm25-q8_0", "m4-gguf-granite42-q8_0"]
        q = R.queue(passes=1, only=ids, modes=["on"])
        if len(q) < 6:
            self.skipTest("configs not staged")
        expected_ids = [cid.replace("m4-", "rtx-", 1) for cid in ids] if R.DEVICE == "rtx" else ids
        self.assertEqual([x["config"]["id"] for x in q], expected_ids)
        if R.DEVICE == "rtx":
            self.assertEqual([x["config"]["staged_id"] for x in q], ids)
        self.assertTrue(all(x["mode"] == "on" for x in q))


class TestNvprobe(unittest.TestCase):
    """RTX energy math (D-088): cumulative counters interpolated at task boundaries; idle floor from the idle phase."""

    def test_integrate_counter(self):
        import json
        import tempfile
        from harness.phase1 import nvprobe as NV
        rows = [{"phase": "meta", "rapl_range_uj": 1000}]
        # idle: 20 W for 2 s; run: 120 W from t=2; CPU counter wraps at 1000 µJ
        for i in range(0, 21):
            t = i * 0.5
            e = 20 * min(t, 2) + 120 * max(t - 2, 0)
            rows.append({"phase": "idle" if t <= 2 else "run", "t": 100 + t, "e_mj": e * 1e3, "p_mw": 0, "temp_c": 50 + i,
                         "reasons": 0x20 if i > 18 else 1, "cpu_uj": int(i * 100) % 1000})
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write("\n".join(json.dumps(r) for r in rows))
        tr = NV.load_trace(f.name)
        self.assertAlmostEqual(tr["idle_w"], 20.0)
        e = NV.integrate(tr, 104.25, 106.25, tr["idle_w"])
        self.assertAlmostEqual(e["E_pstr"], 240.0)
        self.assertAlmostEqual(e["cE_pstr"], 200.0)
        self.assertEqual(e["tmax"], 50 + 12)
        self.assertIsNone(e["dE_dram"])
        c = NV.integrate(tr, 104.5, 105.5, 0)["E_cpu_rapl"]  # 900 -> 1100 across the wrap: 200 µJ
        self.assertAlmostEqual(c, 200e-6)
        self.assertAlmostEqual(NV.integrate(tr, 109.0, 110.0, 0)["therm_frac"], 2 / 3)
        os.remove(f.name)
