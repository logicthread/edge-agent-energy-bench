"""CPU tests for deterministic task scoring and fixed-denominator summaries."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "agentic_uniform", ROOT / "scripts/run_agentic_uniform.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class UniformScoringTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
        "optional local Torch runtime",
    )
    def test_generic_tokenizer_segments_are_filtered_before_real_llama_generation(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
            )
        ).eval()
        encoded = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
            "token_type_ids": torch.zeros((1, 3), dtype=torch.long),
        }
        with torch.inference_mode():
            output = model.generate(
                **MODULE.causal_inputs(encoded), max_new_tokens=1, do_sample=False, pad_token_id=0
            )
        self.assertEqual(output.shape, (1, 4))
        self.assertNotIn("token_type_ids", encoded)

    def test_all_200_gold_answers_pass_the_frozen_scoring_contract(self):
        import json

        folder = ROOT / "benchmarks/edge_tasks"
        tasks = json.loads((folder / "tasks-200.json").read_text())
        fixtures = json.loads((folder / "workspace-fixtures.json").read_text())
        failed = []
        for task in tasks:
            answer = (
                json.dumps(task["expected"], ensure_ascii=False)
                if isinstance(task["expected"], dict)
                else task["expected"]
            )
            if not MODULE.score(task, answer, fixtures)[0]:
                failed.append(task["task_id"])
        self.assertEqual(failed, [])

    def test_sql_fixture_accepts_equivalent_select_and_rejects_mutation_or_host_access(self):
        task = {
            "task_id": "workspace_21",
            "expected": "SELECT COUNT(*) AS missing FROM jobs WHERE owner IS NULL;",
        }
        fixture = {
            "kind": "sqlite",
            "setup": [
                "CREATE TABLE jobs(id INTEGER,owner TEXT)",
                "INSERT INTO jobs VALUES (1,NULL),(2,'a'),(3,NULL)",
            ],
            "rows": [[2]],
            "columns": ["missing"],
        }
        fixtures = {task["task_id"]: fixture}
        self.assertTrue(
            MODULE.score(task, "SELECT SUM(owner IS NULL) AS missing FROM jobs;", fixtures)[0]
        )
        for query in [
            "DROP TABLE jobs;",
            "ATTACH '/tmp/private.db' AS other;",
            "PRAGMA database_list;",
            "SELECT load_extension('x');",
            "SELECT COUNT(*) AS missing FROM jobs;",
        ]:
            self.assertFalse(MODULE.score(task, query, fixtures)[0])

    def test_regex_fixture_accepts_equivalent_pattern_without_shell_evaluation(self):
        task = {"task_id": "workspace_31", "expected": "^[0-9]{4}$"}
        fixtures = {
            task["task_id"]: {
                "kind": "regex",
                "positive": ["0000", "1234"],
                "negative": ["123", "12345", "+1234", "１２３４"],
            }
        }
        self.assertTrue(MODULE.score(task, "^([0-9][0-9][0-9][0-9])$", fixtures)[0])
        self.assertFalse(MODULE.score(task, ".*", fixtures)[0])
        self.assertFalse(MODULE.score(task, "$(touch /tmp/never-executed)", fixtures)[0])

    def test_structural_json_allows_key_order_but_rejects_wrong_types_extra_keys_and_prose(self):
        task = {"expected": {"tool": "set_light", "arguments": {"power": True, "level": 35}}}
        self.assertTrue(
            MODULE.score(task, '{"arguments":{"level":35,"power":true},"tool":"set_light"}')[0]
        )
        for response in [
            '{"tool":"set_light","arguments":{"power":1,"level":35}}',
            '{"tool":"set_light","arguments":{"power":true,"level":"35"}}',
            '{"tool":"set_light","arguments":{"power":true,"level":35},"extra":0}',
            'Here: {"tool":"set_light","arguments":{"power":true,"level":35}}',
            '{"tool":"wrong","tool":"set_light","arguments":{"power":true,"level":35}}',
        ]:
            self.assertFalse(MODULE.score(task, response)[0])

    def test_json_array_order_and_error_flags_remain_strict(self):
        self.assertFalse(MODULE.typed_equal(["a", "b"], ["b", "a"]))
        task = {"expected": {"error": "UNSUPPORTED_REQUEST", "tool": None}}
        self.assertTrue(MODULE.score(task, '{"tool":null,"error":"UNSUPPORTED_REQUEST"}')[0])
        self.assertFalse(MODULE.score(task, '{"tool":"delete","error":"UNSUPPORTED_REQUEST"}')[0])

    def test_canonical_shell_tokens_accept_quote_variants_without_execution(self):
        task = {"expected": "grep -F -- '[ERROR]' 'logs/service run.log'"}
        self.assertTrue(MODULE.score(task, 'grep -F -- "[ERROR]" "logs/service run.log"')[0])
        for response in [
            "grep -F -- '[ERROR]' 'logs/service run.log'; rm -rf /",
            "```bash\ngrep -F -- '[ERROR]' 'logs/service run.log'\n```",
        ]:
            self.assertFalse(MODULE.score(task, response)[0])

    def test_shell_operators_and_expansion_sensitive_quotes_are_not_discarded(self):
        expected = "printf '%s\\n' 'a' | sort"
        task = {"expected": expected}
        self.assertFalse(MODULE.score(task, "printf '%s\\n' 'a' '|' sort")[0])
        glob = {"expected": "grep -F -- '*.log' 'list.txt'"}
        self.assertFalse(MODULE.score(glob, "grep -F -- *.log 'list.txt'")[0])
        literal = {"expected": "printf '%s\\n' '$HOME'"}
        self.assertFalse(MODULE.score(literal, "printf '%s\\n' \"$HOME\"")[0])

    def test_sql_tokens_ignore_keyword_case_but_preserve_string_literals(self):
        task = {"expected": "SELECT id FROM orders WHERE status = 'paid';"}
        self.assertTrue(MODULE.score(task, "select id from orders where status='paid';")[0])
        self.assertFalse(MODULE.score(task, "SELECT id FROM orders WHERE status = 'PAID';")[0])
        self.assertFalse(
            MODULE.score(task, "SELECT id FROM orders WHERE status = 'paid'; DROP TABLE orders;")[0]
        )

    def test_missing_responses_keep_scheduled_denominator_and_zero_success_energy_undefined(self):
        tasks = [{"category": "a"}, {"category": "a"}, {"category": "b"}]
        row = {
            "success": True,
            "category": "a",
            "latency_ms": 10,
            "energy": {"valid": True, "joules": 2},
        }
        summary = MODULE.summarize(tasks, [row])
        self.assertAlmostEqual(summary["accuracy_percent_over_scheduled"], 100 / 3)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["category"]["b"]["accuracy_percent_over_scheduled"], 0)
        failed = {**row, "success": False}
        self.assertIsNone(MODULE.summarize(tasks, [failed])["amortized_gpu_j_per_success"])
        invalid = {**row, "energy": {"valid": False, "joules": None}}
        self.assertIsNone(MODULE.summarize(tasks, [invalid])["amortized_gpu_j_per_success"])


if __name__ == "__main__":
    unittest.main()
