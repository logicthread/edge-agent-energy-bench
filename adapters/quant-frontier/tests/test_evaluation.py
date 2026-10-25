import math

from quant_frontier.common import Deadline
from quant_frontier.evaluation import evaluate_arc, evaluate_ppl, prompt_rows


class UniformBackend:
    def score_window(self, tokens, first_target):
        count = len(tokens) - first_target
        return count * math.log(11), count

    def score_choice(self, prompt, choice, context):
        return {"right": (-1.0, 1), "wrong": (-3.0, 2)}[choice]


def test_ppl_windows_use_token_weighted_likelihood():
    result = evaluate_ppl(UniformBackend(), list(range(29)), 8, 3, Deadline(5))
    assert result["scored_tokens"] == 28
    assert abs(result["ppl"] - 11) < 1e-10


def test_arc_keeps_item_ids_and_likelihood_decisions():
    items = [{"id": "item-1", "question": "Pick", "choices": ["wrong", "right"], "target": 1}]
    result = evaluate_arc(UniformBackend(), items, 512, None, Deadline(5))
    assert result["acc"] == result["acc_norm"] == 1
    assert result["items"][0]["id"] == "item-1"


def test_batched_prompts_have_exact_length_and_are_reproducible():
    rows = prompt_rows(list(range(3000)), 4, 512, 2)
    assert all(len(row) == 512 for row in rows)
    assert len({tuple(row) for row in rows}) == 4
    assert rows == prompt_rows(list(range(3000)), 4, 512, 2)
