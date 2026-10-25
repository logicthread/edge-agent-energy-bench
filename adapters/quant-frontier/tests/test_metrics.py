import math

import pytest

from quant_frontier.metrics import (
    energy_delta,
    paired_delta_ci,
    pareto,
    perplexity,
    scoring_windows,
)


@pytest.mark.parametrize("length", [2, 7, 19, 31])
@pytest.mark.parametrize("context,stride", [(4, 1), (4, 3), (8, 3)])
def test_every_target_scored_once_after_shift(length, context, stride):
    scored = []
    for begin, end, first in scoring_windows(length, context, stride):
        assert 1 <= first - begin < end - begin <= context
        scored.extend(range(first, end))
    assert scored == list(range(1, length))


def test_uniform_language_model_perplexity_is_vocab_size():
    result = perplexity(17 * math.log(5), 17)
    assert result["ppl"] == pytest.approx(5)
    with pytest.raises(ValueError):
        perplexity(0, 0)


def test_energy_units_and_idle_subtraction_preserve_negative_values():
    # Probe supplies joules after converting NVML mJ.
    result = energy_delta(10, 14, 2, idle_watts=3)
    assert result["raw_j"] == 4
    assert result["dynamic_j"] == -2
    assert not energy_delta(14, 10, 2)["valid"]
    assert not energy_delta(None, None, 2)["valid"]
    assert not energy_delta(10, 10, 2)["valid"]


def test_pareto_handles_tradeoffs_duplicates_and_missing_energy():
    points = [
        {"id": "a", "loss": 0, "energy": 4, "latency": 2},
        {"id": "b", "loss": 1, "energy": 2, "latency": 1},
        {"id": "dominated", "loss": 1, "energy": 4, "latency": 2},
        {"id": "duplicate", "loss": 0, "energy": 4, "latency": 2},
        {"id": "unknown", "loss": 0, "energy": None, "latency": 1},
    ]
    assert {p["id"] for p in pareto(points, ["loss", "energy", "latency"])} == {
        "a",
        "b",
        "duplicate",
    }


def test_paired_accuracy_requires_matching_items():
    result = paired_delta_ci({"one": 1, "two": 0}, {"two": 0, "one": 0})
    assert result["mean"] == 0.5
    with pytest.raises(ValueError):
        paired_delta_ci({"a": 1}, {"b": 1})
