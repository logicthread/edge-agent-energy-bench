"""CPU likelihood/shape contracts for the frozen native-B1 architecture fork."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from quant_frontier.common import Deadline, Unsupported, canonical_hash
from quant_frontier.metrics import scoring_windows


@pytest.fixture
def backend_module():
    path = (
        Path(__file__).resolve().parents[1]
        / "campaign-code/mixed-precision-b1/src/quant_frontier/backend.py"
    )
    spec = importlib.util.spec_from_file_location("quant_frontier.native_b1_backend_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def make_backend(backend_module):
    torch = pytest.importorskip("torch")

    class Toy(torch.nn.Module):
        def __init__(self, family, bad=None):
            super().__init__()
            self.config = SimpleNamespace(model_type=family)
            self.bad = bad
            self.observed = []

        def forward(self, input_ids, use_cache=False, return_dict=True):
            self.observed.append((tuple(input_ids.shape), use_cache, return_dict))
            vocab = torch.arange(7, dtype=torch.float32)
            # Depend on both the token and row-local position to expose bad shifts.
            center = ((input_ids + torch.arange(input_ids.shape[1])) % 7).unsqueeze(-1)
            logits = -(vocab - center).square() * 0.3
            if self.bad == "sequence":
                logits = logits[:, :-1]
            elif self.bad == "batch":
                logits = logits.repeat(2, 1, 1)
            elif self.bad == "nonfinite":
                logits[:, :, 2] = float("nan")
            return SimpleNamespace(logits=logits)

    def make(family, bad=None):
        backend = backend_module.HFBackend.__new__(backend_module.HFBackend)
        backend.torch = torch
        backend.device = torch.device("cpu")
        backend.cpu = True
        backend.model = Toy(family, bad)
        backend.forward_args = set()
        return backend

    return make


@pytest.mark.parametrize("family", ["qwen3", "phi3", "granitemoehybrid"])
def test_native_b1_equals_unbatched_with_nontrivial_first_target(make_backend, family):
    backend = make_backend(family)
    tokens, first = [1, 4, 2, 5, 3, 0], 3
    expected_nll, expected_count = backend.score_window(tokens, first)
    scores, meta = backend.score_windows_batched([(tokens, first)], 1)
    assert scores == pytest.approx([(expected_nll, expected_count)])
    assert expected_count == 3
    assert backend.model.observed == [((1, 6), False, True), ((1, 6), False, True)]
    assert meta["actual_batch_size"] == meta["real_rows"] == 1
    assert meta["actual_input_shape"] == [1, 6]
    assert meta["actual_logit_shape"] == [1, 6, 7]
    assert meta["row_target_counts"] == [3]
    assert meta["real_row_lengths"] == [6]
    assert meta["filler_rows"] == meta["filler_scored_tokens"] == 0
    assert meta["real_token_ids_sha256"] == canonical_hash([tokens])
    assert meta["shifted_target_mask_sha256"] == canonical_hash([[False, False, True, True, True]])
    assert meta["attention_mask_sha256"] is meta["position_ids_sha256"] is None
    assert meta["padding_side"] == "none"
    assert meta["position_ids_mode"] == "native_model_default"
    assert meta["forward_route"] == "native_model_no_padding_b1_v1"


def test_overlapping_ppl_scores_every_predictable_token_once(make_backend):
    # Import the fork evaluator without replacing the main package in sys.modules.
    path = (
        Path(__file__).resolve().parents[1]
        / "campaign-code/mixed-precision-b1/src/quant_frontier/evaluation.py"
    )
    spec = importlib.util.spec_from_file_location("quant_frontier.native_b1_evaluator_test", path)
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    backend = make_backend("qwen3")
    tokens = [i % 7 for i in range(23)]
    expected = sum(
        backend.score_window(tokens[b:e], f - b)[0]
        for b, e, f in scoring_windows(len(tokens), 7, 3)
    )
    result = evaluation.evaluate_ppl(backend, tokens, 7, 3, Deadline(30), batch_size=1)
    assert result["scored_tokens"] == 22
    assert result["nll"] == pytest.approx(expected / 22)
    assert result["actual_forward_batch_sizes"] == [1] * len(result["forward_batches"])
    assert all(
        m["filler_scored_tokens"] == 0 and m["forward_route"] == "native_model_no_padding_b1_v1"
        for m in result["forward_batches"]
    )
    assert "allowlisted_native_no_padding_b1_v1" in result["batching_protocol"]


@pytest.mark.parametrize("family", ["qwen3", "phi3", "granitemoehybrid"])
def test_no_native_bigger_batch_support_is_inferred(make_backend, family):
    backend = make_backend(family)
    with pytest.raises(Unsupported, match="B1"):
        backend.score_windows_batched([([1, 2, 3], 1)], 2)
    assert not backend.model.observed


def test_unknown_architecture_is_rejected(make_backend):
    with pytest.raises(Unsupported, match="not validated"):
        make_backend("unknown").score_windows_batched([([1, 2, 3], 1)], 1)


@pytest.mark.parametrize("bad", ["sequence", "batch", "nonfinite"])
def test_native_forward_shape_and_finiteness_are_verified(make_backend, bad):
    with pytest.raises(Unsupported, match="every input position|nonfinite"):
        make_backend("qwen3", bad).score_windows_batched([([1, 2, 3, 4], 2)], 1)


def test_known_padded_route_is_preserved(make_backend):
    backend = make_backend("llama")
    # An unvalidated forward signature must still fail the old padded path.
    with pytest.raises(Unsupported, match="padded quality"):
        backend.score_windows_batched([([1, 2, 3], 1)], 1)
