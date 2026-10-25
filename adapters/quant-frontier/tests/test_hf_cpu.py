"""Optional real forward/cache test: runs once Torch/Transformers are downloaded."""

import pytest


@pytest.mark.parametrize("architecture", ["llama", "gemma3_text"])
def test_real_tiny_model_likelihood_and_cached_decode(tmp_path, architecture):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from quant_frontier.backend import HFBackend
    from quant_frontier.common import Deadline
    from quant_frontier.energy import NullEnergyProbe

    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    fast.save_pretrained(tmp_path)
    torch.manual_seed(0)
    config_cls, model_cls = (
        (transformers.LlamaConfig, transformers.LlamaForCausalLM)
        if architecture == "llama"
        else (transformers.Gemma3TextConfig, transformers.Gemma3ForCausalLM)
    )
    model = model_cls(
        config_cls(
            vocab_size=3,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            **({"sliding_window": 4} if architecture == "gemma3_text" else {}),
        )
    )
    model.save_pretrained(tmp_path)
    backend = HFBackend(cpu=True)
    try:
        backend.load(str(tmp_path), str(tmp_path), backend.resolve_recipe("fp32"))
        ids = [1, 2, 1, 2]
        nll, count = backend.score_window(ids, 2)
        with torch.inference_mode():
            logits = model(torch.tensor([ids])).logits[0, 1:-1].float()
            expected = torch.nn.functional.cross_entropy(
                logits, torch.tensor(ids[2:]), reduction="sum"
            ).item()
        assert count == 2
        assert nll == pytest.approx(expected)
        with torch.inference_mode():
            token, cache = backend.prefill(backend.input_tensor([ids]))
            cached = backend._forward(token, cache, len(ids), generation=True).logits[:, -1]
            full_ids = backend.input_tensor([ids + [int(token.item())]])
            uncached = backend._forward(full_ids).logits[:, -1]
        torch.testing.assert_close(cached, uncached, atol=1e-5, rtol=1e-5)
        generated = backend.generate([ids], 4, NullEnergyProbe("CPU test"), None, Deadline(30))
        assert generated["output_tokens"] == 4
        assert generated["decode_tokens"] == 3
        assert generated["kv_or_recurrent_state_bytes"] > 0
        assert generated["total_energy"]["raw_j"] is None
    finally:
        backend.close()


def test_fp8_metadata_counts_storage_without_inflating_original_parameters():
    import pytest

    torch = pytest.importorskip("torch")
    from quant_frontier.backend import HFBackend

    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.weight = torch.nn.Parameter(
        torch.ones(4, 4).to(torch.float8_e4m3fn), requires_grad=False
    )
    model.layer.weight_scale_inv = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    model.embedding = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16), requires_grad=False)
    backend = HFBackend(cpu=True)
    backend.model = model
    result = backend.weights()
    assert result["resident_weight_and_quant_metadata_bytes"] == 40
    assert result["original_parameter_count"] == 24
    assert result["effective_bits_per_weight"] == pytest.approx(40 * 8 / 24)
    assert result["quantized_parameter_names"] == ["layer.weight"]
    backend.close()
