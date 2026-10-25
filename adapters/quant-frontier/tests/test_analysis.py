import math
from copy import deepcopy

from quant_frontier.analysis import aggregate


def result(recipe="bf16", lineage="original", ppl=5.0, joules=2.0, source="same"):
    return {
        "status": "complete",
        "configuration_id": f"{lineage}-{recipe}",
        "configuration": {
            "device": {"uuid": "test"},
            "runtime": {"torch": "test"},
            "model": {
                "id": lineage,
                "family": "same-model",
                "lineage": lineage,
                "tokenizer_sha256": "same-tokenizer",
            },
            "recipe": {"id": recipe},
            "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
            "quality_protocol": {"stride": 256},
            "data_sha256": source,
            "source_digest": "code",
        },
        "energy_probe": {"available": True, "source": "counter", "domain": "gpu_device"},
        "energy_isolated": True,
        "measurements": [
            {
                "decode_tokens": 10,
                "decode_energy": {"valid": True, "raw_j": joules},
                "ttft_s": 0.1,
                "request_s": 1.0,
                "itl_s": [0.1],
            }
        ],
        "amplified_prefill": {"input_tokens": 100, "energy": {"valid": True, "raw_j": 1.0}},
        "quality": {
            "ppl": {"ppl": ppl, "nll": math.log(ppl), "token_ids_sha256": "tokens"},
            "arc": {
                "acc": 1.0,
                "acc_norm": 1.0,
                "item_ids_sha256": "items",
                "items": [{"id": "x", "correct_norm": True}],
            },
        },
        "memory": {"allocator_peak_bytes": 100, "nvml_sampled_process_peak_bytes": 110},
        "weights": {"effective_bits_per_weight": 5.0},
    }


def test_qat_uses_common_original_and_within_lineage_baselines():
    points = aggregate(
        [
            result(),
            result("nf4", ppl=6),
            result(lineage="vendor_qat", ppl=4.5),
            result("nf4", "vendor_qat", 5.25),
        ]
    )
    point = next(p for p in points if p["lineage"] == "vendor_qat" and p["recipe"] == "nf4")
    assert point["delta_ppl"] == 0.25
    assert point["within_lineage_delta_ppl"] == 0.75
    assert point["decode_j_per_token"] == 0.2


def test_quality_from_another_dataset_is_not_joined_to_baseline():
    points = aggregate([result(), result("nf4", source="different")])
    point = next(p for p in points if p["recipe"] == "nf4")
    assert point["delta_ppl"] is None
    assert not point["frontier_member"]


def test_missing_or_contaminated_energy_has_no_energy_frontier():
    bad = deepcopy(result("nf4"))
    bad["energy_isolated"] = False
    points = aggregate([result(), bad])
    point = next(p for p in points if p["recipe"] == "nf4")
    assert point["decode_j_per_token"] is None
    assert not point["frontier_member"]
