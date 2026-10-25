import copy
import importlib.util
import json
import math
import statistics
from pathlib import Path

import pytest


@pytest.fixture
def reporting():
    path = Path(__file__).parents[1] / "scripts/analyze_memory_budget_repeats.py"
    spec = importlib.util.spec_from_file_location("repeat_analysis_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def memory(gib):
    size = int(gib * 2**30)
    return {
        "allocator_peak_bytes": size - 16,
        "allocator_peak_reserved_bytes": size,
        "nvml_sampled_process_peak_bytes": size - 8,
    }


def acquisition(reporting, campaign, recipe, *, second=False):
    kind = recipe
    policy = {"id": kind, "policy_id": "uniform-" + kind, "keep_modules": []}
    applied = {"verified": True, "requested_keep_modules": []}
    applied_hash = reporting.digest({"recipe": policy, "applied": applied})
    config = {
        "model": {"id": "toy", "weights_sha256": "b" * 64},
        "recipe": policy,
        "applied_policy_hash": applied_hash,
        "device": {"uuid": "GPU-test"},
        "runtime": {"torch": "test"},
        "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        "quality_protocol": {"batch_size": 1, "max_tokens": 9, "arc_limit": 2},
        "source_digest": "f" * 64,
        "data_sha256": "e" * 64,
    }
    nll = (3.0 if second else 2.0) + ((0.6 if second else 0.2) if kind == "nf4" else 0)
    items = [
        {
            "id": "q1",
            "target": 0,
            "prediction": 0,
            "prediction_norm": 0,
            "correct": True,
            "correct_norm": True,
        },
        {
            "id": "q2",
            "target": 0,
            "prediction": int(kind == "nf4"),
            "prediction_norm": int(kind == "nf4"),
            "correct": kind != "nf4",
            "correct_norm": kind != "nf4",
        },
    ]
    if kind == "nf4":
        energies = [16, 112] if second else [8, 72]
        latencies = [0.03, 0.05] if second else [0.02, 0.04]
        peak = 3.0 if second else 2.5
    else:
        energies = [8, 24] if second else [4, 12]
        latencies = [0.01, 0.02]
        peak = 6.0
    return {
        "status": "complete",
        "evaluation_stage": "heldout",
        "campaign": campaign,
        "study_job_id": "toy-heldout-uniform-" + kind,
        "task_id": reporting.digest({"model": "toy", "recipe": kind}),
        "configuration": config,
        "configuration_id": reporting.digest(config),
        "applied_policy": applied | {"policy_hash": applied_hash},
        "cleanup_verified": True,
        "quality_batch_verified": True,
        "energy_isolated": True,
        "energy_probe": {"available": True},
        "memory": memory(peak + 1),
        "phase_memory": {
            "performance": memory(peak),
            "load": memory(peak + 0.25),
            "ppl": memory(peak + 1),
            "arc": memory(peak + 0.5),
        },
        "measurements": [
            {
                "total_energy": {"valid": True, "raw_j": energy},
                "output_tokens": tokens,
                "request_s": latency,
            }
            for energy, tokens, latency in zip(energies, [8, 24], latencies, strict=True)
        ],
        "quality": {
            "ppl": {
                "nll": nll,
                "ppl": math.exp(nll),
                "nll_sum": nll * 8,
                "scored_tokens": 8,
                "token_ids_sha256": "a" * 64,
                "actual_forward_batch_sizes": [1, 1],
            },
            "arc": {
                "items": items,
                "acc": sum(i["correct"] for i in items) / 2,
                "acc_norm": sum(i["correct_norm"] for i in items) / 2,
                "item_ids_sha256": reporting.digest([i["id"] for i in items]),
                "choice_token_ids_sha256": "c" * 64,
                "protocol": "test-arc-protocol",
                "actual_forward_batch_sizes": [1, 1],
            },
        },
    }


def write_session(path, campaigns, *, namespace="/remote/repeated-session"):
    path.mkdir()
    (path / "workflow-config.json").write_text(json.dumps({"session": namespace}))
    rows = []
    for name, campaign_rows in campaigns.items():
        directory = path / "campaigns" / name
        directory.mkdir(parents=True)
        data = "".join(json.dumps(row) + "\n" for row in campaign_rows)
        (directory / "results.jsonl").write_text(data)
        rows.extend(campaign_rows)
    (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def fixture_campaigns(reporting):
    return {
        "toy-r2": [acquisition(reporting, "toy-r2", kind) for kind in ("bf16", "nf4")],
        "toy-r3": [acquisition(reporting, "toy-r3", kind, second=True) for kind in ("bf16", "nf4")],
    }


def test_repeated_acquisitions_preserve_weighted_energy_and_accuracy_sample_size(
    reporting, tmp_path
):
    session = write_session(tmp_path / "study", fixture_campaigns(reporting))
    rows, excluded, _inputs = reporting.load_acquisitions([session])
    assert len(rows) == 4 and not excluded
    summaries = reporting.summarize(rows)
    nf4 = next(row for row in summaries if row["recipe"] == "nf4")
    assert nf4["n_performance_acquisitions"] == 2
    # Unequal output counts require pooling actual tokens within each acquisition.
    assert nf4[reporting.ENERGY + "_mean"] == pytest.approx((80 / 32 + 128 / 32) / 2)
    assert nf4[reporting.ENERGY + "_std"] == pytest.approx(statistics.stdev([2.5, 4.0]))
    assert nf4[reporting.LATENCY + "_mean"] == pytest.approx(35)
    assert nf4[reporting.NLL + "_mean"] == pytest.approx(0.4)
    assert nf4[reporting.MEMORY + "_max"] == pytest.approx(3)
    assert nf4["observed_whole_worker_peak_GiB_max"] == pytest.approx(4)
    assert nf4["unique_accuracy_items"] == nf4["arc_tested_per_acquisition"] == 2
    assert nf4["arc_correct_norm_min"] == nf4["arc_correct_norm_max"] == 1
    assert nf4["arc_outcomes_identical"] and nf4["arc_counts_identical"]


def test_complete_report_writes_range_charts_and_preserves_singleton_behavior(
    reporting, tmp_path, capsys
):
    session = write_session(tmp_path / "study", fixture_campaigns(reporting))
    output = tmp_path / "processed"
    reporting.main(["--session", str(session), "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert result["eligible_acquisitions"] == 4
    assert result["policy_groups"] == 2 and result["variability_charts"] == 1
    assert len(list((output / "figures").glob("*.png"))) == 1
    assert len(list((output / "figures").glob("*.pdf"))) == 1
    assert (output / "policy-variability.csv").is_file()
    assert "not confidence intervals" in (output / "FINDINGS.md").read_text()
    singletons = reporting.summarize(reporting.load_acquisitions([session])[0][:2])
    assert reporting.plots(singletons, tmp_path / "no-singleton-charts") == 0
    assert not (tmp_path / "no-singleton-charts").exists()


def test_cloned_logical_namespaces_are_not_counted_as_independent_acquisitions(reporting, tmp_path):
    original = write_session(tmp_path / "original", fixture_campaigns(reporting))
    clone = write_session(tmp_path / "clone", fixture_campaigns(reporting))
    with pytest.raises(ValueError, match="Duplicate copied acquisition"):
        reporting.load_acquisitions([original, clone])


@pytest.mark.parametrize("corruption", ["configuration_id", "arc_item_identity", "arc_outcome"])
def test_corrupt_raw_identity_or_accuracy_is_rejected(reporting, tmp_path, corruption):
    campaigns = fixture_campaigns(reporting)
    row = campaigns["toy-r2"][1]
    if corruption == "configuration_id":
        row["configuration_id"] = "0" * 64
        message = "configuration_id"
    elif corruption == "arc_item_identity":
        row["quality"]["arc"]["item_ids_sha256"] = "0" * 64
        message = "ARC item/token/protocol"
    else:
        row["quality"]["arc"]["items"][0]["prediction_norm"] = 1
        message = "ARC outcomes"
    session = write_session(tmp_path / "study", campaigns)
    with pytest.raises(ValueError, match=message):
        reporting.load_acquisitions([session])


def test_bf16_references_are_fresh_for_each_campaign(reporting, tmp_path):
    campaigns = fixture_campaigns(reporting)
    campaigns["toy-r3"] = campaigns["toy-r3"][1:]
    session = write_session(tmp_path / "study", campaigns)
    rows, excluded, _inputs = reporting.load_acquisitions([session])
    assert len(rows) == 2
    assert all(row["campaign"] == "toy-r2" for row in rows)
    assert excluded == [
        {
            "logical_session": "/remote/repeated-session",
            "campaign": "toy-r3",
            "study_job_id": "toy-heldout-uniform-nf4",
            "reason": "missing_or_ambiguous_fresh_full_protocol_BF16",
        }
    ]


def test_mean_frontiers_use_maximum_serving_memory_and_separate_protocol_groups(reporting):
    base = {
        "common_group": "protocol-a",
        reporting.NLL + "_mean": 0.1,
        reporting.ENERGY + "_mean": 1.0,
        reporting.LATENCY + "_mean": 2.0,
        reporting.MEMORY + "_max": 5.0,
        "policy_id": "better-but-larger",
    }
    smaller = base | {
        reporting.NLL + "_mean": 0.2,
        reporting.ENERGY + "_mean": 1.5,
        reporting.LATENCY + "_mean": 3.0,
        reporting.MEMORY + "_max": 4.5,
        "policy_id": "smaller",
    }
    unrelated = base | {
        "common_group": "protocol-b",
        reporting.NLL + "_mean": 0.0,
        reporting.ENERGY + "_mean": 0.1,
        reporting.LATENCY + "_mean": 0.1,
        reporting.MEMORY + "_max": 1.0,
        "policy_id": "other-protocol",
    }
    rows = reporting.frontiers([base, smaller, unrelated], [4.5, 6])
    table = {(r["policy_id"], r["posthoc_generation_budget_GiB"]): r for r in rows}
    assert not table[("better-but-larger", 4.5)]["all_observed_acquisitions_fit"]
    assert table[("smaller", 4.5)]["empirical_mean_frontier_member"]
    assert table[("better-but-larger", 6)]["empirical_mean_frontier_member"]
    assert not table[("smaller", 6)]["empirical_mean_frontier_member"]
    assert table[("other-protocol", 6)]["empirical_mean_frontier_member"]


def test_changed_runtime_cannot_borrow_a_baseline_from_the_same_campaign(reporting, tmp_path):
    campaigns = fixture_campaigns(reporting)
    row = campaigns["toy-r2"][1]
    row["configuration"] = copy.deepcopy(row["configuration"])
    row["configuration"]["runtime"]["torch"] = "different"
    row["configuration_id"] = reporting.digest(row["configuration"])
    session = write_session(tmp_path / "study", campaigns)
    rows, excluded, _inputs = reporting.load_acquisitions([session])
    assert len(rows) == 3
    assert len(excluded) == 1 and excluded[0]["campaign"] == "toy-r2"
    assert excluded[0]["reason"] == "missing_or_ambiguous_fresh_full_protocol_BF16"
