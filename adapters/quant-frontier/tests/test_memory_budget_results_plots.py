import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def reporting():
    spec = importlib.util.spec_from_file_location(
        "memory_budget_results_plots",
        Path(__file__).parents[1] / "scripts/plot_memory_budget_results.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_row(policy, arc_correct=2, *, isolated=True):
    return {
        "campaign": "small-model-heldout",
        "study_job_id": policy,
        "evaluation_stage": "heldout",
        "energy_isolated": isolated,
        "energy_probe": {"available": True},
        "measurements": [{"total_energy": {"valid": True, "raw_j": 10}, "output_tokens": 5}],
        "quality": {
            "arc": {
                "acc": arc_correct / 4,
                "acc_norm": arc_correct / 4,
                "items": [
                    {"correct": i < arc_correct, "correct_norm": i < arc_correct} for i in range(4)
                ],
                "item_ids_sha256": "same-items",
                "choice_token_ids_sha256": "same-choice-tokens",
                "protocol": "same-arc-protocol",
            }
        },
    }


def acquisition(policy, nll, energy, latency, memory):
    return {
        "campaign": "small-model-heldout",
        "study_job_id": policy,
        "evaluation_stage": "heldout",
        "model_id": "small-model",
        "recipe": "bf16" if policy == "bf16" else "nf4",
        "policy_id": policy,
        "kept_blocks": "[]",
        "comparison_group": "same-exact-protocol",
        "status": "complete",
        "same_checkpoint_baseline_status": "matched",
        "quality_batch_matches_workload": True,
        "policy_verified": True,
        "cleanup_verified": True,
        "request_GPU_J_per_output_token": energy,
        "request_p50_ms": latency,
        "observed_generation_peak_GiB": memory,
        "observed_load_peak_GiB": memory + 1,
        "observed_ppl_peak_GiB": memory + 2,
        "observed_arc_peak_GiB": memory + 3,
        "delta_NLL_vs_same_checkpoint_BF16": nll - 1,
        "nll": nll,
        "ppl": 2.71828**nll,
    }


def test_arc_counts_are_verified_and_foreign_energy_is_excluded(reporting):
    row = raw_row("nf4", 3, isolated=False)
    result = reporting.raw_metrics(row)
    assert result["arc_correct_norm"] == 3
    assert result["arc_tested"] == 4
    assert result["arc_acc_norm"] == 0.75
    assert result["arc_wilson95_low"] < 0.75 < result["arc_wilson95_high"]
    assert not result["raw_request_energy_valid"]
    row["quality"]["arc"]["acc_norm"] = 0.2
    result = reporting.raw_metrics(row)
    assert not result["arc_counts_verified"]
    assert result["arc_acc_norm"] is None


def test_nll_and_arc_can_have_different_frontiers_without_crossing_protocols(reporting):
    rows = []
    for name, nll, energy, latency, memory, correct in [
        ("bf16", 1, 3, 3, 8, 3),
        ("nf4", 1.1, 1, 1, 4, 2),
        ("mixed", 1.2, 2, 2, 5, 4),
    ]:
        rows.append(
            acquisition(name, nll, energy, latency, memory)
            | reporting.raw_metrics(raw_row(name, correct))
            | {"joint_metric_eligible": True}
        )
    other = dict(
        rows[1],
        comparison_group="other-checkpoint",
        study_job_id="other",
        request_GPU_J_per_output_token=0.01,
        request_p50_ms=0.01,
        delta_NLL_vs_same_checkpoint_BF16=-10,
    )
    frame = pd.DataFrame(rows + [other])
    nll = reporting.frontier_table(frame, [4, 5, 8])
    arc = reporting.frontier_table(frame, [4, 5, 8], arc=True)
    nll8 = nll.loc[
        nll["comparison_group"].eq("same-exact-protocol")
        & nll["posthoc_generation_budget_GiB"].eq(8)
        & nll["conditional_frontier_member"]
    ]
    arc8 = arc.loc[
        arc["comparison_group"].eq("same-exact-protocol")
        & arc["posthoc_generation_budget_GiB"].eq(8)
        & arc["conditional_frontier_member"]
    ]
    assert set(nll8["study_job_id"]) == {"bf16", "nf4"}
    assert set(arc8["study_job_id"]) == {"nf4", "mixed"}
    assert not nll.loc[
        nll["study_job_id"].eq("mixed") & nll["posthoc_generation_budget_GiB"].eq(4),
        "observed_generation_fits",
    ].any()
    frame.loc[frame["study_job_id"].eq("mixed"), "arc_choice_token_ids_sha256"] = None
    assert "mixed" not in set(reporting.frontier_table(frame, [8], arc=True)["study_job_id"])


def test_load_and_render_join_real_counts_and_reject_ambiguous_baseline(tmp_path, reporting):
    session = tmp_path / "session"
    analysis = session / "analysis/small-model/heldout"
    campaign = session / "campaigns/small-model-heldout"
    analysis.mkdir(parents=True)
    campaign.mkdir(parents=True)
    frame = pd.DataFrame([acquisition("bf16", 1, 3, 3, 8), acquisition("nf4", 1.1, 1, 1, 4)])
    frame.to_csv(analysis / "acquisitions.csv", index=False)
    pd.DataFrame({"posthoc_generation_budget_GiB": [5, 8]}).to_csv(
        analysis / "heldout-generation-budget-frontiers.csv", index=False
    )
    (campaign / "results.jsonl").write_text(
        "\n".join(json.dumps(raw_row(name)) for name in ["bf16", "nf4"]) + "\n"
    )
    loaded, _, _ = reporting.load_study(session)
    assert loaded["joint_metric_eligible"].all()
    assert loaded["arc_correct_norm"].tolist() == [2, 2]
    output = tmp_path / "processed"
    reporting.main(["--session", str(session), "--output", str(output)])
    assert len(list((output / "figures").glob("*.png"))) == 9
    assert len(list((output / "figures").glob("*.pdf"))) == 9
    assert (output / "FINDINGS.md").is_file()
    assert pd.read_csv(output / "arc-frontiers.csv")["arc_tested"].eq(4).all()
    duplicate = dict(frame.iloc[0], study_job_id="second-bf16")
    pd.concat([frame, pd.DataFrame([duplicate])], ignore_index=True).to_csv(
        analysis / "acquisitions.csv", index=False
    )
    with (campaign / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(raw_row("second-bf16")) + "\n")
    ambiguous, _, _ = reporting.load_study(session)
    assert not ambiguous["joint_metric_eligible"].any()


def test_arc_plots_and_counts_never_merge_distinct_token_protocol_groups(
    tmp_path, reporting, monkeypatch
):
    rows = []
    for index, name in enumerate(["bf16", "nf4"]):
        raw = raw_row(name)
        raw["quality"]["arc"]["choice_token_ids_sha256"] = f"choice-tokens-{index}"
        rows.append(
            acquisition(name, 1 + index / 10, 3 - index, 3 - index, 8 - index)
            | reporting.raw_metrics(raw)
            | {"joint_metric_eligible": True}
        )
    frame = pd.DataFrame(rows)
    names = []

    def capture(fig, stem):
        names.append(stem.name)
        reporting.plt.close(fig)

    monkeypatch.setattr(reporting, "save_figure", capture)
    reporting.plots(
        frame,
        reporting.frontier_table(frame, [8]),
        reporting.frontier_table(frame, [8], arc=True),
        tmp_path / "figures",
    )
    assert len([name for name in names if name.endswith("energy-arc")]) == 2
    assert len([name for name in names if name.endswith("latency-arc")]) == 2
    assert len([name for name in names if "-arc-" in name and name.endswith("budget-counts")]) == 2
    assert len(set(names)) == len(names) == 12
