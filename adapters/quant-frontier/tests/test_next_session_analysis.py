import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def analyzer():
    path = Path(__file__).parents[1] / "scripts/analyze_next_session.py"
    spec = importlib.util.spec_from_file_location("next_session_analysis_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result(recipe="bf16", *, context=512, batch=1, ppl=10.0, energy=2.0, source="new-code"):
    identity = f"{recipe}-c{context}-b{batch}-{source}"
    return {
        "task_id": "task-" + identity,
        "configuration_id": "configuration-" + identity,
        "status": "complete",
        "configuration": {
            "device": {"name": "test-gpu", "uuid": "same-gpu"},
            "runtime": {"torch": "same-runtime"},
            "model": {
                "id": "smollm3-3b",
                "family": "smollm3-3b",
                "lineage": "original",
                "tokenizer_sha256": "same-tokenizer",
                "weights_sha256": "same-weights",
            },
            "recipe": {"id": recipe, "compute_dtype": "bfloat16"},
            "workload": {"batch_size": batch, "context_length": context, "new_tokens": 64},
            "quality_protocol": {"batch_size": 1, "max_tokens": 1000, "arc_limit": 2},
            "data_sha256": "same-data",
            "source_digest": source,
            "execution_mode": "quiet_cached_artifacts"
            if batch == 1
            else "quiet_cached_exploratory_batched_quality_b1",
        },
        "energy_probe": {"available": True, "source": "NVML-counter", "domain": "GPU-device"},
        "energy_isolated": True,
        "measurements": [
            {
                "repeat": index,
                "decode_tokens": 63 * batch,
                "output_tokens": 64 * batch,
                "decode_energy": {
                    "valid": True,
                    "raw_j": (energy + (index - 4.5) * 0.01) * 63 * batch,
                },
                "ttft_s": 0.1,
                "decode_s": 0.9,
                "request_s": 1.0,
                "itl_s": [0.01] * 63,
            }
            for index in range(10)
        ],
        "amplified_prefill": {
            "input_tokens": context * batch,
            "energy": {"valid": True, "raw_j": 1},
        },
        "quality": {
            "ppl": {
                "ppl": ppl,
                "nll": math.log(ppl),
                "nll_sum": math.log(ppl) * 1000,
                "scored_tokens": 1000,
                "token_ids_sha256": "same-tokens",
                "blocks": [{"tokens": 1000, "nll_sum": math.log(ppl) * 1000}],
            },
            "arc": {
                "acc": 0.5,
                "acc_norm": 0.5,
                "item_ids_sha256": "same-items",
                "items": [{"id": "a", "correct_norm": True}, {"id": "b", "correct_norm": False}],
            },
        },
        "memory": {
            "allocator_peak_bytes": 1000 * batch,
            "nvml_sampled_process_peak_bytes": 1100 * batch,
        },
        "weights": {
            "effective_bits_per_weight": 16 if recipe == "bf16" else 4,
            "resident_weight_and_quant_metadata_bytes": 1000,
        },
    }


def write_rows(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_phase_energy_audit_keeps_unresolved_short_windows_separate(tmp_path, analyzer):
    session = tmp_path / "session"
    row = result()
    for index, measurement in enumerate(row["measurements"]):
        measurement["prefill_energy"] = {
            "valid": index >= 3,
            "raw_j": 0 if index < 3 else 1,
            "reason": "counter did not update" if index < 3 else None,
        }
        measurement["total_energy"] = {"valid": True, "raw_j": 200}
    write_rows(session, [row])
    frames, summary = analyzer.analyze(
        session, tmp_path / "analysis", previous_quiet=None, plots=False
    )
    audit = frames["phase_energy_audit"].iloc[0]
    assert audit.request_windows == 10
    assert audit.short_prefill_zero_raw_j == 3
    assert audit.short_prefill_unavailable == 3
    assert audit.short_prefill_valid == 7
    assert audit.decode_valid == audit.total_valid == 10
    assert audit.amplified_prefill_valid_loads == 1
    assert len(frames["repeats"]) == 10
    assert "phase-boundary aliasing" in summary["energy_uncertainty_limits"]


def test_request_energy_uses_total_window_output_tokens_and_own_frontier(tmp_path, analyzer):
    session = tmp_path / "session"
    baseline, quantized = result(), result("nf4", energy=1, ppl=10.4)
    for row in (baseline, quantized):
        for measurement in row["measurements"]:
            measurement["total_energy"] = {"valid": True, "raw_j": 256}
    write_rows(session, [baseline, quantized])
    frames, summary = analyzer.analyze(
        session, tmp_path / "analysis", previous_quiet=None, plots=False
    )
    configs = frames["configurations"].set_index("recipe")
    assert configs.loc["bf16", "request_gpu_j_per_output_token"] == 4
    assert configs.loc["nf4", "request_gpu_j_per_output_token"] == 4
    assert configs.loc["nf4", "request_energy_ci_low"] == 4
    assert configs.loc["nf4", "request_energy_ci_high"] == 4
    assert configs.loc["nf4", "frontier_member"]
    assert not configs.loc["nf4", "request_frontier_member"]
    choices = frames["request_quality_budget_choices"]
    assert set(choices.min_energy_recipe) == {"bf16"}
    assert set(choices.energy_metric) == {"request_gpu_j_per_output_token"}
    changes = frames["request_paired_recipe_changes"].iloc[0]
    assert changes.energy_change_pct == 0
    assert changes.energy_change_ci_low_pct == changes.energy_change_ci_high_pct == 0
    assert summary["preferred_energy_metric"] == "request_gpu_j_per_output_token"
    assert summary["generation_request_energy_available"] == 2


def test_invalid_request_window_does_not_fall_back_to_decode(tmp_path, analyzer):
    session = tmp_path / "session"
    row = result()
    for measurement in row["measurements"]:
        measurement["total_energy"] = {"valid": True, "raw_j": 256}
    row["measurements"][0]["total_energy"]["valid"] = False
    write_rows(session, [row])
    frames, _summary = analyzer.analyze(
        session, tmp_path / "analysis", previous_quiet=None, plots=False
    )
    config = frames["configurations"].iloc[0]
    assert pd.isna(config.request_gpu_j_per_output_token)
    assert not config.request_frontier_eligible
    assert config.frontier_eligible
    assert frames["request_frontier"].empty


def test_historical_join_excludes_counterbalanced_and_all_ambiguous_loads(tmp_path, analyzer):
    old, session = tmp_path / "old", tmp_path / "session"
    write_rows(old, [result(source="old")])
    for round_id in (1, 2):
        row = result()
        row["configuration"]["execution_mode"] = f"quiet_cached_counterbalanced_round_{round_id}"
        write_rows(session / "runs" / f"round-{round_id}", [row])
    frames, summary = analyzer.analyze(
        session, tmp_path / "counterbalanced-analysis", previous_quiet=old, plots=False
    )
    assert frames["between_sessions_smol_quiet"].empty
    assert summary["historical_counterbalanced_acquisitions_excluded"] == 2
    ambiguous = tmp_path / "ambiguous"
    for phase in ("load-a", "load-b"):
        write_rows(ambiguous / "runs" / phase, [result()])
    frames, summary = analyzer.analyze(
        ambiguous, tmp_path / "ambiguous-analysis", previous_quiet=old, plots=False
    )
    assert len(frames["configurations"]) == 2
    assert frames["between_sessions_smol_quiet"].empty
    assert summary["historical_ambiguous_acquisitions_excluded"] == 2


def test_unstarted_plan_candidates_are_not_failed_or_measured_rows(tmp_path, analyzer):
    session = tmp_path / "session"
    campaign = session / "campaigns/long-context"
    write_rows(campaign / "runs/long-phase", [result(context=2048)])
    (campaign / "plan.json").write_text(
        json.dumps(
            {
                "phases": [
                    {
                        "name": "long-phase",
                        "models": ["smollm3-3b"],
                        "recipes": ["bf16", "nf4"],
                        "batch": 1,
                        "context": 2048,
                    }
                ]
            }
        )
    )
    frames, summary = analyzer.analyze(session, tmp_path / "analysis", None, plots=False)
    assert summary["configuration_acquisitions"] == 1
    assert summary["bad_cases"] == 0
    assert summary["planned_candidates_without_recorded_result"] == 1
    status = frames["planned_coverage"].set_index("recipe").status
    assert status["bf16"] == "complete"
    assert status["nf4"] == "not_observed_in_results"


def test_observed_memory_filter_changes_choice_without_claiming_new_cap_run(analyzer):
    common = {
        "campaign": "campaigns/batch-quality",
        "group_id": "batch16",
        "source_digest": "fresh",
        "family": "smollm3-3b",
        "batch_size": 16,
        "context_length": 512,
        "request_frontier_eligible": True,
        "execution_mode": "quiet_cached_matched_batch_quality",
        "delta_ppl": 0.0,
        "request_p50_ms": 1.0,
    }
    configs = pd.DataFrame(
        [
            common
            | {"recipe": "bf16", "observed_peak_gib": 10.0, "request_gpu_j_per_output_token": 0.25},
            common
            | {
                "recipe": "fp8_dynamic",
                "observed_peak_gib": 7.5,
                "request_gpu_j_per_output_token": 0.35,
            },
        ]
    )
    choices = analyzer.observed_memory_choices(configs)
    choices = choices[choices.max_delta_ppl == 0.5].set_index("observed_peak_cap_gib")
    assert choices.loc[8, "min_energy_recipe"] == "fp8_dynamic"
    assert choices.loc[12, "min_energy_recipe"] == "bf16"
    assert choices.loc[6, "feasible_measured_candidates"] == 0
    assert "not validation" in choices.loc[8, "interpretation"]


def test_quality_baselines_stay_within_context_and_batched_points_leave_frontiers(
    tmp_path, analyzer
):
    session = tmp_path / "session"
    write_rows(
        session,
        [
            result(),
            result("nf4", ppl=10.4, energy=1),
            result(context=2048, ppl=8, energy=4),
            result("nf4", context=2048, ppl=8.2, energy=2),
            result(batch=4),
            result("nf4", batch=4, ppl=10.4, energy=0.5),
        ],
    )
    frames, summary = analyzer.analyze(session, tmp_path / "output", None, plots=False)
    configurations = frames["configurations"]
    quantized_long = configurations[
        (configurations.recipe == "nf4") & (configurations.context_length == 2048)
    ].iloc[0]
    assert quantized_long.delta_ppl == pytest.approx(0.2)
    assert quantized_long.decode_j_per_token == pytest.approx(2)
    assert quantized_long.energy_ci_low < 2 < quantized_long.energy_ci_high
    assert summary["quality_frontier_eligible"] == 4
    assert summary["batched_quality_excluded"] == 2
    assert not configurations[configurations.batch_size == 4].frontier_member.any()
    assert len(frames["repeats"]) == 60
    assert set(frames["context_scaling"].context_length) == {512, 2048}
    assert set(frames["batch_scaling_performance_only"].batch_size) == {1, 4}
    assert not frames["quality_budget_choices"][
        frames["quality_budget_choices"].batch_size == 4
    ].eligible_count.any()
    choice = frames["quality_budget_choices"][
        (frames["quality_budget_choices"].context_length == 512)
        & (frames["quality_budget_choices"].batch_size == 1)
        & (frames["quality_budget_choices"].max_delta_ppl == 0.5)
    ].iloc[0]
    assert choice.min_energy_recipe == "nf4"
    assert choice.min_energy_j_per_token == pytest.approx(1)


def test_missing_float_reference_and_bad_rows_are_explicit_in_partial_snapshot(tmp_path, analyzer):
    session = tmp_path / "session"
    write_rows(
        session,
        [
            result("nf4", ppl=11),
            {"task_id": "unsupported", "status": "unsupported", "reason": "VRAM cap"},
        ],
    )
    with (session / "results.jsonl").open("a") as handle:
        handle.write('{"unfinished":')
    frames, summary = analyzer.analyze(session, tmp_path / "output", None, plots=False)
    assert summary["valid_configurations"] == 1
    assert summary["bad_cases"] == 2
    assert summary["missing_quality_baseline"] == 1
    assert summary["quality_frontier_eligible"] == 0
    assert set(frames["bad_cases"].status) == {"unsupported", "invalid_json"}
    assert not frames["configurations"].frontier_member.any()


def test_unisolated_energy_never_enters_budget_decisions_or_ci(tmp_path, analyzer):
    baseline, quantized = result(), result("nf4", energy=0.5)
    quantized["energy_isolated"] = False
    write_rows(tmp_path / "session", [baseline, quantized])
    frames, summary = analyzer.analyze(tmp_path / "session", tmp_path / "output", None, plots=False)
    quantized_point = frames["configurations"][frames["configurations"].recipe == "nf4"].iloc[0]
    assert pd.isna(quantized_point.decode_j_per_token)
    assert pd.isna(quantized_point.energy_ci_low)
    assert not quantized_point.frontier_eligible
    assert set(frames["quality_budget_choices"].min_energy_recipe.dropna()) == {"bf16"}
    assert summary["missing_energy"] == 1


def test_history_is_descriptive_and_never_pools_repeats_or_sources(tmp_path, analyzer):
    old = result(source="old-code")
    old["measurements"] = old["measurements"][:3]
    old["configuration"]["execution_mode"] = "static_artifacts"
    write_rows(tmp_path / "old", [old])
    write_rows(tmp_path / "new", [result()])
    frames, _ = analyzer.analyze(
        tmp_path / "new", tmp_path / "output", tmp_path / "old", plots=False
    )
    comparison = frames["between_sessions_smol_quiet"].iloc[0]
    assert comparison.repeat_count_oct16 == 3
    assert comparison.repeat_count_oct18 == 10
    assert comparison.source_digest_oct16 == "old-code"
    assert comparison.source_digest_oct18 == "new-code"
    assert "never pooled" in comparison.comparison_warning
    assert len(frames["repeats"]) == 10


def test_int8_labels_mixed_precision_and_incomplete_weight_accounting(tmp_path, analyzer):
    write_rows(tmp_path / "session", [result(), result("int8")])
    frames, _ = analyzer.analyze(tmp_path / "session", tmp_path / "output", None, plots=False)
    int8 = frames["configurations"][frames["configurations"].recipe == "int8"].iloc[0]
    assert int8.weight_accounting_status == "lower_bound_incomplete_INT8_state_SCB"
    assert "mixed precision" in int8.compute_precision_note
    assert "FP16" in int8.compute_precision_note


def test_empty_session_writes_readable_exports_and_manifest(tmp_path, analyzer):
    frames, summary = analyzer.analyze(
        tmp_path / "not-arrived", tmp_path / "output", None, plots=False
    )
    assert summary["valid_configurations"] == 0
    assert summary["figures"] == []
    for path in (tmp_path / "output").glob("*.csv"):
        assert pd.read_csv(path).empty
    assert json.loads((tmp_path / "output/input-manifest.json").read_text())["inputs"] == []
    assert len(frames["bad_cases"]) == 0


def test_paired_energy_changes_match_repeats_within_each_context(tmp_path, analyzer):
    write_rows(
        tmp_path / "session",
        [
            result(energy=2),
            result("nf4", energy=1),
            result(context=2048, energy=4),
            result("nf4", context=2048, energy=4),
        ],
    )
    frames, _ = analyzer.analyze(tmp_path / "session", tmp_path / "output", None, plots=False)
    changes = frames["paired_recipe_changes"]
    assert len(changes) == 2
    short = changes[changes.context_length == 512].iloc[0]
    long = changes[changes.context_length == 2048].iloc[0]
    assert short.paired_repeats == 10
    assert short.energy_change_pct == pytest.approx(-50)
    assert short.energy_change_ci_low_pct < -50 < short.energy_change_ci_high_pct < 0
    assert not short.energy_change_ci_contains_zero
    assert long.energy_change_pct == pytest.approx(0)
    assert long.energy_change_ci_contains_zero
    assert "sequential" in short.interval_caveat


def test_nested_campaigns_and_reused_ids_preserve_independent_acquisitions(tmp_path, analyzer):
    from copy import deepcopy

    session = tmp_path / "session"
    primary = [result(), result("nf4", energy=1)]
    write_rows(session, primary)
    long = [result(context=8192, ppl=7), result("nf4", context=8192, ppl=7.2, energy=1)]
    write_rows(session / "campaigns/long-context/runs/long", long)
    # A diagnostic copy must not become another benchmark acquisition.
    write_rows(session / "diagnostics/copied", primary)
    rounds = []
    for index in (1, 2):
        pair = deepcopy(primary)  # Deliberately reuse task_id AND configuration_id.
        for row in pair:
            for measurement in row["measurements"]:
                measurement["started_server_epoch"] = index * 100 + measurement["repeat"]
                measurement["decode_energy"]["raw_j"] *= 1 + index * 0.01
        write_rows(session / f"campaigns/counterbalanced/runs/round-{index}", pair)
        rounds.extend(pair)
    write_rows(session / "campaigns/counterbalanced", rounds)
    frames, summary = analyzer.analyze(session, tmp_path / "output", None, plots=False)
    configs = frames["configurations"]
    assert summary["configuration_acquisitions"] == 8
    assert summary["distinct_configurations"] == 4
    assert summary["campaign_acquisitions"] == {
        "primary": 2,
        "campaigns/long-context": 2,
        "campaigns/counterbalanced": 4,
    }
    assert configs.acquisition_id.nunique() == 8
    assert len(frames["repeats"]) == 80
    assert summary["bad_cases"] == 0
    counterbalanced = (
        frames["independent_load_summary"].query("campaign == 'campaigns/counterbalanced'").iloc[0]
    )
    assert counterbalanced.load_pairs == 2
    assert counterbalanced.baseline_loads == 2
    assert counterbalanced.request_repeats_total == 20
    assert pd.isna(counterbalanced.load_pair_ci_low_pct)
    assert not counterbalanced.baseline_reused
    assert set(configs.query("campaign == 'campaigns/counterbalanced'").repeat_count) == {10}


def test_ambiguous_unlabelled_reloads_remain_distinct_without_arbitrary_baseline(
    tmp_path, analyzer
):
    from copy import deepcopy

    baseline = result()
    second = deepcopy(baseline)
    second["measurements"][0]["started_server_epoch"] = 999
    second["measurements"][0]["decode_energy"]["raw_j"] += 10
    write_rows(tmp_path / "session", [baseline, second, result("nf4")])
    frames, summary = analyzer.analyze(tmp_path / "session", tmp_path / "output", None, plots=False)
    assert summary["configuration_acquisitions"] == 3
    assert summary["unpaired_repeated_acquisitions"] == 3
    assert len(frames["repeats"]) == 30
    assert frames["paired_recipe_changes"].empty
    assert not frames["configurations"].query("recipe == 'nf4'").quality_paired.any()


def test_batch_matched_quality_campaign_is_separate_from_exploratory_source(tmp_path, analyzer):
    write_rows(tmp_path / "session", [result(batch=4), result("nf4", batch=4)])
    matched = [
        result(batch=4, source="batch-quality-v2"),
        result("nf4", batch=4, source="batch-quality-v2"),
    ]
    for row in matched:
        row["configuration"]["quality_protocol"]["batch_size"] = 4
    write_rows(tmp_path / "session/campaigns/batch-quality", matched)
    frames, summary = analyzer.analyze(tmp_path / "session", tmp_path / "output", None, plots=False)
    assert summary["batched_quality_excluded"] == 2
    assert summary["quality_frontier_eligible"] == 2
    configs = frames["configurations"]
    assert not configs.query("campaign == 'primary'").frontier_eligible.any()
    assert configs.query("campaign == 'campaigns/batch-quality'").frontier_eligible.all()
    assert configs.query("campaign == 'campaigns/batch-quality'").source_changed_from_primary.all()
    assert len(frames["source_strata"]) == 2


def test_nsight_is_staged_locally_and_joined_without_modifying_verified_raw(tmp_path, analyzer):
    import hashlib

    session = tmp_path / "session"
    baseline = result()
    write_rows(session, [baseline])
    task = baseline["task_id"]
    profile_dir = session / "diagnostics/precision-followup/nsight" / task
    profile_dir.mkdir(parents=True)
    native = profile_dir / "decode.ncu-rep"
    native.write_bytes(b"native counter evidence")
    record = {
        "task_id": task,
        "configuration_id": baseline["configuration_id"],
        "model": "smollm3-3b",
        "recipe": "bf16",
        "nsys": {"returncode": 0},
        "nsys_stats": {"returncode": 0},
        "ncu": {"returncode": 0},
        "complete": True,
        "decode_dram_read_bytes": 900,
        "decode_dram_write_bytes": 100,
        "decode_dram_bytes_per_token": 1000,
        "profiled_range_gpu_ns": 100,
        "profiled_range_diagnostic_rate_gb_s": 10,
        "native_report": native.name,
        "native_report_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
    }
    profile = profile_dir / "profile.json"
    profile.write_text(json.dumps(record))
    (profile_dir / "timeline-summary_cuda_gpu_kern_sum.csv").write_text(
        '"Total Time (ns)","Instances","Name"\n"1000000","10","matrix kernel"\n'
    )
    (profile_dir / "timeline-summary_nvtx_sum.csv").write_text(
        '"Total Time (ns)","Instances","Range"\n"1000000","1",":prefill"\n"2000000","1",":decode"\n'
    )
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in session.rglob("*")
        if path.is_file()
    }
    frames, summary = analyzer.analyze(session, tmp_path / "output", None, plots=False)
    assert summary["nsight_profiles"] == 1
    assert summary["nsight_systems_complete"] == 1
    assert summary["nsight_compute_complete"] == 1
    row = frames["nsight"].iloc[0]
    assert row.benchmark_join_status == "matched"
    assert row.unprofiled_decode_j_per_token == pytest.approx(2)
    assert row.kernel_gpu_total_ms == 1
    assert (tmp_path / "output/nsight/nsight-summary.md").is_file()
    assert (
        tmp_path / "output/nsight/nsight" / task / "decode.ncu-rep"
    ).read_bytes() == native.read_bytes()
    assert all(
        hashlib.sha256(path.read_bytes()).hexdigest() == checksum
        for path, checksum in before.items()
    )
    assert not (session / "nsight-summary.csv").exists()


def test_nested_b4_nsight_joins_campaign_source_protocol_and_flags_mismatch(tmp_path, analyzer):
    import hashlib

    session = tmp_path / "session"
    row = result(batch=4, source="batch-quality-v2")
    row["configuration"]["quality_protocol"]["batch_size"] = 4
    write_rows(session / "campaigns/batch-quality", [row])
    task = row["task_id"]
    diagnostic = session / "diagnostics/batch-followup"
    spec = {"source_digest": "batch-quality-v2", "workload": row["configuration"]["workload"]}
    spec_path = diagnostic / "jobs" / f"{task}.json"
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(json.dumps(spec))
    profile = diagnostic / "nsight" / task / "profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps(
            {
                "task_id": task,
                "configuration_id": row["configuration_id"],
                "model": "smollm3-3b",
                "recipe": "bf16",
                "nsys": {"returncode": 0},
                "ncu": {"returncode": 1},
                "complete": False,
                "job_spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
            }
        )
    )
    frames, summary = analyzer.analyze(session, tmp_path / "analysis", None, plots=False)
    assert summary["nsight_profiles"] == 1
    joined = frames["nsight"].iloc[0]
    assert joined.benchmark_join_status == "matched"
    assert joined.batch_size == 4
    assert joined.campaign == "campaigns/batch-quality"
    assert joined.source_digest == "batch-quality-v2"
    assert joined.quality_protocol_digest == analyzer.digest(
        row["configuration"]["quality_protocol"]
    )
    assert "B4/C512" in (tmp_path / "analysis/nsight/nsight-summary.md").read_text()
    spec["source_digest"] = "wrong-source"
    spec_path.write_text(json.dumps(spec))
    record = json.loads(profile.read_text())
    record["job_spec_sha256"] = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    profile.write_text(json.dumps(record))
    frames, summary = analyzer.analyze(session, tmp_path / "mismatch-analysis", None, plots=False)
    assert summary["nsight_profiles"] == 0
    assert summary["nsight_ambiguous_or_unmatched_profiles"] == 1
    assert frames["nsight_join_issues"].iloc[0].join_status == "profile_source_mismatch"


def test_nsight_never_arbitrarily_joins_identical_records_from_distinct_loads(tmp_path, analyzer):
    session = tmp_path / "session"
    row = result()
    for phase in ("round-1", "round-2"):
        write_rows(session / "campaigns/counterbalanced/runs" / phase, [row])
    profile = session / "diagnostics/replay/nsight" / row["task_id"] / "profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps(
            {
                "task_id": row["task_id"],
                "configuration_id": row["configuration_id"],
                "model": "smollm3-3b",
                "recipe": "bf16",
                "complete": False,
            }
        )
    )
    frames, summary = analyzer.analyze(session, tmp_path / "analysis", None, plots=False)
    assert summary["configuration_acquisitions"] == 2
    assert summary["nsight_profiles"] == 0
    assert frames["nsight_join_issues"].iloc[0].join_status == "ambiguous_task_acquisitions"


def test_identical_numeric_records_in_explicit_rounds_are_not_deduplicated(tmp_path, analyzer):
    pair = [result(), result("nf4", energy=1)]
    campaign = tmp_path / "session/campaigns/counterbalanced"
    write_rows(campaign / "runs/round-1", pair)
    write_rows(campaign / "runs/round-2", pair)
    write_rows(campaign, pair + pair)
    frames, summary = analyzer.analyze(tmp_path / "session", tmp_path / "output", None, plots=False)
    assert summary["configuration_acquisitions"] == 4
    assert summary["distinct_configurations"] == 2
    assert frames["configurations"].acquisition_id.nunique() == 4
    assert set(frames["configurations"].phase) == {"round-1", "round-2"}
    assert len(frames["repeats"]) == 40
    assert frames["independent_load_summary"].iloc[0].load_pairs == 2


def test_matched_quality_batch_scaling_uses_fresh_controls_without_mixing_frontiers(
    tmp_path, analyzer
):
    rows = []
    for batch in (1, 4, 16):
        for recipe in ("bf16", "nf4"):
            row = result(recipe, batch=batch, source="matched-quality")
            row["configuration"]["quality_protocol"]["batch_size"] = batch
            rows.append(row)
    write_rows(tmp_path / "session/campaigns/batch-quality", rows)
    frames, summary = analyzer.analyze(tmp_path / "session", tmp_path / "output", None, plots=False)
    assert summary["quality_frontier_eligible"] == 6
    assert summary["batched_quality_excluded"] == 0
    assert set(frames["batch_scaling_performance_only"].batch_size) == {1, 4, 16}
    assert frames["configurations"].group_id.nunique() == 3
    assert frames["batch_scaling_performance_only"].performance_key.nunique() == 2


def test_final_figures_are_separate_png_svg_pairs_with_readme_links(tmp_path, analyzer):
    write_rows(tmp_path / "session", [result(), result("nf4", energy=1, ppl=10.4)])
    output = tmp_path / "output"
    _, summary = analyzer.analyze(tmp_path / "session", output, None, plots=True)
    assert summary["figure_directory"] == "figures"
    assert summary["figures"]
    assert not list(output.glob("*.png"))
    assert not list(output.glob("*.svg"))
    for name in summary["figures"]:
        assert (output / "figures" / (name + ".png")).read_bytes().startswith(b"\x89PNG")
        assert "<svg" in (output / "figures" / (name + ".svg")).read_text()
        assert f"figures/{name}.png" in (output / "README.md").read_text()
