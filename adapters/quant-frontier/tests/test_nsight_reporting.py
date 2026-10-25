import csv
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def reporter():
    path = Path(__file__).parents[1] / "scripts/report_nsight.py"
    spec = importlib.util.spec_from_file_location("nsight_reporting_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def stage_profile(directory, task="task-one", configuration="config-one"):
    profile = directory / "runs/model/nsight" / task / "profile.json"
    write_json(
        profile,
        {
            "task_id": task,
            "model": "model",
            "recipe": "nf4",
            "complete": False,
            "nsys": {"returncode": 0},
            "nsys_stats": {"returncode": 0},
            "ncu": {"returncode": -1},
            # A partial failed run must not leak these into a successful counter report.
            "decode_dram_bytes_per_token": 999,
        },
    )
    raw = {
        "task_id": task,
        "configuration_id": configuration,
        "status": "complete",
        "configuration": {
            "model": {"id": "model"},
            "recipe": {"id": "nf4"},
            "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        },
    }
    (directory / "results.jsonl").write_text(json.dumps(raw) + "\n")
    write_json(
        directory / "points.json",
        [
            {
                "configuration_id": configuration,
                "model_id": "model",
                "recipe": "nf4",
                "decode_j_per_token": 0.25,
                "ppl": 12.5,
                "delta_ppl": 0.5,
                "task_acc_norm": 0.625,
                "request_p50_s": 0.42,
                "ttft_p50_s": 0.02,
                "itl_p95_s": 0.008,
            }
        ],
    )
    write_json(
        profile.parent / "timeline-workload.json",
        {"task_id": task, "decode_steps_profiled": 63},
    )
    (profile.parent / "timeline-summary_cuda_gpu_kern_sum.csv").write_text(
        'Generating report...\n"Time (%)","Total Time (ns)","Instances","Avg (ns)","Name"\n'
        '"75","3,000,000","3","1,000,000","matmul, vectorized"\n'
        '"25","1,000,000","2","500,000","quantize"\n'
    )
    (profile.parent / "timeline-summary_cuda_gpu_mem_time_sum.csv").write_text(
        '"Time (%)","Total Time (ns)","Count","Avg (ns)","Name"\n'
        '"100","200,000","2","100,000","[CUDA memcpy DtoH]"\n'
    )
    (profile.parent / "timeline-summary_nvtx_sum.csv").write_text(
        '"Total Time (ns)","Instances","Avg (ns)","Style","Range"\n'
        '"5,000,000","1","5,000,000","PushPop","prefill"\n'
        '"40,000,000","1","40,000,000","PushPop","decode"\n'
    )
    return profile, raw


def test_systems_only_profiles_generate_matched_metrics_tables_and_plot(tmp_path, reporter):
    stage_profile(tmp_path)
    rows = reporter.report(tmp_path)
    row = rows[0]
    assert row["benchmark_join_status"] == "matched"
    assert row["configuration_id"] == "config-one"
    assert row["nsys_status"] == "complete"
    assert row["nsys_stats_complete"]
    assert row["kernel_gpu_total_ms"] == 4
    assert row["kernel_instances"] == 5
    assert row["transfer_gpu_total_ms"] == pytest.approx(0.2)
    assert row["transfer_instances"] == 2
    assert row["prefill_nvtx_wall_ms"] == 5
    assert row["decode_nvtx_wall_ms"] == 40
    assert row["decode_steps_profiled"] == 63
    assert row["ncu_status"] == "timed_out"
    assert not row["counters_complete"]
    assert row["decode_dram_bytes_per_token"] is None
    assert row["unprofiled_decode_j_per_token"] == 0.25
    assert row["unprofiled_request_p50_ms"] == 420
    assert row["unprofiled_ttft_p50_ms"] == 20
    assert row["unprofiled_itl_p95_ms"] == 8
    assert row["ppl"] == 12.5
    assert row["task_acc_norm"] == 0.625
    with (tmp_path / "nsight-kernels.csv").open() as handle:
        kernels = list(csv.DictReader(handle))
    assert kernels[0]["kernel"] == "matmul, vectorized"
    assert kernels[0]["avg_us"] == "1000.0"
    assert kernels[0]["task_id"] == "task-one"
    assert (tmp_path / "nsight-overview.png").read_bytes().startswith(b"\x89PNG")
    text = (tmp_path / "nsight-summary.md").read_text()
    assert "timed_out" in text
    assert "including synchronization" in text
    assert "40" in text


def test_join_never_falls_back_to_model_recipe_or_ambiguous_task(tmp_path, reporter):
    profile, raw = stage_profile(tmp_path)
    profile_data = json.loads(profile.read_text())
    profile_data["task_id"] = "different-task"
    write_json(profile, profile_data)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["benchmark_join_status"] == "missing_task"
    assert row["ppl"] is None
    assert row["unprofiled_decode_j_per_token"] is None
    profile_data["task_id"] = raw["task_id"]
    write_json(profile, profile_data)
    conflicting = dict(raw, configuration_id="different-configuration")
    (tmp_path / "results.jsonl").write_text(json.dumps(raw) + "\n" + json.dumps(conflicting) + "\n")
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["benchmark_join_status"] == "ambiguous_task"
    assert row["unprofiled_decode_j_per_token"] is None


def test_counter_success_requires_complete_counter_run_and_exact_point(tmp_path, reporter):
    profile, raw = stage_profile(tmp_path)
    data = json.loads(profile.read_text())
    data.update(
        complete=True,
        ncu={"returncode": 0},
        configuration_id="config-one",
        decode_dram_read_bytes=1_000_000_000,
        decode_dram_write_bytes=100_000_000,
        decode_dram_bytes_per_token=1_100_000_000,
        profiled_range_bandwidth_gb_s=110,
    )
    write_json(profile, data)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["counters_complete"]
    assert row["profiled_range_bandwidth_gb_s"] == 110
    assert row["decode_dram_bytes_per_token"] == 1_100_000_000
    data["configuration_id"] = "wrong-config"
    write_json(profile, data)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["benchmark_join_status"] == "profile_configuration_mismatch"
    assert row["ppl"] is None
    assert row["counters_complete"]  # The diagnostic itself still exists.


def test_parser_handles_units_and_does_not_guess_unlabelled_durations(reporter):
    rows = reporter.parse_systems_csv(
        '\ufeffreport preamble\n"Total Time (us)","Instances","Avg (us)","Range"\n'
        '"1250","2","625","decode"\n'
    )
    assert rows[0]["total_ms"] == 1.25
    assert rows[0]["avg_us"] == 625
    assert reporter.parse_systems_csv("No CUDA activities found") == []
    assert reporter.parse_systems_csv('"Total Time (cycles)","Name"\n"200","kernel"\n') == []


def test_missing_profiles_and_trace_only_are_reported_without_fake_zeros(tmp_path, reporter):
    assert reporter.report(tmp_path, plots=False) == []
    assert "No profile.json files" in (tmp_path / "nsight-summary.md").read_text()
    profile, _ = stage_profile(tmp_path)
    for path in profile.parent.glob("*.csv"):
        path.unlink()
    data = json.loads(profile.read_text())
    data.pop("nsys_stats")
    write_json(profile, data)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["nsys_status"] == "trace_only"
    assert row["nsys_complete"]
    assert not row["nsys_stats_complete"]
    assert row["kernel_gpu_total_ms"] is None
    assert row["transfer_instances"] is None
    assert row["decode_nvtx_wall_ms"] is None
    with (tmp_path / "nsight-phases.csv").open() as handle:
        assert list(csv.DictReader(handle)) == []


def test_native_operation_header_and_default_domain_phase_names(tmp_path, reporter):
    profile, _ = stage_profile(tmp_path)
    (profile.parent / "timeline-summary_cuda_gpu_mem_time_sum.csv").write_text(
        "Time (%),Total Time (ns),Count,Avg (ns),Operation\n"
        "63.8,57696,64,901.5,[CUDA memset]\n"
        "36.2,32800,64,512.5,[CUDA memcpy Device-to-Host]\n"
    )
    (profile.parent / "timeline-summary_nvtx_sum.csv").write_text(
        "Total Time (ns),Instances,Avg (ns),Style,Range\n"
        "991835947,1,991835947.0,PushPop,:decode\n"
        "17446318,1,17446318.0,PushPop,:prefill\n"
    )
    # A retry subfolder must not be mistaken for another completed profile.
    write_json(profile.parent / "ncu-retry/profile.json", json.loads(profile.read_text()))
    rows = reporter.report(tmp_path, plots=False)
    assert len(rows) == 1
    row = rows[0]
    assert row["transfer_instances"] == 64
    assert row["transfer_gpu_total_ms"] == pytest.approx(0.0328)
    assert row["memset_instances"] == 64
    assert row["memset_gpu_total_ms"] == pytest.approx(0.057696)
    assert row["memory_operation_instances"] == 128
    assert row["memory_operation_gpu_total_ms"] == pytest.approx(0.090496)
    assert row["decode_nvtx_wall_ms"] == pytest.approx(991.835947)
    assert row["prefill_nvtx_wall_ms"] == pytest.approx(17.446318)
    with (tmp_path / "nsight-transfers.csv").open() as handle:
        transfers = list(csv.DictReader(handle))
    assert [entry["operation_kind"] for entry in transfers] == ["memset", "memcpy"]


def stage_counter_recovery(profile):
    import hashlib

    original = json.loads(profile.read_text())
    native = profile.parent / "retry-app-range-long/decode.ncu-rep"
    native.parent.mkdir()
    native.write_bytes(b"successfully completed native NCU counter report")
    csv_path = native.with_name("decode-counters.csv")
    csv_path.write_text(
        '"ID","Process ID","dram__bytes_op_read.sum","dram__bytes_op_write.sum","gpu__time_duration.sum"\n'
        '"","","byte","byte","ns"\n'
        '"0","1234","6,168,758,528","23,226,112","7,959,008"\n'
    )
    write_json(native.with_name("decode-workload.json"), {"workload": {"batch_size": 1}})
    recovered = dict(
        original,
        complete=True,
        ncu={"returncode": 0},
        nsys={"returncode": -1},  # Recovery must not replace original Systems status.
        decode_dram_read_bytes=6_168_758_528,
        decode_dram_write_bytes=23_226_112,
        decode_dram_bytes_per_token=6_191_984_640,
        profiled_range_gpu_ns=7_959_008,
        profiled_range_bandwidth_gb_s=6_191_984_640 / 7_959_008,
        recovered_from_native_report="retry-app-range-long/decode.ncu-rep",
        native_report_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
        recovered_csv="retry-app-range-long/decode-counters.csv",
        counter_csv_layout="raw_wide_columns",
        recovery_does_not_execute_gpu=True,
        energy_and_latency_excluded_from_frontier=True,
        method="app-range; NVTX decode/; application-only",
    )
    path = profile.with_name("profile-recovered.json")
    write_json(path, recovered)
    return path, recovered


def test_verified_recovered_counters_override_ncu_only_and_preserve_provenance(tmp_path, reporter):
    profile, _ = stage_profile(tmp_path)
    stage_counter_recovery(profile)
    original_bytes = profile.read_bytes()
    rows = reporter.report(tmp_path, plots=False)
    assert len(rows) == 1
    row = rows[0]
    assert row["benchmark_join_status"] == "matched"
    assert row["nsys_status"] == "complete"
    assert row["ncu_original_status"] == "timed_out"
    assert row["ncu_status"] == "complete"
    assert row["counters_complete"]
    assert row["decode_dram_bytes_per_token"] == 6_191_984_640
    assert row["profiled_range_gpu_ns"] == 7_959_008
    assert row["profiled_range_bandwidth_gb_s"] == pytest.approx(777.984472438752)
    assert row["counter_source"] == "recovered_native_report"
    assert row["counter_method"] == "app-range; NVTX decode/; application-only"
    assert row["counter_csv_layout"] == "raw_wide_columns"
    assert row["recovery_does_not_execute_gpu"] is True
    assert row["recovered_from_native_report"] == "retry-app-range-long/decode.ncu-rep"
    assert row["unprofiled_decode_j_per_token"] == 0.25
    assert profile.read_bytes() == original_bytes


@pytest.mark.parametrize(
    "failure", ["identity", "native_hash", "csv_values", "token_normalization"]
)
def test_invalid_counter_recovery_remains_unavailable(tmp_path, reporter, failure):
    profile, _ = stage_profile(tmp_path)
    path, recovered = stage_counter_recovery(profile)
    if failure == "identity":
        recovered["task_id"] = "different-task"
    elif failure == "native_hash":
        recovered["native_report_sha256"] = "0" * 64
    elif failure == "csv_values":
        recovered["decode_dram_read_bytes"] += 100
    elif failure == "token_normalization":
        recovered["decode_dram_bytes_per_token"] /= 2
    write_json(path, recovered)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["ncu_status"] == "timed_out"
    assert not row["counters_complete"]
    assert row["decode_dram_bytes_per_token"] is None
    assert row["counter_source"] == "original_profile"
    assert "ignored counter recovery" in row["warnings"]


def test_recovery_csv_parser_accepts_long_and_native_wide_layouts(tmp_path, reporter):
    profile, _ = stage_profile(tmp_path)
    path, recovered = stage_counter_recovery(profile)
    csv_path = profile.parent / recovered["recovered_csv"]
    assert reporter.metric_values(csv_path)["dram__bytes_op_read.sum"] == 6_168_758_528
    csv_path.write_text(
        '"ID","Metric Name","Metric Unit","Metric Value"\n'
        '"0","dram__bytes_op_read.sum","byte","6,168,758,528"\n'
        '"0","dram__bytes_op_write.sum","byte","23,226,112"\n'
        '"0","gpu__time_duration.sum","nsecond","7,959,008"\n'
    )
    recovered["counter_csv_layout"] = "long_metric_rows"
    write_json(path, recovered)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["counters_complete"]
    assert row["counter_csv_layout"] == "long_metric_rows"


def stage_systems_recovery(profile):
    import hashlib

    original = json.loads(profile.read_text())
    original["nsys"] = {"returncode": 1}
    write_json(profile, original)
    retry = profile.parent / "retry-systems"
    retry.mkdir()
    native = retry / "timeline.nsys-rep"
    native.write_bytes(b"successful repaired Systems trace")
    for path in profile.parent.glob("timeline-summary*.csv"):
        (retry / path.name).write_text(path.read_text())
    write_json(
        retry / "timeline-workload.json",
        {"task_id": original["task_id"], "decode_steps_profiled": 63},
    )
    recovered = dict(
        original,
        nsys={"returncode": 0, "retried": True},
        nsys_stats={"returncode": 0},
        systems_complete=True,
        ncu={"returncode": 0},  # Systems recovery must not replace NCU status.
        recovered_from_systems_report="retry-systems/timeline.nsys-rep",
        native_systems_report_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
        recovered_systems_csv_prefix="retry-systems/timeline-summary",
    )
    path = profile.with_name("profile-systems-recovered.json")
    write_json(path, recovered)
    return path, recovered


def test_systems_recovery_is_separate_from_ncu_and_does_not_double_count_stats(tmp_path, reporter):
    profile, _ = stage_profile(tmp_path)
    stage_systems_recovery(profile)
    original_bytes = profile.read_bytes()
    rows = reporter.report(tmp_path, plots=False)
    assert len(rows) == 1
    row = rows[0]
    assert row["nsys_status"] == "complete"
    assert row["nsys_original_status"] == "failed"
    assert row["nsys_source"] == "recovered_systems_report"
    assert row["kernel_instances"] == 5
    assert row["kernel_gpu_total_ms"] == 4
    assert row["decode_nvtx_wall_ms"] == 40
    assert row["decode_steps_profiled"] == 63
    assert row["ncu_status"] == "timed_out"
    assert not row["counters_complete"]
    assert row["unprofiled_decode_j_per_token"] == 0.25
    with (tmp_path / "nsight-kernels.csv").open() as handle:
        entries = list(csv.DictReader(handle))
    assert len(entries) == 2
    assert all("retry-systems" in entry["source"] for entry in entries)
    assert profile.read_bytes() == original_bytes


@pytest.mark.parametrize("failure", ["identity", "native_hash"])
def test_invalid_systems_recovery_keeps_failed_original_capture(tmp_path, reporter, failure):
    profile, _ = stage_profile(tmp_path)
    path, recovered = stage_systems_recovery(profile)
    if failure == "identity":
        recovered["task_id"] = "different-task"
    else:
        recovered["native_systems_report_sha256"] = "0" * 64
    write_json(path, recovered)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["nsys_status"] == "failed"
    assert row["nsys_source"] == "original_profile"
    assert row["kernel_gpu_total_ms"] is None
    assert "ignored Systems recovery" in row["warnings"]


def test_original_profile_method_and_canonical_diagnostic_rate_are_preferred(tmp_path, reporter):
    profile, _ = stage_profile(tmp_path)
    data = json.loads(profile.read_text())
    method = "app-range; NVTX decode/; application-only; compile_threads=1"
    data.update(
        complete=True,
        ncu={"returncode": 0},
        method=method,
        decode_dram_read_bytes=1_000_000_000,
        decode_dram_write_bytes=100_000_000,
        decode_dram_bytes_per_token=1_100_000_000,
        profiled_range_gpu_ns=10_000_000,
        profiled_range_diagnostic_rate_gb_s=110,
        profiled_range_bandwidth_gb_s=999,  # Canonical field must take precedence.
    )
    write_json(profile, data)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["counters_complete"]
    assert row["counter_source"] == "original_profile"
    assert row["counter_method"] == method
    assert row["profiled_range_diagnostic_rate_gb_s"] == 110
    assert row["profiled_range_bandwidth_gb_s"] == 110
    with (tmp_path / "nsight-summary.csv").open() as handle:
        summary = list(csv.DictReader(handle))[0]
    assert summary["profiled_range_diagnostic_rate_gb_s"] == "110.0"
    assert "profiled_range_bandwidth_gb_s" not in summary
    markdown = (tmp_path / "nsight-summary.md").read_text()
    assert "Profiled range diagnostic rate (GB/s)" in markdown
    assert "not production bandwidth or benchmark latency" in markdown


def test_automatic_collector_provenance_and_missing_systems_are_preserved(tmp_path, reporter):
    profile, _ = stage_profile(tmp_path)
    data = json.loads(profile.read_text())
    data.pop("nsys")  # Actual supplementary BF16 did not attempt Systems capture.
    data.pop("nsys_stats")
    data.update(
        complete=True,
        ncu={"returncode": 0},
        method="app-range; NVTX decode/; application-only",
        decode_dram_read_bytes=1_000_000_000,
        decode_dram_write_bytes=100_000_000,
        decode_dram_bytes_per_token=1_100_000_000,
        profiled_range_gpu_ns=10_000_000,
        profiled_range_diagnostic_rate_gb_s=110,
        native_report="decode.ncu-rep",
        native_report_sha256="a" * 64,
        counter_csv="decode-counters.csv",
        counter_csv_sha256="b" * 64,
        counter_csv_layout="wide",
        replay_mode="app-range",
        hardware_memory_bandwidth_measurement=False,
        range_gpu_duration_contains_interkernel_gaps=True,
    )
    write_json(profile, data)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["counters_complete"]
    assert row["nsys_status"] == "not_collected"
    assert not row["nsys_complete"]
    assert row["kernel_gpu_total_ms"] is None
    assert row["counter_csv_layout"] == "wide"
    assert row["native_report_sha256"] == "a" * 64
    assert row["counter_csv_sha256"] == "b" * 64
    assert row["counter_csv"] == "decode-counters.csv"
    assert row["replay_mode"] == "app-range"
    assert row["hardware_memory_bandwidth_measurement"] is False
    assert row["range_gpu_duration_contains_interkernel_gaps"] is True


def test_explicit_skipped_profiler_is_not_reported_as_failure_or_success(tmp_path, reporter):
    profile, _ = stage_profile(tmp_path)
    data = json.loads(profile.read_text())
    data["nsys"] = {"returncode": None, "reason": "skipped_budget"}
    data["ncu"] = {"returncode": None, "reason": "tool_unavailable"}
    write_json(profile, data)
    row = reporter.report(tmp_path, plots=False)[0]
    assert row["nsys_status"] == "skipped_budget"
    assert not row["nsys_complete"]
    assert row["ncu_status"] == "tool_unavailable"
    assert not row["counters_complete"]
    assert row["decode_dram_bytes_per_token"] is None
