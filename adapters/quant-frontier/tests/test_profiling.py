from quant_frontier.exporting import bundle_metrics, verify_metrics_zip
from quant_frontier.profiling import parse_ncu_csv


def test_range_profile_csv_preserves_base_units_and_sums_ranges():
    text = """==PROF== Connected to process
"ID","Range Name","Metric Name","Metric Unit","Metric Value"
"0","decode","dram__bytes_op_read.sum","byte","1,024"
"0","decode","dram__bytes_op_write.sum","byte","128"
"0","decode","gpu__time_duration.sum","nsecond","512"
"1","decode","dram__bytes_op_read.sum","byte","256"
"""
    assert parse_ncu_csv(text) == {
        "dram__bytes_op_read.sum": 1280,
        "dram__bytes_op_write.sum": 128,
        "gpu__time_duration.sum": 512,
    }
    assert parse_ncu_csv("==ERROR== Profiling permission denied") == {}


def test_metric_export_retains_nsight_reports(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    (session / "timeline.nsys-rep").write_bytes(b"nsys binary report")
    (session / "decode.ncu-rep").write_bytes(b"ncu binary report")
    path = bundle_metrics(session, tmp_path / "metrics.zip")
    manifest = verify_metrics_zip(path)
    assert {entry["path"] for entry in manifest["files"]} == {"timeline.nsys-rep", "decode.ncu-rep"}
