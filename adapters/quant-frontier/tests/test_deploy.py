import importlib.util
from pathlib import Path


def test_streaming_reuses_only_sha_verified_uploads(tmp_path):
    import hashlib
    import subprocess

    script = Path(__file__).parents[1] / "scripts/execute_slot.py"
    spec = importlib.util.spec_from_file_location("streaming_deployment_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class LocalRemote:
        def command(self, command, **kwargs):
            return subprocess.run(command, shell=True, check=True, capture_output=True)

    artifact = tmp_path / "weights.bin"
    artifact.write_bytes(b"known model bytes")
    entries = [
        {
            "path": artifact.name,
            "bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }
    ]
    assert module.verified_staged(LocalRemote(), str(tmp_path), entries)
    artifact.write_bytes(b"other model bytes")
    assert not module.verified_staged(LocalRemote(), str(tmp_path), entries)
    artifact.unlink()
    assert not module.verified_staged(LocalRemote(), str(tmp_path), entries)


def test_code_only_preview_never_connects_and_includes_context(tmp_path, monkeypatch, capsys):
    import json
    import tarfile

    script = Path(__file__).parents[1] / "scripts/deploy.py"
    spec = importlib.util.spec_from_file_location("deployment_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "AGENTS.md").write_text("Existing instructions\n")
    (tmp_path / "SERVER_HANDOFF.md").write_text("Experiment context\n")
    (tmp_path / "SERVER_SESSION.md").write_text("Session template\n")

    def no_network(*args, **kwargs):
        raise AssertionError("Dry run must never invoke SSH or SCP")

    monkeypatch.setattr(module.subprocess, "run", no_network)
    module.main(["--code-only", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["benchmarks_launched"] is False
    assert plan["models"] == []
    with tarfile.open(tmp_path / "dist/quant-frontier-code.tar.gz") as archive:
        assert {"AGENTS.md", "SERVER_HANDOFF.md", "SERVER_SESSION.md"} <= set(archive.getnames())
    assert (tmp_path / "AGENTS.md").read_text() == "Existing instructions\n"
