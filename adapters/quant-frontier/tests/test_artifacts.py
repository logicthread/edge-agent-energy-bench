from pathlib import Path

import pytest

from quant_frontier.common import canonical_hash, file_hash, write_json
from quant_frontier.runner import validate_artifacts
from quant_frontier.staging import bundle, select_models, status


def test_model_selection_includes_qat_reference_tokenizer():
    import json

    registry = json.loads((Path(__file__).parents[1] / "configs/models.json").read_text())
    assert {m["id"] for m in select_models(registry, "gemma3-1b-qat")} == {
        "gemma3-1b",
        "gemma3-1b-qat",
    }
    assert len(select_models(registry, "proposal")) == 5
    with pytest.raises(ValueError):
        select_models(registry, "unknown")


def test_hash_identity_is_order_independent():
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})
    assert canonical_hash({"recipe": "nf4"}) != canonical_hash({"recipe": "bf16"})


def test_artifacts_validate_bytes_and_hashes(tmp_path):
    model = tmp_path / "model.safetensors"
    data = tmp_path / "corpus.txt"
    model.write_bytes(b"known weights")
    data.write_text("known corpus")
    entry = {"path": model.name, "bytes": model.stat().st_size, "sha256": file_hash(model)}
    manifest = {
        "models": {"model": {"ready": True, "files": [entry]}},
        "data": {"ready": True, "files": [{"path": data.name, "sha256": file_hash(data)}]},
    }
    write_json(tmp_path / "manifest.json", manifest)
    validate_artifacts(tmp_path, {"model"}, deep=True)
    model.write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_artifacts(tmp_path, {"model"}, deep=True)


def test_no_download_is_never_reported_ready(tmp_path):
    assert status(tmp_path)["ready"] is False


def test_bundle_excludes_models_and_credentials(tmp_path):
    import tarfile

    (tmp_path / "src").mkdir()
    (tmp_path / "src/module.py").write_text("x=1\n")
    (tmp_path / "AGENTS.md").write_text("Preserve existing instructions\n")
    (tmp_path / "SERVER_HANDOFF.md").write_text("Current context\n")
    (tmp_path / "proposal-1.pdf").write_bytes(b"proposal fixture")
    (tmp_path / ".env").write_text("secret")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts/secret.key").write_text("secret")
    path = bundle(tmp_path, tmp_path / "code.tar.gz")
    with tarfile.open(path) as archive:
        names = archive.getnames()
    assert "src/module.py" in names
    assert {"AGENTS.md", "SERVER_HANDOFF.md", "proposal-1.pdf"} <= set(names)
    assert all("secret" not in name and ".env" not in name for name in names)
