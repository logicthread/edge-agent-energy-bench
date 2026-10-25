import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def builder():
    path = Path(__file__).parents[1] / "scripts/prepare_mixed_precision_followup.py"
    spec = importlib.util.spec_from_file_location("mixed_followup_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(tmp_path):
    candidate = {
        "model": "falcon3-3b",
        "inventory_decoder_blocks": 22,
        "single_blocks_observed": 22,
        "all_blocks_screened": True,
        "selection_uses_heldout_test": False,
        "final_selection_frozen": False,
        "candidate_policies": [
            {
                "recipe": {
                    "id": "nf4",
                    "keep_modules": [f"model.layers.{i}" for i in range(n)],
                    "policy_id": f"ranked-{n}",
                }
            }
            for n in (4, 8, 12, 16)
        ],
    }
    base = {
        "base_specs": {"falcon3-3b": "/server/base-spec.json"},
        "training_corpus": {
            "path": "/server/calibration/calibration-train.txt",
            "sha256": "calibration-sha",
            "split": "train",
        },
        "jobs": [
            {
                "model": "falcon3-3b",
                "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
            }
        ],
    }
    a, b = tmp_path / "candidates.json", tmp_path / "base.json"
    a.write_text(json.dumps(candidate))
    b.write_text(json.dumps(base))
    evidence = tmp_path / "development-evidence.json"
    evidence.write_text(
        json.dumps({"corpus_split": "train", "partition": "development", "heldout_used": False})
    )
    return a, b, evidence


def test_development_plan_has_fresh_controls_disjoint_train_data_and_no_serving(tmp_path, builder):
    a, b, _e = inputs(tmp_path)
    plan = builder.prepare(a, b, "development", admission_cap_gib=8)
    assert len(plan["jobs"]) == 6
    assert [job["recipe"]["id"] for job in plan["jobs"][:2]] == ["bf16", "nf4"]
    assert plan["training_corpus"]["path"] == "/server/calibration/development-train.txt"
    assert plan["training_corpus"]["sha256"] == builder.DEVELOPMENT_SHA256
    assert all(
        job["stage"] == "calibration" and job["repeats"] == 0 and job["warmup_requests"] == 0
        for job in plan["jobs"]
    )
    assert all(
        job["quality"]["max_tokens"] == 4096 and job["quality"]["arc_limit"] == 0
        for job in plan["jobs"]
    )
    assert all("selected_from" not in job for job in plan["jobs"])


def test_heldout_deduplicates_ranked_heuristics_and_requires_dev_evidence(tmp_path, builder):
    a, b, e = inputs(tmp_path)
    with pytest.raises(ValueError, match="development/selection evidence"):
        builder.prepare(a, b, "heldout")
    plan = builder.prepare(a, b, "heldout", evidence_paths=[e])
    assert len(plan["jobs"]) == 7  # Ranked4 equals the first4 heuristic.
    assert (
        len({(job["recipe"]["id"], tuple(job["recipe"]["keep_modules"])) for job in plan["jobs"]})
        == 7
    )
    assert "training_corpus" not in plan
    assert all(
        job["stage"] == "heldout" and job["repeats"] == 10 and job["warmup_requests"] == 2
        for job in plan["jobs"]
    )
    assert all(
        job["quality"]["max_tokens"] == 32768 and job["quality"]["arc_limit"] == 128
        for job in plan["jobs"]
    )
    assert plan["heldout_requires_isolated_gpu"]
    extra = builder.prepare(
        a, b, "heldout", evidence_paths=[e], include_eight_block_heuristics=True
    )
    assert len(extra["jobs"]) == 8  # Both first4 and first8 are already ranked sets.


def test_freeze_is_exact_and_never_replaces_an_existing_plan(tmp_path, builder):
    a, b, e = inputs(tmp_path)
    plan = builder.prepare(a, b, "heldout", evidence_paths=[e])
    path = tmp_path / "frozen.json"
    proof = builder.write_frozen(plan, path)
    assert proof["plan_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.with_suffix(".json.sha256").is_file()
    assert path.with_suffix(".json.freeze.json").is_file()
    assert proof["fresh_control_order"] == ["bf16", "nf4"]
    with pytest.raises(FileExistsError):
        builder.write_frozen(plan, path)


def test_heldout_preserves_explicit_smaller_administrative_cap(tmp_path, builder):
    a, b, e = inputs(tmp_path)
    plan = builder.prepare(a, b, "heldout", evidence_paths=[e], admission_cap_gib=8)
    assert plan["actual_admission_cap_GiB"] == 8
    assert all(job["max_vram_gib"] == 8 for job in plan["jobs"])
    assert plan["heldout_requires_isolated_gpu"]
