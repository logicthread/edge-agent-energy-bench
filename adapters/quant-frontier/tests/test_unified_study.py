from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def driver():
    wrapper = load("run_unified_campaign")
    module, path = wrapper.load_driver()
    return wrapper, module, path


def inputs(root):
    model = "falcon3-3b"
    job = {
        "id": "fixture-bf16",
        "stage": "heldout",
        "model": model,
        "recipe": {"id": "bf16", "keep_modules": [], "policy_id": "uniform-bf16"},
        "quality": {"arc_limit": 1000, "max_tokens": 32768, "stride": 256},
        "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        "max_vram_gib": 12,
    }
    data = root / "data"
    data.mkdir(exist_ok=True)
    corpus = data / "wikitext2-test.txt"
    corpus.write_text("fixture corpus")
    (data / "arc-easy-test.json").write_text(json.dumps([{"id": str(i)} for i in range(2376)]))
    import hashlib

    base = root / "base.json"
    base.write_text(
        json.dumps(
            {
                "artifact": {"spec": {"id": model}},
                "workload": job["workload"],
                "config": {"quality": {"max_tokens": 32768, "stride": 256, "arc_limit": 128}},
                "data": {
                    "files": [
                        {
                            "path": "data/wikitext2-test.txt",
                            "sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                        }
                    ]
                },
            }
        )
    )
    plan = {
        "unified_protocol_id": "unified-20261025-v1",
        "selection_uses_heldout_test": False,
        "base_specs": {model: str(base)},
    }
    args = argparse.Namespace(artifacts=root, max_vram_gib=12)
    return job, plan, args


def test_arc1000_identity_and_inputs_are_explicit(driver, tmp_path):
    wrapper, module, path = driver
    job, plan, args = inputs(tmp_path)
    before = copy.deepcopy(job)
    parent_sha = module.file_hash(path)
    wrapper.configure_driver(module, path, 1000, plan["unified_protocol_id"])
    spec, audit = module.build_spec(job, plan, args, "a" * 64, {}, "GPU-fixture")
    assert job == before
    assert spec["config"]["quality"]["arc_limit"] == 1000
    assert spec["unified_protocol"]["guarded_driver_sha256"] == parent_sha
    assert audit["unified_protocol"] == spec["unified_protocol"]
    task = spec.pop("task_id")
    assert task == module.canonical_hash({"spec": spec, "audit": audit})
    assert module.file_hash(path) == parent_sha
    assert module.__file__.endswith("run_unified_campaign.py")


@pytest.mark.parametrize("arc_limit", [128, 1000])
def test_protocol_and_workload_mismatches_rejected(driver, arc_limit, tmp_path):
    wrapper, module, path = driver
    job, plan, args = inputs(tmp_path)
    wrapper.configure_driver(module, path, arc_limit, plan["unified_protocol_id"])
    job["quality"]["arc_limit"] = 128 if arc_limit == 1000 else 1000
    with pytest.raises(ValueError, match="matching quality"):
        module.build_spec(job, plan, args, "a" * 64, {}, "GPU-fixture")
    job["stage"] = "calibration"
    with pytest.raises(ValueError, match="heldout policies only"):
        module.build_spec(job, plan, args, "a" * 64, {}, "GPU-fixture")


def test_returned_coverage_cannot_silently_shrink(driver):
    wrapper, module, path = driver
    module.validate_complete_result = lambda *args: None
    wrapper.configure_driver(module, path, 1000, "unified-20261025-v1")
    row = {
        "quality": {
            "ppl": {"scored_tokens": 32767},
            "arc": {"items": [{"id": str(i)} for i in range(1000)]},
        }
    }
    module.validate_complete_result(row, {}, {})
    row["quality"]["arc"]["items"] = row["quality"]["arc"]["items"][:128]
    with pytest.raises(ValueError, match="coverage differs"):
        module.validate_complete_result(row, {}, {})


def test_time_admission_never_admits_a_partial_campaign():
    planner = load("prepare_unified_study")
    queue, used = planner.choose_queue(
        [
            {"campaign": "a", "admission_estimate_seconds": 80},
            {"campaign": "b", "admission_estimate_seconds": 40},
        ],
        100,
    )
    assert [x["planned_admission"] for x in queue] == [True, False]
    assert used == 80


def test_randomization_keeps_controls_before_frozen_mixed_policies():
    planner = load("prepare_unified_study")
    original = [
        {"id": "b", "recipe": {"id": "bf16", "policy_id": "b", "keep_modules": []}, "quality": {}},
        {"id": "n", "recipe": {"id": "nf4", "policy_id": "n", "keep_modules": []}, "quality": {}},
        *[
            {
                "id": str(i),
                "recipe": {"id": "nf4", "policy_id": str(i), "keep_modules": [f"model.layers.{i}"]},
                "quality": {},
            }
            for i in range(6)
        ],
    ]
    before = copy.deepcopy(original)
    info = {"plan": {"jobs": original}, "source_plan_sha256": "a" * 64}
    a = planner.campaign_plan(info, "fixture", "bridge128", 1, 128, 4, False)
    b = planner.campaign_plan(info, "fixture", "bridge128", 2, 128, 5, False)
    assert [j["recipe"]["id"] for j in a["jobs"][:2]] == ["bf16", "nf4"]
    assert [j["recipe"]["id"] for j in b["jobs"][:2]] == ["nf4", "bf16"]
    assert sorted(j["id"] for j in a["jobs"]) == sorted(j["id"] for j in b["jobs"])
    assert original == before
    assert [j["id"] for j in a["jobs"][2:]] != [j["id"] for j in b["jobs"][2:]]


def test_estimate_enlarges_only_arc_cost():
    planner = load("prepare_unified_study")
    info = {"durations": {"a": {"wall_s": 20, "arc128_s": 4}}}
    assert planner.campaign_seconds(info, [{"id": "a"}], 128) == 20
    assert planner.campaign_seconds(info, [{"id": "a"}], 1000) == 20 + 4 * (1000 / 128 - 1)


def test_plan_preparation_refuses_overwrite(tmp_path):
    planner = load("prepare_unified_study")
    with pytest.raises(ValueError, match="fresh output"):
        planner.prepare(argparse.Namespace(output=tmp_path))
