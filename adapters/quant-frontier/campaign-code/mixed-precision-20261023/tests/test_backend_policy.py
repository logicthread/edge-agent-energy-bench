import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from quant_frontier.backend import HFBackend, validate_keep_prefixes
from quant_frontier.common import Unsupported
from quant_frontier.energy import MemoryMonitor
from quant_frontier.runner import evaluation_corpus


def test_test_imports_isolated_fork():
    import quant_frontier.backend as module

    assert (
        Path(module.__file__).resolve()
        == Path(__file__).resolve().parents[1] / "src/quant_frontier/backend.py"
    )


def backend():
    result = HFBackend.__new__(HFBackend)
    result.torch = torch
    result.cpu = False
    result.device = torch.device("cpu")
    result.native_bf16 = True
    result.identity = {"compute_capability": [12, 0]}
    result.synchronize = lambda: None
    return result


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList()
        self.model.embed_tokens = torch.nn.Embedding(8, 4, dtype=torch.bfloat16)
        for _ in range(2):
            block = torch.nn.Module()
            block.up_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
            block.down_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
            block.norm = torch.nn.LayerNorm(4, dtype=torch.bfloat16)
            self.model.layers.append(block)
        self.lm_head = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None):
        return input_ids


class Linear4bit(torch.nn.Linear):
    def __init__(self, old):
        super().__init__(old.in_features, old.out_features, bias=False)
        self.weight = torch.nn.Parameter(
            torch.zeros(old.weight.shape, dtype=torch.uint8), requires_grad=False
        )
        self.weight.quant_state = SimpleNamespace(shape=old.weight.shape)
        self.weight.quant_type = "nf4"


@pytest.fixture
def loader(monkeypatch):
    import transformers

    observed = {}

    def load(*args, **kwargs):
        observed["kwargs"] = kwargs
        model = Toy()
        quant = kwargs.get("quantization_config")
        if quant is not None:
            skip = quant.llm_int8_skip_modules or []
            for name, module in list(model.named_modules()):
                if isinstance(module, torch.nn.Linear) and not any(
                    name == p or name.startswith(p + ".") for p in skip
                ):
                    parent, attr = name.rsplit(".", 1)
                    setattr(model.get_submodule(parent), attr, Linear4bit(module))
        return model

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_config", lambda *_args, **_kwargs: Toy()
    )
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: object()
    )
    return observed


def test_exact_prefixes_do_not_match_layer_ten_or_silently_noop():
    names = {"model.layers.1", "model.layers.10", "model.norm"}
    linear = {"model.layers.1.q_proj", "model.layers.10.q_proj"}
    assert validate_keep_prefixes(names, linear, ["model.layers.1"]) == ["model.layers.1.q_proj"]
    with pytest.raises(Unsupported, match="Unknown"):
        validate_keep_prefixes(names, linear, ["model.layers.2"])
    with pytest.raises(Unsupported, match="no quantizable"):
        validate_keep_prefixes(names, linear, ["model.norm"])


def test_nf4_kept_block_and_default_head_are_verified(loader):
    obj = backend()
    recipe = obj.resolve_recipe(
        {"id": "nf4", "keep_modules": ["model.layers.0"], "policy_id": "keep0"}
    )
    obj.load("unused", "unused", recipe)
    policy = obj.applied_policy
    assert policy["verified"] and len(policy["policy_hash"]) == 64
    actual = {item["name"]: item for item in policy["linear_module_inventory"]}
    assert actual["model.layers.0.up_proj"]["assigned_format"] == "bf16"
    assert actual["model.layers.1.up_proj"]["weight_dtype"] == "torch.uint8"
    assert actual["lm_head"]["assigned_format"] == "bf16"
    assert loader["kwargs"]["quantization_config"].llm_int8_skip_modules == [
        "lm_head",
        "model.layers.0.down_proj",
        "model.layers.0.up_proj",
    ]


def test_invalid_or_all_bf16_nf4_policy_fails_before_loading(loader):
    obj = backend()
    for prefixes in (["model.layers.2"], ["model.layers.0.norm"], ["model.layers"]):
        recipe = obj.resolve_recipe({"id": "nf4", "keep_modules": prefixes, "policy_id": "invalid"})
        with pytest.raises(Unsupported):
            obj.load("unused", "unused", recipe)
    assert "kwargs" not in loader


def test_phase_resets_preserve_aggregate_peak(monkeypatch):
    obj = backend()
    values = {"allocated": 100, "reserved": 200}
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: values["allocated"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _device: values["reserved"])
    obj.reset_peak()
    obj.begin_memory_phase("load")
    obj.end_memory_phase()
    values.update(allocated=50, reserved=80)
    obj.begin_memory_phase("ppl")
    obj.end_memory_phase()
    assert obj.phase_memory["load"]["allocator_peak_bytes"] == 100
    assert obj.phase_memory["ppl"]["allocator_peak_bytes"] == 50
    assert obj.memory() == {"allocator_peak_bytes": 100, "allocator_peak_reserved_bytes": 200}


def test_calibration_requires_explicit_train_identity(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("training data")
    spec = {
        "evaluation_stage": "calibration",
        "corpus_path": str(path),
        "corpus_split": "train",
        "corpus_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    stage, actual, identity = evaluation_corpus(spec, tmp_path)
    assert stage == "calibration" and actual == path and identity["split"] == "train"
    with pytest.raises(ValueError, match="TRAIN"):
        evaluation_corpus({"evaluation_stage": "calibration"}, tmp_path)
    with pytest.raises(ValueError, match="SHA256"):
        evaluation_corpus(spec | {"corpus_sha256": "wrong"}, tmp_path)


def test_monitor_keeps_poll_interval_and_phase_timestamps():
    class Probe:
        def memory_bytes(self):
            return 123

        def other_pids(self):
            return []

    monitor = MemoryMonitor(Probe())
    monitor.set_phase("load")
    monitor.start()
    monitor.stop()
    assert monitor.interval == 0.05 and monitor.peak == 123
    assert monitor.samples[0]["phase"] == "load"
    assert monitor.samples[0]["finished_epoch"] >= monitor.samples[0]["epoch"]
