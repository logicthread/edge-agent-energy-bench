"""Local Transformers execution with real packed quantization and no CPU offload."""

from __future__ import annotations

import gc
import inspect
import math
import time

from .common import Unsupported, canonical_hash
from .metrics import energy_delta, percentile


def recipe_description(name, dtype):
    recipes = {
        "bf16": {"weight_format": "bfloat16", "nominal_bits": 16},
        "fp16": {"weight_format": "float16", "nominal_bits": 16},
        "fp32": {"weight_format": "float32", "nominal_bits": 32},
        "nf4": {
            "weight_format": "NF4",
            "nominal_bits": 4,
            "block_size": 64,
            "double_quant": True,
            "library": "bitsandbytes",
            "activation_precision": dtype,
        },
        "int8": {"weight_format": "LLM.int8", "nominal_bits": 8, "outlier_threshold": 6.0},
        "fp8_dynamic": {
            "weight_format": "finegrained_fp8",
            "nominal_bits": 8,
            "weight_block_size": [128, 128],
            "activation_scheme": "dynamic",
            "experimental": True,
        },
    }
    if name not in recipes:
        raise Unsupported(f"Unknown recipe: {name}")
    return {"id": name, "compute_dtype": dtype, **recipes[name]}


class HFBackend:
    name = "hf"

    def __init__(self, device_index=0, max_vram_gib=None, cpu=False):
        import torch

        self.torch = torch
        self.cpu = cpu
        self.device = torch.device("cpu" if cpu else f"cuda:{device_index}")
        self.model = None
        self.tokenizer = None
        if not cpu and not torch.cuda.is_available():
            raise Unsupported("CUDA unavailable; install a compatible Torch CUDA wheel")
        if cpu:
            self.native_bf16 = False
            self.identity = {"device": "cpu", "simulated": False}
        else:
            torch.cuda.set_device(device_index)
            props = torch.cuda.get_device_properties(self.device)
            self.native_bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
            self.identity = {
                "device": str(self.device),
                "uuid": str(getattr(props, "uuid", "")),
                "name": props.name,
                "compute_capability": [props.major, props.minor],
                "total_bytes": props.total_memory,
                "cuda_runtime": torch.version.cuda,
                "native_bf16": self.native_bf16,
            }
            if max_vram_gib is not None:
                torch.cuda.set_per_process_memory_fraction(
                    min(max_vram_gib * 1024**3 / props.total_memory, 1.0), self.device
                )
        self.cap_bytes = None if max_vram_gib is None else max_vram_gib * 1024**3

    def resolve_recipe(self, name):
        if name == "auto16":
            name = "fp32" if self.cpu else "bf16" if self.native_bf16 else "fp16"
        if name == "bf16" and not self.native_bf16:
            raise Unsupported(
                "Native bf16 unavailable; this bf16 configuration will not be relabelled"
            )
        if self.cpu and name != "fp32":
            raise Unsupported("The CPU smoke backend only supports a floating-point reference")
        if name == "fp8_dynamic" and self.identity.get("compute_capability", [0])[0] < 9:
            raise Unsupported("Configured fine-grained FP8 kernels require compute capability >= 9")
        dtype = "float32" if self.cpu else "bfloat16" if self.native_bf16 else "float16"
        if name == "fp16" and not self.cpu:
            dtype = "float16"
        return recipe_description(name, dtype)

    def estimate_memory(self, artifact, model_config, workload, recipe):
        cfg = model_config.get("text_config", model_config)
        hidden = cfg.get("hidden_size", 4096)
        heads = cfg.get("num_attention_heads", 32)
        kv_heads = cfg.get("num_key_value_heads", heads)
        layers = cfg.get("num_hidden_layers", 32)
        dim = cfg.get("head_dim", hidden // heads)
        kv = (
            2
            * workload["batch_size"]
            * (workload["context_length"] + workload["new_tokens"])
            * layers
            * kv_heads
            * dim
            * 2
        )
        # A conservative admission estimate, not a measurement or hard allocator guarantee.
        factor = {"nf4": 0.65, "int8": 0.80, "fp8_dynamic": 0.80}.get(recipe["id"], 1.0)
        weights = artifact["weight_bytes"] * factor
        quality_logits = workload["context_length"] * cfg.get("vocab_size", 262144) * 4 * 2
        required = int(weights + kv + quality_logits + 1024**3)
        if not self.cpu:
            free, _ = self.torch.cuda.mem_get_info(self.device)
            limit = min(self.cap_bytes or free, free)
            if required > limit:
                raise Unsupported(
                    f"Estimated peak {required / 1024**3:.2f} GiB exceeds available/configured {limit / 1024**3:.2f} GiB"
                )
        return {"estimated_bytes": required, "estimated_kv_bytes": kv, "conservative": True}

    def load(self, model_path, tokenizer_path, recipe):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch = self.torch
        self.recipe = recipe
        dtype = getattr(torch, recipe["compute_dtype"])
        kwargs = {
            "local_files_only": True,
            "trust_remote_code": False,
            "torch_dtype": dtype,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        }
        if recipe["id"] == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        elif recipe["id"] == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_enable_fp32_cpu_offload=False
            )
        elif recipe["id"] == "fp8_dynamic":
            from transformers import FineGrainedFP8Config

            kwargs["quantization_config"] = FineGrainedFP8Config(
                activation_scheme="dynamic", weight_block_size=(128, 128)
            )
        kwargs["device_map"] = {"": str(self.device)}
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
        if any(p.device.type != self.device.type for p in self.model.parameters()):
            raise Unsupported(
                "Weights were offloaded; this is not the requested device-only configuration"
            )
        self.forward_args = inspect.signature(self.model.forward).parameters
        self.synchronize()

    def encode(self, text, special=True):
        return self.tokenizer.encode(text, add_special_tokens=special)

    def synchronize(self):
        if not self.cpu:
            self.torch.cuda.synchronize(self.device)

    def reset_peak(self):
        if not self.cpu:
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def memory(self):
        if self.cpu:
            return {"allocator_peak_bytes": None, "allocator_peak_reserved_bytes": None}
        return {
            "allocator_peak_bytes": self.torch.cuda.max_memory_allocated(self.device),
            "allocator_peak_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device),
        }

    def weights(self):
        seen = set()
        total = original_count = 0
        quantized = []

        def add(tensor):
            nonlocal total
            if tensor is None or not hasattr(tensor, "untyped_storage"):
                return
            storage = tensor.untyped_storage()
            key = (str(tensor.device), storage.data_ptr())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()

        def state_tensors(state):
            if state is None:
                return
            for key in ("absmax", "code", "offset"):
                add(getattr(state, key, None))
            state_tensors(getattr(state, "state2", None))

        for name, param in self.model.named_parameters():
            if name.endswith("weight_scale_inv"):
                # FP8 block scales are storage overhead, not original model parameters.
                add(param)
                continue
            state = getattr(param, "quant_state", None)
            original_count += math.prod(state.shape) if state is not None else param.numel()
            add(param)
            for attribute in ("SCB", "CB"):
                add(getattr(param, attribute, None))
            state_tensors(state)
            if state is not None or str(param.dtype).startswith("torch.float8_"):
                quantized.append(name)
        return {
            "resident_weight_and_quant_metadata_bytes": total,
            "original_parameter_count": original_count,
            "effective_bits_per_weight": total * 8 / original_count,
            "quantized_parameter_names": quantized,
        }

    def _forward(self, ids, past=None, position=0, generation=False):
        kwargs = {"input_ids": ids, "use_cache": generation, "return_dict": True}
        if past is not None:
            kwargs["past_key_values"] = past
        if generation and "cache_position" in self.forward_args:
            kwargs["cache_position"] = self.torch.arange(
                position, position + ids.shape[1], device=self.device
            )
        if generation:
            for key in ("logits_to_keep", "num_logits_to_keep"):
                if key in self.forward_args:
                    kwargs[key] = 1
                    break
        return self.model(**kwargs)

    def cache_bytes(self, cache):
        seen_objects, seen_storage = set(), set()

        def visit(value, depth=0):
            if value is None or depth > 8 or id(value) in seen_objects:
                return 0
            seen_objects.add(id(value))
            if hasattr(value, "untyped_storage"):
                storage = value.untyped_storage()
                key = (str(value.device), storage.data_ptr())
                if key in seen_storage:
                    return 0
                seen_storage.add(key)
                return storage.nbytes()
            if isinstance(value, dict):
                return sum(visit(item, depth + 1) for item in value.values())
            if isinstance(value, (list, tuple)):
                return sum(visit(item, depth + 1) for item in value)
            if hasattr(value, "__dict__") and not isinstance(value, self.torch.nn.Module):
                return visit(vars(value), depth + 1)
            return 0

        return visit(cache)

    def prefill(self, inputs):
        outputs = self._forward(inputs, generation=True)
        return outputs.logits[:, -1, :].argmax(-1, keepdim=True), outputs.past_key_values

    def input_tensor(self, rows):
        return self.torch.tensor(rows, dtype=self.torch.long, device=self.device)

    def generate(self, rows, new_tokens, probe, idle_watts, deadline):
        torch = self.torch
        batch, context = len(rows), len(rows[0])
        inputs = self.input_tensor(rows)
        with torch.inference_mode():
            self.synchronize()
            start_j = probe.read_joules()
            start = time.perf_counter()
            token, cache = self.prefill(inputs)
            emitted = [token.cpu().flatten().tolist()]
            self.synchronize()
            first = time.perf_counter()
            prefill_j = probe.read_joules()
            stamps = [first]
            for i in range(new_tokens - 1):
                deadline.check()
                outputs = self._forward(token, cache, context + i, generation=True)
                cache = outputs.past_key_values
                token = outputs.logits[:, -1, :].argmax(-1, keepdim=True)
                emitted.append(token.cpu().flatten().tolist())
                stamps.append(time.perf_counter())
            self.synchronize()
            end = time.perf_counter()
            end_j = probe.read_joules()
            cache_size = self.cache_bytes(cache)
        intervals = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
        return {
            "ttft_s": first - start,
            "decode_s": end - first,
            "request_s": end - start,
            "itl_s": intervals,
            "itl_p50_s": percentile(intervals, 0.5),
            "itl_p95_s": percentile(intervals, 0.95),
            "input_tokens": batch * context,
            "output_tokens": batch * new_tokens,
            "decode_tokens": batch * (new_tokens - 1),
            "throughput_tok_s": batch * new_tokens / (end - start),
            "prefill_energy": energy_delta(start_j, prefill_j, first - start, idle_watts),
            "decode_energy": energy_delta(prefill_j, end_j, end - first, idle_watts),
            "total_energy": energy_delta(start_j, end_j, end - start, idle_watts),
            "generated_ids_sha256": canonical_hash(emitted),
            "timing_mode": "host_token_ready_sync",
            "kv_or_recurrent_state_bytes": cache_size,
            "forced_length_ignoring_eos": True,
        }

    def amplified_prefill(self, rows, probe, idle_watts, min_seconds, max_requests, deadline):
        inputs = self.input_tensor(rows)
        count = 0
        with self.torch.inference_mode():
            self.synchronize()
            start_j = probe.read_joules()
            t0 = time.perf_counter()
            while count < max_requests:
                deadline.check()
                token, cache = self.prefill(inputs)
                self.synchronize()
                del token, cache
                count += 1
                if time.perf_counter() - t0 >= min_seconds:
                    break
            elapsed = time.perf_counter() - t0
            end_j = probe.read_joules()
        return {
            "requests": count,
            "input_tokens": count * len(rows) * len(rows[0]),
            "duration_s": elapsed,
            "energy": energy_delta(start_j, end_j, elapsed, idle_watts),
            "method": "repeated_independent_prefill_in_one_counter_window",
        }

    def score_window(self, token_ids, first_target):
        """first_target is an index in token_ids; correctly count after shifting."""
        if not 1 <= first_target < len(token_ids):
            raise ValueError("Invalid first scored target")
        torch = self.torch
        with torch.inference_mode():
            inputs = self.input_tensor([token_ids])
            outputs = self._forward(inputs)
            predictions = outputs.logits[0, first_target - 1 : -1, :].float()
            targets = inputs[0, first_target:]
            loss = torch.nn.functional.cross_entropy(predictions, targets, reduction="sum")
            return float(loss.item()), len(token_ids) - first_target

    def score_choice(self, prompt, choice, context):
        # Explicit separate encoding fixes the task protocol at a whitespace boundary.
        prefix = self.encode(prompt)
        continuation = self.encode(" " + choice, special=False)
        if not continuation or len(continuation) >= context:
            raise Unsupported("ARC continuation is empty or exceeds context")
        prefix = prefix[-(context - len(continuation)) :]
        nll, count = self.score_window(prefix + continuation, len(prefix))
        return -nll, count

    def close(self):
        self.model = None
        self.tokenizer = None
        gc.collect()
        if not self.cpu:
            self.torch.cuda.empty_cache()
