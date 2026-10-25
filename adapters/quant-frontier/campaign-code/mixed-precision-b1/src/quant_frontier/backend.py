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


def validate_keep_prefixes(module_names, quantizable_names, keep_modules):
    """Resolve exact module prefixes without globs or silent no-op exclusions."""
    resolved = set()
    for prefix in keep_modules:
        if prefix not in module_names:
            raise Unsupported(f"Unknown keep module prefix: {prefix}")
        matches = {
            name for name in quantizable_names if name == prefix or name.startswith(prefix + ".")
        }
        if not matches:
            raise Unsupported(f"Keep prefix matches no quantizable Linear modules: {prefix}")
        if matches.issubset(resolved):
            raise Unsupported(f"Redundant/no-op keep prefix: {prefix}")
        resolved.update(matches)
    return sorted(resolved)


def weight_storage_bytes(weight):
    seen = set()
    total = 0

    def add(value):
        nonlocal total
        if value is None or not hasattr(value, "untyped_storage"):
            return
        storage = value.untyped_storage()
        identity = (str(value.device), storage.data_ptr())
        if identity not in seen:
            seen.add(identity)
            total += storage.nbytes()

    def state(value):
        if value is not None:
            for key in ("absmax", "code", "offset"):
                add(getattr(value, key, None))
            state(getattr(value, "state2", None))

    add(weight)
    state(getattr(weight, "quant_state", None))
    return total


class HFBackend:
    name = "hf"

    def __init__(self, device_index=0, max_vram_gib=None, cpu=False):
        import torch

        self.torch = torch
        self.cpu = cpu
        self.device = torch.device("cpu" if cpu else f"cuda:{device_index}")
        self.model = None
        self.tokenizer = None
        self.phase_memory = {}
        self._memory_phase = None
        self._aggregate_peak_allocated = 0
        self._aggregate_peak_reserved = 0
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
        policy = None
        if isinstance(name, dict):
            unknown = set(name) - {"id", "keep_modules", "policy_id"}
            if unknown or name.get("id") not in {"nf4", "bf16"}:
                raise Unsupported(f"Mixed policy accepts only NF4/BF16 and known keys: {unknown}")
            keep = name.get("keep_modules", [])
            if (
                not isinstance(keep, list)
                or any(not isinstance(p, str) or not p or any(c in p for c in "*?[]") for p in keep)
                or len(set(keep)) != len(keep)
            ):
                raise Unsupported("keep_modules must contain unique exact nonempty module prefixes")
            if name["id"] == "bf16" and keep:
                raise Unsupported("BF16 keep_modules is a no-op; use an empty list")
            if not isinstance(name.get("policy_id"), str) or not name["policy_id"]:
                raise Unsupported("A nonempty policy_id is required")
            policy = {
                "keep_modules": sorted(keep),
                "policy_id": name["policy_id"],
                "policy_scope": "NF4_or_BF16_linear_modules; embeddings_norms_output_head_preserved",
            }
            name = name["id"]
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
        return recipe_description(name, dtype) | (policy or {})

    def estimate_memory(self, artifact, model_config, workload, recipe, quality_batch_size=1):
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
        # A preserved-block policy can approach BF16 storage; never use uniform NF4's
        # heuristic to admit it. Exact observed memory is recorded after loading.
        factor = (
            1.0
            if recipe.get("keep_modules")
            else {"nf4": 0.65, "int8": 0.80, "fp8_dynamic": 0.80}.get(recipe["id"], 1.0)
        )
        weights = artifact["weight_bytes"] * factor
        # Full B-row logits plus one scored row's gathered BF16 + FP32 loss input.
        logit_bytes = 4 if recipe["compute_dtype"] == "float32" else 2
        quality_logits = (
            workload["context_length"]
            * cfg.get("vocab_size", 262144)
            * (quality_batch_size * logit_bytes + logit_bytes + 4)
        )
        required = int(weights + kv + quality_logits + 1024**3)
        if not self.cpu:
            free, _ = self.torch.cuda.mem_get_info(self.device)
            limit = min(self.cap_bytes or free, free)
            if required > limit:
                raise Unsupported(
                    f"Estimated peak {required / 1024**3:.2f} GiB exceeds available/configured {limit / 1024**3:.2f} GiB"
                )
        return {
            "estimated_bytes": required,
            "estimated_kv_bytes": kv,
            "estimated_quality_logits_bytes": quality_logits,
            "quality_forward_batch_size": quality_batch_size,
            "conservative": True,
        }

    def load(self, model_path, tokenizer_path, recipe):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch = self.torch
        self.recipe = recipe
        dtype = getattr(torch, recipe["compute_dtype"])
        expected_linear = protected = kept = []
        if "policy_id" in recipe:
            from accelerate import init_empty_weights

            config = AutoConfig.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=False
            )
            with init_empty_weights(include_buffers=True):
                skeleton = AutoModelForCausalLM.from_config(
                    config, torch_dtype=dtype, trust_remote_code=False, attn_implementation="sdpa"
                )
            named = dict(skeleton.named_modules())
            expected_linear = sorted(
                name for name, module in named.items() if isinstance(module, torch.nn.Linear)
            )
            output_head = skeleton.get_output_embeddings()
            protected = sorted(
                name
                for name, module in named.items()
                if name in expected_linear
                and (module is output_head or name.rsplit(".", 1)[-1] == "lm_head")
            )
            quantizable = set(expected_linear) - set(protected)
            kept = validate_keep_prefixes(set(named), quantizable, recipe["keep_modules"])
            if recipe["id"] == "nf4" and set(kept) == quantizable:
                raise Unsupported("Policy quantizes no Linear modules; request BF16 explicitly")
            del skeleton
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
                llm_int8_skip_modules=sorted(set(protected + kept)) or None,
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
        self.applied_policy = None
        if "policy_id" in recipe:
            actual = dict(self.model.named_modules())
            inventory = []
            for name in expected_linear:
                module = actual[name]
                keep = recipe["id"] == "bf16" or name in protected or name in kept
                expected = "bf16" if keep else "nf4"
                if keep:
                    if type(module) is not torch.nn.Linear or module.weight.dtype != torch.bfloat16:
                        raise Unsupported(
                            f"Preserved module is not a BF16 Linear: {name}: {type(module).__name__}/{module.weight.dtype}"
                        )
                elif (
                    type(module).__name__ != "Linear4bit"
                    or module.weight.dtype != torch.uint8
                    or getattr(module.weight, "quant_state", None) is None
                    or getattr(module.weight, "quant_type", None) != "nf4"
                ):
                    raise Unsupported(f"Requested NF4 module was not really packed: {name}")
                inventory.append(
                    {
                        "name": name,
                        "class": type(module).__module__ + "." + type(module).__name__,
                        "weight_dtype": str(module.weight.dtype),
                        "assigned_format": expected,
                        "original_weight_shape": list(
                            getattr(
                                getattr(module.weight, "quant_state", None),
                                "shape",
                                module.weight.shape,
                            )
                        ),
                        "bf16_weight_bytes": math.prod(
                            getattr(
                                getattr(module.weight, "quant_state", None),
                                "shape",
                                module.weight.shape,
                            )
                        )
                        * 2,
                        "weight_and_quant_metadata_bytes": weight_storage_bytes(module.weight),
                    }
                )
            protected_other = []
            for name, module in actual.items():
                if (
                    isinstance(module, torch.nn.Embedding)
                    or "norm" in type(module).__name__.lower()
                ):
                    for parameter_name, parameter in module.named_parameters(recurse=False):
                        if parameter.is_floating_point() and parameter.dtype != torch.bfloat16:
                            raise Unsupported(
                                f"Protected embedding/norm dtype changed: {name}.{parameter_name}"
                            )
                    protected_other.append(name)
            self.applied_policy = {
                "policy_id": recipe["policy_id"],
                "requested_keep_modules": recipe["keep_modules"],
                "resolved_kept_linear_modules": kept,
                "default_protected_linear_modules": protected,
                "protected_embedding_norm_modules": sorted(protected_other),
                "linear_module_inventory": inventory,
                "module_class_dtype_hash": canonical_hash(inventory),
                "verified": True,
            }
            self.applied_policy["policy_hash"] = canonical_hash(
                {"recipe": recipe, "applied": self.applied_policy}
            )
        self.synchronize()

    def encode(self, text, special=True):
        return self.tokenizer.encode(text, add_special_tokens=special)

    def synchronize(self):
        if not self.cpu:
            self.torch.cuda.synchronize(self.device)

    def reset_peak(self):
        self.phase_memory = {}
        self._memory_phase = None
        self._aggregate_peak_allocated = 0
        self._aggregate_peak_reserved = 0
        if not self.cpu:
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def begin_memory_phase(self, name):
        self.end_memory_phase()
        self.synchronize()
        if not self.cpu:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        self._memory_phase = name
        self.phase_memory[name] = {"started_epoch": time.time()}

    def end_memory_phase(self):
        if self._memory_phase is None:
            return
        self.synchronize()
        allocated = None if self.cpu else self.torch.cuda.max_memory_allocated(self.device)
        reserved = None if self.cpu else self.torch.cuda.max_memory_reserved(self.device)
        self._aggregate_peak_allocated = max(self._aggregate_peak_allocated, allocated or 0)
        self._aggregate_peak_reserved = max(self._aggregate_peak_reserved, reserved or 0)
        self.phase_memory[self._memory_phase].update(
            finished_epoch=time.time(),
            allocator_peak_bytes=allocated,
            allocator_peak_reserved_bytes=reserved,
        )
        self._memory_phase = None

    def memory(self):
        if self.cpu:
            return {"allocator_peak_bytes": None, "allocator_peak_reserved_bytes": None}
        return {
            "allocator_peak_bytes": max(
                self._aggregate_peak_allocated, self.torch.cuda.max_memory_allocated(self.device)
            ),
            "allocator_peak_reserved_bytes": max(
                self._aggregate_peak_reserved, self.torch.cuda.max_memory_reserved(self.device)
            ),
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
        tokens, first_target = self.choice_window(prompt, choice, context)
        nll, count = self.score_window(tokens, first_target)
        return -nll, count

    def choice_window(self, prompt, choice, context):
        # Explicit separate encoding fixes the task protocol at a whitespace boundary.
        prefix = self.encode(prompt)
        continuation = self.encode(" " + choice, special=False)
        if not continuation or len(continuation) >= context:
            raise Unsupported("ARC continuation is empty or exceeds context")
        prefix = prefix[-(context - len(continuation)) :]
        if not prefix:
            raise Unsupported("ARC prompt has no preceding token")
        return prefix + continuation, len(prefix)

    def score_windows_batched(self, windows, batch_size):
        """Score real rows in one fixed-size forward; partial-batch fillers are never scored."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("Quality batch size must be a positive integer")
        if not windows or len(windows) > batch_size:
            raise ValueError("Require between one and batch_size real windows")
        for tokens, first in windows:
            if not 1 <= first < len(tokens):
                raise ValueError("Every scored window requires a preceding token and a target")
        allowed = {"llama", "smollm3", "gemma3_text"}
        model_type = getattr(self.model.config, "model_type", None)
        native_b1 = {"qwen3", "phi3", "granitemoehybrid"}
        if model_type in native_b1:
            if batch_size != 1 or len(windows) != 1:
                raise Unsupported(
                    f"Only one unpadded real B1 quality row is validated for {model_type}"
                )
            return self._score_native_b1_window(windows[0])
        if model_type not in allowed or not {"attention_mask", "position_ids"}.issubset(
            self.forward_args
        ):
            raise Unsupported(f"Matching-batch padded quality is not validated for {model_type}")
        torch = self.torch
        real_count = len(windows)
        rows = [list(tokens) for tokens, _ in windows]
        rows += [list(rows[0]) for _ in range(batch_size - real_count)]
        length = max(map(len, rows))
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is None:
            pad = getattr(self.tokenizer, "eos_token_id", None)
        if pad is None:
            pad = 0
        ids = torch.full((batch_size, length), pad, dtype=torch.long, device=self.device)
        attention = torch.zeros_like(ids)
        # Mask is indexed by target-token position; shift once when consuming logits.
        targets = torch.zeros_like(ids, dtype=torch.bool)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = torch.tensor(row, dtype=torch.long, device=self.device)
            attention[index, : len(row)] = 1
            if index < real_count:
                targets[index, windows[index][1] : len(row)] = True
        positions = attention.cumsum(-1) - 1
        positions.masked_fill_(attention == 0, 0)
        shifted_mask = targets[:, 1:] & attention[:, 1:].bool() & attention[:, :-1].bool()
        scores = []
        with torch.inference_mode():
            outputs = self.model(
                input_ids=ids,
                attention_mask=attention,
                position_ids=positions,
                use_cache=False,
                return_dict=True,
            )
            if outputs.logits.shape[:2] != ids.shape:
                raise Unsupported("Quality forward did not return logits for every input position")
            for index in range(real_count):
                mask = shifted_mask[index]
                predictions = outputs.logits[index, :-1, :][mask].float()
                labels = ids[index, 1:][mask]
                loss = torch.nn.functional.cross_entropy(predictions, labels, reduction="sum")
                scores.append((float(loss.item()), int(mask.sum().item())))
                del predictions, labels, loss
        metadata = {
            "actual_batch_size": int(outputs.logits.shape[0]),
            "sequence_length": int(ids.shape[1]),
            "real_rows": real_count,
            "filler_rows": batch_size - real_count,
            "filler_scored_tokens": int(shifted_mask[real_count:].sum().item()),
            "real_row_lengths": [len(tokens) for tokens, _ in windows],
            "row_target_counts": [count for _, count in scores],
            "real_token_ids_sha256": canonical_hash([list(tokens) for tokens, _ in windows]),
            "attention_mask_sha256": canonical_hash(attention.cpu().tolist()),
            "position_ids_sha256": canonical_hash(positions.cpu().tolist()),
            "shifted_target_mask_sha256": canonical_hash(shifted_mask.cpu().tolist()),
            "padding_side": "right",
            "filler_policy": "duplicate_first_real_row_unscored",
        }
        return scores, metadata

    def _score_native_b1_window(self, window):
        """Native family forward on one unpadded row; no padded B>1 support implied."""
        tokens, first_target = window
        torch = self.torch
        with torch.inference_mode():
            ids = self.input_tensor([list(tokens)])
            if ids.ndim != 2 or tuple(ids.shape) != (1, len(tokens)):
                raise Unsupported("Native B1 quality input shape differs from the real window")
            outputs = self._forward(ids)
            logits = outputs.logits
            if logits.ndim != 3 or tuple(logits.shape[:2]) != tuple(ids.shape):
                raise Unsupported("Native B1 quality must return logits for every input position")
            predictions = logits[0, first_target - 1 : -1, :].float()
            labels = ids[0, first_target:]
            count = int(labels.numel())
            expected = len(tokens) - first_target
            if count != expected or count <= 0 or predictions.shape[0] != count:
                raise Unsupported("Native B1 shifted target count differs")
            if not bool(torch.isfinite(predictions).all().item()):
                raise Unsupported("Native B1 quality contains nonfinite scored logits")
            loss = torch.nn.functional.cross_entropy(predictions, labels, reduction="sum")
            nll = float(loss.item())
            if not math.isfinite(nll):
                raise Unsupported("Native B1 quality produced nonfinite NLL")
            # The mask describes scored targets; attention/positions are NOT passed.
            target_mask = [[index >= first_target - 1 for index in range(len(tokens) - 1)]]
            metadata = {
                "actual_batch_size": int(logits.shape[0]),
                "sequence_length": int(ids.shape[1]),
                "actual_input_shape": list(ids.shape),
                "actual_logit_shape": list(logits.shape),
                "real_rows": 1,
                "filler_rows": 0,
                "filler_scored_tokens": 0,
                "real_row_lengths": [len(tokens)],
                "row_target_counts": [count],
                "real_token_ids_sha256": canonical_hash([list(tokens)]),
                "attention_mask_sha256": None,
                "position_ids_sha256": None,
                "shifted_target_mask_sha256": canonical_hash(target_mask),
                "padding_side": "none",
                "filler_policy": "none_single_real_row",
                "forward_route": "native_model_no_padding_b1_v1",
                "model_type": self.model.config.model_type,
                "attention_mask_mode": "omitted_no_padding",
                "position_ids_mode": "native_model_default",
            }
        return [(nll, count)], metadata

    def close(self):
        self.model = None
        self.tokenizer = None
        gc.collect()
        if not self.cpu:
            self.torch.cuda.empty_cache()
