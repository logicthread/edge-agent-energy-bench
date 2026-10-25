#!/usr/bin/env python3
"""Bounded text-only task evaluation with uniform BF16/NF4 and per-request GPU energy.

Scoring never executes model-generated shell commands. JSON uses strict structural
matching; text uses exact or canonical token matching, labelled in every result.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import shlex
import signal
import sqlite3
import subprocess
import threading
import time
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("non-JSON constant")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def causal_inputs(encoded):
    """Generic fast tokenizers may emit BERT-style segments; causal LMs do not use them."""
    encoded.pop("token_type_ids", None)
    return encoded


def typed_equal(actual, expected):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (float, int)) and isinstance(expected, (float, int)):
        return math.isfinite(actual) and math.isfinite(expected) and actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            typed_equal(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            typed_equal(a, e) for a, e in zip(actual, expected, strict=True)
        )
    return actual == expected


def sql_tokens(text):
    pattern = re.compile(
        r"\s+|'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|[A-Za-z_][A-Za-z_0-9]*|[0-9]+(?:\.[0-9]+)?|!=|<>|<=|>=|[-+*/%=<>,().;]"
    )
    position, tokens = 0, []
    for match in pattern.finditer(text):
        if match.start() != position:
            raise ValueError("unrecognized SQL token")
        token = match.group()
        if not token.isspace():
            tokens.append(token if token.startswith(("'", '"')) else token.upper())
        position = match.end()
    if position != len(text):
        raise ValueError("unrecognized SQL suffix")
    return tokens


def shell_contract_tokens(text):
    """Preserve operators and expansion-sensitive quoting without evaluating Bash."""
    if "\n" in text or "\r" in text:
        raise ValueError("Command contract is one line")
    lexer = shlex.shlex(text, posix=False, punctuation_chars=";&|<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    result = []
    for raw in lexer:
        if re.fullmatch(r"[;&|<>]+", raw):
            result.append(("operator", raw))
            continue
        values = shlex.split(raw)
        if len(values) != 1:
            raise ValueError("Unsupported compound shell word")
        quote = None
        escaped = False
        expansions = []
        for position, character in enumerate(raw):
            if escaped:
                escaped = False
                continue
            if character == "\\" and quote != "'":
                escaped = True
                continue
            if character in {"'", '"'}:
                if quote is None:
                    quote = character
                elif quote == character:
                    quote = None
                continue
            if quote != "'" and character in {"$", "`"}:
                expansions.append((character, "double_quoted" if quote == '"' else "unquoted"))
            if quote is None and (character in "*?[]" or (position == 0 and character == "~")):
                expansions.append((character, "unquoted"))
        result.append(("word", values[0], tuple(expansions)))
    return result


def sqlite_fixture_score(response, fixture):
    """Evaluate one SELECT against a bounded in-memory database, never a host file."""
    if len(response) > 8192 or not re.match(r"\s*SELECT\b", response, re.IGNORECASE):
        return False
    with closing(sqlite3.connect(":memory:")) as database:
        for statement in fixture["setup"]:
            database.execute(statement)
        database.commit()
        functions = {
            "count",
            "sum",
            "avg",
            "min",
            "max",
            "coalesce",
            "lower",
            "upper",
            "length",
            "abs",
            "like",
        }

        def authorize(action, first, second, database_name, trigger):
            if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ}:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and str(second).lower() in functions:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        database.set_authorizer(authorize)
        until = time.monotonic() + 0.2
        database.set_progress_handler(lambda: int(time.monotonic() >= until), 1000)
        database.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1024 * 1024)
        database.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 8192)
        try:
            result = database.execute(response)
            columns = [column[0] for column in result.description]
            rows = [list(row) for row in result.fetchmany(1001)]
            return columns == fixture["columns"] and typed_equal(rows, fixture["rows"])
        except sqlite3.Error:
            return False


def regex_fixture_score(response, fixture):
    """A generated pattern is one grep argument, never a shell command."""
    if not response or len(response) > 2048 or "\n" in response:
        return False
    samples = fixture["positive"] + fixture["negative"]
    try:
        result = subprocess.run(
            ["grep", "-E", "--", response],
            input="\n".join(samples) + "\n",
            text=True,
            capture_output=True,
            timeout=1,
            env={"PATH": os.environ.get("PATH", ""), "LC_ALL": "C"},
        )
        return result.returncode == 0 and result.stdout.splitlines() == fixture["positive"]
    except (OSError, subprocess.TimeoutExpired):
        return False


def score(task, response, fixtures=None):
    expected = task["expected"]
    if isinstance(expected, dict):
        try:
            actual = strict_json(response)
            success = typed_equal(actual, expected)
            return (
                success,
                "strict_structural_json",
                "match" if success else "wrong_structure_value_or_type",
            )
        except (ValueError, TypeError):
            return False, "strict_structural_json", "invalid_json_or_extra_prose"
    candidate = response.strip()
    fixture = (fixtures or {}).get(task.get("task_id"), {})
    if fixture.get("kind") == "sqlite":
        success = sqlite_fixture_score(candidate, fixture)
        return (
            success,
            "readonly_sqlite_fixture",
            "fixture_match" if success else "fixture_or_readonly_contract_failed",
        )
    if fixture.get("kind") == "regex":
        success = regex_fixture_score(candidate, fixture)
        return (
            success,
            "posix_ere_fixture",
            "fixture_match" if success else "fixture_or_regex_contract_failed",
        )
    if candidate == expected:
        return True, "canonical_text_contract", "exact_reference"
    # No subprocess/eval calls: token matching cannot run untrusted generated code.
    try:
        if expected.lstrip().upper().startswith(("SELECT ", "WITH ")):
            success = sql_tokens(candidate) == sql_tokens(expected)
            return (
                success,
                "canonical_text_contract",
                "sql_token_match" if success else "different_sql_tokens",
            )
        if fixture.get("kind") in {"bash", "git", "tar"} or expected.startswith(
            (
                "git ",
                "grep ",
                "tar ",
                "find ",
                "sort ",
                "wc ",
                "awk ",
                "sed ",
                "printf ",
                "mkdir ",
                "cp ",
                "mv ",
                "head ",
                "tail ",
                "cut ",
                "sqlite3 ",
                "bash ",
            )
        ):
            success = shell_contract_tokens(candidate) == shell_contract_tokens(expected)
            return (
                success,
                "canonical_text_contract",
                "shell_token_match" if success else "different_shell_tokens",
            )
    except ValueError:
        return False, "canonical_text_contract", "invalid_text_syntax"
    return False, "canonical_text_contract", "different_reference_text"


def summarize(tasks, records):
    successes = sum(row["success"] is True for row in records)
    energy = [row["energy"]["joules"] for row in records if row["energy"]["valid"]]
    summary = {
        "scheduled_tasks": len(tasks),
        "attempted_tasks": len(records),
        "successful_tasks": successes,
        "accuracy_percent_over_scheduled": 100 * successes / len(tasks),
        "complete": len(records) == len(tasks),
        "valid_energy_attempts": len(energy),
        "total_valid_request_gpu_j": sum(energy) if energy else None,
        "mean_gpu_j_per_valid_attempt": sum(energy) / len(energy) if energy else None,
        "amortized_gpu_j_per_success": sum(energy) / successes
        if successes and len(energy) == len(records)
        else None,
        "latency_p50_ms": None,
        "category": {},
        "scoring_scope": "strict JSON; read-only SQLite/POSIX ERE fixtures when supplied; other text canonical token contract, not arbitrary-code semantic equivalence",
    }
    if records:
        import statistics

        summary["latency_p50_ms"] = statistics.median(row["latency_ms"] for row in records)
    for category in sorted({task["category"] for task in tasks}):
        planned = [task for task in tasks if task["category"] == category]
        observed = [row for row in records if row["category"] == category]
        correct = sum(row["success"] is True for row in observed)
        valid = [row["energy"]["joules"] for row in observed if row["energy"]["valid"]]
        summary["category"][category] = {
            "scheduled": len(planned),
            "attempted": len(observed),
            "successful": correct,
            "accuracy_percent_over_scheduled": 100 * correct / len(planned),
            "valid_energy_attempts": len(valid),
            "mean_gpu_j_per_valid_attempt": sum(valid) / len(valid) if valid else None,
        }
    return summary


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DeviceMonitor:
    def __init__(self, nvml, handle, cap_bytes):
        self.nvml, self.handle, self.cap_bytes = nvml, handle, cap_bytes
        self.own_pid = os.getpid()
        self.stop_event = threading.Event()
        self.foreign_pids = set()
        self.max_own_bytes = 0
        self.errors = []

    def sample(self):
        try:
            for process in self.nvml.nvmlDeviceGetComputeRunningProcesses(self.handle):
                if process.pid == self.own_pid:
                    memory = process.usedGpuMemory
                    if isinstance(memory, int) and 0 <= memory < 2**63:
                        self.max_own_bytes = max(self.max_own_bytes, memory)
                else:
                    self.foreign_pids.add(process.pid)
        except Exception as exc:
            self.errors.append(type(exc).__name__)

    def start(self):
        def loop():
            while not self.stop_event.wait(0.05):
                self.sample()

        self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        self.sample()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--recipe", choices=["bf16", "nf4"], required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--max-vram-gib", type=float, required=True)
    parser.add_argument(
        "--absolute-end", required=True, help="Timezone-aware ISO time; leave an export margin"
    )
    parser.add_argument("--task-timeout-seconds", type=float, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--chat-kwargs", default='{"enable_thinking":false}')
    parser.add_argument("--workspace-fixtures", type=Path)
    parser.add_argument("--checkpoint-manifest", type=Path)
    parser.add_argument("--execution-mode", choices=["quiet", "transfer_overlap"], default="quiet")
    parser.add_argument(
        "--energy-window-seconds",
        type=float,
        default=0.0,
        help="Optional separate amplified block of fresh identical requests for short-counter resolution",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; use a new acquisition directory")
    end = datetime.fromisoformat(args.absolute_end)
    if end.tzinfo is None or end.timestamp() <= time.time():
        parser.error("Execution end must be timezone-aware and in the future")
    if not math.isfinite(args.max_vram_gib) or args.max_vram_gib <= 0:
        parser.error("Positive finite VRAM allowance required")
    tasks = strict_json(args.dataset.read_text())
    fixtures_file = args.workspace_fixtures or args.dataset.parent / "workspace-fixtures.json"
    fixtures = strict_json(fixtures_file.read_text()) if fixtures_file.is_file() else {}
    ids = [task["task_id"] for task in tasks]
    if len(set(ids)) != len(ids):
        parser.error("Duplicate task IDs")
    random.Random(args.seed).shuffle(tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if not tasks:
        parser.error("No scheduled tasks")
    checkpoint_file = args.checkpoint_manifest or args.model_dir / "checkpoint-manifest.json"
    checkpoint = strict_json(checkpoint_file.read_text())
    if checkpoint["repo"] != args.model_repo or checkpoint["revision"] != args.model_revision:
        parser.error("Checkpoint manifest identity does not match requested model/revision")
    for item in checkpoint["files"]:
        path = args.model_dir / item["name"]
        if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            parser.error(f"Checkpoint file hash mismatch: {item['name']}")
    args.output.mkdir(parents=True)
    import pynvml as nvml
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        StoppingCriteria,
    )

    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByIndex(args.device_index)
    uuid = nvml.nvmlDeviceGetUUID(handle)
    if isinstance(uuid, bytes):
        uuid = uuid.decode()
    processes = nvml.nvmlDeviceGetComputeRunningProcesses(handle)
    if processes:
        raise RuntimeError("GPU is not exclusive; no attributed energy benchmark started")
    physical_bytes = nvml.nvmlDeviceGetMemoryInfo(handle).total
    cap_bytes = int(args.max_vram_gib * 1024**3)
    if cap_bytes > physical_bytes:
        raise ValueError("Allowance exceeds physical device memory")
    # Map visible Torch devices to the requested physical UUID, never override scheduler visibility.
    logical = None
    for index in range(torch.cuda.device_count()):
        if str(torch.cuda.get_device_properties(index).uuid).lower().removeprefix(
            "gpu-"
        ) == uuid.lower().removeprefix("gpu-"):
            logical = index
            break
    if logical is None:
        raise RuntimeError("Assigned physical GPU UUID is not visible to Torch")
    device = f"cuda:{logical}"
    torch.cuda.set_device(logical)
    torch.cuda.set_per_process_memory_fraction(cap_bytes / physical_bytes, logical)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    chat_kwargs = strict_json(args.chat_kwargs)
    meta = {
        "dataset_sha256": sha(args.dataset),
        "workspace_fixtures_sha256": sha(fixtures_file) if fixtures_file.is_file() else None,
        "script_sha256": sha(__file__),
        "model_repo": args.model_repo,
        "model_revision": args.model_revision,
        "model_dir": str(args.model_dir.resolve()),
        "recipe": args.recipe,
        "uniform_quantization": True,
        "execution_mode": args.execution_mode,
        "mixed_layer_overrides": False,
        "quantization_origin": "runtime PTQ"
        if args.recipe == "nf4"
        else "unquantized BF16 control",
        "quantization_recipe": {
            "type": "NF4",
            "double_quantization": True,
            "compute_dtype": "bfloat16",
            "custom_module_overrides": False,
        }
        if args.recipe == "nf4"
        else None,
        "checkpoint_manifest_sha256": sha(checkpoint_file),
        "device_uuid": uuid,
        "device_name": torch.cuda.get_device_name(logical),
        "physical_index": args.device_index,
        "logical_index": logical,
        "max_vram_gib": args.max_vram_gib,
        "absolute_end": args.absolute_end,
        "chat_kwargs": chat_kwargs,
        "chat_template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "task_timeout_seconds": args.task_timeout_seconds,
        "seed": args.seed,
        "task_order": [task["task_id"] for task in tasks],
        "energy_scope": "NVML GPU-device energy around backend generation including prefill and decode; excludes grading/tool execution/model load",
        "energy_window_seconds": args.energy_window_seconds,
        "energy_measurement_mode": "amplified_fresh_request_block"
        if args.energy_window_seconds
        else "single_request",
        "timing_mode": "host-synchronized token streamer",
        "evaluation_status": "development/pilot; not vendor benchmark score",
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "bitsandbytes", "nvidia-ml-py"]
        },
    }
    meta["nvml_driver_version"] = str(nvml.nvmlSystemGetDriverVersion())
    meta["physical_memory_bytes"] = physical_bytes
    try:
        meta["initial_temperature_c"] = nvml.nvmlDeviceGetTemperature(
            handle, nvml.NVML_TEMPERATURE_GPU
        )
        meta["power_limit_mw"] = nvml.nvmlDeviceGetPowerManagementLimit(handle)
    except Exception:
        meta["initial_temperature_c"] = None
    write_json(args.output / "run.json", meta)
    monitor = DeviceMonitor(nvml, handle, cap_bytes)
    monitor.start()
    t_load = time.perf_counter()
    load_kwargs = {
        "local_files_only": True,
        "dtype": torch.bfloat16,
        "device_map": {"": device},
        "attn_implementation": "sdpa",
    }
    if args.recipe == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, **load_kwargs).eval()
    torch.cuda.synchronize()
    meta["load_seconds"] = time.perf_counter() - t_load
    meta["parameter_dtypes"] = dict(
        Counter(str(parameter.dtype) for parameter in model.parameters())
    )
    meta["quantized_linear_modules"] = sum(
        type(module).__name__ == "Linear4bit" for module in model.modules()
    )
    meta["unquantized_linear_module_names"] = [
        name for name, module in model.named_modules() if type(module).__name__ == "Linear"
    ]
    if (args.recipe == "nf4") != (meta["quantized_linear_modules"] > 0):
        raise RuntimeError("Observed module precision does not match requested uniform recipe")
    write_json(args.output / "run.json", meta)
    records = []

    def energy_counter():
        try:
            return nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        except Exception:
            return None

    class StopAtDeadline(StoppingCriteria):
        def __init__(self, deadline):
            self.deadline = deadline

        def __call__(self, input_ids, scores, **kwargs):
            return (
                time.time() >= self.deadline
                or bool(monitor.foreign_pids)
                or monitor.max_own_bytes > cap_bytes
            )

    class TokenClock:
        def __init__(self):
            self.prompt = True
            self.times = []

        def put(self, value):
            if self.prompt:
                self.prompt = False
            else:
                self.times.append(time.perf_counter())

        def end(self):
            pass

    def stop_signal(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_signal)
    try:
        # One fixed unscored warm-up, excluded from all per-task energy intervals.
        warm = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Reply with OK."}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **chat_kwargs,
        ).to(device)
        warm = causal_inputs(warm)
        with torch.inference_mode():
            model.generate(
                **warm,
                max_new_tokens=8,
                do_sample=False,
                stopping_criteria=[StopAtDeadline(end.timestamp())],
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        for task in tasks:
            if (
                time.time() >= end.timestamp() - 5
                or monitor.foreign_pids
                or monitor.max_own_bytes > cap_bytes
            ):
                break
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": task["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                **chat_kwargs,
            ).to(device)
            inputs = causal_inputs(inputs)
            torch.cuda.synchronize()
            clock = TokenClock()
            before = energy_counter()
            started = time.perf_counter()
            deadline = min(end.timestamp() - 3, time.time() + args.task_timeout_seconds)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    streamer=clock,
                    stopping_criteria=[StopAtDeadline(deadline)],
                    pad_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            finished = time.perf_counter()
            after = energy_counter()
            monitor.sample()
            tokens = output[0, inputs["input_ids"].shape[-1] :]
            response = tokenizer.decode(tokens, skip_special_tokens=True)
            success, scoring, reason = score(task, response, fixtures)
            elapsed = finished - started
            energy_before, energy_after = before, after
            energy_elapsed, energy_requests = elapsed, 1
            output_stable = True
            repeat_token_counts, repeat_matches = [], []
            if args.energy_window_seconds > 0:
                # Separate from the primary accuracy/latency request. Every repeat
                # starts with a fresh KV cache and identical host-sync instrumentation.
                energy_before = energy_counter()
                block_started = time.perf_counter()
                energy_requests = 0
                first_token_ids = tokens.tolist()
                while energy_requests < 32 and time.time() < deadline:
                    if monitor.foreign_pids or monitor.max_own_bytes > cap_bytes:
                        break
                    with torch.inference_mode():
                        repeat_output = model.generate(
                            **inputs,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            streamer=TokenClock(),
                            stopping_criteria=[StopAtDeadline(deadline)],
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    torch.cuda.synchronize()
                    repeated_ids = repeat_output[0, inputs["input_ids"].shape[-1] :].tolist()
                    matches = repeated_ids == first_token_ids
                    repeat_token_counts.append(len(repeated_ids))
                    repeat_matches.append(matches)
                    output_stable = output_stable and matches
                    energy_requests += 1
                    if time.perf_counter() - block_started >= args.energy_window_seconds:
                        break
                energy_elapsed = time.perf_counter() - block_started
                energy_after = energy_counter()
            energy_total_j = (
                (energy_after - energy_before) / 1000
                if energy_before is not None
                and energy_after is not None
                and energy_after >= energy_before
                else None
            )
            energy_j = (
                energy_total_j / energy_requests
                if energy_total_j is not None and energy_requests
                else None
            )
            valid_energy = bool(
                energy_j is not None
                and energy_j > 0
                and energy_elapsed >= 0.2
                and output_stable
                and not monitor.foreign_pids
                and not monitor.errors
            )
            invalid_reason = None
            if not valid_energy:
                invalid_reason = (
                    "counter_unavailable"
                    if energy_before is None or energy_after is None
                    else "counter_reset"
                    if energy_after < energy_before
                    else "unresolved_counter_delta"
                    if energy_j is None or energy_j <= 0
                    else "window_below_0.2_seconds"
                    if energy_elapsed < 0.2
                    else "repeated_output_changed"
                    if not output_stable
                    else "other_gpu_process_observed"
                    if monitor.foreign_pids
                    else "sampler_error"
                )
            row = {
                "task_id": task["task_id"],
                "category": task["category"],
                "prompt_sha256": hashlib.sha256(task["prompt"].encode()).hexdigest(),
                "success": success,
                "scoring": scoring,
                "scoring_reason": reason,
                "response": response,
                "input_tokens": inputs["input_ids"].shape[-1],
                "output_tokens": len(tokens),
                "latency_ms": elapsed * 1000,
                "ttft_ms": (clock.times[0] - started) * 1000 if clock.times else None,
                "token_timestamps_relative_ms": [(value - started) * 1000 for value in clock.times],
                "output_limit_reached": len(tokens) >= args.max_new_tokens,
                "deadline_reached": time.time() >= deadline,
                "energy": {
                    "valid": valid_energy,
                    "joules": energy_j,
                    "counter_before_mj": before,
                    "counter_after_mj": after,
                    "measurement_mode": meta["energy_measurement_mode"],
                    "block_counter_before_mj": energy_before,
                    "block_counter_after_mj": energy_after,
                    "block_total_joules": energy_total_j,
                    "block_seconds": energy_elapsed,
                    "block_requests": energy_requests,
                    "repeated_output_identical": output_stable,
                    "repeat_output_token_counts": repeat_token_counts,
                    "repeat_matches_primary": repeat_matches,
                    "primary_request_counter_delta_j": (after - before) / 1000
                    if before is not None and after is not None and after >= before
                    else None,
                    "minimum_window_seconds": 0.2,
                    "source": "NVML cumulative GPU-device energy",
                    "idle_subtracted": False,
                    "invalid_reason": invalid_reason,
                },
                "peak_own_nvml_bytes_so_far": monitor.max_own_bytes,
                "foreign_pids": sorted(monitor.foreign_pids),
                "sampler_errors": monitor.errors[-5:],
                "finished_epoch": time.time(),
            }
            if row["deadline_reached"] or monitor.foreign_pids or monitor.max_own_bytes > cap_bytes:
                row["success"] = False
                row["scoring_reason"] = "deadline_or_resource_guard"
            records.append(row)
            with (args.output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            write_json(args.output / "summary.json", summarize(tasks, records))
            print(
                json.dumps(
                    {
                        "task": task["task_id"],
                        "success": row["success"],
                        "latency_ms": row["latency_ms"],
                        "gpu_j": energy_j,
                        "energy_valid": valid_energy,
                    }
                ),
                flush=True,
            )
    except (Exception, KeyboardInterrupt) as exc:
        failed_task = task if "task" in locals() else None
        error = {
            "type": type(exc).__name__,
            "message": str(exc)[:2000],
            "task_id": failed_task["task_id"] if failed_task else None,
            "epoch": time.time(),
        }
        write_json(args.output / "error.json", error)
        if failed_task and not any(row["task_id"] == failed_task["task_id"] for row in records):
            row = {
                "task_id": failed_task["task_id"],
                "category": failed_task["category"],
                "success": False,
                "scoring": "runtime_failure",
                "scoring_reason": type(exc).__name__,
                "response": "",
                "latency_ms": max(0, (time.perf_counter() - started) * 1000)
                if "started" in locals()
                else 0,
                "ttft_ms": None,
                "input_tokens": None,
                "output_tokens": 0,
                "energy": {"valid": False, "joules": None, "invalid_reason": "runtime_failure"},
            }
            records.append(row)
            with (args.output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        raise
    finally:
        monitor.stop()
        write_json(args.output / "summary.json", summarize(tasks, records))
        with (args.output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "task_id",
                    "category",
                    "success",
                    "latency_ms",
                    "ttft_ms",
                    "input_tokens",
                    "output_tokens",
                    "gpu_j",
                    "energy_valid",
                ],
            )
            writer.writeheader()
            for row in records:
                writer.writerow(
                    {key: row[key] for key in writer.fieldnames if key in row}
                    | {"gpu_j": row["energy"]["joules"], "energy_valid": row["energy"]["valid"]}
                )
        del model
        torch.cuda.empty_cache()
        nvml.nvmlShutdown()
    return 0 if len(records) == len(tasks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
