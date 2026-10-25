"""Replay one benchmark workload for profiling; never emit benchmark energy/timing."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from quant_frontier.backend import HFBackend
from quant_frontier.common import Deadline, read_json, write_json
from quant_frontier.energy import make_probe
from quant_frontier.evaluation import corpus_tokens, prompt_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--phase", choices=["all", "decode"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    debug = os.environ.get("QF_PROFILE_DEBUG") == "1"
    if debug:
        import atexit
        import faulthandler

        faulthandler.enable()
        faulthandler.dump_traceback_later(15, repeat=True)
        atexit.register(faulthandler.cancel_dump_traceback_later)

    def stage(name):
        if debug:
            print(f"PROFILE_STAGE epoch={time.time():.6f} {name}", file=sys.stderr, flush=True)

    stage("read_spec")
    spec = read_json(args.spec)
    artifact, workload = spec["artifact"], spec["workload"]
    root = Path(spec["artifacts_root"])
    probe = make_probe(spec["gpu_uuid"])
    other = probe.other_pids()
    if other is None or other:
        raise RuntimeError(f"Profiling requires an idle assigned GPU: {other}")
    stage("backend_init_begin")
    backend = HFBackend(spec["device_index"], spec["max_vram_gib"])
    stage("backend_init_end")
    recipe = backend.resolve_recipe(spec["recipe"])
    backend.estimate_memory(
        artifact, read_json(root / artifact["model_path"] / "config.json"), workload, recipe
    )
    stage("model_load_begin")
    backend.load(str(root / artifact["model_path"]), str(root / artifact["tokenizer_path"]), recipe)
    stage("model_load_end; encode_begin")
    torch = backend.torch
    tokens = corpus_tokens(
        backend,
        (root / "data/wikitext2-test.txt").read_text(),
        spec["config"]["quality"]["max_tokens"],
    )
    rows = prompt_rows(tokens, workload["batch_size"], workload["context_length"], 0)
    stage("encode_end")
    for index in range(spec["config"]["warmup_requests"]):
        stage(f"warmup_{index}_begin")
        backend.generate(rows, workload["new_tokens"], probe, None, Deadline(120))
        stage(f"warmup_{index}_end")
    inputs = backend.input_tensor(rows)
    with torch.inference_mode():
        if args.phase == "decode":
            stage("prefill_begin")
            token, cache = backend.prefill(inputs)
            token.cpu()
            stage("prefill_end")
        backend.synchronize()
        stage("profiler_start_begin")
        torch.cuda.cudart().cudaProfilerStart()
        stage("profiler_start_end")
        if args.phase == "all":
            torch.cuda.nvtx.range_push("prefill")
            token, cache = backend.prefill(inputs)
            token.cpu()
            backend.synchronize()
            torch.cuda.nvtx.range_pop()
        steps = workload["new_tokens"] - 1 if args.phase == "all" else 1
        stage("decode_begin")
        torch.cuda.nvtx.range_push("decode")
        for step in range(steps):
            outputs = backend._forward(
                token, cache, workload["context_length"] + step, generation=True
            )
            cache = outputs.past_key_values
            token = outputs.logits[:, -1, :].argmax(-1, keepdim=True)
            token.cpu()
        backend.synchronize()
        torch.cuda.nvtx.range_pop()
        stage("decode_end; profiler_stop_begin")
        torch.cuda.cudart().cudaProfilerStop()
        stage("profiler_stop_end")
    write_json(
        args.output,
        {
            "task_id": spec["task_id"],
            "purpose": "diagnostic_profile_only",
            "phase": args.phase,
            "recipe": recipe,
            "workload": workload,
            "decode_steps_profiled": steps,
            "decode_tokens_profiled": steps * workload["batch_size"],
            "decode_start_context": workload["context_length"],
            "weights_sha256": artifact["weights_sha256"],
            "device": backend.identity,
            "energy_and_latency_excluded_from_frontier": True,
        },
    )
    backend.close()
    probe.close()
    stage("workload_complete")


if __name__ == "__main__":
    main()
