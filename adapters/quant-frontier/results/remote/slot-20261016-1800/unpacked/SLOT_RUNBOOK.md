# GPU allocation runbook

## Confirmed allocation

**16 October 2026, 18:00–20:00 Asia/Kolkata (IST).** This is 12:30–14:30 UTC. The launcher polls the server's Unix clock after login, so clock comparisons are independent of the server's display timezone.

A pre-slot clock probe reached the booking gate, which reported team03 booked until 18:00 and denied team05 login. Start remote preparation at 18:00. Use SSH keys or an authenticated SSH control socket; credentials stay outside source, logs, and exports.

## Streaming execution

The local coordinator is `scripts/execute_slot.py`. It first checks for a server Python environment matching the pinned runtime; when available, it skips the large wheelhouse transfer. Otherwise it sends one prepared wheelhouse and overlaps offline installation with the first model transfer. Code, fixed data, and portable Python are sent first. **The GPU consumer starts the first completed model as soon as the runtime is ready, while subsequent models continue copying.** There is no barrier waiting for all checkpoints. `--remote-python /path/to/python` selects an existing interpreter to check instead of `python3`.

Transfer/benchmark order: Gemma 3 1B original (2.00 GB), Gemma QAT (2.00 GB), then SmolLM3-3B, Falcon3-3B, Granite-4-micro, Phi-4-mini, and Qwen3-4B, ordered by checkpoint size. The QAT checkpoint uses the original tokenizer already copied.

Each upload goes into a session's `artifacts/.../incoming/` directory. An atomic rename and immutable ready manifest publish a completed upload. The receiver verifies hashes before loading it. Partial uploads cannot become jobs. Each model has a separate immutable run manifest; new arrivals do not invalidate active runs.

## Nsight diagnostics

Completed configurations receive separate Nsight Systems CUDA/NVTX traces and Nsight Compute range profiles, within at most 180 seconds of the existing model budget. Systems exports kernel, GPU transfer, and phase summaries. Compute profiles one decode step at context 512 and exports DRAM read/write bytes, bytes per generated token, and profiled range bandwidth. Blackwell uses `dram__bytes_op_read.sum` / `dram__bytes_op_write.sum`; counter names are hardware dependent. CSV and native `.nsys-rep` / `.ncu-rep` reports are included in the returned ZIP. Missing tools, timeouts, and unavailable counters stay explicit.

Profiling uses the benchmark's immutable job specification, weights, tokenizer, prompt, recipe, and VRAM cap. Nsight timings and energy never enter the main frontier: replay/instrumentation changes execution. A one-step traffic profile is a diagnostic for RQ4, not proof of traffic across the entire 63-step decode.

## Timing and admission

| Time | Action |
|---|---|
| 18:00 onward | Login, poll server clock, inspect GPU/driver, transfer runtime/code/data. |
| First model/runtime ready | Start reference/NF4 jobs; warmup and hardware checks are part of the first real job. |
| Until 19:50 | One GPU consumer processes completed uploads while later models copy. |
| 19:50 | GPU hard deadline; recover partial checkpoints and build summaries. |
| By 19:58 target | ZIP metrics, copy back, verify checksums, generate plots locally. |
| 20:00 | Allocation ends. |

Defaults are **900 seconds per model** and **420 seconds per configuration**. A model includes its reference and NF4 cases under the same fixed protocol. Admit a new model only when its complete configured budget plus a 30-second guard fits before 19:50. Transfer admission also reserves execution/publication time and uses observed transfer speed to skip copies unlikely to be useful. Late arrivals are recorded as skipped. Timeouts, OOMs, and unsupported recipes remain explicit; incomplete configurations do not enter the frontier.

The workload remains batch 1, context 512, 64 output tokens, three repeats, 32,768 WikiText tokens, and 128 fixed ARC items. Quality workload is never silently reduced to fit more models. A shorter explicit model budget can be selected after observing real runtime.

## Launch locally

At or after 18:00, replace the example memory/index with the lab's actual assignment:

```bash
.venv/bin/python scripts/execute_slot.py \
  --slot-date 2026-10-16 --max-vram-gib 12 --device-index 0
```

The example values are not discovered allowances. Free VRAM is not the permitted cap. The coordinator selects a prepared runtime using `nvidia-smi`; override with `--wheel-flavor cu126`, `cu118`, or `cu128` after checking hardware/driver support. Real CUDA forwards validate that choice. The launcher refuses real execution outside the dated allocation.

Preview anytime without network access:

```bash
.venv/bin/python scripts/execute_slot.py \
  --slot-date 2026-10-16 --max-vram-gib 12 --device-index 0 --dry-run
```

The remote controller log streams to the local terminal while models copy. Keep the local coordinator alive for automatic return. The server independently retains its GPU deadline if SSH disconnects.

If necessary, establish an interactive authenticated SSH master at 18:00, then rerun the coordinator:

```bash
mkdir -p .cache
ssh -M -S "$PWD/.cache/ssh-slot-20261016-1800.sock" \
  -o ControlPersist=600 -fN team05@10.4.25.63
```

Enter passwords only at SSH's terminal prompt. The coordinator reuses this socket. Passwords do not belong in command arguments or repository files.

## Metrics and automatic return

| File | Purpose |
|---|---|
| `results.jsonl` | Durable raw completed/failed/recovered job records. |
| `runs/<model>/run.json`, `jobs/*.json` | Frozen device/software/configuration identities and worker specs. |
| `jobs/*.checkpoint.json`, `*.ppl.json` | Performance repeats and completed PPL checkpoints. |
| `points.csv`, `points.json` | Derived metrics and Pareto membership. |
| `recommendations.json`, `summary.md` | Quality-budget recommendations and readable report. |
| `slot.json`, `device.json`, logs, receipts | Allocation, hardware, timestamps, transfers, failures. |

After stopping the consumer, the coordinator recovers interrupted appends/checkpoints, consolidates all model runs, and creates `metrics.zip` with an internal per-file SHA-256 manifest and an external ZIP checksum. It copies both back to:

```text
results/remote/slot-20261016-1800/metrics.zip
results/remote/slot-20261016-1800/metrics.zip.json
results/remote/slot-20261016-1800/unpacked/
```

The downloaded ZIP is verified before extraction. Plots are computed locally. Weights, environments, and credentials are excluded. Partial measurements remain labelled incomplete. Gemma original/QAT results are consolidated together for common-baseline and within-lineage comparisons, even though their jobs ran separately.

## Recovery and server Codex

`SERVER_HANDOFF.md` carries research decisions and the current policy. Server Codex should monitor the existing controller and update `SERVER_SESSION.md`; it must not launch a second GPU runner or edit code during a run.

After a connection failure, reconnect before 20:00, confirm the consumer has stopped, then export manually and SCP the ZIP/checksum back:

```bash
cd ~/quant-frontier
PYTHONPATH=src python-runtime/bin/python3.12 -m quant_frontier export \
  results/slot-20261016-1800 --recover \
  --output results/slot-20261016-1800/metrics.zip
```

Do not recover live worker files. The GPU controller still stops at 19:50 independently of local SSH. Overlapping transfers and per-repeat server timestamps are recorded; this measurement mode is kept separate from runs with static artifacts so host-latency effects can be inspected.
