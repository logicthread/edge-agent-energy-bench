# Phase 1 CUDA collection

`scripts/run_phase1_rtx.py` runs the committed Phase 1 tasks through the shared
drivers and official BFCL/tau2 workers. It uses the pinned GGUF checkpoints and
chat templates from `configs/phase1-variants.json` with llama.cpp b11146 on CUDA.
This path supports one model and one request at a time; layer-wise mixed
quantization is outside this campaign.

## Prepare before the allocation

1. Run `python3 scripts/adapter.py detect` and check the assigned GPU and VRAM
   allowance. Keep CPU grading environments separate from the CUDA runtime.
2. Stage checkpoints locally with their `STAGED.json` receipts. Copy one complete
   checkpoint at a time and verify every size and SHA-256 before promoting its
   directory into the server's model root. Do not load partially copied files.
3. Prepare a Linux x86-64 CUDA llama.cpp b11146 runtime and its required CUDA
   libraries. The macOS release cannot run on the server. Verify the official
   archive digest, `llama-server --version`, and `--list-devices` before loading.
4. Prepare `.venv-bfcl` and `.venv-tau2` using the versions in `configs/env/`.
   Transfer compatible Linux/Python wheels for offline installation; preserve
   `pip freeze` after installation. A frozen task file supplies the workload;
   grading packages supply the local checkers and simulators.
5. Set `TAU2_DATA_DIR` to the pinned tau2 v1.0.1 data directory and
   `LITELLM_LOCAL_MODEL_COST_MAP=True`. Run the official gold replay scripts in
   `benchmarks/phase1/` and create `runtime/tau2-ready` only after admission passes.
   These gold replay results validate the grading setup, not model accuracy.

## Run in the server checkout

Use a fresh output directory and an explicit timestamp with timezone:

```bash
python scripts/run_phase1_rtx.py \
  --configs m4-gguf-minicpm5-q4_k_m,m4-gguf-lfm25-q4_0 \
  --models-dir /data/team/models \
  --llama-dir /data/team/runtime/llama-b11146 \
  --out results/phase1-rtx/session-01 \
  --absolute-end 2026-10-27T19:50:00+05:30 \
  --max-vram-gib 12 --subset subset_150 --mode on
```

Set `LD_LIBRARY_PATH` for the selected CUDA runtime and set both
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The `m4-` source IDs identify
shared checkpoints; output names use `rtx-` and explicitly record the CUDA
backend. This run uses a 16K context, f16 KV, full GPU offload, a single slot,
greedy decoding, and a 30-second warmup. Cache resets separate tasks; caching
within a task follows the shared driver protocol. LFM has no thinking toggle.

Install an independent, campaign-owned process-group cutoff. Reserve at least
ten minutes before the booking ends to archive and return results. Copy later
models while the first runs; record transfer intervals in `transfers.jsonl`
because transfers can affect observed conditions. Do not launch another GPU
benchmark concurrently. The collector stops its server on foreign GPU compute
or a device-memory cap breach.

## Read the measurements

- `attempts.jsonl`: task outcomes, timestamps, token timing, tool calls, energy
  validity, transfer overlap, and source/category labels.
- `transcripts.jsonl`: full model responses and local tool trajectories.
- `nvml-samples.jsonl`: GPU-process and device memory, clocks, temperature and
  power at approximately 250 ms intervals, starting after server load. Attempt memory values are the
  **running configuration peak**, not independent per-task peaks.
- `metrics.csv` and `summary.json`: compact, continuously updated views.
- `run.json`, `session.json`, and `collector-source.py`: checkpoint, arguments,
  device, driver, source/template hashes, guards and the measured implementation.

GPU energy is the NVML cumulative-counter difference over the whole task,
including GPU idle during local CPU tool work. Model load, warmup and CPU energy
are excluded. Missing, nonpositive, contaminated or sub-200 ms counter windows
are invalid and retain no numeric energy value. Always report energy coverage;
the summary withholds total joules per success when coverage is incomplete.

`scripts/analyze_phase1_rtx.py` also derives a separate, longer energy window
from the first scheduled task's before-counter to the last task's after-counter.
This sequence boundary includes inter-task recording and cache-reset gaps. It
requires all scheduled IDs exactly once, monotonic counters, ordered windows,
and clean GPU guards. It supports sequence joules per task/success without
imputing invalid individual-task readings. Keep both energy boundaries labelled.

`complete=false` means the full scheduled denominator has not been attempted.
Context overflow is an accuracy failure. Allocation interruptions and runtime
errors leave partial configurations; do not rank these as completed points.
Preserve category-level scores and the fixed task IDs when comparing models.
M4 system energy and CUDA GPU-device energy have different boundaries; follow
`COMPARABILITY.md` before combining plots.

Archive every completed configuration and the final partial data. Verify ZIP
integrity and match the remote/local SHA-256 before declaring the return complete.
Keep model files, wheelhouses and credentials out of Git.

## CPU checks

```bash
python -m unittest discover -s tests -p test_phase1_rtx.py -v
python -m unittest discover -s tests -p test_phase1_rtx_reporting.py -v
ruff check scripts/run_phase1_rtx.py tests/test_phase1_rtx.py
ruff format --check scripts/run_phase1_rtx.py tests/test_phase1_rtx.py
```

These checks cover counter units/validity, incomplete-energy accounting, transfer
intervals and the frozen 150-task composition. They do not establish GPU support.

After verified archives arrive locally, generate the DataFrame tables, findings
and PNG/SVG plots with:

```bash
python scripts/analyze_phase1_rtx.py results/phase1-rtx-20261027
```

This requires pandas and matplotlib locally. The analyzer verifies input archive
receipts, avoids counting a configuration export twice when the final archive
also contains it, and excludes incomplete acquisitions from the frontier. The
frontier maximizes task accuracy and minimizes sequence energy per task, mean
task latency and peak GPU-process memory. Independent repeated acquisitions and
controlled thermal/transfer conditions are still needed for stronger claims.

## Optional telecom diagnostic

The official strict evaluator assigns zero reward to an `agent_error` termination,
including a final prose answer without the required `done` call. Distinguish that
protocol outcome from the environment goal. In the pinned tau2 Python environment:

```bash
python scripts/diagnose_phase1_telecom.py results/phase1-rtx-20261027 \
  --tau2-source /path/to/tau2-v1.0.1
```

This replays recorded calls using the unchanged shared worker and the official
`EnvironmentEvaluator`, checking that replayed strict outcomes match the measured
outcomes. The ENV-only diagnostic bypasses the termination gate and excludes
ACTION/COMMUNICATE requirements. It does not alter primary accuracy. Save replay
errors, source hashes and gold-admission evidence; CPU diagnostic work is outside
the measured GPU windows. Rerun the analyzer to include the separate comparison
plot and diagnostic table.
