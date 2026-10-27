# Phase 1 on the RTX box (D-088)

This box runs the same Phase 1 benchmark as the two M4 Airs:
- the same 150-task subset `subset_150` (100 BFCL single-turn + 30 BFCL multi-turn + 20 tau2 telecom);
- the same GGUF weights (pinned revision, sha256), chat templates, official checkers and runner;
- the same protocol (D-085/D-086): thinking on, one pass, 16K context, greedy, prefix cache on, heat-soaked first.

Only the platform layer differs:

| | M4 Air | RTX (this box) |
|---|---|---|
| runtime | llama.cpp b11146 Metal (prebuilt) | llama.cpp b11146 CUDA (built from the same tag) |
| energy | `calib run`: SMC PSTR (SoC + DRAM), lag-corrected | `harness/phase1/nvprobe.py`: NVML board energy counter, ~0.1 s samples |
| boundary | SoC + DRAM | **GPU board only**, plus CPU package (RAPL) if readable |
| idle floor | trace idle phase (8 s) | trace idle phase (20 s) |
| peak memory | lifetime-max `phys_footprint` (unified) | GPU memory of llama-server + host VmHWM |
| thermal | `calib therm` (SoC temps) | NVML temperature, SM clock, throttle reasons |

Energy is therefore **not** directly comparable across devices. Accuracy, tokens, latency and memory are, with labels.

Results go to `results/2026-10-27_phase1_rtx/` (the default on Linux) on branch `phase1/rtx`.

## 0. Requirements
- Linux x86_64. Windows: WSL2 should work but is untested.
- NVIDIA driver with NVML; the card is Volta or newer (needed for the energy counter).
- CUDA toolkit (`nvcc`), `cmake`, `gcc`/`g++`, `git`, `curl`, `python3`, `uv`.
- About 55 GB free disk.
- Pick one GPU. If there is more than one: `export CUDA_VISIBLE_DEVICES=<i> PHASE1_GPU=<i>`, with the same index (NVML numbering) in both.
- Turn off suspend/screen lock; the runner does not keep a Linux desktop awake.
- Close other GPU jobs: no other process on the GPU during measured runs.
- Optional, for CPU energy: make RAPL readable, e.g. `sudo chmod o+r /sys/class/powercap/intel-rapl:*/energy_uj`. If you skip it, it is recorded as unavailable.

## 1. Get the code
```bash
git clone <repo-url> edge-agent-energy-bench && cd edge-agent-energy-bench
git checkout -b phase1/rtx origin/integration/m4-rtx-unified
```

## 2. Set up (network; mostly downloads + one CUDA build)
```bash
bash scripts/setup_phase1_rtx.sh
```
If the Python freeze check fails only because Linux wheels differ from the macOS freeze, re-run with `STRICT_FREEZE=0`. The diff is kept in `work/upstream/*.freeze.diff`; report it.

It must end with:
- `nvprobe selftest` showing `energy_counter_ok: true`;
- unit tests OK;
- BFCL gold replay 345/345 and tau2 gold replay 60/60;
- the queue: 10 runs `p1__rtx-gguf-<model>-<quant>__think-on`, each with 150 remaining.

## 3. Dev smoke (not measured; writes to `work/`)
```bash
PHASE1_TASK_IDS=p1-dst-001,p1-dst-017,p1-dmt-006,p1-dmt-013 python3 -m harness.phase1.runner run \
  --out work/phase1_dev_rtx --sets dev --modes on --passes 1 \
  --configs m4-gguf-minicpm5-q4_k_m,m4-gguf-lfm25-qad-q4_0,m4-gguf-granite42-q4_k_m,m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m
python3 -m harness.phase1.runner report --out work/phase1_dev_rtx   # use .venv/bin/python (matplotlib)
```

Check:
- every run ends `rc=0` with 4/4 tasks in `work/phase1_dev_rtx/runner.log`;
- `parse_source` in the attempt steps is `server` or `text:*`, with no `runtime_error` failures;
- `*_worker.log` files are empty of tracebacks;
- `report.md` shows J/task and peak GiB.

For reference, the M4 smoke (same 4 tasks) gave:

| config | passed |
|---|---|
| MiniCPM5 Q4_K_M | 2/4 |
| LFM2.5 QAD Q4_0 | 2/4 |
| Granite 4.2 Q4_K_M | 4/4 |
| MiniCPM5 Q8_0 | 3/4 |
| LFM2.5 Q8_0 | 2/4 |

Greedy decoding on another backend can still differ token by token, so matching outcomes is not required. Large systematic differences are worth a look.

## 4. Measured runs (no downloads, no other GPU work while running)
```bash
nohup sh -c 'python3 -m harness.phase1.runner soak && python3 -m harness.phase1.runner run --subset subset_150 --modes on --passes 1 \
  --configs m4-gguf-minicpm5-q4_k_m,m4-gguf-lfm25-qad-q4_0,m4-gguf-granite42-q4_k_m,m4-gguf-nemotron3-q4_k_m,m4-gguf-qwen3-8b-q4_k_m,m4-gguf-minicpm5-q8_0,m4-gguf-lfm25-q8_0,m4-gguf-granite42-q8_0,m4-gguf-nemotron3-q8_0,m4-gguf-qwen3-8b-q8_0' \
  > work/phase1_rtx.nohup.log 2>&1 &
```

- The soak runs LFM2.5 Q4_K_M decode until tok/s and GPU temperature are steady (15–60 min). It is the same workload as on the M4s.
- Pause: `touch work/phase1/PAUSE`. Resume: remove the file and run the same command (finished tasks are skipped).
- Status: `python3 -m harness.phase1.runner status --subset subset_150`.
- Report: `.venv/bin/python -m harness.phase1.runner report --subset subset_150` writes `report.md`, `runs.json` and `tasks.csv`.
- The runner commits locally after each run. Push between runs, never during one:
  ```bash
  git push -u origin phase1/rtx
  ```
