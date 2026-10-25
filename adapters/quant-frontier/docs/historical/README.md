# Quant Frontier

A fresh benchmark adapter for the five models in `proposal-1.pdf`, with an additional Gemma PTQ/QAT comparison. The initial executable backend is NVIDIA CUDA through Transformers, with real NF4/LLM.int8 quantization and NVML cumulative energy. Native bf16 and the experimental fine-grained FP8 recipe are capability-gated. Apple MLX/IOReport and matched llama.cpp Q4_0 deployment are planned extensions, not implemented backends in this release.

## Completed GPU slot: 16 October 2026

All fourteen main bf16/NF4 configurations completed on an RTX PRO 5000 Blackwell. A separate quiet SmolLM3 bf16/NF4/dynamic-FP8 comparison adds three configurations. Final diagnostic coverage is seventeen Systems traces and ten Compute profiles. See [FINAL_REPORT.md](FINAL_REPORT.md) for results and limitations, and [LIVE_SESSION.md](LIVE_SESSION.md) for the execution record and cached server paths. The two experiment groups retain their own source versions and execution modes.

Verified raw results are under `results/remote/slot-20261016-1800/metrics.zip`; `metrics-with-reports.zip` includes the final tables and plots. All seven models and the working cu128 runtime remain cached on the server for a future allocated session. Today's dated launcher must not be reused for another allocation.

## Layout

Reusable implementation lives in `src/quant_frontier/`, tests in `tests/`, experiment definitions in `configs/`, and measurements in `results/`. Downloaded, relocatable model snapshots and fixed evaluation data live in `artifacts/`. `dist/` holds the source deployment archive, offline wheels, and portable Python. These generated directories are ignored. `edge-agent-energy-bench/` is the previous implementation and is not imported by this package. The pre-existing `AGENTS.md` has been preserved.

## Prepare locally with internet access

Run from this directory on Linux x86_64. The script installs a workspace-local Python 3.12 environment, pins model revisions on the first download, records SHA-256 hashes, stages WikiText-2 and ARC-Easy, and builds the code archive. It resumes downloads using the frozen revisions on later invocations.

For the complete local preparation queue, run `bash scripts/finish_preparation.sh`. It prioritizes the Gemma pair and Qwen before the remaining models, prepares the offline wheel options, and records progress in `dist/preparation-phases.tsv`. `PREPARATION_STATUS.md` lists the handoff commands.

```bash
bash scripts/prepare_local.sh --models proposal
```

The public proposal models do not require a token. To add the Gemma original and QAT checkpoints, accept the repositories' Gemma terms on Hugging Face and configure a read token in the environment or Hugging Face's token store. Do not put it in source files or shell commands saved in this repository.

```bash
.venv/bin/python -m quant_frontier stage --models qat
.venv/bin/python -m quant_frontier verify
```

Select `--models qwen3-4b` for only the first GPU experiment, `pilot` for Qwen plus the Gemma pair, or `all` for the entire registry. Model files remain high precision on disk; the NVIDIA backend prepares packed NF4 during model load. Load/quantization time is recorded separately and excluded from steady inference energy.

Prepare the CUDA wheel options while the exact RTX 5000 generation/driver is unknown. This downloads dependencies but does not require a local GPU. Source dependency pins are frozen; transitive wheel versions and hashes are captured in each wheelhouse manifest.

```bash
bash scripts/prepare_wheels.sh cu126
bash scripts/prepare_wheels.sh cu118
bash scripts/prepare_wheels.sh cu128
```

The primary option is Torch 2.8/CUDA 12.6. Torch 2.7.1/CUDA 11.8 is the legacy-driver option; Torch 2.8/CUDA 12.8 covers supported Blackwell hardware. Select the compatible one after inspecting the server. The portable Python runtime and wheelhouse target Linux x86_64 and Python 3.12, with glibc at least 2.28; another server platform requires a matching preparation environment.

## Deploy during the allocation

The confirmed allocation is **16 October 2026, 18:00–20:00 IST**. Use the streaming coordinator to start Gemma original as soon as its upload/runtime are ready, followed by Gemma QAT and proposal models by checkpoint size. A matching existing server runtime skips wheelhouse transfer; otherwise installation overlaps the first model copy. Later copies overlap GPU work. Default limits are 15 minutes/model and 7 minutes/configuration, with GPU execution ending at 19:50. The coordinator polls the server clock, skips transfers/models that cannot fit, and automatically ZIPs/returns verified metrics before 20:00.

```bash
.venv/bin/python scripts/execute_slot.py --slot-date 2026-10-16 \
  --max-vram-gib <actual-allowed-GiB> --device-index <assigned-index>
```

Add `--dry-run` for an offline preview. `SLOT_RUNBOOK.md` contains the exact schedule, authentication fallback, metric formats, and recovery steps. Local output is `results/remote/slot-20261016-1800/metrics.zip` plus an extracted directory and locally generated plots. Raw JSONL and checkpoints preserve incomplete work; CSV/JSON reports contain complete comparable configurations. Transfer intervals and per-repeat timestamps are recorded, and this mode is grouped separately from runs with static artifacts.

The remaining commands in this section are manual alternatives. The streaming coordinator performs deployment and export itself; do not launch a second runner while it is active.

Follow `SLOT_RUNBOOK.md` for the timed launch and `SERVER_HANDOFF.md` for starting a fresh Codex on the server. The source archive includes these documents, the original proposal and `AGENTS.md`, and a verification report. Run `python3 scripts/deploy.py --models pilot --wheel-flavor cu126 --dry-run` to inspect the selected transfer without connecting.

The configured target is `team05@10.4.25.63`, SSH port 22. Configure the user's key in the SSH agent. The deploy script uses batch authentication, checks artifacts before copying, and never sends the Hugging Face token, SSH keys, or the local environment.

```bash
ssh team05@10.4.25.63 nvidia-smi
python3 scripts/deploy.py --models qwen3-4b --wheel-flavor cu126
```

For Gemma, deploy `--models pilot` after its artifacts are ready. For an older driver, deploy `--wheel-flavor cu118`. `--code-only` copies just the source archive. SCP is used because rsync is not required on either machine. A failed SCP can be repeated; model downloads themselves are resumable locally.

On the server, use the lab's assigned GPU and **permitted** VRAM allowance. Free physical VRAM is not a substitute for that allowance. The example below assumes the lab has granted 12 GiB on physical GPU 0; replace both values with the actual allocation.

```bash
cd quant-frontier
WHEEL_FLAVOR=cu126 SLOT_SECONDS=5400 bash scripts/remote/run.sh \
  --max-vram-gib 12 --device-index 0 --models qwen3-4b --max-pairs 1
```

Set `SLOT_SECONDS` to the actual remaining allocation time after copying files; 5400 above is only an example of 90 minutes remaining. Alternatively provide `ALLOCATION_END_UTC` with the actual timezone-aware allocation end. The launch script bounds installation and benchmarking together, installs from the copied wheels without internet, measures on the server, and leaves an export margin. It starts jobs in separate processes so OOM/timeout failures do not poison the next model. Use a lab scheduler if required; `tmux` is an optional way to retain the worker when SSH disconnects, not a way to extend the allocation.

```bash
scp -r team05@10.4.25.63:quant-frontier/results ./results-remote
```

An SSH dashboard tunnel is optional. Remote inference and timing do not traverse the tunnel. If other GPU compute processes are present, the worker refuses attribution rather than charging their energy to the benchmark.

## Direct commands

```bash
PYTHONPATH=src python3 -m quant_frontier detect
PYTHONPATH=src python3 -m quant_frontier status
PYTHONPATH=src python3 -m quant_frontier bundle
.venv/bin/python -m quant_frontier run --config configs/pilot.json \
  --max-vram-gib 12 --device-index 0 --budget-seconds 5400 \
  --models qwen3-4b --run-dir results/rtx5000-qwen3-4b-pilot
.venv/bin/python -m quant_frontier analyze results/rtx5000-qwen3-4b-pilot --plots
```

The VRAM flag is required. Admission estimates include weights, cache, evaluation logits, and workspace headroom; the Torch allocator is limited and sampled process memory is checked. A strict allocation bound cannot be guaranteed for external CUDA allocations without platform isolation. Oversized jobs are recorded as unsupported. No CPU offload or hidden context reduction is permitted. `CUDA_VISIBLE_DEVICES` set by a scheduler is respected.

`configs/pilot.json` uses batch 1, context 512, 64 output tokens, three repeats, 32k WikiText-2 tokens, and 128 fixed ARC items. `configs/full.json` expands to the proposal's batch/context grid and full accuracy sets. The pilot chooses native bf16 when supported; an explicit FP16 pilot reference is used otherwise. Such a result does not answer the proposal's bf16 comparison. Unsupported dynamic FP8 kernels are recorded without substitution.

Accuracy evaluation currently uses batch 1, recorded independently of the performance batch. Batch 4/16 measurements are exported but excluded from quality-constrained recommendations/frontiers until matching-batch evaluation is implemented or numerical invariance is established. This is especially relevant to activation quantization. The first-slot pilot uses batch 1 for both.

## Metrics and scientific controls

- Energy is GPU-device counter energy in joules; it is not whole-system energy. Raw and idle-subtracted values are retained. Missing/reset/unresolved counters never become zero-joule successes. External-meter validation is still required before claiming calibrated absolute energy.
- Prefill energy is amplified by repeating fresh-cache prefills within a counter window. Decode energy counts only tokens after the first token emitted by prefill. Total request energy counts the entire generated response. Counter resolution can still limit short decode windows; raw windows and validity flags are retained.
- TTFT and token-ready latency use the remote host's monotonic clock. CPU-visible token synchronization is part of the recorded instrumentation mode. Output length is forced for the performance workload; accuracy uses teacher-forced likelihood rather than these artificial continuations.
- WikiText-2 uses strided windows and token-weighted NLL with each predictable target counted once. ARC uses fixed item IDs and separately encoded space-prefixed answer choices, reporting both raw and length-normalized likelihood accuracy. This exact ARC protocol is recorded; do not equate it with other published prompt settings.
- Original and QAT checkpoints share the original tokenizer. QAT's common ΔPPL is relative to the original model's high-precision reference; an additional within-lineage ΔPPL exposes quantization loss separately from training effects. The supplied QAT pilot applies NF4 to Q4_0-trained weights and is a format-transfer study, not the vendor Q4_0 result. Public QAT releases do not prove identical continuation training examples or compute.
- Frontiers minimize quality loss, decode J/token, and request latency within the same model family, hardware, runtime, tokenizer/data protocol, and workload. Missing baselines, missing energy, and contaminated runs do not produce a frontier entry. Paired ARC uncertainty and repeat-level energy intervals are exported. Pilot repeats are not sufficient for definitive rankings.

Each result records device/driver/runtime identity, checkpoint and tokenizer hashes, recipe and compute dtype, batch/context, energy source, resident weight bytes/effective precision, peak allocator/process memory, and KV or recurrent state bytes. Immutable hashes prevent resuming with changed code, inputs, runtime, or configurations. Unsupported/missing/failed jobs remain in the raw output. A resumed run uses its existing immutable identity; stage additional models into a new run directory.

Outputs include `results.jsonl`, `run.json`, job logs and specifications, `points.json`, `points.csv`, `recommendations.json`, `summary.md`, and optional PNG plots. Model families with different tokenizers must not be ranked by absolute PPL or ΔPPL.

## Analyze the completed slot with pandas

Run `.venv/bin/python scripts/analyze_slot_results.py` to load the seventeen canonical configurations and detailed measurements into DataFrames. Analysis dependencies are pinned in `requirements/analysis.txt`. The script checks aggregates against raw records and keeps the streaming and quiet FP8 experiments separate.

Outputs are in `results/analysis/slot-20261016-1800/`: `figures/` contains nine PNG/SVG plot pairs, `dataframes/` contains reusable CSV tables, and `INSIGHTS.md` explains the findings and limitations. Original measurement archives remain unchanged.

The academic report is `reports/quantization-energy-study/report.pdf`, with editable LaTeX, bibliography, data-driven tables, and publication figures alongside it. Rebuild with `.venv/bin/python scripts/build_academic_report.py`; see the report directory's README for LaTeX dependencies and a standalone source build.

## 18 October follow-up results

The 22:00–midnight IST booking produced **96 completed acquisitions / 960 performance requests**: 42 primary, 24 with physically matched accuracy batches, 16 counterbalanced BF16/NF4 reloads, and 14 longer-context acquisitions. Six optional longer-context candidates were not started. Primary exploratory B4/B16 rows retain B1 quality evaluation and are excluded from quality frontiers; the separate matched-batch campaign has fresh, source-matched BF16 baselines.

The preferred energy metric for this follow-up is **GPU joules per output token over the whole backend generation request**, including prefill and decode. It excludes outer host/service work and is not whole-system energy. Short phase boundaries are sensitive to the observed approximately 100 ms NVML counter update cadence; preserve decode-only estimates as exploratory. Twenty-four longer validation blocks assess consistency, without providing external calibration. See `results/analysis/slot-20261018-2200/energy-window-audit/` and the final supplement's measurement note.

Reproduce the final DataFrames, PNG/SVG plots, and academic supplement after collecting the final verified archive:

```bash
.venv/bin/python scripts/analyze_next_session.py \
  --session results/remote/slot-20261018-2200/unpacked \
  --output results/analysis/slot-20261018-2200
.venv/bin/python scripts/build_session_supplement.py \
  --analysis results/analysis/slot-20261018-2200 \
  --output reports/quantization-energy-study/session-20261018 \
  --status final \
  --energy-audit results/analysis/slot-20261018-2200/energy-window-audit/whole-request-audit.json
```

Raw measurements and native profiler reports are retained in the weights-free metrics ZIP. Source/protocol cohorts and independent acquisitions remain separate. See `SESSION_20261018.md` for execution and collection records. The earlier October 16 PDF and source archive remain historical artifacts; use the follow-up supplement for the phase-energy correction.

## Verification

Core tests require pytest and no downloads. The real-model tests create tiny random Llama and Gemma models locally and exercise actual likelihood and cached decoding; they skip if Torch/Transformers are absent. They run with the prepared runtime. These are implementation smoke tests, not measured research results.

```bash
python3 -m pytest -q
.venv/bin/ruff format src tests scripts/*.py
.venv/bin/ruff check src tests scripts/*.py
python3 -m compileall -q src scripts tests
bash -n scripts/*.sh scripts/remote/*.sh
```

GPU kernel execution, NVML support/resolution, and actual memory/latency must be validated on the assigned hardware. Downloads and the hardware smoke test are prerequisites for declaring deployment ready.
