# Server Codex handoff

## Completed slot: current state

Read `LIVE_SESSION.md` and `FINAL_REPORT.md` first. The 16 October slot produced fourteen main measurements and a separate three-format SmolLM3 comparison. All seven model snapshots, evaluation data and the working cu128 runtime remain cached on the server. The completed main and supplemental measurements use separately archived source versions. Final ZIPs, plots and diagnostic coverage are recorded in the live session and verification report. A new allocation requires a fresh result directory and fresh deadline; do not rerun today's dated coordinator.

## Read first

Read `AGENTS.md`, this file, `SLOT_RUNBOOK.md`, `PREPARATION_STATUS.md`, `README.md`, and `ADAPTER_PLAN.md`. The original proposal is included as `proposal-1.pdf`. `VERIFICATION_REPORT.json` records local checks. `AGENTS.md` was written before implementation and must remain unchanged; README describes the current layout.

## Objective and decisions already made

Build a hardware-aware adapter that measures quantization quality, GPU energy, latency, and memory, then computes Pareto frontiers within comparable configurations. The user authorized local preparation and later SSH/SCP execution on `team05@10.4.25.63:22` once the GPU allocation is assigned. All remote copying, setup, and execution must fit the two-hour allocation; there is no authorized preparation time on the server before it starts. SSH keys are supplied by the user.

The proposal models are Qwen3-4B, Phi-4-mini, SmolLM3-3B, Falcon3-3B, and Granite-4-micro. The explicit Falcon choice is Instruct because the proposal does not specify Base/Instruct. The additional pair is:

- `gemma3-1b`: `google/gemma-3-1b-it`, original checkpoint.
- `gemma3-1b-qat`: `google/gemma-3-1b-it-qat-q4_0-unquantized`, QAT-trained weights.

Both use the original Gemma tokenizer. Public QAT lineage does not establish identical continuation training data/compute. Applying NF4 to Q4_0-trained weights is a format-transfer study. Matched vendor Q4_0 kernels and a controlled same-data QAT versus float continuation are future work. Do not describe these pilot results as that controlled experiment.

## Implemented scope

The new package is `src/quant_frontier/`; the previous `edge-agent-energy-bench/` is not used. NVIDIA Transformers execution supports native bf16 where available, explicitly labelled fp16 otherwise, actual bitsandbytes NF4 and LLM.int8, and capability-gated experimental dynamic FP8. M4 MLX/IOReport and llama.cpp Q4_0 are planned, not implemented. The old IOReport reader may be reused in later M4 work.

Pinned model revisions, hashes, tokenizers, WikiText-2 test text, and deterministic ARC-Easy items are staged locally. Portable Python and offline Linux x86_64 / Python 3.12 wheels are deployed separately from the small source/context archive. A filtered deployment manifest contains only the copied models. Hugging Face credentials, SSH keys, and local Codex authentication are not deployed.

The confirmed slot is **16 October 2026, 18:00–20:00 IST**. `scripts/execute_slot.py` is the local streaming coordinator. `configs/slot.json` orders Gemma original, Gemma QAT, then proposal checkpoints by size. Start each fully uploaded model while later transfers overlap the single GPU consumer. `configs/pilot.json` supplies reference/NF4 recipes, batch 1, context 512, 64 generated tokens, three repeats, 32,768 corpus tokens, and 128 ARC items. The first real job performs warmup/hardware checks without a separate smoke-stage delay. `configs/full.json` remains for later sessions.

## Measurement rules

- Record the real GPU UUID/model, compute capability, runtime, driver, permitted VRAM cap, actual recipe, workload, and energy source. Use the assigned device and preserve scheduler restrictions.
- No CPU offload, hidden context reduction, or relabelled precision. bf16 is required for the proposal's final baseline; fp16 pilot results remain explicitly labelled.
- NVML cumulative energy is GPU-device energy. Preserve raw and idle-subtracted measurements. Missing, reset, unresolved, or contaminated counters do not become zero energy or eligible frontier points. Missing energy can still leave useful quality/latency results.
- Check other GPU processes. Shared device energy cannot be attributed to this experiment. Counter support and granularity must be tested on the assigned GPU.
- PPL uses token-weighted NLL and strided windows, predicting each target once. Pair quantized quality against the same original model's high-precision baseline. Gemma also reports within-lineage quantization loss. Keep the original/QAT corpus token IDs and ARC item IDs matched.
- ARC reports raw and length-normalized likelihood accuracy with paired uncertainty. Absolute PPL across different tokenizers is not a cross-model accuracy ranking.
- Prefill emits the first token; decode energy counts the remaining generated tokens. Record TTFT, ITL, request latency, weights/quant metadata, allocator/process peak, and KV/recurrent state size.
- Frontiers minimize quality loss, decode J/token, and request latency within each model family, device/runtime, workload, tokenizer/data protocol, and source revision. Quality is evaluated at batch 1; larger performance batches are excluded until matching-batch quality is validated.

## Proposal coverage after the pilot

RQ1/RQ2 have measured single-GPU quality-budget/frontier results; the M4/GB10 comparison and full quantization ladder need later hardware sessions. RQ3 has performance workload definitions, but matching-batch quality remains to be implemented. RQ4 has resident weight/effective-bit accounting and separate native Nsight DRAM-counter captures for selected configurations, including a matched three-format SmolLM3 comparison. The first cached decode step is profiled; derived byte/time rates include instrumentation gaps and are not production bandwidth. The pilot supplies measurements and implementation checks, not final answers to every research question.

## Execution and recovery

Follow `SLOT_RUNBOOK.md`. Before GPU work, the operator supplies the assigned physical GPU index and permitted VRAM cap. The coordinator polls the server clock and enforces today's dated allocation. GPU execution ends at 19:50; the last ten minutes are for ZIP export and verified return before 20:00. Probe the GPU/driver and select a compatible runtime. Do not infer permitted VRAM from free memory.

Use one benchmark controller at a time. The local coordinator owns transfers/export; the server consumer owns GPU scheduling. Limits are fifteen minutes per model and seven minutes per configuration. Admit only models whose complete budget fits before 19:50. Publish immutable per-model manifests after full upload completion. Workers checkpoint performance repeats and PPL and append terminal JSONL records. Recovery preserves interrupted checkpoints and truncated JSONL tails. Do not change active code or launch a second GPU runner.

JSONL is the raw source, JSON stores identities/checkpoints, and CSV/JSON store derived metrics/frontiers. The coordinator ZIPs metrics/manifests/logs, verifies the local copy, and generates plots under `results/remote/slot-20261016-1800/unpacked/`. Weights and credentials stay outside the ZIP. Record assignment, commands, failures, and next steps in `SERVER_SESSION.md`. No GPU benchmark has been executed during local preparation.

## Starting a fresh Codex on the server

Codex must already be installed and authenticated there, or the user must complete that separately during the allocation. Run it from the deployed project root and give this initial prompt:

> Read SERVER_HANDOFF.md, SLOT_RUNBOOK.md, PREPARATION_STATUS.md, and VERIFICATION_REPORT.json. The slot is 16 October, 18:00–20:00 IST. Inspect the streaming controller and assignment. Monitor its one GPU consumer; start fully uploaded models while later transfers continue. Respect the 19:50 GPU cutoff and automatic ZIP return before 20:00. Preserve raw records and update SERVER_SESSION.md. Do not launch a second runner, edit active code, or download staged models.

The files carry the decisions and current state; a fresh server chat does not automatically contain this local conversation. `codex resume` applies to saved chats available in that environment. If server Codex is unavailable, the existing local Codex can run exactly the same remote commands over SSH; inference and measurements still run on the server.

Official guidance: [AGENTS.md discovery](https://learn.chatgpt.com/docs/agent-configuration/agents-md), [Codex CLI and saved chats](https://learn.chatgpt.com/docs/codex/cli).
