# Historical study: uniform quantization and 200 short agentic tasks

This document preserves the October 25 short-task protocol. The active Phase 1
workload is described in [CURRENT_STUDY.md](CURRENT_STUDY.md).

All new work lives in `edge-agent-energy-bench-unified/` on
`integration/m4-rtx-unified`. Historical mixed-layer work is preserved as evidence,
but its next-run queue is inactive. There is no mixed-layer search in this study.

## Dataset and success criterion

`benchmarks/edge_tasks/tasks-200.json` contains exactly 200 original tasks: 50 each
for formatting, workspace, serialized multi-turn tracking and programmatic rejection.
The first 20-task preview remains unchanged. SHA-256:
`cbb8f49062b98a5653f3c1f5679b99470f150c6090c4b66e641dc708be40657d`.
Fixture SHA-256:
`cad079324bb0bcc31b9bd9b350706acd3dd0deea2a447a7c28e0f167df4e859e`.

Task success is deterministic schema/value correctness, bounded SQL/regex fixture
correctness or explicit command syntax/token conformance. Report the scoring mode
with every result. All 200 reference answers pass the scorer and all 50 workspace
references have independent effect checks. Do not execute generated shell directly.
The benchmark measures short-context tool-use reliability, not long-horizon autonomous
interaction. It is not an official BFCL or tau-bench evaluation.

Accuracy is successful tasks divided by the fixed scheduled task count, overall
and by category. Keep failed, invalid, timed-out and unfinished cases visible.
Do not combine repeated requests into a larger independent accuracy dataset.

## Updated roster

Verified publisher repositories/revisions are in `configs/agentic-models.json`:

| Model | Repository | BF16 weight download |
|---|---|---:|
| MiniCPM5-2B | `openbmb/MiniCPM5-2B` | 5.03 GB |
| LFM2.5-2.6B | `LiquidAI/LFM2.5-2.6B` | 5.39 GB |
| Granite 4.2 3B | `ibm-granite/granite-4.2-3b` | 7.32 GB |
| Nemotron 3 Nano 4B | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | 7.95 GB |
| Qwen3-8B | `Qwen/Qwen3-8B` | 16.38 GB |

These are distinct from cached Qwen3-4B and Granite 4.0 Micro. Cached proposal
models can supply supplementary runs with their own exact identities, but there
was zero exact checkpoint overlap with the updated roster at initial preflight.

BF16 means the unquantized 16-bit baseline, not FP32. NF4 is applied uniformly to
eligible linear weights during loading; normal embeddings, norms and other exempt
components can remain higher precision. It is not a mixed-layer policy search.
Vendor QAD, FP8, GPTQ, AWQ and GGUF are separate recipes, not aliases for NF4.
Published vendor scores on other datasets remain background, not our measurements.

Qwen3-8B's BF16 weights alone exceed the current 12 GiB allowance; report that cell
as infeasible rather than using hidden CPU offload. Nemotron declares custom
`auto_map` code: its runtime dependencies/code require review before admission.
An export's Transformers version does not prove compatibility with this server;
record actual loading results and unsupported configurations honestly.

## Installation, staging and bounded execution

Use `scripts/adapter.py detect` to inspect hardware without importing Torch.
The new GPU dataset collector is `scripts/run_agentic_uniform.py`; the older
`benchmark_selected.py` remains the imported proposal-model pilot.
Use the current GPU environment or follow `INSTALL.md` to install dependencies.
Do not copy wheelhouses or environments as part of the source repository.

The user explicitly authorized local model download followed by SCP because the
server connection to model hosting is slow. `scripts/download_agentic_snapshot.py`
downloads exact revisions and verifies publisher SHA-256; weights stay under ignored
`artifacts/agentic-models/`. `scripts/stream_agentic_parts.py` pipelines complete
chunks to the server. The remote checkpoint must pass final SHA verification before
loading; completed chunks survive connection interruptions. No credentials belong
in source files, command arguments or exports.

Example invocation after staging (replace every placeholder):

```bash
python scripts/run_agentic_uniform.py \
  --dataset benchmarks/edge_tasks/tasks-200.json \
  --workspace-fixtures benchmarks/edge_tasks/workspace-fixtures.json \
  --model-dir /absolute/path/to/verified/checkpoint \
  --model-repo openbmb/MiniCPM5-2B \
  --model-revision f97400052a43d642bbc6e9975e2397e3ae6a6b52 \
  --recipe bf16 --output results/new-acquisition \
  --device-index 0 --max-vram-gib GRANTED_GIB \
  --absolute-end YYYY-MM-DDTHH:MM:SS+05:30
```

Use a fresh output directory per model/recipe/acquisition. NF4 is a separate run
with `--recipe nf4`. Greedy decoding and disabled thinking, where the tokenizer
supports it, are the controlled project protocol; they are not necessarily each
vendor's recommended leaderboard settings. Record all actual chat-template kwargs,
versions, maximum output tokens and source/checkpoint/dataset/fixture hashes.

## Energy and provenance

The collector measures NVML GPU-device energy around generation, including prefill
and decode, excluding model loading, scoring and tool execution. Keep counter
availability/resolution, energy coverage, timeouts, memory and isolation flags.
Report J/attempt and amortized J/success including failed-attempt energy. Do not
turn missing counters into zero energy. Incomplete runs are partial, with their
scheduled denominator retained.

Quiet and `transfer_overlap` runs are separate execution cohorts. Earlier cached
model runs overlapping model SCP are supplementary; never silently pool their
latency/energy with quiet runs. Preserve raw task responses/JSONL and summary CSV/JSON.

## Current allocation and resumption

The user authorized the 25 October booking until **22:00 IST**, using the previous
**12 GiB** cap. GPU work stops by **21:50 IST** for export. These dates are historical
instructions after that time: do not reconnect, poll or launch automatically for
a later allocation. The testing agent owns remote execution; a separate coordinator
maintains `results/agentic-uniform-20261025/LIVE_STATUS.md`. Reconnect by checking
existing PIDs and verified artifacts before launching another worker.
