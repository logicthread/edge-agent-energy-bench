# Teammate benchmark review — 26 October 2026

## Update after the second pull: active Phase 1 workload

The teammate's subsequent push added four commits ending at `b8fdf97`, now merged
as `14bca79`. **The historical timings below do not measure the new Phase 1 suite.**
The active task files are under `benchmarks/phase1/`:

- Final: 200 BFCL single-turn tasks plus 150 BFCL multi-turn and 50 tau2 telecom
  solo tasks, for 400 per configuration.
- Development: 20 single-turn plus 20 multi-turn tasks, disjoint from the final set.
- All tasks use a 16,384-token context limit; overflowing it must be recorded as a
  failure. Multi-turn trajectories can make many model calls per task.

The chosen slices are intended for offline evaluation. Single-turn BFCL checks
function-call arguments rather than contacting the described weather/travel/etc.
service; `live_*` denotes a data category, not a requirement for live API access.
BFCL multi-turn requires its stateful executors, and telecom requires tau2's local
environment and reward evaluator. Web-search and memory-backend categories, LLM
user simulation, and the retail LLM judge were excluded.

Static validation passed for all 440 final/dev records with DNS, sockets and
`urlopen` blocked, with zero network calls. This establishes dataset validity,
not complete offline simulator/official-checker execution. `work/upstream/` is
absent here, so the telecom source checks and upstream rebuild were skipped; the
official gold replays and a Phase 1 execution adapter still need verification.
The legacy file-assistant loop and our existing 200-task runner do not implement
these new stateful environments simply by pointing at the new JSONL files.

There is no measured per-configuration runtime for this new suite. Its prompts
include roughly 5–7.5K-token BFCL multi-turn renderings and 9.5K-token telecom
renderings before tool outputs, versus the short prompts in our earlier 200-task
suite. Those screening counts also use the older four tokenizers, not all five
current checkpoints and their actual chat templates.

Time the dev set with the actual backend and energy measurement enabled. Project
runtime as `startup + sum(final_count[slice] * mean_dev_task_seconds[slice])`,
including complete tool trajectories, then reserve time for exports and scheduling
margin. Weight BFCL and telecom separately: multi-turn dev is 10 BFCL + 10 telecom,
whereas final is 150 BFCL + 50 telecom, so multiplying dev time by ten is inaccurate.
No fresh inference or server activity was performed during this review. The full
local suite now reports 58 passed and one upstream-dependent test skipped.

## Imported revision

Merged teammate branch `energy-accuracy-and-latency-tradeoffs-of-llm-quantization`
at `f27ed75e0a7334f52a547ba35d985b502afb519d` into
`integration/m4-rtx-unified`, producing merge commit `1777e9f`. Kept the existing
`EDGE_BENCH_RUN_DIR` override and accepted the new R-012/R-013 deviation notes.
The existing stash and untracked local staging files were preserved. Nothing was pushed.

The latest commit adds findings and orchestration notes, rather than a new agentic
task dataset. Distinguish the following workloads.

## Internet requirements

| Workload | Contents | Internet during evaluation? |
| --- | --- | --- |
| Teammate personal-files suite | 10 interactive tasks in `harness/tasks/llm/personal_files.py` | No; fixtures and checkers are in the repository. |
| Teammate quality pass | WikiText-2: 32,768 tokens; ARC-Easy: 128 questions | No after downloading the data and checkpoint. |
| Teammate energy/latency pass | 512 input tokens, 64 output tokens, 2 warmups, 3 measured requests, 10 amplified prefills | No after staging its WikiText input, model and runtime. |
| Our agentic suite | 200 short tasks, 50 per category | No; prompts, expected answers and workspace fixtures are checked in. |

The 10 tasks cover invoice filing, sorting files, reading a bill amount, creating
directories, renaming photos, extracting action items, archiving resume versions,
counting invoices, filing receipts and identifying duplicate file contents. Files
with `.pdf`, `.docx` and image extensions contain plain-text fixtures; no OCR,
vision service, real personal files or remote service is involved. All available
tools operate on a disposable local filesystem. HTTP requests from the backend go
to a local llama.cpp server at `127.0.0.1`; this does not require internet access.

Validation: all 6 personal-files test cases passed with socket connections, DNS
and `urlopen` blocked, covering every task's oracle and the scripted agent loop.
No network calls were attempted. This validates task/tool/checker execution;
real-model offline inference was not rerun. All 49 tracked integration tests passed.

Setup scripts (`fetch_data.py`, `fetch_models.py`, dependency installation) use
the internet. `repro/overnight.sh` also pushes Git commits and deletes completed
MLX intermediates; use the direct evaluation runners for an offline allocation.
For Transformers, set these before launching Python:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost
```

Expected `models/repro/data/` and `models/repro/manifest.json` are absent in this
checkout. The newly staged five-model roster does not populate that historical
layout. Stage the quality datasets separately before an allocation. The fetcher
resolves the current dataset commit and records it; reuse frozen data/manifests
when reproducing an earlier cohort.

## Measured time per configuration

Configuration means one checkpoint, runtime, quantization recipe and protocol.
The following are historical observations, not speed predictions for other models.

### Teammate's 10 interactive tasks on Apple M4

One complete repetition, summed task wall time; model/server loading and campaign
cooldown are excluded. Source: `2026-10-16_ac_campaign_bright0/A2_cool_tasks`, three
repetitions per model.

| Historical model/format | Median minutes | Observed range |
| --- | ---: | ---: |
| Granite 4.0 H Micro Q4_0 | 1.16 | 1.15–1.17 |
| LFM2.5-2.6B vendor QAD Q4_0 | 5.56 | 5.52–6.35 |
| Qwen3.5-4B Q4_K_M | 6.57 | 6.55–8.06 |
| Gemma 4 E2B vendor QAT Q4_0 | 10.15 | 10.14–12.74 |

Three repetitions cost approximately three times the task time. These model
identities and formats differ from the current HF BF16/NF4 roster; in particular,
Qwen3.5-4B is not Qwen3-8B and Granite 4.0 is not Granite 4.2.

### Teammate's quality plus fixed-generation protocol on M4

| Runtime/format | WikiText + ARC minutes | Timed generation job minutes |
| --- | ---: | ---: |
| PyTorch MPS BF16 | 4.31–7.82 | 0.99–1.43 |
| PyTorch MPS NF4 | 7.99–13.09 | 3.38–5.22 |
| MLX BF16/8-bit/4-bit | 4.11–6.84 | 0.56–1.02 |
| llama.cpp GGUF formats | Elapsed quality time not saved | 0.54–1.01 |

Quality fields include model loading for PyTorch but start after loading for MLX.
The generation column uses tracer run time, including load, warmups and sleep gaps;
add the 8-second idle trace and the cooldown. Saved cooldowns span roughly 2–15
minutes, including faulty sensor gates documented in R-012. The recorded combined
quality + generation + cooldown + idle totals were 8.09–24.37 minutes for MPS
BF16, 16.78–27.94 for MPS NF4 and 7.09–10.07 for MLX. These sensor-affected totals
describe historical scheduling, not clean performance comparisons.

### Our 200-task suite on RTX PRO 5000

| Checkpoint | BF16 task-loop minutes | NF4 task-loop minutes |
| --- | ---: | ---: |
| MiniCPM5-2B | 4.27 | 5.22 |
| SmolLM3-3B | 2.82 | 4.33 |

Source: quiet configurations under `results/agentic-uniform-20261025/server/`.
Approximate spans are computed from task finish timestamps plus the first task's
request/energy-block duration. They include scoring and amplified energy requests;
checkpoint verification, model loading, startup and warmup are excluded. MiniCPM
used a 1-second energy window and SmolLM3 0.5 seconds. All configurations attempted
200 tasks; repeated inference for energy does not increase the accuracy sample size.

## Implications for the next allocation

- Keep our 200 tasks as the primary accuracy workload and the teammate's 10
  interactive tasks as a complementary trajectory test. A single error changes
  the 10-task score by 10 percentage points, versus 0.5 points on 200 tasks.
- The teammate's reproduction directly targets MPS/MLX and contains Mac-specific
  paths. Its interactive harness accepts GGUF through llama.cpp, whereas our
  staged checkpoints are HF safetensors. Task reuse is straightforward; running
  the existing commands on CUDA requires the appropriate backend or conversion.
- The interactive loop caps steps at 20, with a default 900-second HTTP timeout
  per model call. It has no tight overall task deadline. Add an allocation-level
  deadline and per-task limits before scheduling that path on the booked server.
- For each newly supported model/precision, time a balanced 20-task pilot (5 per
  category), including energy amplification, then project the full 200-task loop
  as roughly 10 times that pilot. Budget checkpoint checks, loading and export
  separately and retain a scheduling margin. No current measured runtime exists
  for LFM/Granite 4.2/Nemotron/Qwen3-8B on the RTX with this dataset.

Machine-readable evidence: `results/teammate-benchmark-audit-20261026/timing-audit.csv`
and `timing-audit.json` contain 81 timing records, offline-check scope and 185 input
file hashes. Raw source measurements were not modified. No remote work was started.
