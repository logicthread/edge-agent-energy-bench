# Benchmark evidence handoff — 21 November 2026

## Stop state and scope

The operator stopped remaining configurations and requested this analysis handoff.
All model, energy-probe and queue processes are stopped. `work/config-study/PAUSE`
is present. Do not restart or remove it without a new operator instruction.
The last Qwen speculative run is **partial: 189/200 tasks, 147 passed**.

There are **11 completed ST200 configurations: 10 LFM and 1 Qwen reference**.
This is a configuration count, not completion of the original five independent
knobs. No further Qwen thinking-off, FA, KV or mixed evaluation was completed.
Nemotron and new multi-turn work were deferred. Historical NVIDIA results belong
to a different campaign and must not supply metrics for this Mac study.

## Protocol and implementation

- Hardware: MacBook Air M4, 16 GB unified memory, unit m4b; Metal llama.cpp.
- Models: local LFM2.5-2.6B QAD Q4_0 and Qwen3-8B Q4_K_M. See each lock for artifact, tokenizer, template and runtime hashes. No model downloads.
- Dataset: physical Edge BFCL 250, 200 single-turn + 50 multi-turn, frozen under `benchmarks/edge_bfcl_250/`. Current runs schedule ST200 only. Dev tasks are separate. Gold replay passed 290/290 with negative controls rejected.
- Thinking on unless explicitly controlled; no completed native thinking-off experiment here. Greedy decoding, 16K context and f16 K/V are the reference; changes are named per configuration. Output limit4096, ST whole-task timeout100s, complete MT scenario timeout150s.
- mmap disabled (`load_mode: none`), one task/model at a time, 12GiB observed process-footprint budget. Effective flags verified before tasks.
- Full thermal stability gate waived by operator: no cooldown waits, temperatures/state logged. Some separate operator-requested dev-only heat soaks exist. Never claim all runs were at an identical verified steady state.
- AC and brightness zero required. Earlier runs required full battery; later explicitly authorized `ac_charging_allowed` (D-101). Actual battery/charging states remain recorded. Charging-inclusive PSTR and thermal differences confound clean energy-attribution across these protocol groups.
- Energy: raw PSTR system energy over task windows, not wall-plug or GPU-only energy. Historical sensor-lag assumption2.7s and bounded timestamp-overlap handling are in locks; deployment revalidation remains a limitation. No idle-energy subtraction.
- Memory: process `phys_footprint` acquisition/load peak, not hard GPU isolation or a per-task independent distribution. Old LFM S0/S4 include ST+MT; later runs ST only. The resumed Qwen summary memory field covers its latest load, not a synthesized maximum across both loads.
- Speculation: target-verified prompt/history lookup (`ngram-simple`, N3/M4/min_hits1), no neural draft checkpoint. Paired dev decoded-output checks are finite evidence, not proof of universal bitwise identity. Actual proposal/acceptance counters are retained.
- No previous task/config output is fed to another independent task. Conversation is retained only within a task for tools. Prompt/KV cache reset between tasks; gold/category/source_id never supplied as model input.

Implemented code: `harness/config_study/` for admission, collector, execution and
separate-split reporting; `scripts/run_mac_config_queue.py` serial supervisor;
`scripts/resume_mac_config_run.py` narrowly handles volatile runtime startup-clock
text while checking all other frozen lock identities. No prior result was repaired.
The AC watchdog and five-minute chat checks are local helpers under work/.
Latest root suite:132 tests,5 skips, using installed GNU coreutils PATH and
`COPYFILE_DISABLE=1` for legacy Mac shell fixtures; Ruff passed. CPU tests do not
establish new hardware/sensor compatibility.

## Completed single-shot data

All numbers below come directly from each runner-written `single_turn_200/summary.json`.
Each row has200 recorded tasks and200 valid-energy tasks. Times/energy are descriptive
means of tasks including failures, not independent repeat measurements.

| Model / configuration | Passed/200 | Mean latency(s) | Mean raw energy(J/task) | Loads | Export directory under results/config-study-20261120/m4b/ |
|---|---:|---:|---:|---:|---|
| LFM S0 reference | 152 | 7.8696 | 117.4419 | 1 | `lfm25-S0-20261120-061726` |
| LFM S4 FA on, f16 KV | 152 | 7.6429 | 111.1764 | 1 | `lfm25-S4-execution` |
| LFM S2 full q8 K/V, FA on | 157 | 7.4587 | 119.4065 | 1 | `lfm25-S2-KVq8-FA-single-execution` |
| LFM S2 full q4 K/V, FA on | 155 | 7.6794 | 118.7347 | 1 | `lfm25-S2-KVq4-FA-single-execution` |
| LFM S1 prompt/history lookup, f16 KV, FA off | 152 | 9.9499 | 154.9564 | 1 | `lfm25-S1-ngram3x4-single-execution` |
| LFM Extra context8K screen, f16 KV, FA off | 152 | 7.8928 | 118.7707 | 1 | `lfm25-S2-ctx8K-single-execution` |
| LFM Speculation + FA; f16 K/V, 16K | 152 | 9.7119 | 163.5631 | 1 | `lfm25-H1-spec-FA-single-execution` |
| LFM Speculation + full KVq8 + FA; 16K | 156 | 10.0246 | 154.0437 | 1 | `lfm25-H2-spec-KVq8-FA-single-execution` |
| LFM Matched 8K context + FA control; f16 KV, no speculation | 152 | 7.7266 | 117.2222 | 1 | `lfm25-C1-ctx8K-FA-single-execution` |
| LFM Speculation + 8K context + FA; f16 KV | 152 | 10.1269 | 156.1747 | 1 | `lfm25-H4-spec-ctx8K-FA-single-execution` |
| Qwen S0 reference | 162 | 35.4738 | 515.9871 | 2 | `qwen3-8b-S0-single-resumed-qwen-resume-1795199746` |

Qwen reference finished across **two load segments**, paused after101 tasks then
resumed at102 with identical config/source. Its runner sets
`complete_independent_acquisition: false` and `raw_j_per_success: null`. Preserve
that policy: task completion/accuracy is available, but do not present it as one
uninterrupted acquisition or invent a combined independent J/success.

### What was and was not independently tested on LFM

| Original intervention | Evidence | Interpretation |
|---|---|---|
| Speculative decoding | S1 prompt lookup, FA off, f16KV,16K | Independent setting against S0; mechanism is prompt lookup. |
| Flash Attention | S4, f16KV,16K | Independent setting against S0. |
| KV precision | q8/q8 and q4/q4, FA on,16K | Both K and V changed; quantized V requires FA in pinned runtime. Contrast against S4 at fixed FA. Not an independent FA-off KV test. |
| Thinking off | No native LFM off switch | Unsupported, not evaluated; no prompt trick substituted. |
| Hesitation suppression | No defined weight-transform/calibration recipe | Deferred, not implemented/evaluated. |

The8K-context tests are supplementary, not an extra original basic knob.
Later mixtures were speculation+FA, speculation+KVq8+FA, speculation+8K+FA
plus the matched8K+FA control. Speculation+KVq4+FA **failed dev equivalence**
on dev003 (dev008 matched); it was not evaluated. Preserve this failure at
`admissions/lfm-mixtures-20261120-183703-lfm25-H3-spec-KVq4-FA-single/check.json`.
Do not call “LFM all five knobs complete.”

## Partial data and overlapping snapshots

Paths below are relative to `results/config-study-20261120/m4b/`.
Each contains `single_turn_200/summary.json`, `derived_tasks.json`, `run.json`,
`lock.json`, `receipt.json` and related provenance.

| Archive | Recorded / passed | Energy-valid tasks | Status / use |
|---|---:|---:|---|
| `qwen3-8b-S1-ngram3x4-single-execution` | 189 / 147 | 189 | Current stopped S1: valid partial prefix;11 tasks missing. Do not report full-ST200 accuracy/J per success. |
| `qwen3-8b-S0-single-execution` | 101 / 82 | 101 | Paused101 snapshot of SAME acquisition later completed in resumed reference; never double count. |
| `qwen3-8b-S0-single-execution_PAUSED_47` | 47 / 40 | 47 | Earlier independent full-battery partial S0; do not pool with later controls. |
| `qwen3-8b-S0-single-execution_FAILED_AC_power` | 71 / 57 | 0 | Excluded71 attempt: AC disconnected; diagnostic only, no campaign accuracy/energy point. |
| `qwen3-8b-S1-ngram3x4-single-execution_FAILED_AC_power` | 42 / 35 | 0 | Excluded42 attempt: AC watchdog detected Battery Power; diagnostic only, no campaign point. |

For the current189-task S1, compare against the Qwen reference using exactly
the **intersection of recorded task IDs**, not189-task S1 versus200-task S0
headline rates. Report denominators, all failure types, missing IDs and partial
status. Preserve official correctness per task; no new grading or evaluation
answer tuning. Energy contrasts also need power/thermal/segment labels. Such
prefix comparisons are exploratory, not completed full-workload conclusions.

## Multi-turn evidence (separate from single-shot)

Only the earlier completed LFM S0 and S4 runs include the full MT50 scenarios:

| Configuration | Passed/50 | Source |
|---|---:|---|
| lfm25-S0-20261120-061726 | 9 | `lfm25-S0-20261120-061726/multi_turn_50/summary.json` |
| lfm25-S4-execution | 9 | `lfm25-S4-execution/multi_turn_50/summary.json` |

These are complete multi-turn measurements, not substitutes for missing Qwen or
other-config MT data. Whole-scenario timeout150s. Keep ST and MT metrics separate.

## Where raw records live

Compact exports are committed; raw local archives are **not necessarily present
in another clone**. `receipt.json.local_raw_archive` points to the local raw path;
some failed archives were renamed after export. Use this mapping and
`archive-relocations.json`; never silently follow a now-reused original path.

| Export directory | Actual local raw directory (relative to repository) |
|---|---|
| `lfm25-S0-20261120-061726` | `work/config-study-runs/lfm25-S0-20261120-061726` |
| `lfm25-S4-execution` | `work/config-study-queues/20261120-061726-deadline-recovery/execution/01-lfm25-S4/evaluation` |
| `lfm25-S2-KVq8-FA-single-execution` | `work/config-study-queues/20261120-112506-single-shot-KV/execution/01-lfm25-S2-KVq8-FA-single/evaluation` |
| `lfm25-S2-KVq4-FA-single-execution` | `work/config-study-queues/20261120-112506-single-shot-KV/execution/02-lfm25-S2-KVq4-FA-single/evaluation` |
| `lfm25-S1-ngram3x4-single-execution` | `work/config-study-queues/20261120-122316-with-speculation/execution/01-lfm25-S1-ngram3x4-single/evaluation` |
| `lfm25-S2-ctx8K-single-execution` | `work/config-study-queues/20261120-122316-with-speculation/execution/02-lfm25-S2-ctx8K-single/evaluation` |
| `lfm25-H1-spec-FA-single-execution` | `work/config-study-queues/lfm-mixtures-20261120-183703-1795183997/execution/01-lfm25-H1-spec-FA-single/evaluation` |
| `lfm25-H2-spec-KVq8-FA-single-execution` | `work/config-study-queues/lfm-mixtures-20261120-183703-1795183997/execution/02-lfm25-H2-spec-KVq8-FA-single/evaluation` |
| `lfm25-C1-ctx8K-FA-single-execution` | `work/config-study-queues/lfm-mixtures-20261120-183703-1795183997/execution/03-lfm25-C1-ctx8K-FA-single/evaluation` |
| `lfm25-H4-spec-ctx8K-FA-single-execution` | `work/config-study-queues/lfm-mixtures-20261120-183703-1795183997/execution/04-lfm25-H4-spec-ctx8K-FA-single/evaluation` |
| `qwen3-8b-S0-single-resumed-qwen-resume-1795199746` | `work/config-study-queues/qwen-ac-retry-1795195399/execution/01-qwen3-8b-S0-single/evaluation` |
| `qwen3-8b-S1-ngram3x4-single-execution` | `work/config-study-queues/qwen-spec-final-only-1795205144/execution/01-qwen3-8b-S1-ngram3x4-single/evaluation` |
| `qwen3-8b-S0-single-execution` | `work/config-study-queues/qwen-ac-retry-1795195399/execution/01-qwen3-8b-S0-single/evaluation` |
| `qwen3-8b-S0-single-execution_PAUSED_47` | `work/config-study-queues/20261120-132913-qwen-spec-admitted/execution/01-qwen3-8b-S0-single/evaluation` |
| `qwen3-8b-S0-single-execution_FAILED_AC_power` | `work/config-study-queues/qwen-charging-20261120-215450/execution/01-qwen3-8b-S0-single/evaluation_FAILED_AC_power` |
| `qwen3-8b-S1-ngram3x4-single-execution_FAILED_AC_power` | `work/config-study-queues/qwen-after-reference-1795203304/execution/01-qwen3-8b-S1-ngram3x4-single/evaluation_FAILED_AC_power` |

Raw acquisition layout:

- `single_turn_200/attempts.jsonl`: append-only task outcomes, timings, usage, failures and step metadata.
- `single_turn_200/transcripts.jsonl`: model/tool conversations for audit; never use gold to construct later model inputs.
- `raw_trace_*.txt`: original PSTR/thermal samples; `probe_exit_*.json` proves closure and hashes the trace.
- `events.jsonl`: task_start/task_end, segments and collection boundaries.
- `segment_*.json`: per-load records for resumed runs; retain load identity.
- `lock.json`, `source_snapshot/`, `effective_settings.json`, `admission_*.json`: exact hashes, runtime proof and actual battery/display conditions.
- `server.log`, `console.log`: runtime diagnostics. Slots, model weights and environments stay local, never commit them.

Use `derived_tasks.json` for task-energy joins and summaries for runner-defined
accuracy, latency, memory and energy. Read `analysis_manifest.json` and receipt
hashes to establish which raw records/source implementation produced a report.
A summary flag alone is insufficient: exclusions in this handoff/index take
precedence over historical eligibility flags.

## Other failed and historical artifacts

- `lfm25-S0-20261120-045733`: full acquisition failed streamed-deadline classification. Its old ST summary may say eligible; the acquisition remains excluded. Use the independent061726 replacement. Raw alias resolves to `_FAILED_deadline_classification`; do not rehabilitate its prefix.
- `lfm25-S4-execution_FAILED_export_path`: incomplete duplicate export of the same valid S4 acquisition; count canonical `lfm25-S4-execution` once.
- `work/config-study-queues/lfm-mixtures-20261120-183703/execution_FAILED_interrupted_process/`: first H1 attempt stopped with32 completed tasks and unfinished33; exclusion sidecars preserve the interruption. Not a valid comparison point.
- `configs/config-study/lfm-mixtures-20261120-183703/execution_FAILED_battery_admission/`: failed before scored inference because battery was below then-required100%.
- `development/`, `admissions/` and `results/config-study-dev-20261120/`: dev/admission evidence, not evaluation accuracy. No model accuracy inferred from gold replay.
- `work/config-study-soaks/`: unscored thermal-load archives, including `20261121-000129/soak.json`; exclude from task metrics.
- `results/energy-baseline-20261120/m4b/ac-idle-023617/summary.json`: earlier idle charging baseline. Do not subtract it from a different charge/thermal regime.

## Inference/reporting checklist for the next agent

1. Start with `campaign-index.json`, this handoff and each lock/exclusion. Read `docs/integration/COMPARABILITY.md`; do not aggregate historical NVIDIA/phase1 data into this workload.
2. Use paired per-task outcomes on identical IDs for setting contrasts; distinguish full200, partial prefixes and overlapping snapshots. Independent acquisition is the unit of repeatability;200 tasks are not200 independent hardware reruns.
3. KV contrasts: S4 versus KVq8/q4, all atFA on. Speculation×FA: S0/S1/S4/H1 at fixed16K f16KV, but acknowledge changed power/thermal protocols. Context×speculation atFA on: S4/H1/C1/H4. KV×speculation atFA on: S4/KVq8/H1/H2. These are exploratory single acquisitions, not causally isolated repeated factorial trials.
4. Do not claim speculation saved energy from theoretical token acceptance. Use actual runner energy/latency and recorded proposal/acceptance counters, including failures. Different numerical kernels can alter outputs despite target verification.
5. Keep raw J/success null where runner declares it undefined. Include failed-task energy in valid complete acquisition cost/success; do not select successful-task-only energy as headline cost.
6. For memory, match workload/load scope. Old S0/S4 peaks coverST+MT; Qwen resumed summary peak covers latest load. No invented per-task memory distribution.
7. State no full stability gate, charge policy/actual battery state, single acquisitions, incomplete interventions, unavailable repeats and partial data. No proven optimal configuration or hardware-only causal claim.
8. No gold/task/template/checker edits, no fabricated results, no posthoc fixing excluded records. Reanalysis goes in a new analysis directory/tag with source hashes, never edits frozen raw data.

## Next actions (only if operator authorizes more benchmarking)

Current stop overrides earlier finish-current-config request. S1 stopped at189;
do not finish its missing11 tasks automatically. Qwen S3 native thinking-off,
S4 Flash Attention, fullKVq8+FA and fullKVq4+FA are still unrun evaluations;
their JSON recipes are planning artifacts, not measurements. Qwen mixtures
are unrun. Nemotron remains out of scope. Five-minute chat polling was used
during active work; stop monitoring now. Resume requires a new explicit go,
matching lock, restored AC, separate load provenance and a fresh compact export
name to preserve this paused snapshot.

Primary maintained narrative: `implementation.md`; current operator/runtime
instructions: `instructions.md`; method decisions: `DECISIONS.md` (D-092–D-101).
This file is the frozen analysis handoff for the present stop.
