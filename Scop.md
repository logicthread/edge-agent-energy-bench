# Project brief for the presentation agent

Updated: 20 November 2026. Branch: `integration/m4-rtx-unified`.

**Working title:** Energy, Accuracy, Latency and Memory Tradeoffs in Local LLM Agents.

**Presentation status:** Build the project story and experiment-design slides now.
New-study performance metrics will be supplied later. Use `[PENDING]` for results;
do not populate charts with illustrative numbers or reuse historical task scores.

## 1. What the project is doing

We study how inference settings affect the cost and reliability of small language
models performing tool-using agent tasks on resource-constrained hardware.

**Research question:** Which feasible deployment configurations complete useful
agent tasks with the least energy while retaining acceptable accuracy, latency
and memory use?

Models can spend energy reasoning, calling tools and retaining history, yet still
fail. Measure complete task trajectories, including failures. The contribution is
a reproducible study of configuration tradeoffs and interactions. A new quantization
algorithm, mixed-layer precision search and an adaptive controller are out of scope.

## 2. Experimental structure: individual knobs, then interactions

The user-confirmed study has two stages:

1. **Test five basic knobs one by one**, keeping other settings fixed. Record a
   hypothesis for each metric before running the experiment.
2. **Test four or five selected interactions**, motivated by the individual-knob
   observations. Compare the expected behavior with what actually happens.

A matched reference is a comparison control, not a sixth knob: unmodified weight
artifact, native thinking on, speculation off, f16 KV, Flash Attention off where
supported, no hesitation transform. Start context screening at 16K on development
tasks; freeze the final capacity and limits before evaluation.

| ID | Basic knob | What changes and what we investigate |
|---|---|---|
| S1 | Speculative decoding | Supported exact drafting and verification; test whether reduced target-model work outweighs draft overhead. Include draft memory and energy. |
| S2 | KV-cache tuning | Context capacity and/or cache precision; screen these independently first to separate their effects. |
| S3 | Thinking control | Use native thinking off; test savings from shorter reasoning against possible task-success regressions. Hiding reasoning after generation is not this intervention. |
| S4 | Flash Attention | Verify the enabled attention path; measure its effect on task latency, energy and runtime memory. |
| S5 | Hesitation suppression | User-specified weight-space intervention. Exact paper/code, transformation and calibration recipe are still required. |

Verify effective settings; record unsupported controls and infeasible configurations.

## 3. Workload: two separately reported evaluation splits

The active dataset is **Edge BFCL 250**, a frozen custom subset of
`bfcl-eval==2026.3.23`. It contains:

| Evaluation split | Count | Meaning | Primary accuracy denominator |
|---|---:|---|---|
| Single-turn / single-shot | 200 tasks | One user turn; function selection, arguments, parallel calls and abstention | Successful tasks / 200 |
| Multi-turn | 50 complete scenarios | Evolving conversations with local tool execution; 17 base, 17 missing-function and 16 missing-parameter scenarios | Successful complete scenarios / 50 |

Multi-turn scenarios have 2–6 actual user turns, plus occasional empty steps that
restore tools. Partial completion is diagnostic, not full success. “Single-shot”
means one user-turn task, not the number of demonstrations or repetitions.

There are **20 single-turn + 20 multi-turn development tasks**, separate from the
250 evaluation tasks. Use development tasks to check execution, choose parameters,
screen interactions and estimate runtime. Freeze the selected recipes before final
evaluation; do not optimize using evaluation answers or outcomes.

**Report accuracy, energy, latency and memory separately for single-turn and
multi-turn workloads. Do not replace these with one headline score over 250.**

Use official AST scoring and strict abstention for single-turn, and both official
state/response and irrelevance checks for multi-turn. Parse failure is not valid
abstention. Tools run locally without a remote judge; `live_*` does not imply
internet access. Gold, future turns and private simulator/scoring state stay hidden.

Limitation to disclose: no historical source IDs or exact task payloads are
reused, but only **20 evaluation multi-turn scenarios are historically unused**;
30 are alternative variants of previously sampled scenarios. Report the 20-scenario
stratum separately. Do not call the dataset fully unseen, contamination-free, or
an official BFCL leaderboard evaluation.

## 4. Models, hardware and fair comparisons

The established model roster is MiniCPM5-2B, LFM2.5-2.6B, Granite 4.2 3B,
Nemotron 3 Nano 4B and Qwen3-8B. The **remaining benchmarking is on this MacBook Air M4 only**. The operator
reports NVIDIA benchmarking is complete; retain those results as historical
evidence without scheduling more NVIDIA work. Final supported model/runtime/weight
combinations remain to be locked; the inventory is not evidence that every
combination runs.

Use 100 seconds per single-turn task and 150 seconds per complete multi-turn
scenario, shared across configurations. Timeouts count as failures; report
success within these budgets. Use the same frozen 50 scenarios for every setting.

Hold model, weights, tokenizer, template, runtime, hardware, task order, decoding
and limits fixed except for the declared intervention. Weight formats get separate
matched blocks. No silent truncation or offloading to make a configuration fit.

For an interaction A+B, compare **reference, A alone, B alone and A+B**. This
distinguishes an interaction from the standalone effects. Use a small compatible
selection rather than sweeping every combination.

## 5. Interesting interaction candidates and hypotheses

This is the latest proposed shortlist discussed with the user, not a completed
or final locked experiment matrix. The last row is conditional on defining S5.
Expectations are hypotheses, not measured findings or promised improvements.

| Pair | Why it is interesting | Expected accuracy | Expected energy per task | Expected latency | Expected peak memory |
|---|---|---|---|---|---|
| Speculation + Flash Attention | Does faster verification justify drafting? | Similar to target control; validate exactness and numerics. | Lower if verification savings exceed overhead. | Potentially faster than speculation alone. | Draft overhead remains; workspace may shrink. |
| KV quantization + Flash Attention | Complementary savings or overlapping benefits? | Similar to KV-only; quality risk remains. | Potentially lower, particularly for long histories. | Kernel overhead may offset gains. | Lower than Flash Attention alone. |
| Thinking off + speculation | Do shorter outputs leave too little work to accelerate? | Similar to thinking-off alone; reasoning losses possible. | Smaller savings; could exceed thinking-off alone. | Draft overhead may dominate short outputs. | Draft remains; reserved KV may not shrink. |
| KV quantization + speculation | Can cache savings make room for a draft model? | KV-related risk; preserve target verification semantics. | Acceptance changes could erase savings. | Depends on acceptance and cache overhead. | Lower than speculation alone; possible feasibility gain. |
| Hesitation suppression + thinking off | Complementary or duplicate suppression? | Possible compounded loss; method-dependent. | Potential diminishing returns. | Potential diminishing returns. | Little change if storage/allocation stay fixed. |

For the cache interactions, keep capacity fixed while testing precision and state
whether target or draft KV is changed. If quantized KV requires Flash Attention,
label that dependency; do not claim an independent two-factor interaction without
the necessary controls. No assumption of additive savings is justified in advance.

## 6. What to measure and plug into the slides later

| Metric | Required presentation treatment |
|---|---|
| Task success | Separate success/200 and success/50, Wilson intervals and category breakdowns. |
| Energy | Joules per attempted task: mean, median, p90 and valid coverage. Include failures. |
| Energy per success | Sum of all attempted energy / successful tasks, only with complete compatible energy coverage; undefined with zero successes. |
| Latency | Whole-task mean, median and p90; first-token/generation timing where available. |
| Memory | Configuration peak with its scope and units; include draft model, weights, KV and runtime state. |
| Mechanism diagnostics | Input/output/reasoning tokens, tool calls, context use, speculative acceptance and draft overhead. |
| Failure/coverage diagnostics | Parse errors, wrong calls/state, timeouts, step exhaustion, overflow, OOM, unsupported configurations and incomplete acquisitions. |

**Current energy boundary:** Apple PSTR system energy, including possible
display/SSD activity. Completed historical NVIDIA results use GPU-board energy
and must remain separate if cited; the active measurement campaign is Mac-only. Keep load/warmup separate and invalid energy
explicitly missing, never zero-filled.

Show paired changes and independent-acquisition variability. Repeated requests
from one load do not create independent acquisitions or new accuracy tasks. P90
is task spread, not uncertainty. Lower J/task can still mean worse J/success.

Suggested result-slide template, repeated separately for each task split:

| Configuration / pair | Expected mechanism | Actual accuracy | Actual J/task and J/success | Actual latency | Actual peak memory | Interpretation |
|---|---|---|---|---|---|---|
| `[CONFIG ID]` | `[Hypothesis recorded before inference]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[Supported / contradicted / inconclusive, after measurement]` |

## 7. Current status and implementation work

- **Available:** frozen dataset/loader, validation receipts, gold replay tooling,
  tokenizer profiles, historical measurement/runtime components and presentation assets.
- **Dataset validation:** new physical-set receipt reports 290/290 gold self-replays and
  three wrong traces rejected. This is checker validation, not model accuracy.
  Replay in each deployment environment; a NumPy pin difference is disclosed.
- **Implemented for Apple development:** explicit runner/config locks, strict
  simulator/grader integration, effective-setting checks, append-only records,
  resource guards, per-split reports and timing projections. Remaining knob
  adapters, full development screening and final admission are incomplete.
  The historical Phase 1 runner selects old data and cannot be reused unchanged.
- **Pending:** exact S5 method; verified speculation/backend compatibility;
  locked Mac parameters and interactions;
  any accuracy-loss tolerance or deployment target used to choose a winner.
- **New-study performance findings:** `[PENDING]`. Historical Phase 1/dev scores
  are not measurements on Edge BFCL 250 and must not fill this gap.

Order: runner/config locks -> correctness/measurement checks -> individual-knob
development tests -> select/freeze interactions -> individual and combined evaluation
-> verified exports and analysis. Repeat independent acquisitions when time permits.
No further remote/NVIDIA benchmarking or booking is planned for this campaign.

## 8. Suggested slide story and source map

1. **Problem:** efficient tokens do not guarantee efficient successful agent tasks.
2. **Question and contribution:** controlled configuration study across accuracy,
   energy, latency and memory.
3. **Workload and scoring:** 200 single-turn versus 50 complete multi-turn
   scenarios, shown as separate evaluation tracks.
4. **Five individual knobs:** mechanisms, controls and hypotheses.
5. **Four or five interactions:** predicted reinforcement, diminishing returns,
   memory-feasibility gains and accuracy risks.
6. **Measurement design:** matched configurations, full trajectories and explicit
   device boundaries.
7. **Results placeholders:** individual-knob and interaction expected-versus-actual
   tables; separate single-/multi-turn and device panels.
8. **Tradeoffs and conclusions:** energy/accuracy, latency/accuracy and memory/accuracy
   plots, failure breakdowns, limitations and evidence-supported deployment guidance.

Adjust slide count as needed. Until results arrive, present expected effects as
hypotheses and conclusions as pending. Avoid “optimal,” “no accuracy loss” or
specific energy-savings claims without corresponding measurements and uncertainty.

Primary repository sources:

- [Implementation handoff](instructions.md).
- [Active dataset and scoring contract](benchmarks/edge_bfcl_250/README.md),
  [safe loader](benchmarks/edge_bfcl_250/dataset.py),
  [manifest](benchmarks/edge_bfcl_250/manifest.json), and
  [historical-overlap disclosure](benchmarks/edge_bfcl_250/overlap-audit.json).
- [Dataset validation receipts](benchmarks/edge_bfcl_250/validation/).
- [Measurement comparability](docs/integration/COMPARABILITY.md).
- [Model provenance](configs/agentic-models.json) and
  [historical variant inventory](configs/phase1-variants.json).
- [Approved Evaluation 1 presentation](presentations/evaluation1-linked/README.md):
  historical motivation and design reference; its scores belong to the older study.
- [Editable Typst preview](presentations/evaluation1-typst-preview/README.md):
  available slide styling, not new-study evidence.

Mechanism background: [exact speculative decoding](https://arxiv.org/abs/2211.17192),
[FlashAttention](https://arxiv.org/abs/2205.14135), and
[KV-cache quantization research](https://arxiv.org/abs/2402.02750).
These motivate hypotheses; their published speedups or memory reductions are not
results for our models, runtime or task set, and the cited KV method is not an
implementation commitment.

For every populated result, retain the configuration ID, dataset hash, task split,
sample/acquisition counts, units, measurement boundary and exact source file.
