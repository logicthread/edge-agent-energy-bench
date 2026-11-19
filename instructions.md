# Continue the Edge Model Configuration Study

## Mission and project motivation

Continue work in this unified repository, on `integration/m4-rtx-unified`. Read
`AGENTS.md` first. The user has confirmed six standalone settings: a baseline
and five individual interventions, followed by selected combinations.

A person deploying a local edge agent must choose a model, weight quantization,
runtime and memory budget. Cheap inference tokens do not necessarily produce
cheap completed tasks: reasoning, tool calls, retries and growing conversation
history can increase energy or cause failure. We want to answer:

**Which feasible deployment configuration completes useful agent tasks with the
least energy, subject to acceptable accuracy, latency and memory?**

Study the energy–accuracy–latency–memory tradeoff of deployment knobs. The
contribution is a reproducible, hardware-aware configuration study and evidence
about which interventions and interactions reduce energy per successful task.
Do not claim a new quantization algorithm, a proven optimal configuration, or
energy savings before measurements establish them. An adaptive controller is a
possible later extension, not the primary deliverable. Mixed-layer weight
quantization search remains out of scope. “Hybrid configurations” below means
combined inference interventions, not mixed weight precision or hybrid model
architectures.

## Current state and files to read

- `benchmarks/edge_bfcl_250/README.md`: active dataset and scoring contract.
- `benchmarks/edge_bfcl_250/dataset.py`: explicit loader and safe turn exposure.
- `benchmarks/edge_bfcl_250/manifest.json` and `validation/`: frozen hashes,
  composition and new gold replay; parent five-model tokenizer profiles remain
  under `benchmarks/edge_bfcl_300/validation/`.
- `harness/hardware_adapter.py`, `harness/phase1/` and `scripts/adapter.py`:
  reusable hardware detection, measurement and local simulator integration.
- `docs/integration/INSTALL.md`, `COMPARABILITY.md`, `LOCAL_MODEL_STAGING.md`
  and `PHASE1_RTX.md`: setup, measurement boundaries and transfer workflow.
- `configs/agentic-models.json` and `configs/phase1-variants.json`: checkpoint
  provenance and historical variant inventory. Wildcards and unpinned runtime
  entries are planning material, not executable experiment locks.
- `presentations/evaluation1-linked/`: approved mid-evaluation presentation,
  source audit, figures, data summaries and presenter handbook.
- `presentations/evaluation1-typst-preview/`: four-page editable Typst preview,
  PDF and layout style available for the final presentation.

The active physical dataset is now Edge BFCL 250 (200 single-turn + 50 multi-turn),
derived by deterministic metadata-only selection from the preserved 300-task parent.
It is built and validated. A **development-only Apple collector**
now exists at `harness/config_study/`; read its README and `implementation.md`
for current validation, failures, active-run checks and agent handoff. One
single-shot and one multi-turn development item have been attempted with the
corrected collector. Full development screening, the remaining knob adapters and
final evaluation admission are not complete. Ask the operator before starting
any final evaluation (currently 250 tasks). The historical `harness.phase1.runner` hardcodes previous
datasets; do not launch it unchanged for this study. Historical benchmark
directories, raw results and frozen campaign code must remain intact and must
not supply new-study task scores.

Current physical-dataset checks: 290/290 gold self-replays passed and all three
wrong controls were rejected. Retained task/answer lines are byte-identical to
the parent, whose earlier 340-task replay and five tokenizer profiles remain
historical evidence. These are dataset checks, not model accuracy.
Replay gold again in the actual deployment environment; the local checker receipt
documents a NumPy version differing from the upstream dependency pin.

## Workload and accuracy

Run both evaluation splits for every supported confirmed configuration:

| Split | Count | Composition |
|---|---:|---|
| `single_turn_200` | 200 tasks | Function selection, parameters, parallel calls and abstention |
| `multi_turn_50` | 50 complete scenarios | 17 base, 17 missing-function, 16 missing-parameter |

Multi-turn means an evolving conversation with executed local tools, not
multiple independent shots or demonstrations. The selected set has 2–6 actual user turns
per scenario; some scenarios also have empty tool-restoration steps. Separate
`dev_single_turn_20` and `dev_multi_turn_20` splits are for implementation checks,
parameter selection and timing calibration. They are not evaluation tasks.

Use `load_split` and `prompt_for_turn`. Never expose gold, future turns, private
simulator initialization, IDs or scoring metadata to a model. Preserve upstream
system instructions; maintain visible assistant/tool history and reset the
environment between scenarios. Respect scheduled tool availability, including
empty-message steps restoring withheld tools. Tools execute locally; BFCL
`live_*` labels do not require internet. No external LLM judge is needed.

Use the pinned official AST checker for single-turn calls. Abstention requires
validly parsed no-call output; a parse failure is not a successful rejection.
For multi-turn require both official state/response and irrelevance checkers.
Award success only for a complete scenario; report partial-turn completion as
diagnostics. Keep strict scoring unchanged across all settings.

Report success/200 and success/50 separately, plus category breakdowns. No old
source IDs or exact payloads are reused, but only 20 evaluation multi-turn
scenarios are historically unused: the remaining 30 are alternative variants
of previously sampled scenarios. Preserve this disclosure and report the
20-scenario stratum separately. Do not describe the set as fully unseen or
claim these are official BFCL leaderboard scores.

## Models, runtimes and experimental controls

The established roster is MiniCPM5-2B, LFM2.5-2.6B, Granite 4.2 3B, Nemotron 3
Nano 4B and Qwen3-8B. Confirm any roster additions with the user; an additional
model appearing in an old inventory is not automatically scheduled. Begin with
one supported, affordable model for development, then expand the locked matrix.

Treat model, weight format and runtime as outer experimental factors. Within a
six-setting comparison, hold checkpoint/weight artifact, tokenizer, chat
template, runtime build, hardware, task order, decoding policy and limits fixed,
except for the intended intervention. Compare weight formats in separate
matched blocks with their own baseline; do not sweep every Cartesian product.
Do not represent a publisher QAD checkpoint as our own QAT training or assume
its training data matches a PTQ baseline.

Create an immutable manifest before inference. Record exact artifact/tokenizer
hashes, runtime commit and flags, backend/kernel selection, quantization, context
capacity, K/V precision, thinking control, draft model, speculation settings,
transformation provenance, batch size, seed, limits and resource allowance.
Detect effective settings; a flag being accepted does not prove it took effect.
Unsupported settings are `unsupported`, with a reason, not silently substituted.

## Six standalone configurations

| ID | Setting | Difference from S0 |
|---|---|---|
| S0 | Controlled baseline | Original weights; native thinking on where supported; speculation off; f16 KV; Flash Attention explicitly off where supported; no hesitation transformation |
| S1 | Speculative decoding | Enable a supported exact draft/verification method; account for draft memory and energy |
| S2 | KV-cache tuning | Use a development-selected context capacity and/or K/V quantization policy |
| S3 | Thinking off | Use the checkpoint's supported native thinking-off control |
| S4 | Flash Attention | Enable and verify a supported Flash Attention path |
| S5 | Hesitation suppression | Apply the user's intended weight-space intervention, with exact method and artifact provenance |

Resolve baseline context capacity on development trajectories, initially trying
16,384 tokens where feasible. Never silently truncate. Multi-turn initial
schemas can already approach 7,100 tokens before runtime template and generated
history. Context overflow, generation/step-limit exhaustion and OOM must be
visible. Predeclare limits from development runs and apply them consistently.
The operator subsequently selected **100 seconds for each single-turn task and
150 seconds for each complete multi-turn scenario** (D-094), with only 50
evaluation multi-turn scenarios. Use the physical `edge_bfcl_250` dataset and
apply these deadlines consistently across configurations. Exhaustion is failure.
Preserve older 900-second and uniform-100-second development protocols separately.
Current config: `configs/config-study/m4b-nemotron-q4-dev-250.json`.

For S2, screen K/V precision and context capacity independently on development
tasks before selecting a combined S2 recipe; otherwise their effects cannot be
separated. Suggested candidates are f16, q8_0 and q4_0 KV and 8K/16K capacities
where supported; verify actual backend compatibility rather than assuming it.
If quantized KV requires Flash Attention, label the dependency explicitly and
add the appropriate S4 control rather than pretending it is a one-factor change.

S1 must preserve the target decoding semantics. Freeze the draft artifact,
draft length and acceptance/verification procedure using development data.
Do not introduce lossy speculation under the same label. For S3, removing visible
reasoning text after generation does not turn thinking off or save its energy.
LFM2.5 was previously recorded as having no native thinking-off switch; verify
the actual checkpoint/template and mark unsupported when appropriate.

The exact S5 weight-space method has **not been specified in this handoff**.
Ask the user for its paper/code, transformation recipe and calibration needs
before implementing that intervention. Do not invent a transform, zero arbitrary
weights, use evaluation tasks for calibration, or replace it with a prompt trick.
S5 is distinct from S3 and may affect accuracy. Continue independent work while
this detail is pending. If the runtime cannot explicitly disable Flash Attention,
record its actual baseline path and mark the standalone S4 contrast unavailable.

## Proposed hybrid configurations

Use development results and compatibility checks to select a small interaction
study. These are proposed combinations, not established winners:

| ID | Combination | Question |
|---|---|---|
| H1 | S1 + S4 | Does efficient attention improve speculation's end-to-end energy benefit? |
| H2 | S2 + S4 | Can reduced cache storage and efficient attention jointly reduce cost? |
| H3 | S3 + S4 | Does efficient attention still help when reasoning is shorter? |
| H4 | S1 + S3 | Does speculation pay off when fewer output tokens are needed? |
| H5 | S5 + S4 | Can weight-space hesitation suppression reduce cost while retaining task success? |
| H6 | Best compatible combination selected on development data | Does the combined recipe improve the observed tradeoff beyond its constituent settings? |

Freeze exact parameters and selected hybrids before evaluating the 250 tasks.
Run each selected hybrid's supported constituents as controls. Report all
confirmed configurations, including regressions; do not select winners using
evaluation answers. Do not run every possible interaction. If S5 is undefined
or unsupported, defer H5 and any H6 dependency on it. Do not claim an interaction
effect from an unpaired change of model, runtime or weight format.

## Implementation and execution order

1. Inspect repository status and preserve existing uncommitted work. Confirm
   active branch, dataset identity and available artifacts without remote GPU
   polling. Build the new runner/config manifests in new paths, with explicit
   dataset selection and no legacy fallback. Document exact commands.
2. Implement resumable per-task records, simulator isolation, strict grading,
   timeout/step/context guards, effective-setting verification and resource
   measurement. Test measurement math and grading using known inputs and wrong
   traces. Do not record synthetic values as measurements.
3. Detect hardware and runtime capabilities. Produce a supported/infeasible/
   unsupported matrix. Pin model/runtime dependencies and prepare locally;
   keep weights, wheelhouses, environments and secrets outside Git and under
   `/home`, not the root filesystem. Provide user-run installation instructions.
4. Use only the 40 development tasks for smoke tests, parameter screening and
   time estimates. Estimate a full configuration as loading/warmup plus the
   measured development-weighted single/multi-turn cost; include margin and
   clearly label uncertainty. Do not promise a fixed runtime without calibration.
5. Obtain the active GPU allocation's date, start/end time and permitted VRAM.
   Previous server access was `team05@10.4.25.63`; this is historical context,
   not evidence of a current booking. Use the configured SSH key; never put
   credentials in this file or commits. No current booking is established here.
   Prepare locally until a booking is confirmed; do not poll or run GPU work.
6. Once allocated, probe device/time/quota and competing processes without
   killing another user's jobs. Copy the first required model/runtime payload
   from local staging and start once ready. Transfer subsequent artifacts between
   measured configurations, or flag/exclude windows contaminated by transfer,
   installation or other GPU activity. The server network was historically slow.
7. Run S0 and supported standalone settings, then the development-selected
   hybrids. Every completed configuration evaluates all 200 + 50 items. Use a
   reproducible task order shared across settings and counterbalance configuration
   order across independent acquisitions. Warm each configuration using a logged
   stability gate; record warmup/load costs separately from steady-state tasks.
8. Prefer at least three independent acquisitions for confirmed baseline and
   promising combinations if booking time permits. Repeated requests from one
   load do not create additional distinct accuracy tasks. Stop cleanly before
   the booking ends, reserving export time; checkpoint partial runs explicitly.
9. Save results to a new `results/config-study-YYYYMMDD/<device>/<run-id>/`
   directory. Never overwrite historical data or merge attempts from different
   acquisitions into an apparently complete single run. Resume only with the
   identical configuration and dataset hashes and logged segment boundaries.
10. ZIP the metrics, manifests, traces and transcripts; SCP back to local and
    verify SHA-256 plus record counts before declaring export complete. Preserve
    server copies until local verification succeeds. Notify the user through
    `notify-send` for milestones or requested input when available; also report
    important status in the conversation.

## Metrics, records and energy boundaries

Use append-only **JSONL** for task attempts/events and transcripts, **JSON** for
configuration/environment/export manifests, and derived **CSV/Parquet** tables
for analysis. Retain raw traces in ignored local archives; publish compact
sanitized measurements, checksums and reproduction instructions according to
repository conventions. No weights, actual credentials or environments in Git.

Each attempt needs dataset/config/run/task IDs and hashes, device identity,
timestamps, scenario/turn counts, complete strict success, failure reason,
latency, energy validity/source, memory scope, input/output/reasoning tokens,
effective settings and simulator/grader version. Include tool calls, parsing
errors, retries, context peak and timeout/limit events. S1 additionally records
draft/accepted/proposed/verified token counts and draft+target resource use.

Measure the whole task trajectory, including failed attempts and local tool
waits within the declared boundary. Synchronize asynchronous execution before
closing windows. Report first-token and generation timing separately if available.
Record load/startup energy separately; do not mix it into only some settings.

- **RTX:** prefer verified cumulative NVML GPU-board energy counters; record
  units, counter resets, foreign work, start/end boundaries and sampling fallback.
  This is GPU energy, not CPU-inclusive or wall-plug energy. Distinguish per-task
  windows from sequence totals including gaps. Missing/contaminated measurements
  remain invalid, not zero or silently imputed.
- **Apple:** reuse the validated local probe with its declared lag correction,
  idle subtraction and sustained thermal protocol. PSTR is system energy and can
  include display/SSD. Keep device energy scopes separate; do not calculate an
  M4-versus-RTX energy ratio as if boundaries matched.
- **Memory:** report peak process GPU usage and device allocation on RTX, and
  the documented process/unified-memory scope on Apple. Include draft model,
  weights, KV and runtime state. Distinguish file size, reserved memory and
  observed peak; record sampling interval. Never infer a VRAM allowance from
  physical capacity or silently offload an infeasible GPU configuration.
- Nsight is optional diagnostic evidence if accessible without elevated access.
  Run it in separate profiled acquisitions; profiler overhead must not enter
  primary latency/energy results. Lack of Nsight does not block the core study.

## Analysis and new findings

Produce separate single-turn and multi-turn result tables. Report accuracy with
Wilson intervals and paired task-level changes against the same baseline. Use
paired bootstrap intervals and/or exact McNemar tests as appropriate; disclose
multiple comparisons and do not interpret nonsignificance as equivalence.

Report energy and latency **mean, median and p90**, valid counts and acquisition
variability. P90 describes task spread, not measurement uncertainty. Preserve
configuration peak memory as a peak, not a manufactured per-task distribution.
Compute amortized **J/success = all valid attempted energy / successful tasks**
only with complete, compatible energy coverage; zero successes makes it
undefined. If coverage is incomplete, label it and do not manufacture total cost
from available cases. Keep unfinished bookings separate from complete frontier
points, while showing scheduled denominators and missingness in coverage tables.

Generate reproducible figures under a separate `figures/` directory:

1. Energy–accuracy scatter/Pareto frontiers, separate by device and task split.
2. Latency–accuracy and memory–accuracy tradeoffs with configuration labels.
3. Paired relative energy/latency changes versus S0, alongside accuracy changes.
4. Category success and failure-mode heatmaps, especially multi-turn errors.
5. Token/reasoning and energy distributions with median/p90 and coverage.
6. Standalone versus hybrid interaction plots; speculative acceptance and draft
   overhead plots where S1 is supported.

Predeclare any accuracy-loss tolerance, latency target or memory budget with the
user before applying a “best configuration” rule. Until then present tradeoffs
and observed frontiers, with incomplete and unsupported cases clearly separated.
Do not invent findings, smooth away regressions or claim global optimality from
a screened matrix. Freeze a development selection manifest so final evaluation
does not become an optimization loop.

## Presentation and handoff deliverables

Write a findings report and a slide-ready evidence summary mapping every claim
to configuration IDs, exact dataset hashes, sample sizes, units and source files.
Use the approved Evaluation 1 deck for historical motivation only; do not present
its 150-task numbers as results on the new dataset. The Typst preview provides
editable styling; choose the final presentation format with the user.

Suggested story: (1) deployment problem and user choices; (2) research questions
and expected mechanisms; (3) fixed benchmark and controlled baseline; (4) six
standalone settings; (5) selected hybrid interactions; (6) energy/accuracy and
latency/memory frontiers; (7) failures, uncertainty and device-specific guidance;
(8) supported conclusions and remaining limitations. Separate hypotheses from
measured findings and make mean/median/p90 visible where meaningful.

Finish with the locked config matrix, tested runner and exact setup/run/resume/
export commands, verified local raw export, analysis script, tables, figures,
report, slide sources/PDF and a short remaining-work handoff. Report the actual
completed configuration/task/acquisition counts. Commit task-related code and
compact findings when requested; do not include unrelated uncommitted files or
push automatically. Continue useful local implementation while awaiting missing
hardware booking details or the S5 method.
