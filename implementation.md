# Implementation status and measurement log

Updated: 20 November 2026. Active branch: `integration/m4-rtx-unified`.

**Current hardware scope (D-095): Mac-only. NVIDIA benchmarking is complete per
the operator. No RTX booking, remote polling, NVML implementation or Linux test
validation is pending for this campaign.** Use root/Mac and relevant local
collector/dataset checks. Preserve the NVIDIA code/results as historical work.

**Current protocol (D-094): Edge BFCL 250, physically stored as 200 single-turn
and 50 multi-turn scenarios. Whole-task deadlines: single-turn 100 s, multi-turn
150 s. Use `configs/config-study/m4b-nemotron-q4-dev-250.json`.** Older dataset,
config and timing entries below are historical. The final evaluation is still
blocked pending development selection and operator approval. See the latest
update at the end of this file before following an older handoff command.

This file records what has been completed, the current measurement reference,
and the remaining implementation work. [Scop.md](Scop.md) is the presentation
brief; [instructions.md](instructions.md) contains the detailed study contract.

## Current AC-powered idle baseline

**Recorded baseline system power: 2.5833 W (SMC PSTR).**

The operator requested an immediate idle AC measurement, with no model loaded.
This is system power while connected to AC, not adapter-input or wall-socket
power; charger losses and the full battery-charging power are not established
by this sensor. It is separate from the model reference configuration used to
compare inference knobs.

| Item | Recorded result |
|---|---|
| Acquisition | `ac-idle-20261120T023617+0530` |
| Machine | MacBook Air M4, `Mac16,12`, 16 GiB unified memory |
| Conditions recorded | 20 November 2026, 02:36:17–02:41:30 IST, including probe prelude |
| Mean system power, weighted by recorded intervals | **2.5833079285 W** |
| Integrated energy over recorded sample intervals | **775.4701293 J** |
| Integration duration | **300.1849376 s** |
| Probe-reported run duration | 300.2010831 s |
| Probe-reported arithmetic mean power | 2.5832726517 W |
| Valid power samples | 1,125 / 1,125 |
| Median sampling interval | 0.2672701 s |
| Power-sample median / p90 | 2.4890 / 3.0090 W |
| First / last minute mean power | 2.7055 / 2.5149 W |
| Absolute first-to-last-minute drift | **7.0465%**, below the existing 10% idle-drift criterion |
| Thermal state | 0 throughout the trace |
| Power source | AC Power before and after |
| Battery | **94% → 96%, charging** |
| Display brightness | **0.0**, verified through DisplayServices before and after |
| Model inference / GPU stress workload | None |
| mmap | Not applicable to idle measurement; no model was loaded |

Brightness initially read 0.43335; it was set to zero and verified before
recording. The unchanged compiled `calib` probe ran `calib run "/bin/sleep 300"`:
its normal 3.5-second settling and 8-second idle prelude preceded the five-minute
trace. `caffeinate -dis` prevented sleep. System services, Terminal, the Codex
session and the sampling process remained present; this is an observed session
idle reference, not proof of zero background activity. No downloads, Git transfer,
model load or compilation was launched during the trace.

Energy is `sum(PSTR_watts × recorded_interval_seconds)`. Mean power is that
energy divided by the summed intervals. These values use the full trace, with
no selection of quiet windows, idle subtraction or thermal-lag shift. The
sample median/p90 describe power fluctuations, not uncertainty in mean power.

**Use 2.5833 W as the recorded reference for this session's conditions.** The
measurement passes the endpoint-drift check, but the battery was charging and
there is only one acquisition. Recheck the floor when charge state, display,
background activity or thermal conditions change; do not silently subtract this
number from incompatible future measurements or call it a fully charged baseline.
Keep raw task energy alongside any explicitly labelled idle-subtracted energy.

Evidence:

- [Machine-readable summary](results/energy-baseline-20261120/m4b/ac-idle-023617/summary.json).
- [Before/after conditions](results/energy-baseline-20261120/m4b/ac-idle-023617/conditions.json).
- [Probe command, source/binary hashes and acquisition manifest](results/energy-baseline-20261120/m4b/ac-idle-023617/manifest.json).
- [Collector source](results/energy-baseline-20261120/m4b/ac-idle-023617/collector_source.py)
  and [checksums](results/energy-baseline-20261120/m4b/ac-idle-023617/receipt.json).
- Raw local trace: `work/energy-baseline/ac-idle-20261120T023617+0530/raw_trace.txt`
  (Git-ignored). SHA-256:
  `96583479f109e9b3086f92ae3099800133c65e85cbae3398719779fc3f4007ec`.

## High-level overview of completed work

1. **Unified repository and hardware foundations.** Integrated the Apple harness
   and preserved CUDA project, with hardware detection, device selection, model
   staging/provenance and platform-specific measurement components. Historical
   code, measurements, exclusions and measurement boundaries remain separate.

2. **Historical Phase 1 preparation and m4b smoke.** Set up the local M4 runtime,
   checker environments and energy probe for the earlier dataset. Existing local
   weights were reused. The operator authorized a separately labelled Nemotron
   Q8_0 derived from the vendor FP8 checkpoint and omission of the LFM soak.
   The four-config dev smoke completed; its logs, outcomes and peak-footprint
   records remain under `work/phase1_dev_m4b/`. An interrupted acquisition was
   preserved separately, and an implausible thermal sample was retained with the
   operator's continuation decision. These are historical checks, not accuracy
   or energy results on the new dataset.

3. **New workload available: Edge BFCL 300.** The repository now contains 200
   single-turn tasks and 100 complete multi-turn scenarios, plus separate
   20+20 development tasks. Frozen hashes, an explicit loader, safe current-turn
   exposure, tokenizer profiles and official-checker replay tooling are present.
   The stored validation receipt reports 340/340 gold self-replays and three
   wrong traces rejected; these establish checker checks, not model accuracy.
   Replay is still required in the actual deployment environment. See the
   [dataset contract](benchmarks/edge_bfcl_300/README.md).

4. **Experiment design clarified with the operator.** First test five knobs
   individually: exact speculative decoding, KV-cache tuning, native thinking
   control, Flash Attention and weight-space hesitation suppression. Then test
   four or five motivated interactions. A matched reference is a comparison
   control, not a sixth knob. Hold other experimental factors fixed.

5. **Interaction hypotheses shortlisted.** Proposed pairs are speculation +
   Flash Attention, KV quantization + Flash Attention, thinking off + speculation,
   KV quantization + speculation, and hesitation suppression + thinking off.
   The last pair is conditional on the method. Record expected changes in
   accuracy, energy, latency and memory before running, then compare actual
   outcomes. Select parameters/pairs using development tasks and freeze them
   before evaluation; the shortlist is not yet an executable locked matrix.

6. **Reporting and presentation handoff prepared.** Report single-turn success
   over 200 and complete multi-turn scenario success over 100 separately, with
   separate energy/latency/memory analyses. [Scop.md](Scop.md) contains the slide
   story, hypotheses, source map and pending-result placeholders. It was pushed
   to GitHub on the integration branch. No historical scores should fill the
   new study's result slots.

7. **Current idle system reference measured.** Collected the five-minute AC-powered,
   brightness-zero trace documented above. The raw recording and compact evidence
   retain actual charging conditions and exact provenance.

## Implementation still to complete

### Agreed thermal protocol and readiness check

On 20 November the operator endorsed sustained warmed operation without cooldown
periods because time is limited. Warm up before scoring, log thermal/throughput
stability, and continue configurations without scheduled cooldowns. Record load
and warmup separately, and record any thermal drift or failure to stabilize. Do
not introduce an unrelated stress workload during scored task windows or force
different configurations to the same temperature. The exact stability-gate
parameters for the new runner still need development validation.

The readiness check found the local energy probe, pinned llama.cpp runtime,
Nemotron Q4 artifact and BFCL environment present. Local preflight confirms
structural validation and **340/340 gold replays, with all three negative controls
rejected**, in the installed BFCL environment; receipt:
`work/config-study-preflight/gold-replay-20261120.json`. These are grading checks,
not model task scores. No 300-task evaluation has started. The operator requires
an explicit request and approval before starting that evaluation; development
permission does not open the evaluation gate.

The first new collector now exists under `harness/config_study/`, with commands
and limitations in its [README](harness/config_study/README.md). It is intentionally
restricted to local Apple development acquisitions. It implements explicit
20+20 development split selection, safe visible-turn execution, a fresh simulator
worker per task, strict AST/no-call scoring, and both multi-turn state/response
and irrelevance checks. Task-wide deadlines, context/step/output limits, observed
process-footprint guards, hash locks and runtime setting checks are included.
Attempts/transcripts are append-only; derived task energy and reports are written
separately for each split. Mixed single-/multi-turn statistics are rejected.

The first pilot failed before launching the probe or model: standalone thermal
queries omitted the existing `CALIB_TKEYS` environment variable, so the unchanged
probe returned NaN temperatures and JSON serialization rejected them. The failed
folder and original driver log were preserved; the collector now supplies the
existing sensor list and explicitly rejects nonfinite readings. The diagnostic
receipt is `work/config-study-preflight/thermal-env-diagnosis.json`. This was a
collector setup defect; the probe code and historical measurements were unchanged.

The second pilot reached its initial warmup gate at 935.1374 seconds and
recorded one task in each split. It exposed a simulator-identifier defect:
a UUID beginning with a digit was interpolated into Python expressions by the
upstream executor. Tool execution and gold re-execution both failed, which could
produce a spurious checker pass. **That acquisition is excluded in full**, not a
model success or failure and not a timing-calibration source. Raw attempts,
transcripts, original collector source and the exclusion receipt are retained at
`work/config-study-dev/nemotron-q4-S0-20261120-031425_FAILED_simulator_identifier/`.
Its apparent raw checker counts must never be presented as valid accuracy.

The private simulator adapter now maps attempt IDs consistently to a letter-led
hashed identifier. A real pinned-simulator regression check confirms that a
numeric-leading original ID executes tools, passes a gold trace, and rejects a
wrong trace. The frozen historical worker and official checkers were not edited.
New acquisitions also snapshot their source files, hash the temperature-key
list and use `caffeinate -dis` to prevent sleep. Derived reporting honors explicit
exclusion receipts. A fresh two-task admission pilot completed at
`work/config-study-dev/nemotron-q4-S0-20261120-033704/`. No evaluation has started.

Known-input and simulator regression checks currently pass **21/21** new-study
tests. The full root suite runs **119 tests, with 5 skips and no failures**; the
imported CUDA adapter suite had 250 passes, 16 skips and 6 Linux `/proc` cleanup
failures on macOS. Local checker bridging previously passed 35/35 applicable
development gold call/state traces. CPU checks and gold replay are not hardware
validation or model accuracy. Reports remain provisional pending live admission,
full 20+20 development screening and sensor-lag validation for this deployment.

The derived timing projection uses the single-shot mean multiplied by 200 plus
the complete multi-turn mean multiplied by 100, adding observed load/warmup/gap
overhead. A separately labelled 30% planning margin is not a confidence interval;
input verification, probe prelude and export are outside this projection. Small
or selected development samples may be unrepresentative. Excluded or unfinished
acquisitions do not supply a projection. The operator will be asked explicitly
before the 300-task evaluation starts, regardless of development results.
Tasks run strictly one at a time, as the operator reaffirmed on 20 November.
The collector uses a sequential task loop and one server slot. The operator then
authorized some measurement precision loss to save time. Sampling-interval
jitter was diagnosed in the excluded trace: overlaps peaked near 1.1 ms. The
new analysis trims tiny overlaps once, leaving gaps missing, with bounds of
5 ms per boundary and 0.1% total clipped task time. Every derived record retains
the adjustment and validity; larger inconsistencies remain invalid. D-092 records
the permission and proposed final-protocol details. Model/scoring controls do not
change. Revised analyses use a new `analysis/<tag>/` directory, preserving older
reports, raw-input hashes and analysis-source hashes. The completed pilot
started with the older energy analysis; its preserved raw trace received the
new, explicitly versioned analysis after exit. Raw-input hashes were verified
unchanged and analysis source files were copied into the derived report archive.

- Finish live admission and the full 20+20 development screening before freezing
  evaluation settings. The historical Phase 1 runner still selects its old
  datasets and must not supply new-study scores.
- Validate pause/resume and failure exports on actual runtime paths. Keep load
  failures, failed admissions and segment boundaries visible.
- Finish runtime controls/admission for the remaining knobs and models; exact
  speculation and the undefined S5 transform remain pending. RTX collection is
  outside the remaining Mac-only campaign (D-095).
- Validate task energy/memory scope and current sensor lag; keep Apple PSTR system
  energy separate from RTX NVML GPU-board energy. Separate load/warmup from task
  costs. The charging-state idle floor is not automatically subtracted from
  hotter inference windows.
- Preserve the operator's **mmap-disabled** policy for future model checks. The
  existing pinned llama.cpp build uses `--load-mode none`; verify the effective
  setting when building the new adapter. This idle measurement required no
  model-loading flag.
- Develop on one supported affordable model, then expand the locked roster:
  MiniCPM5-2B, LFM2.5-2.6B, Granite 4.2 3B, Nemotron 3 Nano 4B and Qwen3-8B.
- Use the 40 development tasks to verify execution, screen independent knobs,
  select compatible interactions, establish limits and estimate runtime.
- Run the locked individual settings and selected combinations on both evaluation
  splits, then produce paired analyses, coverage/failure tables, figures and
  expected-versus-actual findings with verified exports.

Pending inputs are the exact S5 weight-space recipe/calibration requirements,
verified Mac speculation/backend support,
and any accuracy-loss tolerance or deployment constraint used to name a winner.
Only 40 evaluation multi-turn scenarios are historically unused; report that
stratum separately and retain the overlap disclosure. New-study inference
performance results remain pending.

## Completed two-task development admission

Nemotron 3 Nano 4B Q4_K_M, S0 development control, one task from each split,
sequentially. This is not a 20+20 development result or a 300-task evaluation.

| Split | Strict result | Whole-task latency | Raw system task energy | Failure / parser |
|---|---|---|---|---|
| Single-shot dev | 1/1 passed | 11.5691562 s | 167.8945914 J | None; server-native call parsing |
| Multi-turn dev | 0/1 passed | 345.8039610 s | 4955.0724743 J | `generation_limit`; native calls, then no call source for the capped response |

The multi-turn task produced a response reaching the frozen 4,096-token output
cap; the remaining scripted trajectory was not awarded success. Its failed-attempt
energy stays recorded. Configuration-wide peak process physical footprint was
4,577,955,656 bytes (4.2636 GiB), shared as acquisition metadata, not a separate
memory distribution for each split. Warmup reached its gate at 572.5644764 seconds.
Energy temporal coverage was 99.9833% for single-shot and 99.9754% for multi-turn;
the clipped overlaps were 0.0018826 and 0.0836704 seconds respectively. Both met
the D-092 development bounds. No idle-floor subtraction was applied.

The runner's **provisional** timing extrapolation is 37,469.8371 seconds
(**10.4083 hours**) for 200 single-shot plus 100 complete multi-turn tasks,
including observed loaded-run overhead. A 30% planning margin gives 48,710.7883
seconds (**13.5308 hours**). One selected task per split, with a capped multi-turn
failure, is an unreliable estimate of the whole dataset. This is a feasibility
warning for this thinking-on configuration, not a promised runtime or a measured
evaluation result. Other configurations may differ substantially.

Source directory:
`work/config-study-dev/nemotron-q4-S0-20261120-033704/analysis/timestamp-jitter-v1/`.
It contains separate split `summary.json` and `derived_tasks.json`,
`timing_projection.json`, `analysis_manifest.json`, and analysis source snapshots.
The original acquisition retains lock/source snapshots, raw attempts, transcripts,
server/worker logs and raw PSTR trace. All raw-input hashes matched after analysis.

No collector/model server is left running after this pilot. Final evaluation
remains blocked; the remaining standalone knobs, full development screening and
selection freeze are not complete. The operator must be asked before 300 tasks.

## Agent handoff: resume here

- **Branch and scope:** `integration/m4-rtx-unified`. New code is in
  `harness/config_study/`, config in `configs/config-study/`, tests in
  `tests/test_config_study.py`. Historical Phase 1 code/data are preserved.
  The new code, this log and compact evidence are versioned with the D-094 update;
  use `git log -1` for the commit identity. `Scop.md`
  was previously committed and pushed; do not push other changes automatically.
- **Before launching anything:** inspect
  `work/config-study-preflight/active-pilot.json`, its PID, run metadata and driver
  log. Never launch another collector while a server/probe is active. The current
  acquisition is `work/config-study-dev/nemotron-q4-S0-20261120-033704/` and is a
  two-task **development** pilot, not evaluation. Latest check: the acquisition and driver have exited. Warmup passed at
  572.5645 seconds; single-shot passed and multi-turn hit the output cap.
  Read files again before any launch; do not restart this completed acquisition.
- **Completed analysis:** the reporter already ran with this tag (do not reuse it):
  `python3 -m harness.config_study.runner report --out
  work/config-study-dev/nemotron-q4-S0-20261120-033704
  --analysis-tag timestamp-jitter-v1`. Keep each split's summary/transcripts
  separate. Inspect strict score, parser sources, energy validity/adjustment,
  configuration peak footprint and `timing_projection.json`. Use a new tag for
  any further analysis revision; never overwrite this version. A projection from
  one item per split is provisional, not a reliable whole-dataset duration.
- **Never rehabilitate failed pilots:** the `031049_FAILED_probe_env_missing`
  directory failed before inference. The `031425_FAILED_simulator_identifier`
  acquisition is excluded in full; apparent raw checker passes are invalid.
  It includes its original collector source snapshot and `exclusion.json`.
- **Controls:** local Nemotron Q4 only so far; thinking on, context 16,384,
  f16 K/V, Flash Attention off, `--load-mode none`, greedy seed 0, one slot.
  No model downloads. AC/100%/brightness-zero admission; `caffeinate -dis`.
  Resume/pause only through this study's `work/config-study/PAUSE` and documented
  identical-lock resume. Do not remove historical Phase 1 PAUSE files.
- **Approval gate:** ask before **any final evaluation**, now the 250-task set.
  The code currently blocks evaluation entirely pending development selection.
  The operator is short on time; an asynchronous question asks for the remaining
  total time budget. Do not infer a deadline or launch the long configuration
  queue before presenting an evidence-based duration estimate.
- **Still pending:** full 20+20 dev screening, admitted remaining knob/model
  matrix, runtime estimates, final selection freeze and analyses. Exact S1
  speculation and S5 transformation are not implemented; S5 needs its recipe.
  NVIDIA work is complete and not a remaining dependency (D-095). No final
  250-task model evaluation scores exist.
- **Verification receipts:** `work/config-study-preflight/` holds gold replay,
  negative controls, tests and timestamp audit. The new 21-test suite passes;
  the last complete root-suite receipt has 119 tests/5 skips. Run root checks
  after collector exit; imported adapter tests have 6 macOS `/proc` limitations.

## Current update: 100-second task budget (D-093)

The operator selected a **100-second whole-task timeout** for future acquisitions.
Interpret results as **strict task success within a 100-second budget**, which
reflects both task-solving ability and speed. Report timeout failures separately.
The evaluation multi-turn split contains 2–7 actual user turns per scenario, so
this budget is more stringent for multi-turn than single-turn. The pilot does
not establish that 100 seconds is sufficient for typical complete scenarios.
Active development config: `configs/config-study/m4b-nemotron-q4-dev-t100.json`
(`nemotron3-q4-s0-dev-v2-t100`). The original v1 config retains its 900-second
budget. Apply the new deadline to the complete multi-turn scenario and to each
single-shot task, consistently across future knob configurations. Exhaustion is
recorded as failure; tasks that could succeed after 100 seconds will now time out.
The earlier pilot's 345.8-second generation-limit failure remains unchanged.
New acquisitions and locks are required; never resume an old lock with new limits.

The runner's new `project-timeout` command wrote
`work/config-study-preflight/timeout100-projection-20261120.json`, using the
admitted two-task analysis above. It caps each task's historical duration for
counterfactual scheduling, without inferring new task outcomes or energy.

| Scope, one model/configuration | Projection including observed overhead | With 30% planning margin |
|---|---|---|
| 200 single-turn tasks | 2,889.4410 s (48.16 min) | 3,756.2733 s (62.60 min) |
| 200 single + 100 multi-turn | 12,889.4410 s (3 h 34 min 49 s) | 16,756.2733 s (4 h 39 min 16 s) |

These assume single-turn times resemble the lone 11.569-second pilot and budget
100 seconds for each multi-turn scenario, plus the observed 575.610-second
load/warmup/gap overhead. They are not measured runtimes under the new deadline
or guaranteed maxima; cleanup, input verification, probe prelude and export can
add overhead. The 30% margin is a planning choice, not a confidence interval.

Validation: 21 new-study tests pass, including a known-input check that clips
individual times before averaging; the whole-task SIGALRM deadline check still
passes. The full root suite runs 119 tests, 5 skipped, with no failures; receipt
`work/config-study-preflight/root-tests-t100.log`. Ruff passes. The new config's
`plan` shows separate 20+20 dev splits and starts no inference. No new benchmark
or evaluation was launched by this update. Read this section before older
readiness/timing entries; the older numbers remain historical evidence.

## Latest agent handoff: physical Edge BFCL 250 (D-094)

The operator explicitly requested changing the task set itself and committing and
pushing all current project work. New task and answer files are materialized in
`benchmarks/edge_bfcl_250/`; the old 300-task files, configs, hashes and acquisitions
are preserved. Use the new package, study ID and config for future work. This
supersedes D-093's uniform 100-second plan. No model inference was launched by
this update, and the final-evaluation approval gate applies to the reduced set.

- **Evaluation:** `single_turn_200` (200), `multi_turn_50` (50). Separate reporting.
- **Selection:** fixed seed/hash ranking within category and historical-overlap
  strata; 17 base, 17 missing-function, 16 missing-parameter. Same ordered IDs for
  every configuration. No model outcomes/gold content select tasks. Retained task
  and answer lines are byte-identical to the parent.
- **Exposure:** 20 historically unused multi-turn scenarios and 30 alternative
  variants of previously sampled ones. Report the 20-scenario stratum separately.
- **Development:** original 20+20 task payloads unchanged in the new directory.
- **Limits:** single-turn 100 s; complete multi-turn scenario 150 s, covering model
  calls, local tools and grading. Store each attempt's selected deadline. Timeout
  is failure; never assign a fresh 150-second budget to each user turn.
- **Config:** `configs/config-study/m4b-nemotron-q4-dev-250.json`,
  `nemotron3-q4-s0-dev-v3-250-st100-mt150`. The current collector rejects older
  study IDs. Do not resume historical runs using new dataset, source or limits.
- **Verification:** 290/290 official gold replays; all three negative controls
  rejected. New physical-dataset tests cover composition, unchanged payloads,
  isolation, deterministic reconstruction and tamper detection. Root suite:
  123 tests, 5 skipped, no failures. Adapter suite: 250 passes, 16 skips and the
  same six Linux `/proc` process-cleanup failures on macOS. Ruff passes.
- **Agent-facing docs:** this file is the persistent log; `instructions.md` is the
  active study contract; `Scop.md` is updated for the presentation agent;
  `harness/config_study/README.md` gives commands. Full knob implementation and
  20+20 development screening still remain; no 250-task performance results exist.

The new runner-written planning receipt is
`results/config-study-planning-20261120/m4b/edge250-time-projection-v2.json`.
It reuses the old two-item pilot only for counterfactual scheduling: single-only
2,889.4410 s (~48 min; 3,756.2733 s/~63 min with margin); both splits 10,389.4410 s
(~2 h 53 min; 13,506.2733 s/~3 h 45 min with 30% margin). It budgets 150 seconds
for each of 50 multi-turn scenarios and retains the lone observed 11.569-second
single-turn duration plus observed overhead. This is an uncertain planning
projection, not measured new-protocol runtime, accuracy or energy.

Commands for the next agent:

```sh
python3 -m benchmarks.edge_bfcl_250.validate
python3 -m harness.config_study.runner plan \
  --config configs/config-study/m4b-nemotron-q4-dev-250.json --mode evaluation
```

`plan` starts no inference. Ask the operator before actual evaluation; reduced
task count is not launch authorization. Development uses only the explicit dev
splits and a fresh acquisition directory. Do not start a second server/collector
until checking the process inventory and the previous acquisition's metadata.


Compact pre-change pilot evidence is now under
`results/config-study-dev-20261120/m4b/nemotron-q4-admission/`, with original
collector/analysis source snapshots, locks, effective flags, raw-input hashes
and per-split summaries. Earlier setup/simulator failures have compact exclusion
receipts beside it. These remain historical development acquisitions, not
new 250-task evaluation results. Full transcripts/traces remain local.


Publication scope: the operator authorized committing and pushing all current
project work on `integration/m4-rtx-unified`. The commit includes runner/configs,
physical dataset and validation, tests, updated scope/instructions/decision logs,
idle evidence and compact historical development/provenance records. Weights,
environments, caches and raw local archives remain excluded by repository policy.
No final benchmark was launched as part of publication.


## Scope correction for future agents: Mac only (D-095)

The operator explicitly confirmed that NVIDIA benchmarking is already complete.
Local hardware detection reports Apple M4, 17,179,869,184 bytes unified memory
(16 GiB), Darwin/arm64 and no NVIDIA device. The remaining campaign uses the
Mac's Metal runtime and Apple sensors only. Old RTX booking/validation to-dos in
historical notes are superseded. The six imported Linux process-test failures
are an earlier cross-platform test observation, not a Mac admission requirement.
Do not rerun or fix that unrelated suite for current Mac-only changes. Root/Mac
and relevant dataset/collector checks remain required; CPU checks alone still
do not establish physical sensor compatibility.

`AGENTS.md`, `instructions.md`, `Scop.md` and the collector README now reflect this
scope. Continue the local 200+50 configuration study, with ST 100 s / complete MT
150 s, sequential tasks, mmap disabled and final-evaluation operator approval.
No new benchmark or remote activity was started by this documentation correction.
