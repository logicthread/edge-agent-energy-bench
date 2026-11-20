# Implementation status and measurement log

Updated: 20 November 2026. Active branch: `integration/m4-rtx-unified`.

**LATEST SCOPE — single-shot only (D-098).** The operator deferred multi-turn
and corrected KV to mean both K and V. Future recipes schedule ST200 only,
100 seconds each. Existing complete LFM S0/S4 acquisitions remain intact.
Full KV q8/q4 recipes use FA on, with S4 as the matched f16/f16 FA control.
Earlier key-only plans are superseded. Read the active queue receipt/status;
there is no clock cutoff, and an active monitoring agent is still requested.

**LIVE CAMPAIGN — read first (20 November, D-097).** Actual LFM evaluation is
running, with an unattended serial queue behind it. The operator authorized
skipping the stability gate and continuing until **manual interruption**.
**No 10 AM or 9:45 AM stop.** Before touching code or starting processes, inspect
`work/config-study-preflight/active-queue-plan.json`, then `<out>/status.json`.
Pause with `touch work/config-study/PAUSE`; finish the current task. Do not kill
processes, edit live collector source, launch a second benchmark, download or
push Git during acquisition. Source/config/evidence locks are already frozen.

**Current hardware scope (D-095): Mac-only. NVIDIA benchmarking is complete per
the operator. No RTX booking, remote polling, NVML implementation or Linux test
validation is pending for this campaign.** Use root/Mac and relevant local
collector/dataset checks. Preserve the NVIDIA code/results as historical work.

**Current model queue (operator reversed the proposed order):**
LFM2.5-2.6B QAD Q4_0 → Qwen3-8B Q4_K_M → Nemotron 3 Nano 4B Q4_K_M.
All three weights are local. LFM and Qwen still need development admission;
only Nemotron has completed the earlier live pilot. Q8 is deferred from this
queue; absent MiniCPM5/Granite weights are not automatically downloaded.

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

## Local operator alerts confirmed

The operator requested macOS notifications with sound for blockers/input requests
while brightness is zero. `harness/config_study/notifications.py` sends a local
banner and explicitly plays three Glass chimes via `afplay`; no messages leave
the Mac. The live test returned success for the banner and all three sound
playbacks, and the operator confirmed "yep, works." Receipt:
`work/config-study-preflight/notification-test-20261120.json`. Output was unmuted
at volume 63 at the preflight check; volume/Focus/brightness were not changed.

The collector alerts after the probe exits on paused/failed acquisition, and on
setup exceptions. Agents must also invoke the helper for decision/input blockers
and describe the issue in the conversation. Keep notification/sound activity
outside measured task/probe windows to avoid energy contamination. Audio routing,
mute or notification settings can change delivery; past confirmation is not a
guarantee of future human receipt. No benchmark was launched by this alert test.


## Benchmark launch authorized: LFM first

The operator explicitly said "start benchmarking now" after confirming audible
notifications and the queue reversal. Queue: LFM2.5 QAD Q4_0, Qwen3-8B Q4_K_M,
Nemotron3 Q4_K_M. This is authorization for the final 200+50 campaign once each
model's runtime is admitted and its exact configuration is frozen; do not ask
for the same launch permission again. Native LFM thinking-off is unsupported;
preserve the pinned template and mark S3 unavailable instead of inventing a switch.

The local LFM artifact was hashed against `models/manifest.json` and matches
`a247afd6414918eac8e520a9e6137dc271235461ecbe1180462221d5b8d40b03`.
A portable compact receipt is `configs/model-artifacts/lfm25-qad-q4-local.json`;
no weights were copied/downloaded. Development config:
`configs/config-study/m4b-lfm25-qad-q4-dev-250.json`. Tied embeddings remain on
Metal using D-065's tensor override. Runtime adapter now distinguishes native
always-on thinking from a real on/off switch and verifies rendered prompts.

The root suite still passes 123 tests (5 skips); Ruff passes. Local adapter detect
confirms M4/16 GiB. Generic `configure` uses the older reproduction registry and
does not recognize the agentic LFM model ID; the generic proposal receipt was
created only as the required setup preflight, with no installs or execution.
It is not this experiment's GGUF config. The actual runtime controls are frozen
in the explicit config-study lock. Current admission path/PID are recorded in
`work/config-study-preflight/active-pilot.json`; inspect it before any launch.


## Live queue handoff: no stability wait, no clock cutoff

The operator authorized immediate benchmarking, then explicitly waived the full
stability check and requested as many configurations as feasible until manually
interrupted after waking. 10 AM is tentative, not a deadline. The proposed
9:45 AM stop was never installed and is withdrawn. Stable-state claims do not
apply: early tasks may include thermal settling. Temperatures/throughput remain
recorded; raw task data, checkers, decoding and deadlines are unchanged.

The initial LFM admission stopped cleanly through PAUSE during warmup. All
on-device effective-setting checks passed, including actual tied tensor placement
shown at debug verbosity 5. The operator's waiver admitted the reference from
runtime-only evidence: **zero development task scores are claimed**. The freeze
records `warmup_stable=false`, explicit waiver and actual evidence hashes.
The source runtime files were preserved; debug logging is fixed for this LFM block.

First actual run:
`work/config-study-runs/lfm25-S0-20261120-045733/`.
PID/driver/config receipt: `work/config-study-preflight/active-evaluation.json`.
At the last checkpoint 29 single-turn attempts existed, 20 strict successes;
these are partial counts, not completed split metrics. The earlier `045628`
attempt failed brightness admission before probe/inference and is preserved as
`*_FAILED_brightness_admission`. Current admission passed brightness zero.

Persistent queue:
`work/config-study-queues/20261120-050052/plan.json` and
`work/config-study-queues/20261120-050052/execution/status.json`.
Supervisor receipt/PID:
`work/config-study-preflight/active-queue-plan.json` (PID 51443 at launch).
Supervisor source: `scripts/run_mac_config_queue.py`; its exact copy and frozen
plan are retained under the execution folder. No deadline exists in the driver.
It polls small append-only task files for progress every 15 seconds; it never
integrates a live trace or runs another model concurrently.

Five predeclared LFM recipes (same local QAD Q4_0): reference; FA on; q8_0 key
cache/f16 value cache at 16K; q8_0 keys + FA at 16K; f16 KV with 8K context.
Context overflow remains a recorded failure and prompts are not truncated.
Then Qwen Q4 and Nemotron Q4, each reference/native thinking off/FA/key-q8/FA+key-q8.
Each candidate first gets a no-wait two-item development runtime admission, then
an immutable recipe selection and a 200+50 evaluation. Model mistakes and timeouts
remain results. Infrastructure/admission failure stops the queue and alerts the
operator; no unsupported setting is silently substituted. Recipes are fixed
before evaluation scores, so the queue cannot choose parameters based on winners.

This is a feasible attention/cache/thinking queue, **not all five basic knobs**.
LFM S3 is unsupported; S1 exact speculation is not admitted; S5 still needs the
user's exact weight-transform recipe. Do not invent either missing intervention.
The queue contains 15 evaluation recipes including the active LFM reference,
and stops earlier if manually paused or blocked. Additional research knobs may
be implemented later using dev data; never change source mid-acquisition.

After a probe and server exit, the supervisor copies separate split summaries,
derived task records, locks/runtime evidence and checksums into
`results/config-study-20261120/m4b/<recipe-run>/`. Full traces/transcripts remain
in ignored `work/` archives. No installs/downloads/Git transfers overlap runs.
There is no automatic push. Live progress stays under the queue status file;
energy metrics are derived only after the original trace closes.

The new Mac test receipt before actual evaluation reports 126 root tests,
5 skipped and no failures; Ruff passes. The queue's owned-child polling was
checked with a completed process fixture to avoid a zombie PID wait loop.
Token totals currently cover completed responses; tokens in an interrupted
stream may be missing. Do not interpret a zero partial-call count as proof the
model generated no tokens during a timeout. Primary whole-task time/energy and
strict failures remain recorded.

To pause on the next user request: create `work/config-study/PAUSE`, wait for
its current task and probe to finish, verify queue state and split reports,
then report the actual completed/partial counts. Keep local audible alerts for
blockers; use them outside measured windows. Do not reinstate the old stability
wait, cutoff, NVIDIA work, previous 300-task protocol or Q8 queue.


## Operator delegates routine blocker decisions

The operator instructed the active agent to keep monitoring at intervals until
manual stop, resolve blockers with reasonable assumptions, proceed, and disclose
decisions when they return. Decision log:
`work/config-study-preflight/operator-decisions.jsonl` (append only).
Preserve failed/infeasible attempts and advance feasible configurations rather
than waiting on routine questions. Keep scoring/tasks/provenance intact and
missing data explicit. Undefined S5 remains deferred rather than inventing a
weight transformation. The active agent remains in the monitoring loop; the
persistent queue is an aid, not a substitute for those checks.


### Live recovery: streaming deadline classification

The first reference stopped after 200 ST attempts (152 passed) and 23 MT
attempts (4 passed), because one model-call TimeoutError was classified as a
runtime failure. Original task `edge1-mt-040` remains recorded exactly as written.
The archive now has `_FAILED_deadline_classification`; its original path is a
symlink so existing receipts still resolve. No results were rewritten.

The adapter now maps stream/socket deadline exceptions to task timeout, matching
the existing SIGALRM timeout. A regression check and full root suite passed
(127 tests, 5 skips); Ruff passed. No weights/scoring/decoding/limits changed.
A fresh full reference acquisition and the original predeclared queue restarted.
Read `active-evaluation.json` and `active-queue-plan.json` for current PID/paths;
the prior literal queue status paths above are historical. The failed acquisition
will not be pooled into the new one. This autonomous fix and its rationale are
in `work/config-study-preflight/operator-decisions.jsonl`.


## Current recovery and single-shot queue

Full LFM S0/S4 each passed ST 152/200 and MT 9/50; all 250 energy records valid.
S4 finished 10:50:09 IST. Export failed at 10:50:33 due to a relative path used
with absolute ROOT.relative_to. The partial export was preserved as
`_FAILED_export_path`; path normalization repaired export and repeat-export
checksum checks passed. No measurement was edited or completed run repeated.
The exact chat/session-limit timestamp is not logged by the benchmark.

An operator-requested heat soak ran 181.3 seconds, ending at thermal state 1 and
97.99 C, in `work/config-study-soaks/20261120-111526/`; it is not a scored task
or proof of stability. The next pre-inference admission failed because brightness
returned to 0.0625. Setup now resets and records brightness immediately before
admission/model load. That failed attempt is preserved. Root checks passed after
repair; the ST-only scope change passed 128 tests (5 skips) and Ruff.

Current queue receipt: `work/config-study-preflight/active-queue-plan.json`.
Current plan: `work/config-study-queues/20261120-112506-single-shot-KV/plan.json`.
Remaining LFM recipes: full KV q8 + FA, full KV q4 + FA, context-only 8K.
Then Qwen/Nemotron each S0, S3, S4, full KV q8 + FA, full KV q4 + FA. All new
work is ST200 only; development admission is ST-only too. The previous key-only
admission was stopped through PAUSE after its current scenario, not evaluated.

Completed-file analyses live at `work/config-study-preflight/lfm-time-and-failures.json`
and `lfm-successful-multi-time.json`. MT used ~80.8% of task time. Both MT splits
failed 41/50; timeouts were S0 33/50 and S4 29/50. Successful MT means: S0 84.904 s,
S4 76.564 s (9 successes each). These describe the prior full acquisitions.
Earlier whole-acquisition peak memory includes MT; do not directly compare that
scope with an ST-only peak. Use labelled common ST-prefix observations if needed.

Continue the active agent monitoring loop until explicit operator stop, keep
assumptions/repairs in `work/config-study-preflight/operator-decisions.jsonl`,
and preserve all raw records. A background supervisor does not replace the
operator's requested agent-in-the-loop checks.


## Speculative decoding admitted after operator follow-up

The operator asked about the missing speculative knob. At the q4-KV completion
boundary, a helper requested PAUSE after the configuration completed, preserving
all 200 attempts. No scored run was interrupted to add the feature.

The pinned runtime supports `ngram-simple` prompt/history lookup with exact
source-level target verification and hybrid-context checkpoint rollback. This is
**not neural-draft-model speculation**. Parameters fixed before evaluation:
lookup 3, draft 4, min hits 1; f16 K/V, FA off, 16K, original LFM weights/template,
greedy decoding and ST100 deadline. No new artifact/model was downloaded.

`work/config-study-preflight/spec-equivalence-20261120-122047/` contains paired
control/spec raw outputs and runtime locks for frozen development tasks 003/008.
Decoded content/reasoning/calls matched for both prompts. Runtime counters recorded
164 proposed and 83 accepted tokens across the checks. This small check does not
prove global bitwise equivalence; the algorithm uses target verification and
numerical/runtime differences remain empirically testable. The evidence is bound
to exact model/runtime hashes; evaluation admission rejects reuse for another
recipe/model. No evaluation outcomes chose these parameters.

S1 config: `configs/config-study/m4b-lfm25-s1-ngram-single-dev.json`.
Root suite passed 129 tests with 5 skips; Ruff passed. Per-call counter deltas and
server timing counts are retained in raw task steps/transcripts. Run metadata
also records cumulative proposals, acceptances and verification steps, including
failed calls when the runtime counters report them. Incomplete token/stream
coverage stays disclosed rather than invented. Draft lookup/checkpoint memory
and whole-process energy are included in the existing measurement boundaries.

Current queue receipt remains `work/config-study-preflight/active-queue-plan.json`;
current plan is `work/config-study-queues/20261120-122316-with-speculation/plan.json`.
LFM S1 is first, then context8K and the prior Qwen/Nemotron recipes. **Insert S1
for Qwen and Nemotron after their own per-model greedy-equivalence/activation
checks at a safe boundary**; these are not yet admitted or scheduled. Do not
reuse the LFM evidence, change collector source during an active acquisition,
or omit this pending step when the agent context changes.

Four LFM configurations now have completed ST200 measurements: S0 152/200,
S4 152/200, full KVq8+FA 157/200 and full KVq4+FA 155/200. q4 mean latency was
7.6794 s and mean raw system energy 118.7347 J, all 200 energy records valid.
S1 evaluation has started with positive actual proposal/acceptance counters.
Keep raw records and source snapshots immutable; do not treat the extra context
and precision levels as five distinct intervention types. S5 remains undefined
and LFM native thinking-off remains unsupported.


## LFM speculative ST200 completed; next model admission boundary

The independent S1 `ngram-simple` acquisition completed, exported under
`results/config-study-20261120/m4b/lfm25-S1-ngram3x4-single-execution/`.
The runner's `single_turn_200/summary.json` records 152/200 successes, 16 spurious
calls and 32 wrong calls, with 200/200 valid-energy tasks. Mean latency is
9.949853165149689 s, mean raw PSTR task energy 154.9563934024268 J and raw
J/success 203.88999131898265. Acquisition process-physical-footprint peak is
2249410768 bytes. Runtime totals: 20847 proposed tokens, 7939 accepted tokens,
5214 verification steps, no counter error. These are actual runner files, not
inferred counts or repaired results. The strict aggregate success count equals
S0, but this does not imply per-task or decoded-output identity.

This S1 acquisition is slower and higher-energy than the completed S0 ST200
control; retain thermal/acquisition differences and the no-stability-gate label.
Do not report theoretical speculation savings as measured gains. Target-verified
lookup can have overhead, especially in this hybrid runtime/short-task workload.
Raw trace/transcripts/attempts are untouched and hashed in the compact receipt.

Five LFM settings now have complete ST200 measurements. The context8K screen
is active. A local helper (`pause_at_model_boundary.py`) will request PAUSE after
`lfm25-S2-ctx8K-single` completes; receipt is
`work/config-study-preflight/spec-qwen-boundary.json`. This creates a safe idle
boundary for Qwen's own S1 admission, before resuming its benchmark block. It
never kills a process or changes current task settings. The new generic helper
`check_speculation_model.py` accepts a development config and fresh output path;
it compares the same frozen dev tasks 003/008, and records failures/evidence.
It is prepared but has not been run on Qwen or Nemotron. Nemotron requires its
own later boundary/admission. Do not reuse LFM's check for either model.


## LFM block finished; Qwen S1 independently admitted

Six LFM ST200 acquisitions now have completed reports: S0, S4, full KVq8+FA,
full KVq4+FA, S1 prompt lookup, and context8K. The last is an extra context screen,
not a new basic intervention. Its runner summary records 152/200 successes,
7.8928142619132995 s mean latency, 118.77069868317358 J mean raw task energy,
156.27723510943892 raw J/success, all 200 energy tasks valid, and acquisition
process-footprint peak 2108639368 bytes. Source:
`results/config-study-20261120/m4b/lfm25-S2-ctx8K-single-execution/`.

A task-safe boundary pause completed the LFM block. No model/probe remained
running. Plain system-PATH root tests exposed historical shell-fixture macOS
portability issues (BSD chmod rejects the GNU-style option placement; tar emits
Apple metadata entries). No gold, task or checker was modified. Using the
already installed GNU coreutils and `COPYFILE_DISABLE=1`, all 129 root tests
passed with 5 skips. Exact command:
`COPYFILE_DISABLE=1 PATH="/opt/homebrew/opt/coreutils/libexec/gnubin:$PATH" python3 -m unittest discover -s tests -v`.
Log: `work/config-study-preflight/root-tests-spec-boundary.log`. This environment
adjustment is for legacy unit-test fixtures only; the BFCL benchmark runtime
and frozen source remain unchanged. A plain system-PATH suite must not be
reported as passing without this qualification.

Qwen's paired development check completed independently. Both decoded outputs
matched with speculation off/on. Its runtime reported cumulative 155 proposed,
56 accepted tokens and 39 verification steps across those two calls. This is
development evidence, not evaluation accuracy or a global identity guarantee.
The original records and checker script are copied unchanged with hashes to
`results/config-study-20261120/m4b/admissions/qwen3-8b-S1-ngram3x4/`.
LFM admission evidence is separately archived in the adjacent LFM directory.
Qwen S1 config is `configs/config-study/m4b-qwen3-8b-s1-ngram-single-dev.json`.
The next frozen plan puts it immediately after Qwen S0. Nemotron still needs
its own dev check; schedule a task-safe pause after Qwen's final KVq4 recipe.
See D-099 for the proposed method and its delegated execution status.


## Explicit operator pause: resume Qwen S0 at task 048

The operator requested a temporary stop and continuation later from the same point.
Touched `work/config-study/PAUSE`; the current task finished normally before the
collector stopped. No benchmark process was killed. Qwen S0 paused after 47/200
recorded tasks, 40 successes, with 4 wrong calls, 2 spurious calls and 1 timeout.
All 47 completed tasks have valid energy records; the full configuration remains
incomplete. Do not use its partial means as a completed 200-task result or its
undefined full-configuration J/success as zero.

Raw acquisition:
`work/config-study-queues/20261120-132913-qwen-spec-admitted/execution/01-qwen3-8b-S0-single/evaluation`.
Paused compact report:
`results/config-study-20261120/m4b/qwen3-8b-S0-single-execution/`.
Resume handoff: `work/config-study-preflight/operator-pause-resume.json`, also
copied to `results/config-study-20261120/m4b/operator-pause-20261120.json`.
It contains the exact `run ... --resume` argument vector, lock hash and remaining
queue plan. The next task is `edge1-st-048` (153 remain). Await a new explicit
operator resume instruction before removing PAUSE or launching any process.

The existing passive future-model-boundary helper was stopped after validating
its command/PID. Model, probe, runner and supervisor are stopped. Restore the
watcher only when resuming the supervisor. Preserve the paused compact snapshot;
resumed reports must use a new export name to avoid mutating the frozen partial
archive. Resume appends attempts and creates a new load segment with unchanged
locks; the report keeps this separate from a single independent acquisition.
The six completed LFM configurations stay untouched and need no repetition.


### Resume admission timestamp issue resolved without restarting

A check-only regeneration found that the original runtime-version field includes
a volatile startup log timestamp (the only difference). Direct `run --resume`
would therefore reject an otherwise identical lock. The new external setup
adapter `scripts/resume_mac_config_run.py` compares fresh and original locks,
normalizing only that exact initialization clock prefix. It rejects all other
changes, records the raw old/new version strings and adapter hash in a new receipt,
and passes the original lock to the unchanged runner only after verification.
Original locks, raw attempts, transcripts and frozen collector code remain intact.
The check-only path succeeded with PAUSE still present; no model inference resumed.
See D-100. The handoff's resume command now uses this adapter with `--execute`,
which is authorized only after the operator explicitly asks to resume.

Root validation: 132 tests passed, 5 skipped using the documented Mac shell-fixture
environment; log `work/config-study-preflight/root-tests-pause-resume.log`.
The three added tests reject identity/message changes while allowing only the
known startup timestamp variation. Ruff format/check passed on the adapter/tests.
All processes remain stopped. Keep the paused export unchanged when resuming and
write later resumed reports to a different compact export name.


## Scope narrowed while paused

Operator: focus on LFM and Qwen, leave Nemotron. No further Nemotron admission
or evaluation is scheduled. A new pending plan filters it out without editing
the historical frozen plan. The local resume handoff points to
`work/config-study-preflight/lfm-qwen-only-pending-plan.json`. Keep PAUSE present
until an explicit resume request. The six completed LFM acquisitions and paused
Qwen S0 records remain unchanged.


## Authorized LFM-first restart and battery admission wait

Operator resumed: LFM all feasible configurations first, then Qwen; Nemotron is
excluded. Predeclared five candidates in
`configs/config-study/lfm-mixtures-20261120-183703/draft-plan.json`, each with
latency/energy/memory/accuracy hypotheses before evaluation. S1+FA, S1+KVq8+FA
and S1+ctx8K+FA passed paired dev checks. S1+KVq4+FA mismatched dev003 (dev008
matched), so it is preserved and not evaluated; no parameters were tuned to fix it.
The admitted queue contains those three mixtures plus a context8K+FA matched
control. Native thinking off and undefined S5 are still not feasible LFM recipes.

The initial queue emitted an alert and stopped before inference: AC was connected
but battery was 65% charging instead of the required 100%. Preserve its directory
as `execution_FAILED_battery_admission`. A preparation controller waits for full
charge while honoring PAUSE, then launches a fresh output directory under work/.
No measured task was started or repaired. The earlier statement that the queue
had started meant the supervisor launch; admission prevented scored execution.
The controller continues Qwen's existing acquisition only after the LFM block,
retaining its original lock and writing resumed output to a new compact name.
No downloads, installs, NVIDIA work or parallel model tasks are scheduled.


## Operator allows charging: start LFM without battery wait

D-101 supersedes the 100%-battery wait for newly frozen configs only. Added an
explicit authorized `power_protocol` opt-in, preserved AC/brightness admission,
and added the power regime to split summaries. Real battery readings remain
unchanged; charging power is included in raw PSTR. Root tests and Ruff passed.
No full-battery acquisition is rewritten. The earlier Qwen47 snapshot remains
preserved; changed charging protocol/source requires fresh Qwen ST200 output.
Controller runs admitted LFM recipes serially, then Qwen charging configs.


## Continue after operator charged battery

Operator requested continuation; observed AC at 99%, not charging. Earlier LFM
H1 processes were absent with 32 task_end records and unfinished task033. Preserve
that entire archive as `execution_FAILED_interrupted_process` with an explicit
exclusion sidecar; do not change its collecting metadata or raw records. Restart
a fresh independent H1 ST200 using unchanged locked recipe, followed by the other
admitted LFM recipes and then Qwen. New campaign controller is detached with
stdio redirected; receipt `work/config-study-preflight/active-campaign-controller.json`.
AC-charging-allowed authorization remains in configs; actual battery readings
are recorded, including the current non-charging condition. No completed LFM
acquisition is rerun and no Nemotron task is scheduled.


## H1 complete; H2 active

LFM speculation+FA completed 200 tasks, 152 successes, all 200 energy-valid.
Runner summary: mean latency 9.71191527724266 s, mean raw PSTR task energy
163.56314218706396 J, raw J/success 215.21466077245256, process physical-footprint
peak 2245314744 bytes. Runtime accepted 8192 of 21579 proposed tokens across
5397 verification steps, no counter error. Export hashes verified. Source:
`results/config-study-20261120/m4b/lfm25-H1-spec-FA-single-execution/`.
This is the new charging-allowed protocol; do not attribute differences versus
old full-battery acquisitions solely to inference settings. Actual start was
AC/99%, not charging; subsequent samples/admission audits recorded finishing
charge. Early thermal settling remains reported. H2 speculation+KVq8+FA is
now active. Six earlier LFM configurations plus H1 are complete; three admitted
LFM recipes remain including H2. The q4 speculative mismatch remains unadmitted.


## H2 complete; context8K+FA control next

Source `results/config-study-20261120/m4b/lfm25-H2-spec-KVq8-FA-single-execution/single_turn_200/summary.json` records 156/200 successes, all 200 energy tasks valid. Mean latency 10.02460828781128 s; mean raw PSTR energy 154.04365015084193 J; raw J/success 197.49185916774604. Process footprint peak 2121533528 bytes. Speculation counters and actual failures retained in the runner summary; compact receipt hashes verified. Power protocol allows charging, while actual audits observed AC/full battery. Eight LFM ST200 configurations are now complete. The C1 context8K+FA matched control is being admitted, then H4 speculation+ctx8K+FA. No q4 speculation evaluation was run.


## Context8K+FA control complete; final LFM mixture active

Source `results/config-study-20261120/m4b/lfm25-C1-ctx8K-FA-single-execution/single_turn_200/summary.json` records 152/200 successes with all 200 energy tasks valid. Mean latency 7.726592744588852 s; mean raw PSTR energy 117.22220972304669 J; raw J/success 154.23974963558774. Process footprint peak 2106787928 bytes. Receipt hashes verified. Nine LFM ST200 configurations are complete. H4 speculation+ctx8K+FA is being admitted and is the last admitted LFM recipe before Qwen. Charging-allowed protocol and actual AC/full-battery observations remain distinct metadata.


## LFM admitted block complete; Qwen next

Ten LFM ST200 configurations are complete, each with 200 valid-energy tasks.
Final H4 source `results/config-study-20261120/m4b/lfm25-H4-spec-ctx8K-FA-single-execution/single_turn_200/summary.json`: 152/200 passed, mean latency 10.126948291063309 s, mean raw PSTR energy 156.17472149074254 J, raw J/success 205.4930545930823, process footprint peak 2115242072 bytes. All compact receipt hashes verified. Q4 speculation remains a dev equivalence failure, not an evaluation score. LFM thinking-off and undefined S5 remain unsupported/deferred; ten configurations do not mean ten distinct basic knobs.

At the final LFM boundary PAUSE was requested only after completion, allowing
Git checkpoint with no model/probe running. The next launch receipt is
`work/config-study-preflight/qwen-next-launch.json`. Qwen uses a fresh ST200
charging-authorized acquisition: preserve its prior47 full-battery frozen
snapshot, do not append a changed source/power lock. Operator is informed.
Current order: S0, S1 prompt lookup, S3 native thinking-off, S4 FA, full KVq8+FA,
full KVq4+FA. No Nemotron or multi-turn work is scheduled.


## Preserve old Qwen47 export under distinct paused name

Renamed only the compact directory from `qwen3-8b-S0-single-execution` to
`qwen3-8b-S0-single-execution_PAUSED_47` so the active fresh run can export at its
predeclared target without collision. Every file hash before/after matches.
Original records and frozen receipt contents remain untouched; machine-readable
`results/config-study-20261120/m4b/archive-relocations.json` maps the historical
path to the preserved snapshot. The old raw acquisition path is unchanged.
This is not a reclassification, repair or pooling of its partial measurements.


## AC power lost during Qwen reference

Audit `work/config-study-preflight/qwen-S0-health-1795195197.json` observed
Battery Power, discharging, during AC-required Qwen S0. Touched PAUSE so current
task finishes, no process killed. Added an explicit exclusion sidecar to the
acquisition because unplug time is unknown; do not report its energy as clean
AC. Raw attempts/traces remain preserved. Blocker receipt:
`work/config-study-preflight/ac-power-blocker.json`. Reconnect AC before any
new scored task. Charging is allowed; battery-only operation is not authorized.


## Charger restored; preserve excluded71 Qwen acquisition and retry

Operator confirmed charger reconnected; verified AC/full battery. Qwen stopped
after 71 recorded tasks, 57 passed. Because a battery-power interval occurred
with unknown onset, its runner report explicitly excludes energy and comparison.
Preserve raw folder as `evaluation_FAILED_AC_power` and compact export as
`qwen3-8b-S0-single-execution_FAILED_AC_power`. Relocations are recorded without
changing raw attempts, results or receipt contents. Fresh identical ST200 Qwen
reference retries under restored AC; six completed LFM controls and four LFM
additions remain untouched. Do not promote this excluded partial acquisition.


## Fresh Qwen AC retry active; frequent power watchdog

After verified charger reconnection, launched the identical frozen Qwen queue
in `work/config-study-queues/qwen-ac-retry-1795195399/execution/`. The active
queue receipt is authoritative. Development admission passed; evaluation starts
from ST001 as a fresh independent acquisition. No excluded71 or old47 record
is pooled into this run. External helper `watch_ac_power.py` records real pmset
readings every15 seconds and touches PAUSE on AC loss; it never kills a task.
Its receipt is `work/config-study-preflight/active-ac-watchdog.json`. The helper
exits on any PAUSE and must be relaunched after an authorized resume/checkpoint.
It complements, rather than replaces, active-agent health checks. No frozen
collector source was changed to add this watchdog.


## Operator reduces model usage: background polling instead of chat loop

Operator requested polling to reduce conversation-limit usage. Stop foreground
model/tool polling and minute-by-minute messages. Detached Python health checks
now run every5 minutes, logging `background-health-latest.json` and
`background-health-polls.jsonl` under work/config-study-preflight. They use no
model/API calls. AC watchdog remains at15 seconds for physical admission safety;
serial benchmark supervisor continues. Existing runner/queue alerts cover stops
and completion after probe exit. Poller requests only task-safe PAUSE on stale
heartbeat/task/probe; it does not kill or fix measurements. Human/agent input
is needed to diagnose a blocker; no automatic model turn is promised.


## Operator requests five-minute chat polling

Supersedes background-only polling: keep the chat turn open, wait interruptibly
for5 minutes between model check-ins, then inspect progress/health and report
briefly. Stop the detached5-minute health poller only. Benchmark supervisor and
15-second AC safety watchdog remain active. No minute-by-minute chat loop.


## Operator pauses current Qwen at101; same-lock resume supported

Explicit temporary pause requested. PAUSE finished current task and stopped
model/probe/supervisor. Current clean-AC Qwen S0 has101 recorded tasks,82 passed,
next ST102 (99 remaining). Same configuration, source and power policy remain
locked, so use the timestamp-normalizing resume adapter after a new operator go;
no completed task needs repeating. Resume records a separate load segment and
reports must retain that distinction. Handoff:
`work/config-study-preflight/operator-pause-current.json`, copied under results/.
AC watchdog exits on PAUSE; restart it after an authorized resume. Keep five-minute
chat check-ins when active. No automatic restart based on elapsed time.


## 21 November: operator heat soak and same-lock Qwen continuation

Explicit request to heat the machine briefly and continue. AC/full battery
verified and resume admission passed. Unscored Qwen dev-only heat soak completed
in187.51277017593384 s, thermal state1, mean74.55 C / max78.18 C; source
`work/config-study-soaks/20261121-000129/soak.json`. All soak processes stopped
before evaluation. Resumed exact frozen Qwen S0 at ST102; no task repeated.
Second load segment remains identified separately; do not claim a single
independent acquisition or pool energy/J per success across loads. Preserve
paused101 compact archive; resumed export has a distinct name. The new active
queue receipt identifies resume/supervisor PIDs and remaining Qwen-only plan.
AC watchdog restarted, chat check-ins every5 minutes. No NVIDIA or MT work.


## Qwen reference ST200 complete across two load segments

Source `results/config-study-20261120/m4b/qwen3-8b-S0-single-resumed-qwen-resume-1795199746/single_turn_200/summary.json`:162/200 passed,7 timeouts,9 spurious calls,22 wrong calls; all200 energy-valid. Runner mean latency35.47382210969925s and mean raw energy515.9870741203927J are task observations across two loads; not a single independent acquisition. Combined raw J/success remains null. The resumed acquisition memory field covers the latest load, not a synthesized whole-study peak. Preserve the earlier101 snapshot and each segment. Receipt hashes verified. Eleven configurations have completed their scheduled tasks,10LFM plus1Qwen. Idle checkpoint then continue Qwen S1,S3,S4,fullKVq8+FA,fullKVq4+FA, no Nemotron orMT.


## Stop after current Qwen S1 configuration — operator request

Operator requested finish all tasks of current configuration, then stop and
notify. Current config Qwen S1 ngram3x4; completion-boundary helper will touch
PAUSE only after run state complete. Keep task/probe running until then, no
next config. After probe closes and report/export completes, send audible Mac
notification, commit/push with nothing running, report final metrics and end
the chat loop. Do not continue to S3 without a new operator go. Receipt:
`work/config-study-preflight/stop-after-current-config.json`.


## Qwen speculative42 excluded on second AC interruption; final-only retry

AC watchdog observed Battery Power at1795205032 and paused at42tasks/35passed.
Raw and compact directories preserved with FAILED_AC_power suffixes. Report
already excludes energy and comparison. Current AC/full battery restored.
Operator requested finish only this config then stop/notify; next retry plan
contains only S1, noS3 or later recipe. Do not claim42tasks as complete. Preserve
all failures; no pooling with retry. Plan receipt: pending-spec-retry.json.


## Requested progress commit during Qwen S1

Status-only checkpoint `results/config-study-20261120/m4b/progress-checkpoints/qwen-spec-1795212483.json` records 162/200 attempts, 123 successes at its timestamp. No live trace integration or final energy claim. Original raw acquisition and collector remain untouched. The queue contains S1 only; complete it, notify audibly after probe exit, save final report and stop. Eleven other configurations are complete. Excluded42-task S1 power-deviation export is preserved separately. Local Git checkpoint authorized by operator; do not push while measurements are active.


## Final operator stop and analysis handoff

Operator stopped remaining configs and requested a new Markdown for another
agent. PAUSE completed current task; S1 stopped at189/200,147passed, all189
energy-valid.11 tasks missing. All models/probes/queues stopped. Do not continue
S1 or launch any remaining recipe without a new go. The earlier finish-S1-only
request is superseded. `BENCHMARK_HANDOFF.md` inventories11 complete configs,
all partial snapshots and excluded runs, exact raw/compact paths, independent
knob coverage gaps and analysis limitations. Current partial export hashes
verified; complete and partial results remain separate. No results altered.
