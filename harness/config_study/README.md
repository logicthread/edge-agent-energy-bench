# Edge BFCL configuration-study collector

This is a new Apple collector with separate development and frozen evaluation
admission. It explicitly loads the new
Edge BFCL development splits. The historical Phase 1 runner and its measurements
are preserved. Final evaluation is blocked until development selection and the
configuration matrix are frozen. The active campaign is Mac-only; NVIDIA
benchmarking is complete and has no pending validation or booking dependency
here. Speculation and the unspecified S5 transformation are not implemented.
The operator explicitly authorized benchmarking on 20 November 2026 with
"start benchmarking now". Each evaluation recipe still requires a completed
development admission and immutable selection manifest. Do not ask for the same
launch approval again or silently admit unsupported settings.

Operator alerts use local Notification Center banners plus three Glass chimes:
`python3 -m harness.config_study.notifications --message "Input needed: ..."`.
The `run` command alerts on a failed/paused acquisition or setup exception,
after the energy probe exits. Agents also use it for decisions that block work.
Keep audio/notification activity outside measured windows. Output mute, audio
routing and notification preferences affect delivery; settings are not changed.

## Separate workloads and reports

Each acquisition has independent directories for `dev_single_turn_20` and
`dev_multi_turn_20`. Evaluation will use `single_turn_200` and `multi_turn_50`.
Task attempts, transcripts, derived energy records and summaries stay inside
their respective split directory. Mixed-split statistics are rejected. A
multi-turn item is one complete evolving scenario, including tool execution and
empty tool-restoration steps; its user turns are not independent accuracy tasks.
Tasks execute one at a time through a sequential loop and a single server slot.
The sensor samples concurrently with that one task; it does not run another task.

Each split gets its own strict success count, failure/category counts, latency
and valid task-energy mean/median/p90, coverage, and energy per successful task.
The latter includes failed-attempt energy and is undefined for incomplete
coverage, zero successes, or multiple load segments. Process physical-footprint
memory is a configuration acquisition peak, not a per-task distribution. The
historically unused multi-turn stratum is identified separately.

`timing_projection.json` estimates configuration duration from the separate
development means weighted by 200 and 50, plus observed loaded-run overhead.
Its optional planning margin is not a confidence interval, and a tiny pilot is
not a representative timing sample. Excluded/incomplete acquisitions cannot
supply this projection. An `exclusion.json` receipt invalidates an acquisition
for comparison without editing its raw checker outcomes or transcripts.

Raw task records are append-only JSONL. Reports write separate derived JSON;
they never replace raw attempts. The raw PSTR trace spans the acquisition, with
each task's own start/end boundaries and a declared historical 2.7-second sensor
lag. That lag still needs validation for this deployment. Missing/invalid energy
is excluded with its reason; gaps are not filled. The charging-state idle
reference in `implementation.md` is not automatically subtracted from hot runs.
Small timestamp overlaps are clipped once, at most 5 ms per boundary and 0.1%
of the task window in total (D-092 development policy). Adjustment amounts stay
in the derived records. Larger inconsistencies remain invalid.

## Local development commands

Use the existing runtime, staged weights and pinned BFCL environment. No command
below installs dependencies or downloads models. Start from the repository root.

```sh
python3 -m harness.config_study.runner plan \
  --config configs/config-study/m4b-nemotron-q4-dev-250.json --mode dev

python3 -m harness.config_study.runner run \
  --config configs/config-study/m4b-nemotron-q4-dev-250.json --mode dev \
  --task-ids edge1-dst-003,edge1-dmt-002 \
  --out work/config-study-dev/<new-acquisition>

python3 -m harness.config_study.runner report \
  --out work/config-study-dev/<acquisition>

# Preserve an older report when validating a revised analysis implementation:
python3 -m harness.config_study.runner report \
  --out work/config-study-dev/<acquisition> --analysis-tag timestamp-jitter-v1
```

Omit `--task-ids` for all 20+20 development items. A two-task admission pilot is
not a full development comparison or an evaluation result. Use a fresh output
directory for each independent load/acquisition. Source, artifact, runtime,
template, dataset and checker hashes are locked before inference; changes
require a new acquisition. The adapter verifies native thinking controls for
Nemotron, and LFM's reasoning-only capability with S3 explicitly unsupported.
Other models require their own admission. LFM tied embeddings use the existing
D-065 Metal override; debug startup evidence must prove actual tensor placement.

Conditions require AC power, 100% battery and verified brightness zero. The
recorder runs under `caffeinate -dis`. Effective
context, mmap-disabled loading (`--load-mode none`), FA setting, K/V precision,
Metal offload and template control must be verified before warming. The shared
development warmup gate records throughput, temperature and sampled power in
blocks; it has a finite cap and fails rather than admitting unstable data. Its
cap is checked between completed blocks, so the last block can overrun it. The
initial thresholds are not a validated evaluation protocol. There is no
scheduled cooldown or concurrent stress workload.

```sh
touch work/config-study/PAUSE
```

Pause completes the current scored task before stopping. During warmup it stops
between model calls. Do not kill the collector or model server to pause it.
After the collector exits, remove this study's PAUSE file to resume using the
same `run` arguments plus `--resume`. Resume requires identical locks and records
a new load segment. Reports retain that distinction and do not pool resumed
segments into an independent acquisition. Do not remove historical campaigns'
pause files. Completed acquisitions cannot be resumed.

The 12-GiB development budget is checked using kernel process physical-footprint
observations after load and around model calls; it is not a hard allocation
limit or a continuous GPU-memory sampler. Resource/runtime failures stop further
tasks after recording the failure. Load/warmup events remain separate from task
windows. Keep measurement failures and original logs for investigation.

## Verification

```sh
python3 -m unittest tests.test_config_study -v
python3 -m benchmarks.edge_bfcl_250.validate
```

Known-input checks cover split isolation, failed-attempt cost, invalid coverage,
lag integration, task-wide deadlines, visible-only prompting, empty restoration
steps, malformed abstention and thermal-probe setup. These checks do not
establish runtime/sensor compatibility. Record live admission and development
outcomes separately before opening final evaluation.

## Current deadline and scheduling projection

D-094 selects a physical 200+50 workload and whole-task deadlines of 100 seconds
for single-turn and 150 seconds for a complete multi-turn scenario. The original
300-task dataset and v1/900-second and v2/uniform-100-second configs are historical.
Use `m4b-nemotron-q4-dev-250.json`, study `edge-bfcl-250-v1`, for new development.
The old config files are not admitted by the current collector. Timeouts are
failures and may reduce accuracy. Bounded cleanup is outside the deadline. The
operator's launch authorization is recorded; each recipe still needs its freeze.

A scheduling-only calculation can use the previous admitted development timings:

```sh
python3 -m harness.config_study.runner project-timeout \
  --source-analysis work/config-study-dev/<acquisition>/analysis/<tag> \
  --task-timeout-s 100 --multi-turn-timeout-s 150 --out work/config-study-preflight/<new-projection>.json
```

This caps each observed duration before averaging separately within each split.
It writes a new file exclusively, preserves input/source hashes, and does not
change past outcomes or energy. A tiny selected pilot is not representative.

## Freeze an admitted reference before evaluation

The `freeze` command requires a completed development acquisition, actual
effective-setting verification, stable warmup, complete task/energy coverage in
both dev splits, matching artifact hashes and recorded launch authorization.
Task mistakes/limits remain recorded; infrastructure failures cannot be admitted.
It copies compact admission evidence and writes new immutable config/selection
files. Evaluation rejects modified configs, changed evidence or dataset hashes.
Only this exact recipe is frozen; other interventions require their own
development selection. A small runtime pilot does not establish accuracy or
guarantee that all evaluation trajectories fit context/time limits.

```sh
python3 -m harness.config_study.runner freeze \
  --config configs/config-study/m4b-lfm25-qad-q4-dev-250.json \
  --source-acquisition work/config-study-dev/<completed-lfm-admission> \
  --out configs/config-study/m4b-lfm25-qad-q4-eval-250.json \
  --selection-out configs/config-study/selections/lfm25-s0-v1.json \
  --evidence-out results/config-study-dev-20261120/m4b/<new-lfm-evidence> \
  --operator-authorization '2026-11-20: start benchmarking now'
```
