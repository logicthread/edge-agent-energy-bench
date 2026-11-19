# Edge BFCL 300 — configuration study v1

**Historical version:** future configuration-study runs now use the physical
[Edge BFCL 250](../edge_bfcl_250/README.md) dataset (D-094). Files here remain frozen
for earlier provenance; the original composition and contract are recorded below.

This is the active workload for the next edge-model configuration study:
**200 short single-turn tasks and 100 multi-turn scenarios**. The previous
`benchmarks/phase1/` and `benchmarks/edge_tasks/` remain historical records;
do not use them or combine their scores with this study.

## Composition

| Single-turn category | Tasks |
|---|---:|
| Simple Python / live simple | 30 / 30 |
| Multiple function selection / live multiple | 25 / 35 |
| Parallel calls / live parallel | 20 / 5 |
| Parallel multiple / live parallel multiple | 20 / 5 |
| Irrelevance / live irrelevance | 12 / 18 |
| **Total** | **200** |

| Multi-turn category | Scenarios |
|---|---:|
| Base | 34 |
| Missing function | 33 |
| Missing parameter | 33 |
| **Total** | **100** |

Each single-turn item has exactly one user message, optional upstream system
instructions, no assistant history, and at most 800 UTF-8 bytes of user text.
Function schemas add input tokens. Each multi-turn scenario has at least two
actual user turns; empty-message tool-restoration steps are counted separately.
The distribution is recorded in `manifest.json`.

Two additional **20-task development splits** are for parser/template checks,
configuration screening and runtime calibration, outside the 300-task evaluation.
No underlying multi-turn scenario repeats across these four new splits.

## Provenance and limitations

Tasks, schemas, simulator initialization and gold answers come from the pinned
official `bfcl-eval==2026.3.23` source archive, not generated examples or an LLM
judge. `selection-policy.json` fixes the seed, quotas and eligibility rules.
`manifest.json` records upstream and output SHA-256 hashes; `exclusions.json`
explains rejected candidates. This is a custom BFCL subset, **not an official
BFCL leaderboard score**. See [NOTICE.md](NOTICE.md) for attribution.

Historical tasks are excluded using a frozen metadata-only ID/fingerprint list;
the builder does not depend on the old benchmark's code, prompts or answers.
**No old source IDs or exact task payloads are reused.** However, the pinned
release has only 200 underlying multi-turn scenarios, 160 previously sampled.
Consequently, 40 evaluation scenarios are historically unused and 60 are fresh
variants of previously sampled scenarios. All 20 development scenarios also
overlap historically at scenario level. See `overlap-audit.json`; this is not a
wholly unseen holdout. Report the 40-scenario stratum separately if assessing
sensitivity to historical exposure. Published BFCL data may also occur in model
training data; absence from our earlier tests does not establish noncontamination.

## Offline execution and model inputs

Single-turn calls are graded structurally; they do not contact their described
services. Multi-turn functions run in BFCL's local simulated APIs for files,
messages, social posts, tickets, math, trading, travel and vehicles. A `live_*`
category denotes collected examples, not a requirement for live services.
No web search, live API keys, tau2 telecom, remote judge or network is needed
after dependencies and models have been installed.

Use the explicit loader; it never falls back to a historical split:

```python
from benchmarks.edge_bfcl_300.dataset import load_split, prompt_for_turn

tasks = load_split("multi_turn_100")
current = prompt_for_turn(tasks[0], turn=0)
# Give the model only current["messages"] and current["functions"].
```

Answers live separately in `answers/`, keyed by task/source IDs. The evaluator
may request `include_answers=True`. Never serialize an entire task record into
a model prompt: `item` contains private simulator state and future turns.
Maintain conversation/tool-result history in the adapter. Respect withheld
functions and introduce them only at their scheduled step. An empty-message
step restores tools without inventing a new user message. Preserve upstream
system instructions when composing the runtime template.

**The historical `harness.phase1.runner` still selects its old datasets. Do not
run it unchanged for this study.** This delivery provides the new dataset and
loader, not a completed new configuration-study runner. Runtime adapters must
explicitly use this loader and verify the manifest before collecting results.

## Scoring and measurement contract

- Single-turn: official BFCL Python AST checker, including allowed parameter
  alternatives, call multiplicity and parallel semantics. Irrelevance succeeds
  only with no executable tool call. A parser failure is not valid abstention.
- Multi-turn: require both official `multi_turn_checker` (state and execution
  responses) and `multi_turn_irrelevance_checker` (no calls on abstention steps).
  Success is for the complete scenario; partial turn completion is diagnostic.
- Report success/200 and success/100 separately, with category breakdowns and
  confidence intervals. Keep the task order and limits identical across configs.
  Do not tune configurations using evaluation answers or model outcomes.
- Record whole-attempt latency, energy and peak memory, including failed
  attempts; amortized J/success is total attempted energy / successful tasks.
  Report mean, median and p90 latency/energy, and keep device energy boundaries
  separate. Mark timeouts, invalid outputs, OOM and context overflow explicitly.
- Context capacity is an experimental knob. Do not truncate prompts silently.
  Preflight actual runtime templates and reserve generation space. Static token
  profiles omit generated tool/assistant history and cannot prove a trajectory
  fits. Compare common feasible settings and report failures at smaller budgets.

## Validate and reproduce

Run from the repository root. Loading and structural validation use only Python's
standard library. GPU inference is not needed:

```bash
python3 -m benchmarks.edge_bfcl_300.validate
python3 -m unittest tests.test_edge_bfcl_300 -v
```

To rebuild, obtain the source archive from the pinned PyPI release. The local
ignored cache is currently `artifacts/rtx-session-20261027/bfcl_eval-2026.3.23.tar.gz`.
The builder rejects any archive with a different checksum. Rebuild to a separate
directory, or check byte identity without changing the frozen files:

```bash
python3 -m benchmarks.edge_bfcl_300.validate \
  --source-archive artifacts/rtx-session-20261027/bfcl_eval-2026.3.23.tar.gz
python3 -m benchmarks.edge_bfcl_300.build --source-archive /path/to/archive.tar.gz \
  --output work/rebuilt-edge-bfcl-300
```

For official checker replay, use a separate CPU grading environment with the
pinned BFCL package and its dependencies installed by the user:

```bash
python3 -m venv .venv-grading
.venv-grading/bin/python -m pip install bfcl-eval==2026.3.23
.venv-grading/bin/python -m benchmarks.edge_bfcl_300.replay_gold \
  --report work/edge-bfcl-300-gold-replay.json
```

`validation/gold-replay.json` records gold self-replay, not model accuracy or
independent proof of prompt correctness. It also checks rejection of three
deliberately wrong traces: an unknown function, omitted required calls, and a
call on an abstention turn. The actual checker environment is recorded in
`validation/checker-environment.json`; its cached NumPy version differs from the
upstream dependency pin, so replay again in the deployment environment.
`validation/structure.json` records
isolation and byte-identical reconstruction. `validation/token-lengths.json`
profiles all five locally staged tokenizer files, with tokenizer hashes and
mean/median/p90/min/max counts. To profile another local tokenizer, install
`tokenizers` in the chosen environment and run:

```bash
python3 -m benchmarks.edge_bfcl_300.profile_tokens \
  --tokenizer ModelName=/path/to/tokenizer.json \
  --report work/edge-bfcl-300-token-lengths.json
```

No weights, credentials, dependencies or environments are part of this dataset.
