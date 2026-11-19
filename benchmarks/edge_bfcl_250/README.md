# Edge BFCL 250 — active configuration-study workload

This physical dataset supersedes the 300-task version for future acquisitions
(D-094). It contains **200 single-turn tasks and 50 complete multi-turn scenarios**,
plus unchanged **20+20 development tasks**. The runner explicitly imports this
package. The parent `benchmarks/edge_bfcl_300/` remains intact for historical runs.

| Evaluation split | Count | Composition | Whole-task deadline |
|---|---:|---|---:|
| `single_turn_200` | 200 | Parent single-turn composition unchanged | 100 s |
| `multi_turn_50` | 50 | 17 base, 17 missing-function, 16 missing-parameter | 150 s |

Task files and aligned answer files are materialized here, not selected only at
runtime. Every retained JSONL line is byte-identical to its parent. Tasks, gold,
templates, scoring semantics and safe turn exposure were not rewritten. Dataset
identity is `edge-bfcl-250-v1`; old and new protocols must not be pooled.

## Selection and provenance

`selection-policy.json` fixes SHA-256 ranking of seed + task ID within category
and historical-overlap strata, followed by retaining parent task order. No model
outcomes or gold content select the tasks. The 50 include **20 historically unused
scenarios and 30 variants of previously sampled scenarios**; report that stratum
separately. This is not a wholly unseen holdout or an official BFCL leaderboard.
`manifest.json` records ordered IDs, quotas, exact file hashes, pinned upstream
provenance and the parent manifest hash. Attribution and license are included.

## Execution and scoring

Use `load_split` and `prompt_for_turn` from this package. Only current visible
messages and offered functions reach the model. Keep IDs, gold, future turns,
private initialization and category metadata outside prompts. Preserve empty
tool-restoration steps. The simulator/tools and official checkers run locally;
no model downloads, network services or external judge are needed by these checks.

Report **success/200** and **success/50** separately, with separate energy and
latency distributions and category/timeout breakdowns. Single-turn uses official
AST/no-call grading; multi-turn requires official state/response and irrelevance
checks. Timeout means failure for the complete task, including all turns, model
calls, tools and grading. Bounded cleanup can add overhead. Report success within
each split's deadline, with identical limits across configurations. Do not use
the 150-second budget separately for each user turn. Configuration peak process
memory remains acquisition metadata, not a per-task distribution.

## Verify and reproduce

```sh
python3 -m benchmarks.edge_bfcl_250.validate
python3 -m unittest tests.test_edge_bfcl_250 -v
.venv-bfcl/bin/python -m benchmarks.edge_bfcl_250.replay_gold \
  --report work/config-study-preflight/edge250-gold-replay.json
python3 -m benchmarks.edge_bfcl_250.build --output work/rebuilt-edge-bfcl-250
```

The builder reads the frozen local parent and refuses to overwrite a completed
dataset. Validation checks exact retained payload bytes, split sizes, answer
alignment, task/scenario isolation and the historical-overlap disclosure. Gold
replay passed **290/290** (250 evaluation + 40 development), with all three wrong
controls rejected, in the installed pinned BFCL environment. These are checker
checks, not model accuracy. See `validation/` for receipts.

The collector config is `configs/config-study/m4b-nemotron-q4-dev-250.json`.
Development controls are implemented; the full knob matrix and final evaluation
admission remain incomplete. Ask the operator before launching any final
evaluation, including this reduced 250-task set.
