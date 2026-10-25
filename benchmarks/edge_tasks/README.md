# Short-context edge tool-use benchmark

Current artifact: **200-task candidate v1**, exactly 50 each for `formatting`,
`workspace`, `multi_turn` and `rejection`, in `tasks-200.json`. The original
`sample-20.json` is preserved unchanged. All 200 gold answers pass the scorer;
all 50 workspace references also pass executable disposable-fixture checks.
These checks validate the artifacts and references, not general real-world agent ability.

Dataset SHA-256: `cbb8f49062b98a5653f3c1f5679b99470f150c6090c4b66e641dc708be40657d`.
Workspace-fixture SHA-256: `cad079324bb0bcc31b9bd9b350706acd3dd0deea2a447a7c28e0f167df4e859e`.

Each task has only `task_id`, `category`, `prompt` and `expected`. Feed only the
prompt to a model; task IDs, categories and expected answers are evaluation metadata.
Prompts are offline and self-contained. All tool-routing tasks use the same error
contract, including successful cases, to reduce accidental rejection-label cues.
The history tasks serialize prior turns into one prompt; they measure context
tracking, not interactive tool execution over a long agent trajectory.

## Validation

```bash
python3 scripts/validate_edge_tasks.py benchmarks/edge_tasks/sample-20.json --size 20
python3 scripts/validate_edge_tasks.py benchmarks/edge_tasks/tasks-200.json --size 200
python3 -m unittest discover -s tests -p 'test_edge_tasks.py' -v
```

The validator checks strict JSON, fields, IDs, exact counts, category balance,
duplicate prompts and text-only constraints. The tests execute only the known
gold commands in temporary directories/databases and check expected effects.
The full set has 75–149 prompt tokens across seven historical local tokenizers,
without special tokens/chat templates. MiniCPM5-2B reports 78–140 raw tokens and
91–153 including its chat template. Weights are not loaded for these audits.
Other tokenizers/templates can produce different counts and must be recorded.
`build_dataset.py` reproduces the full set and fixture metadata without model calls.

## Scoring and energy protocol for the complete release

- Task accuracy is `100 * successful_tasks / scheduled_tasks`; report category
  accuracy and uncertainty alongside the overall percentage. Invalid output,
  unsupported calls and missing/timeout responses are failures. Keep the planned
  task denominator fixed; do not quietly drop hard cases.
- Compare parsed JSON structurally, ignoring key order/whitespace but rejecting
  duplicate keys, extra keys, wrong booleans/types and unwanted prose. Preserve
  required array ordering. Do not use an LLM judge for these deterministic answers.
- Workspace gold strings are executable references. A fixture-based scorer should
  check allowed syntax, stdout/results, side effects and untouched files in a
  restricted disposable execution environment, accepting equivalent correct code
  when it meets the prompt. The current runner checks 11 SQLite tasks in bounded
  read-only in-memory databases, 11 regex tasks with bounded POSIX ERE checks, and
  28 Bash/Git tasks using canonical syntax/token contracts. Those 28 checks are
  stricter than complete command semantic equivalence. Generated shell is never
  executed on the host; no general shell sandbox is provided.
- Use the same frozen task/prompt hashes, chat template, decoding settings, output
  limit, timeout policy, batch size and energy interval for each model/precision.
  Start each task with fresh conversation state; all supplied history is in its
  prompt. Do not truncate serialized JSON or modify tasks after looking at scores.
- Report J/attempt and per-category energy, plus `total_valid_attempt_energy /
  successful_tasks` as amortized J/success (undefined when zero successes). Include
  failed attempts in that energy numerator. Keep energy validity and missing-counter
  coverage separate from accuracy failures. Do not report model-load energy as
  steady inference energy. Define model-only versus tool-inclusive boundaries.
- Repeating the same tasks improves timing/energy estimates, not the number of
  independent accuracy questions. Freeze independent development examples before
  completing the held-out set. Public preview tasks should be reported as such;
  keep the final test set out of prompt/recipe tuning.

The current project direction uses **uniform quantization**. Mixed-layer policy
search is deferred. Use `scripts/run_agentic_uniform.py` for bounded BF16/NF4 runs
with exact dataset/model/source identities, raw responses, per-category accuracy,
latency, GPU-device energy and memory. See `docs/integration/CURRENT_STUDY.md`.
An always-reject baseline scores 25%; interpret overall accuracy alongside category
results. This custom dataset's score is not BFCL or tau-bench accuracy.

## Existing benchmark sources

[BFCL](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/README.md)
is a suitable candidate for offline function-selection and irrelevance subsets;
its dataset README declares Apache-2.0. [ToolSandbox](https://github.com/apple-aiml-research/ToolSandbox)
provides stateful tool-use methodology, but its interactive simulator/search setup
does not directly satisfy this short offline snapshot format. Its Apple license
is distinct; inspect original notices before redistributing any source material.

This dataset contains original scenarios, not copied benchmark rows. External
sources are design references only. Any future imported/adapted items need a
separate provenance manifest recording source commit, item ID, license and
transformations. A modified subset is not an official BFCL or ToolSandbox score.
