# Phase 1 benchmark: runtime budget and technical review

Reviewed repository head `14bca7917a0ac75ddde682e9c3a14602e360832f`, including
teammate revision `b8fdf97`. This review does not change frozen tasks, recipes or
measurement code, and does not use the server. Machine-readable evidence is in
`audit.json`; explicit timing assumptions are in `runtime-scenarios.csv`.

## Time for one configuration

**Provision roughly two hours for one full 400-task pass on the RTX initially.**
This is a scheduling allowance, not a measured runtime or a guarantee. A fast
configuration could finish in under an hour; a slow one can require several hours.
The Phase 1 adapter has not yet produced real-model timings, so assigning precise
times to individual models/quantizations would be unsupported.

The final set contains 200 single-turn BFCL tasks, 150 BFCL multi-turn tasks and
50 telecom tasks. The 150 BFCL multi-turn tasks alone contain 643 scripted user
turns and 864 reference tool calls. A tool call is not necessarily a separate
generation: batching independent calls, recovery steps, final responses and cache
reuse change the actual number and cost of model requests.

Use whole-trajectory average times, including tool execution and retries:

`T = setup + 200*t_single + 60*t_base + 45*t_miss_func + 45*t_miss_param + 50*t_telecom`

Illustrative assumptions, with the three BFCL multi-turn means collapsed:

| Scenario | Single-turn task | BFCL multi-turn task | Telecom task | 400-task loop |
| --- | ---: | ---: | ---: | ---: |
| Fast | 1 s | 8 s | 20 s | 40 min |
| Planning allowance | 2 s | 20 s | 60 s | 107 min |
| Slow | 5 s | 45 s | 120 s | 229 min |

These are scenarios, not speed measurements or confidence bounds. They exclude
downloads, conversion, dependency setup, checkpoint admission and initial thermal
conditioning. The referenced M4 `B_soak` code starts with 20 minutes and can add
another 20; no equivalent verified RTX stabilization gate is present. Do not use
the earlier 2.8–5.2 minute short-task results to predict this suite.

The next useful measurement is a dev/calibration run on each actual backend.
The current telecom dev set is insufficient for timing the hardest final tasks:
all 10 dev tickets have one fault, whereas the final tickets have 2–9, median 4.
Add a separately frozen calibration set from unused multi-fault scenarios before
final evaluation, without tuning on final outputs. Weight slices using final
quotas; multi-turn dev is 10 BFCL + 10 telecom, whereas final is 150 + 50.
Three independent full repetitions would require approximately three times the
task-loop time, plus their preparation costs.

## What is well designed

- Public sources and checkpoint revisions are recorded, with deterministic
  sampling and hashes; the final data was frozen before model inference.
- BFCL scenario variants are kept distinct across final/dev instead of counting
  nearly identical base/missing-function/missing-parameter variants repeatedly.
- Abstention, parallel calls, corrections and stateful telecom provide more
  useful coverage than the earlier short synthetic routing tasks.
- Gold is stored separately, live web-search/user-simulator/judge-dependent
  slices are excluded, and the scores are labelled as subsets.
- Same-runtime full-precision references and separate device panels are sensible.

## Changes required before collecting final results

1. **Finish the execution adapter and official grading integration.**
   `harness/core/run.py:21` still imports the old 10 personal-files tasks.
   `scripts/run_agentic_uniform.py` expects the old JSON-array prompt/expected
   schema. The new directory provides selection, rendering, static validation
   and an unexecuted gold-replay script, not an end-to-end Phase 1 benchmark.
   Implement tool dispatch, per-task environment reset, scripted BFCL user turns,
   held-out-function reintroduction, telecom solo mode and official grading.
   Preserve tool schemas when converting BFCL types to backend-specific schemas.
   Require successful gold replay, deliberate failing trajectories and an offline
   dev inference run before the GPU allocation.

2. **Strengthen validation; passing static tests does not establish solvability.**
   In-memory testing showed that `validate.check_multi_turn` accepts
   `authenticate_travel()` although its schema requires six arguments. The
   validator checks names but does not fully validate required arguments/types
   or execute the state transition. This is not evidence that existing gold is
   wrong. Add negative schema tests and official state/response replay; implement
   the telecom replay as well. Rebuild tests should write into a temporary output
   directory rather than rewriting the frozen release. Verify upstream hashes
   against locks before building; current source-version labels are constants.

3. **Create a strict model-visible prompt boundary.**
   The telecom record retains `item.id` containing fault names, `description`
   and `initial_state.initialization_actions`. These belong to the environment,
   not the model prompt. Whole-record serialization could disclose the diagnosis.
   Whitelist ticket, permitted policy, tool schemas and visible tool outputs;
   keep gold, setup state and diagnostic metadata private. Test this explicitly.
   No current Phase 1 model run was found, so this is a prevention requirement,
   not an allegation of already contaminated results.

4. **Recount actual prompts for the current roster.**
   `measure_tokens.py:30` still uses the old four tokenizers, including Gemma 4,
   Qwen3.5-4B and Granite 4.0. Counts exclude actual chat templates and tool outputs;
   BFCL renderings concatenate all user turns and gold calls for screening, not
   actual per-request conversations. Check all five new tokenizers/templates,
   reasoning settings and generated trajectories against 16K. Reserve output
   space, record overflow as failure, and specify within-trajectory KV reuse and
   cross-task prefix-cache policy. Re-prefilling 5–10K tokens at each step can
   change runtime and energy substantially.

5. **Define fair resource and stopping limits.**
   Freeze model-step, output-token and wall-time limits before evaluating final
   items. The legacy loop has a step cap and a 900-second per-call HTTP timeout,
   without a tight complete-task deadline. Record timeout, overflow, OOM and
   unsupported-runtime cases explicitly. A full configuration must include
   runtime/build, template, KV dtype/cache policy, context, batch and limits,
   not just model name plus nominal bits. Expand wildcard matrix entries and pin
   currently unspecified MLX/vLLM versions. Respect the granted VRAM quota;
   Qwen3-8B BF16 cannot fit a 12 GiB allowance without changing deployment scope.

6. **Make steady-state measurement reproducible.**
   Keeping cooldowns disabled is valid for a sustained-use study. Define a
   rolling stability gate for clocks/power/throughput, however: `B_soak` checks
   first-versus-last throughput and returns success even after its fallback,
   without proving stable clocks/power. JIT downloading/loading can interrupt
   thermal state; re-establish the gate after each interruption. Randomize or
   counterbalance config order and repeat independent acquisitions. Reset each
   environment for repeats; do not reuse the old amplified-request mechanism on
   a mutated stateful trajectory. State whether energy includes tool/controller
   work, and retain startup energy separately from steady inference energy.

## Improvements to the research claims and reporting

- **Accuracy:** retain full-task success and per-source/category rates; label
  AST function-call correctness separately from environment task completion.
  Include false abstention and irrelevance rejection, paired configuration
  differences and uncertainty. At 50 telecom tasks, a worst-case approximate
  95% accuracy margin is about 14 percentage points; tiny changes are weak
  evidence. Repeating identical tasks does not increase the number of questions.
- **Energy:** report J/attempt including failed attempts. Amortized J/success
  is total attempt energy divided by successful tasks, undefined at zero
  successes; averaging only successful-task energy hides failure costs. Keep
  counter-invalid records and partial configurations visible and separate from
  valid energy comparisons. Report per-slice values because long telecom
  trajectories can dominate the energy total despite only 50/400 tasks.
- **Latency and memory:** retain trajectory p50/p95 and model TTFT/throughput,
  rather than focusing only on energy versus footprint. Record actual workload
  peak and configured/reserved KV capacity separately; a reserved engine pool
  can dominate process memory. A shared 16K limit does not mean every task uses
  16K of KV. Keep M4 physical footprint and CUDA memory scopes explicitly named.
- **QAD/PTQ:** the LFM same-format pair reduces kernel/format differences but
  does not establish identical parent weights, training data or training budget.
  Call it a vendor checkpoint comparison unless those controls are documented.
  Nemotron FP8 KV versus higher-precision KV is an additional intervention and
  needs a matched KV ablation or an explicitly combined-recipe label.
- **Cross-device claims:** identical GGUFs improve comparability, but M4
  system/SoC energy and RTX GPU-device energy still measure different boundaries.
  Keep frontiers per device/backend and avoid interpreting their raw-J ratio
  as a hardware-efficiency ratio. Align boundaries for stronger causal claims.
- **Documentation:** root README and `CURRENT_STUDY.md` still direct readers to
  the old 200-task study; CLAUDE guidance also mixes historical and current
  protocols. Publish one active run specification so the wrong runner is not
  launched during the booking.

The selection is a useful foundation. Prioritize official replay, leak-free
rendering, representative timing calibration and a working bounded adapter
before enlarging the format matrix or spending GPU time on final measurements.
