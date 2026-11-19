# Current study: Phase 1 function calling and telecom tasks

> **Superseded workload, 2026-11-19:** The next configuration study uses
> [Edge BFCL 300](../../benchmarks/edge_bfcl_300/README.md), comprising 200 short
> single-turn and 100 multi-turn BFCL tasks, with separate development splits.
> The Phase 1 workload and fixed-context assumptions below describe the previous
> study. Preserve them for reproduction; do not select them for new runs.
> Use the new loader explicitly. Existing Phase 1 runner defaults still select
> historical data and require adaptation before the new study can run.

Work in this repository on `integration/m4-rtx-unified`. The active design is
recorded in `DECISIONS.md` sections P and Q. Historical mixed-layer experiments
and the October 25 short-task study remain research records.

## Frozen workloads and configuration matrix

[`benchmarks/phase1/`](../../benchmarks/phase1/README.md) contains 400 final items:
200 single-turn BFCL tasks, 150 stateful BFCL multi-turn tasks, and 50 tau2 telecom
solo tasks. The separate 20 + 20 development items are for parser/template work.
Keep gold and environment initialization private; expose only the intended user
messages, policy, offered tools and visible tool results. Do not tune on final
outputs or call these subset scores official leaderboard scores.

All tasks use a 16,384-token context limit. Overflow is a failure, never silent
truncation. The existing screening counts use historical tokenizers and omit full
tool trajectories, so validate actual templates and context use on each new model.

The roster is MiniCPM5-2B, LFM2.5-2.6B, Granite 4.2 3B, Nemotron 3 Nano 4B and
Qwen3-8B. Base checkpoints are pinned in `configs/agentic-models.json`; the planned
GGUF, MLX and RTX variants are in `configs/phase1-variants.json`. Wildcards and
unverified runtime versions in that matrix are planning entries, not executable
configuration locks. Mixed-layer policy search remains deferred.

## Implementation and staging status

The new task sets have builders, renderings and static checks. Their complete
execution adapter, simulator integration and official gold replays still require
implementation/verification. The legacy `harness.core.run` executes the earlier
10 personal-files tasks. `scripts/run_agentic_uniform.py` executes the historical
200 short tasks; it cannot consume the new Phase 1 JSONL files directly.

All five HF base checkpoints are staged locally in ignored `artifacts/` with
verified clean transfer directories. See [LOCAL_MODEL_STAGING.md](LOCAL_MODEL_STAGING.md).
This does not establish that the new GGUF/vendor-format matrix or its runtimes is
ready. Dependencies are installed separately following [INSTALL.md](INSTALL.md).
Hardware detection with `python3 scripts/adapter.py detect` is read-only; do not
launch remote inference or GPU polling without an active allocation.

## Measurement requirements

Run one configuration at a time, with no downloads during measured energy
windows. The accepted protocol targets sustained warmed operation with no
cooldowns; define and log a stability gate before measurement. Record runtime,
checkpoint/tokenizer hashes, template, quantization and KV dtypes, cache policy,
limits, granted memory and thermal conditions. Reject infeasible configurations
rather than silently offloading; Qwen3-8B BF16 exceeds a 12 GiB GPU allowance.

Report full-task success by source/category, failed and unfinished cases,
trajectory latency, energy per attempt and peak memory with their boundaries.
Include failed-attempt energy in amortized J/success. Keep M4 and RTX energy/memory
scopes separate; see [COMPARABILITY.md](COMPARABILITY.md). Independent repetitions
improve timing estimates without increasing the number of accuracy questions.

There are no measured Phase 1 model runtimes yet. Calibrate on representative
development trajectories before scheduling final runs; the current telecom dev
set contains easier single-fault tickets. See the
[runtime and implementation review](../../results/phase1-review-20261026/REVIEW.md).

## Local validation and historical results

```bash
python3 benchmarks/phase1/validate.py
python3 -m unittest discover -s tests -v
```

Static validation without `work/upstream/` skips upstream telecom source checks;
it does not establish official-checker or model-inference success.

The [October 25 protocol](SHORT_TASK_STUDY_20261025.md),
[`benchmarks/edge_tasks/`](../../benchmarks/edge_tasks/README.md), and
`results/agentic-uniform-20261025/` preserve earlier measurements. Keep their
frozen code, source hashes, exclusions and raw results unchanged.
