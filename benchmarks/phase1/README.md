# Phase 1 task sets: BFCL v4 + τ²-bench telecom

The final tasks for the Phase 1 testbench adapter: **200 single-turn** and **200 multi-turn** items, plus disjoint 20 + 20 dev sets. Upstream items are stored verbatim with their upstream IDs, so the official checkers can grade them. They were frozen before any model ran, and the decisions behind them are DECISIONS.md §P (D-069 to D-074).

| File | Contents |
|---|---|
| `single_turn_200.jsonl` / `multi_turn_200.jsonl` | final sets, prompt-side data only |
| `dev_single_turn_20.jsonl` / `dev_multi_turn_20.jsonl` | dev sets for adapter, template and parser work |
| `answers/*.jsonl` | gold for each set, aligned by `task_id`; never send to a model |
| `manifest.json` | upstream pins and file hashes, quotas, eligibility rules, exclusions, output hashes |
| `token_counts.json` | token counts per rendering under the four roster tokenizers |

## Sources
- **BFCL v4:** `bfcl-eval==2026.3.23`, Apache-2.0 (sdist sha256 `4a386967…4bc1`).
- **τ²-bench:** `sierra-research/tau2-bench` tag `v1.0.1` (`fc0055dc`), MIT. The English telecom data files are byte-identical at v2.0.0.

## Composition

**Single-turn 200** (BFCL v4; screen: rendered prompt ≤ 6,144 tokens, actual max 2,357)

| Category | n | Median / max tokens | Scoring |
|---|---:|---|---|
| simple_python | 30 | 175 / 285 | AST |
| multiple | 25 | 378 / 546 | AST |
| parallel | 20 | 204 / 335 | AST, order-free |
| parallel_multiple | 20 | 455 / 750 | AST, order-free |
| live_simple | 30 | 236 / 605 | AST |
| live_multiple | 35 | 628 / 1,833 | AST |
| live_parallel | 5 | 195 / 337 | AST, order-free |
| live_parallel_multiple | 5 | 1,270 / 2,357 | AST, order-free |
| irrelevance | 12 | 163 / 273 | must make no call |
| live_irrelevance | 18 | 586 / 1,532 | must make no call |

Abstention items are 15% of the set. Live items take at most one item per contributor group.

**Multi-turn 200**

| Slice | n | Tokens before tool outputs | Scoring |
|---|---:|---|---|
| BFCL multi_turn_base | 60 | median 5,610, max 7,223 | official state + response checker, per turn |
| BFCL multi_turn_miss_func | 45 | median 5,684, max 7,428 | same; a held-out function is re-offered at its turn |
| BFCL multi_turn_miss_param | 45 | median 5,643, max 7,474 | same; the missing parameter arrives in a later user turn |
| τ² telecom, solo mode | 50 | 9,514–9,551 | τ² reward basis (ENV_ASSERTION; plus ACTION for 10) |

- **BFCL slices:** the 150 items come from 150 distinct scenarios (the miss_* variants are copies of base scenarios), spread over 20 API-class combinations, with 1–8 user turns. The user turns are scripted, so no user simulator is needed.
- **Telecom:** drawn from the official `base` split, proportional to issue type × fault count: mms 21, mobile data 16, service 13. Solo mode means the agent receives the ticket plus the agent and device tools, with no user in the loop.

**Context:** **16K (16,384 tokens) for every task, single-turn and multi-turn** (D-073, accepted). Overflowing it is recorded as a failure (`context_overflow`), never truncated.

## Subset for the M4 queue (D-086)
`subset_150.json` is a fixed, seeded, stratified subset of the final sets: 100 single-turn (15 abstention), 30 BFCL multi-turn (10 per variant) and 20 telecom. Rebuild it with `python3 benchmarks/phase1/make_subset.py`. The remaining thinking-on configs run only these tasks. Report them with `report --subset subset_150`, and don't compare them with full-400 aggregates.

## Excluded on purpose
- **BFCL:** web_search (live network), memory_* (memory backends), format_sensitivity (non-scoring), live_relevance (no argument check), simple_java/simple_javascript (outside scope), multi_turn_long_context (conflicts with a fixed memory budget).
- **τ²:** airline (needs an LLM user simulator) and retail (graded by a GPT-4.1 judge).
- **8 upstream items with static gold defects** are ineligible before sampling (list in the manifest). One example: `multi_turn_miss_func_49` calls `tail` at turn 1, but `tail` is held out until turn 3.

## Rebuild and checks
Fetch the upstream sources into `work/upstream/` (gitignored), then:

```bash
# the BFCL sdist (sha256 must match the manifest), unpacked
curl -sLO https://files.pythonhosted.org/packages/source/b/bfcl-eval/bfcl_eval-2026.3.23.tar.gz && tar xzf bfcl_eval-2026.3.23.tar.gz
# tau2 at the pinned tag
git clone --depth 1 --branch v1.0.1 https://github.com/sierra-research/tau2-bench.git tau2-v1.0.1
```

From the repo root:

```bash
python3 benchmarks/phase1/build.py work/upstream            # select (seed 20261026) and write the sets
python3 benchmarks/phase1/measure_tokens.py work/upstream   # token counts (cached in work/); then build again
python3 benchmarks/phase1/validate.py work/upstream         # static checks: sizes, disjointness, hashes, gold
python3 -m unittest tests.test_phase1_tasks                 # includes a byte-identical rebuild check
```

### Gold replay (user-run)
- **BFCL:** `replay_gold_bfcl.py` feeds the gold back through the official bfcl-eval checkers. It needs `bfcl-eval==2026.3.23` in a Python 3.12 environment, as in D-050; the setup commands are in the script's docstring. It wasn't run in this session, because running downloaded benchmark code needs your OK.
- **τ²:** gold has to be replayed through tau2's own evaluator, which also needs its environment installed (D-051).

## Rules for use
- Feed the model only the prompt-side records, rendered with the model's own chat template. Never use `answers/`, `source_id` or the category.
- Tune prompts, templates and parsers on the dev sets only. Run the final 400 items only for measurement, and report every scheduled item; failures stay in the denominator.
- Report results per source and category. These are subsets, so never call a number "BFCL overall" or compare it to the τ² leaderboard.
- All items are public, so training-data contamination is possible for any model.
