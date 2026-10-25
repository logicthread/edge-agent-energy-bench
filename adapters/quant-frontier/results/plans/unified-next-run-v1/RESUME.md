# Resume tomorrow

User requested stopping for the day. The next booking is tomorrow; exact times, duration and VRAM allowance will be supplied then. **Do not SSH, poll, or start GPU work before that authorization.** No execution is scheduled.

## Prepared drafts

- `queue.json`, `coverage.csv`, `campaigns.csv` and frozen recipe plans: core Falcon/Smol comparisons, representative BF16/NF4/ranked-eight policies, batch 4/16 sweeps, larger ARC evaluation and optional extensions.
- Primary target: 60 B1 acquisitions (all eight policies three times, three representative policies twice more), 36 batch-4/16 acquisitions, and six ARC1000 acquisitions. Timing estimates include assumptions for unmeasured batch scaling; actual GPU admission and memory fit remain pending.
- `shared-inputs/`: pinned evaluation data, seven tokenizer fixtures reproducing historical PPL/ARC128 hashes, ARC1000 choices, and 56 exact policy definitions. No model weights or credentials are included.
- New scripts: `scripts/prepare_unified_study.py`, `scripts/export_unified_fixtures.py`, `scripts/run_unified_campaign.py`. Eight initial CPU tests passed. The later batch/context admission edits still need final review and expanded tests; no GPU validation has occurred.

## Outstanding

1. Confirm booking and quota; re-estimate and freeze the schedule. Older draft `results/plans/unified-20261025-v1/` predates the batch sweep and is superseded by this draft.
2. Finish the unified protocol/data contract, graph checklist and a handoff prompt/export request for the teammate's Claude session. These documents are not yet complete.
3. M4 source is now pulled: `edge-agent-energy-bench` main is e7ca5c1; the reproduction branch 1f135b4 has a separate worktree at `.cache/m4-reproduction-1f135b4`. Most raw results and handoff context are present. Read `results/references/m4-repository-20261025/README.md` before merging: ARC IDs/normalization differ, effective-bit denominator needs correction, and allocation uses its evaluation proxies for selection. Only ignored reproduction model/data manifests remain requested for complete provenance; no large new export is needed for the committed files.
4. Review/test the new ARC1000 wrapper and batch4/16 guards. Preserve original frozen sources and `AGENTS.md`. GPU tests must run only inside the next allocation.

Unified reporting must separate memory/power scopes, backend versions and model revisions. Do not pool historical ARC128 with ARC1000, multiply accuracy sample size by repeats, claim native QAT transfer is controlled same-data training, or present RTX results as GB10 measurements. Report RQ3 batching explicitly; mark infeasible cells honestly. Mixed-policy selection remains frozen from TRAIN, with no TEST-driven changes.
