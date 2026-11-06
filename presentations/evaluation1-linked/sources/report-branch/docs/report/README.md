# Phase 1 report pack (draft, 2026-10-29)

| File | What it is |
|---|---|
| `FINDINGS_CATALOG.md` | Every finding (F1–F25), with a strength rating and its chart. Shortlist slides from here |
| `REPORT.md` | Full report, ordered by the course rubric: problem, setup, formulas, baseline, proposed approach, experimental plan, limitations |
| `BACKGROUND_QA.md` | For presenters: primer, glossary, design rationale, 40 anticipated questions, what we can't claim |
| `LITERATURE.md` | Related work, hardware precision specs, technique evidence, model facts, mobile runtimes (all cited) |
| `FIGURES.md` | All 36 charts with captions and formulas |
| `data/metrics.json` | Every derived number used in the docs |

Regenerate the charts and metrics with:

    .venv/bin/python analysis/presentation/make_charts.py

The script reads only committed result files: `results/2026-10-27_phase1_m4/`, `results/phase1-rtx-20261027/` and `results/2026-10-17_repro_quant_tradeoffs/`.
