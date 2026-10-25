# Quant Frontier adapter and CUDA study

This directory imports the complete working CUDA project, including untracked
campaign scripts, tests, frozen source forks, canonical measurements, report sources,
PDFs and figures. Model weights and installed dependencies are not included.

Start with the repository's [hardware selection and installation guide](../../docs/integration/INSTALL.md).
The entry point is `python3 scripts/adapter.py configure` from the repository root.

Useful paths:

- `src/quant_frontier/`: preserved original adapter implementation.
- `campaign-code/`: frozen measurement implementations; do not rewrite their source identities.
- `scripts/`, `tests/`, `configs/`, `requirements/`: campaign, verification and analysis code.
- `results/studies/2026-10-24-memory-budgets/report/report.pdf`: latest CUDA academic report.
- `reports/quantization-energy-study/`: earlier reports and editable LaTeX.
- `results/plans/unified-next-run-v1/`: next-booking draft, explicitly not scheduled.
- `provenance/`: historical artifact metadata and the pinned model/dataset revision lock.
- `docs/historical/`: original README and contributor guide, retained as historical documents.

Run CPU-compatible verification from this directory after installing development
dependencies: `python -m pytest -q`. The original README contains dated SSH/transfer
instructions for completed sessions. Use the new installation guide for this checkout;
there is no automatic model transfer or dependency-bundle deployment.

Some archived documents and immutable run specifications contain original local/server
paths. They are evidence, not current launch defaults. New runs use newly generated
selections and output directories. Discarded October 23 measurements are excluded.
