# Reproduce the local figures

Run `python scripts/analyze_agentic_uniform.py --collected results/agentic-uniform-20261025/server --output results/agentic-uniform-20261025/analysis`. Requires pandas and matplotlib from the analysis environment.

`figures/` contains seven PNG/PDF pairs; `dataframes/` holds acquisition, task and matched precision tables. Energy panels separate quiet 1 s blocks, quiet 0.5 s blocks and exploratory transfer-overlap single requests. Latency boxplots omit outlier markers; the complete data remain in CSV. Memory is the sampled GPU process peak. Initialization failure has no accuracy score. The immutable ZIP and `root-verification.json` retain independent integrity checks. See `../REPORT.md` for findings and limits.
