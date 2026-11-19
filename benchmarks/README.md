# Benchmark selection

The active workload for the new configuration study is
[`edge_bfcl_300/`](edge_bfcl_300/README.md): **200 short single-turn BFCL tasks
and 100 multi-turn BFCL scenarios**, with separate development splits.

`phase1/` and `edge_tasks/` are preserved for historical reproduction only.
Do not use their task files, hardcoded runner defaults or measurements for the
new evaluation. Use the explicit loader in `edge_bfcl_300/dataset.py`.
