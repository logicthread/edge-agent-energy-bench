# RTX Phase 1 booking — 27 October 2026

This directory receives checksum-verified archives from the RTX PRO 5000
Blackwell allocation ending at **20:00 IST**. GPU inference has a **19:50 IST**
cutoff, leaving ten minutes for final export. The conservative device-memory cap
is 12 GiB. Each configuration uses one published quantization recipe.

## Files

- `LOCAL_BACKUP_RECEIPTS.json`: filenames, sizes, SHA-256 values and local
  verification times. An entry proves that a returned ZIP passed both checksum
  and ZIP integrity checks.
- `preflight-20261027.zip`: deployment, hardware and grading admission evidence;
  this contains no scored model results.
- `session-01__*.zip`: completed or interrupted configuration exports. Inspect
  `summary.json` for completion and energy coverage before analysis.
- `final-20261027.zip`: final consolidated results, including partial attempts,
  transcripts, NVML traces, frozen task/gold files, source snapshots, checkpoint
  receipts, actual grading-environment versions and deployment logs.
- `configuration-summary.csv`, `category-summary.csv`, `tasks.csv`, `analysis.json`
  and `FINDINGS.md`: derived DataFrame tables, analysis provenance and findings.
- `plots/`: PNG and SVG figures, refreshed when verified result archives arrive.
- `diagnostics/`: post-hoc telecom environment-goal checks and replay provenance.
  These retain the original strict scores and separately test ENV-only goals;
  they exclude termination and ACTION requirements and do not replace accuracy.

The verified ZIP archives listed in `LOCAL_BACKUP_RECEIPTS.json` are committed
for this booking, including the complete 3.5 MB raw export. They preserve all
858 task attempts, six sets of transcripts and NVML traces, source snapshots,
and run metadata. Per-configuration exports overlap the final archive; the
analyzer deduplicates acquisitions. Unfinished `.part` transfers remain ignored.
No model weights or dependency bundles belong here.

To reproduce the compact tables, findings and plots from the committed archives,
install pandas and matplotlib in a local analysis environment, then run from the
repository root:

```bash
python scripts/analyze_phase1_rtx.py results/phase1-rtx-20261027
```

The ENV-only diagnostics are already committed. Recomputing those requires the
separate pinned tau2 environment and source described in the collection guide.

## Protocol and interpretation

The frozen `subset_150` contains 100 BFCL single-turn, 30 BFCL multi-turn and 20
tau2 telecom solo tasks. Thinking is enabled for models that expose a toggle;
LFM does not expose one. Context is fixed at 16,384 tokens. Preserve overflow
and other model failures in the denominator. `complete=false` marks a partial
configuration and must remain visible in every table or plot.

Energy is raw GPU-device energy over each task window, measured using NVML's
cumulative counter. It includes GPU idle during CPU tool execution and excludes
CPU energy, model loading and warmup. Report the count of valid energy windows;
short or invalid windows are missing observations. Memory is NVML GPU-process
memory sampled at approximately 4 Hz, with a running peak for the configuration.
Sampling starts after the server loads; the footprint describes warmup and
inference rather than a transient peak during loading.
Task latency includes local tool work; separate model-call timing is also stored.

Model transfers run concurrently with inference. Their intervals and task
overlap flags are preserved so this condition can be examined rather than hidden.
Compare these pilot points with the same tasks and checkpoint recipes. Apple M4
PSTR energy and system-memory footprint have different boundaries from CUDA
GPU-device energy and GPU-process memory.

See [the collection guide](../../docs/integration/PHASE1_RTX.md) for setup and
measurement details. Live local status and orchestration logs are under ignored
`artifacts/rtx-session-20261027/`.
