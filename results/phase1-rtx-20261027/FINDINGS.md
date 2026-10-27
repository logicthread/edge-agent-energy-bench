# RTX Phase 1 findings

These are descriptive pilot acquisitions on one RTX PRO 5000 Blackwell. Each complete point uses the same frozen 150 tasks; partial configurations are excluded from rankings. The percentages describe this subset, not an upstream leaderboard.

| Configuration | Success / 150 | Accuracy | Sequence J/task | Mean task s | Peak GPU GiB | Valid task energies |
|---|---:|---:|---:|---:|---:|---:|
| Granite 4.2 Q4_K_M | 107 | 71.3% | 4368.88 | 14.591 | 3.674 | 150/150 |
| MiniCPM5 Q4_K_M | 100 | 66.7% | 3551.89 | 12.007 | 2.424 | 146/150 |
| LFM2.5 QAD-Q4_0 | 106 | 70.7% | 1371.55 | 4.580 | 2.205 | 147/150 |
| LFM2.5 Q4_0 | 100 | 66.7% | 1235.79 | 4.128 | 2.205 | 147/150 |
| Nemotron 3 Nano Q4_K_M | 93 | 62.0% | 2340.95 | 8.029 | 3.277 | 150/150 |

Among completed acquisitions, LFM2.5 Q4_0 has the lowest mean task latency (4.128 s). Accuracy varies by task family; the overall score uses the fixed 100/30/20 composition.

The supplementary `single-turn-100-summary.csv` compares the exact frozen 100 single-turn IDs. A completed family can be reported even when its parent 150-task acquisition was interrupted; the parent-completion flag remains visible. These results are not pooled with the primary 150-task frontier.

Telecom diagnostic (20 tasks per completed acquisition): recorded tool calls are replayed locally using the pinned official environment. The original strict scores are reproduced and retained. ENV-only checks bypass the termination gate and exclude ACTION/COMMUNICATE requirements; they are diagnostics, not replacement task-success scores. CPU replay is excluded from measured GPU energy.

| Configuration | Strict success | ENV-only goal success |
|---|---:|---:|
| Granite 4.2 Q4_K_M | 20% | 20% |
| MiniCPM5 Q4_K_M | 15% | 25% |
| LFM2.5 QAD-Q4_0 | 0% | 70% |
| LFM2.5 Q4_0 | 0% | 75% |
| Nemotron 3 Nano Q4_K_M | 5% | 20% |

LFM QAD versus PTQ: 106 versus 100 successes on the same 150 tasks (+4.0 percentage points). 13 tasks succeed only with QAD; 7 succeed only with PTQ. This compares published quantized artifacts. Their training data, teacher and training compute were not controlled locally, so this is not a controlled same-data QAT training experiment.

Sequence energy uses the cumulative counter from the first task to the last, including between-task recording and cache-reset gaps. It excludes load, warmup and CPU energy. Invalid individual task readings remain missing; this aggregate does not fill them in. `configuration-summary.csv` retains both boundaries.

Overflow and all other model failures remain in accuracy. Family scores and failure counts are in the CSV/JSON outputs. Thinking settings, pinned checkpoints and measured source snapshots are in each archive.

Model transfers overlap some tasks. The GPU starts with a 30-second warmup; temperature, clocks and power are logged. These are single acquisitions without independent repeats, randomized order or a demonstrated thermal steady state. Treat the four-objective frontier as descriptive of this workload and booking.

M4 PSTR energy and system-memory footprint have different boundaries from GPU-device energy and GPU-process memory. Keep these scopes explicit in a unified report. See `LOCAL_BACKUP_RECEIPTS.json` and `analysis.json` for archive verification and analysis provenance.
