## 1. Energy-aware local agents

0:30. Our goal is successful agent tasks under resource constraints. Results are a pilot, not a finished quantization study.

## 2. The problem: smaller does not always mean better

0:55. Novelty is the integrated task-level measurement and selection workflow; we do not claim a new quantization algorithm.

## 3. A measurable research question

0:50. Be explicit: deployment baselines are complete; full-precision baselines needed for quantization-effect claims are pending. Select tolerance before the next experiment, for example 2 percentage points.

## 4. Completed experiment: a shared task protocol

0:55. These are subset results, not official full leaderboard scores. M4 thinking-off is extracted from a larger run; MiniCPM thinking-on spans sessions.

## 5. RTX baseline: the observed tradeoff

0:55. LFM PTQ: 66.7%, 1236 J/task, 4.13 s. LFM QAD: 70.7%, 1372 J/task, 4.58 s. Granite: 71.3%, 4369 J/task, 14.59 s. MiniCPM: 66.7%, 3552 J/task. Nemotron: 62%, 2341 J/task. Energy is sequence-average GPU energy. These are descriptive single-pass points.

## 6. Accuracy depends strongly on task family

0:45. Discuss family-specific performance rather than relying only on overall accuracy. Long trajectories, context overflow and completion protocol errors matter.

## 7. Memory is measured alongside energy

0:40. LFM 2.21 GiB, MiniCPM 2.42, Nemotron 3.28, Granite 3.67. Sampling starts after load and misses transient loading peaks. Pareto selection uses measured memory, not download size.

## 8. M4 provides an independent deployment baseline

1:00. M4 uses idle-subtracted SMC PSTR SoC+DRAM energy and process physical footprint. RTX uses gross GPU board energy and GPU-process memory. Do not compute cross-device energy ratios. MiniCPM on spans sessions including charging; off was extracted from the larger protocol.

## 9. Two findings guide the next experiments

0:55. QAD had 13 uniquely successful tasks versus 7 for PTQ. No significance claim from one run. Environment diagnostic bypasses termination gating and excludes other requirements; it is not replacement accuracy.

## 10. Proposed adapter: measure, filter, select

0:55. Detection/configuration and collection infrastructure exist. Broad validated automatic selection is the next integration target. Runtime/kernel compatibility must be tested; a downloaded checkpoint is not a validated configuration.

## 11. Next run: complete matched comparisons first

0:55. Finish one model’s matrix before broadening. Weights for these comparisons are locally staged. Full-precision models are 16-bit baselines, not FP32. Keep runtime-version changes as separate experiments.

## 12. Ablations and evidence needed for the final claim

0:45. Total talk approximately ten minutes. One pass does not establish repeatability. Failed tasks consume energy and remain in the denominator. Bootstrap task differences and retain acquisition-level uncertainty; do not use overlapping marginal intervals as a significance test.

## 13. Appendix: provenance and interpretation

Backup slide. M4 report contains statements superseded by our RTX run; this deck uses the actual RTX results. No BF16 or Q8 benchmark is claimed complete.