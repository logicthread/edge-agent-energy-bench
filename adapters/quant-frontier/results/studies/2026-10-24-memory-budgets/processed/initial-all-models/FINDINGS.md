# Memory-budget study findings

These are descriptive measurements of frozen policies, grouped by checkpoint and protocol.

## falcon3-3b (38dffeda)

8 of 8 heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.

Observed serving memory spans 3.248–6.549 GiB; initialization and evaluator peaks are separate columns.

- Lowest measured generation energy: **NF4**, 1.356 J/output token; heldout PPL 11.0174.
- Lowest measured request p50: **BF16**, 449.7 ms; heldout PPL 10.6480.
- Same-checkpoint BF16 reference: PPL 10.6480, 1.833 J/output token, serving peak 6.549 GiB.
- ARC-Easy BF16: 96/128 normalized correct (75.00%; Wilson95% 66.8–81.7%).
- ARC-Easy NF4: 98/128 normalized correct (76.56%; Wilson95% 68.5–83.1%).
- ARC-Easy ranked 4: 94/128 normalized correct (73.44%; Wilson95% 65.2–80.3%).
- ARC-Easy ranked 8: 95/128 normalized correct (74.22%; Wilson95% 66.0–81.0%).
- ARC-Easy ranked 12: 94/128 normalized correct (73.44%; Wilson95% 65.2–80.3%).
- ARC-Easy ranked 16: 94/128 normalized correct (73.44%; Wilson95% 65.2–80.3%).
- ARC-Easy first 4: 96/128 normalized correct (75.00%; Wilson95% 66.8–81.7%).
- ARC-Easy last 4: 97/128 normalized correct (75.78%; Wilson95% 67.7–82.4%).

- 1.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 1.75 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.25 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3.5 GiB: 1 serving fits; NLL–energy–latency frontier: NF4.
- 4 GiB: 4 serving fits; NLL–energy–latency frontier: NF4, ranked 4, first 4.
- 4.5 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, first 4.
- 5 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, first 4.
- 6 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 8 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 10 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 12 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.

## gemma3-1b (9d352b6b)

8 of 8 heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.

Observed serving memory spans 1.408–2.340 GiB; initialization and evaluator peaks are separate columns.

- Lowest measured generation energy: **BF16**, 1.244 J/output token; heldout PPL 32.2901.
- Lowest measured request p50: **BF16**, 685 ms; heldout PPL 32.2901.
- Same-checkpoint BF16 reference: PPL 32.2901, 1.244 J/output token, serving peak 2.340 GiB.
- ARC-Easy BF16: 90/128 normalized correct (70.31%; Wilson95% 61.9–77.5%).
- ARC-Easy NF4: 85/128 normalized correct (66.41%; Wilson95% 57.9–74.0%).
- ARC-Easy ranked 4: 81/128 normalized correct (63.28%; Wilson95% 54.7–71.1%).
- ARC-Easy ranked 8: 83/128 normalized correct (64.84%; Wilson95% 56.2–72.6%).
- ARC-Easy ranked 12: 87/128 normalized correct (67.97%; Wilson95% 59.5–75.4%).
- ARC-Easy ranked 16: 85/128 normalized correct (66.41%; Wilson95% 57.9–74.0%).
- ARC-Easy first 4: 80/128 normalized correct (62.50%; Wilson95% 53.9–70.4%).
- ARC-Easy last 4: 85/128 normalized correct (66.41%; Wilson95% 57.9–74.0%).

- 1.5 GiB: 1 serving fits; NLL–energy–latency frontier: NF4.
- 1.75 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8.
- 2 GiB: 7 serving fits; NLL–energy–latency frontier: ranked 16.
- 2.25 GiB: 7 serving fits; NLL–energy–latency frontier: ranked 16.
- 2.5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 3 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 3.5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 4 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 4.5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 6 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 8 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 10 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.
- 12 GiB: 8 serving fits; NLL–energy–latency frontier: BF16.

## gemma3-1b-qat (c073d73d)

8 of 8 heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.

Observed serving memory spans 1.408–2.340 GiB; initialization and evaluator peaks are separate columns.

- Lowest measured generation energy: **BF16**, 1.276 J/output token; heldout PPL 37.0838.
- Lowest measured request p50: **BF16**, 681.4 ms; heldout PPL 37.0838.
- Same-checkpoint BF16 reference: PPL 37.0838, 1.276 J/output token, serving peak 2.340 GiB.
- ARC-Easy BF16: 86/128 normalized correct (67.19%; Wilson95% 58.7–74.7%).
- ARC-Easy NF4: 80/128 normalized correct (62.50%; Wilson95% 53.9–70.4%).
- ARC-Easy ranked 4: 84/128 normalized correct (65.62%; Wilson95% 57.0–73.3%).
- ARC-Easy ranked 8: 84/128 normalized correct (65.62%; Wilson95% 57.0–73.3%).
- ARC-Easy ranked 12: 84/128 normalized correct (65.62%; Wilson95% 57.0–73.3%).
- ARC-Easy ranked 16: 86/128 normalized correct (67.19%; Wilson95% 58.7–74.7%).
- ARC-Easy first 4: 85/128 normalized correct (66.41%; Wilson95% 57.9–74.0%).
- ARC-Easy last 4: 80/128 normalized correct (62.50%; Wilson95% 53.9–70.4%).

- 1.5 GiB: 1 serving fits; NLL–energy–latency frontier: NF4.
- 1.75 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8.
- 2 GiB: 6 serving fits; NLL–energy–latency frontier: ranked 12.
- 2.25 GiB: 7 serving fits; NLL–energy–latency frontier: ranked 16.
- 2.5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 3 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 3.5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 4 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 4.5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 5 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 6 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 8 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 10 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.
- 12 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, ranked 16.

## granite4-micro (8ce9e604)

8 of 8 heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.

Observed serving memory spans 3.660–6.830 GiB; initialization and evaluator peaks are separate columns.

- Lowest measured generation energy: **NF4**, 2.171 J/output token; heldout PPL 12.5275.
- Lowest measured request p50: **BF16**, 570.3 ms; heldout PPL 11.9700.
- Same-checkpoint BF16 reference: PPL 11.9700, 2.247 J/output token, serving peak 6.830 GiB.
- ARC-Easy BF16: 102/128 normalized correct (79.69%; Wilson95% 71.9–85.7%).
- ARC-Easy NF4: 99/128 normalized correct (77.34%; Wilson95% 69.4–83.7%).
- ARC-Easy ranked 4: 102/128 normalized correct (79.69%; Wilson95% 71.9–85.7%).
- ARC-Easy ranked 8: 102/128 normalized correct (79.69%; Wilson95% 71.9–85.7%).
- ARC-Easy ranked 12: 104/128 normalized correct (81.25%; Wilson95% 73.6–87.1%).
- ARC-Easy ranked 16: 102/128 normalized correct (79.69%; Wilson95% 71.9–85.7%).
- ARC-Easy first 4: 101/128 normalized correct (78.91%; Wilson95% 71.0–85.1%).
- ARC-Easy last 4: 100/128 normalized correct (78.12%; Wilson95% 70.2–84.4%).

- 1.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 1.75 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.25 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 4 GiB: 6 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 12, first 4.
- 4.5 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 12, ranked 16, first 4.
- 5 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 12, ranked 16, first 4.
- 6 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 12, ranked 16, first 4.
- 8 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 16.
- 10 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 16.
- 12 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 16.

## phi4-mini (19b3bd88)

8 of 8 heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.

Observed serving memory spans 4.094–7.736 GiB; initialization and evaluator peaks are separate columns.

- Lowest measured generation energy: **NF4**, 2.175 J/output token; heldout PPL 11.5507.
- Lowest measured request p50: **BF16**, 597.3 ms; heldout PPL 10.3411.
- Same-checkpoint BF16 reference: PPL 10.3411, 2.571 J/output token, serving peak 7.736 GiB.
- ARC-Easy BF16: 110/128 normalized correct (85.94%; Wilson95% 78.9–90.9%).
- ARC-Easy NF4: 106/128 normalized correct (82.81%; Wilson95% 75.3–88.4%).
- ARC-Easy ranked 4: 107/128 normalized correct (83.59%; Wilson95% 76.2–89.0%).
- ARC-Easy ranked 8: 107/128 normalized correct (83.59%; Wilson95% 76.2–89.0%).
- ARC-Easy ranked 12: 108/128 normalized correct (84.38%; Wilson95% 77.1–89.7%).
- ARC-Easy ranked 16: 108/128 normalized correct (84.38%; Wilson95% 77.1–89.7%).
- ARC-Easy first 4: 105/128 normalized correct (82.03%; Wilson95% 74.5–87.7%).
- ARC-Easy last 4: 105/128 normalized correct (82.03%; Wilson95% 74.5–87.7%).

- 1.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 1.75 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.25 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 4 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 4.5 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, first 4.
- 5 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, first 4.
- 6 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 8 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 10 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 12 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.

## qwen3-4b (a63fbfb1)

8 of 8 heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.

Observed serving memory spans 4.275–8.096 GiB; initialization and evaluator peaks are separate columns.

- Lowest measured generation energy: **NF4**, 2.574 J/output token; heldout PPL 15.6364.
- Lowest measured request p50: **BF16**, 710.7 ms; heldout PPL 14.5067.
- Same-checkpoint BF16 reference: PPL 14.5067, 2.842 J/output token, serving peak 8.096 GiB.
- ARC-Easy BF16: 104/128 normalized correct (81.25%; Wilson95% 73.6–87.1%).
- ARC-Easy NF4: 96/128 normalized correct (75.00%; Wilson95% 66.8–81.7%).
- ARC-Easy ranked 4: 99/128 normalized correct (77.34%; Wilson95% 69.4–83.7%).
- ARC-Easy ranked 8: 101/128 normalized correct (78.91%; Wilson95% 71.0–85.1%).
- ARC-Easy ranked 12: 102/128 normalized correct (79.69%; Wilson95% 71.9–85.7%).
- ARC-Easy ranked 16: 100/128 normalized correct (78.12%; Wilson95% 70.2–84.4%).
- ARC-Easy first 4: 96/128 normalized correct (75.00%; Wilson95% 66.8–81.7%).
- ARC-Easy last 4: 98/128 normalized correct (76.56%; Wilson95% 68.5–83.1%).

- 1.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 1.75 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.25 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 4 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 4.5 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, first 4, last 4.
- 5 GiB: 6 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, first 4, last 4.
- 6 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4, last 4.
- 8 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4, last 4.
- 10 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 16, last 4.
- 12 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4, ranked 4, ranked 16, last 4.

## smollm3-3b (4c45663b)

8 of 8 heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.

Observed serving memory spans 3.387–6.256 GiB; initialization and evaluator peaks are separate columns.

- Lowest measured generation energy: **NF4**, 2.032 J/output token; heldout PPL 10.4194.
- Lowest measured request p50: **BF16**, 526.1 ms; heldout PPL 9.7797.
- Same-checkpoint BF16 reference: PPL 9.7797, 2.077 J/output token, serving peak 6.256 GiB.
- ARC-Easy BF16: 103/128 normalized correct (80.47%; Wilson95% 72.8–86.4%).
- ARC-Easy NF4: 92/128 normalized correct (71.88%; Wilson95% 63.5–78.9%).
- ARC-Easy ranked 4: 99/128 normalized correct (77.34%; Wilson95% 69.4–83.7%).
- ARC-Easy ranked 8: 100/128 normalized correct (78.12%; Wilson95% 70.2–84.4%).
- ARC-Easy ranked 12: 103/128 normalized correct (80.47%; Wilson95% 72.8–86.4%).
- ARC-Easy ranked 16: 103/128 normalized correct (80.47%; Wilson95% 72.8–86.4%).
- ARC-Easy first 4: 99/128 normalized correct (77.34%; Wilson95% 69.4–83.7%).
- ARC-Easy last 4: 94/128 normalized correct (73.44%; Wilson95% 65.2–80.3%).

- 1.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 1.75 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.25 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 2.5 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3 GiB: 0 serving fits; NLL–energy–latency frontier: none.
- 3.5 GiB: 5 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, first 4.
- 4 GiB: 6 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, first 4.
- 4.5 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 5 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 6 GiB: 7 serving fits; NLL–energy–latency frontier: NF4, ranked 4, ranked 8, ranked 12, ranked 16, first 4.
- 8 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4.
- 10 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4.
- 12 GiB: 8 serving fits; NLL–energy–latency frontier: BF16, NF4.

## Interpretation limits

- Policies were proposed from fresh TRAIN single-block sensitivity per added weight byte. Separate TRAIN development verifies completion/evidence; it does not rerank or prune the four predeclared mixed candidates. Heldout data is reporting only.
- NF4 applies to eligible decoder linear modules. Selected decoder blocks remain BF16; embeddings, output head and normalization modules retain their protected native precision. This is a block-level NF4/BF16 search, not an exhaustive search over quantization formats or individual parameters.
- NLL frontiers minimize NLL delta, GPU J/output token and request p50 within the same checkpoint/protocol. The separate ARC frontiers maximize normalized accuracy while minimizing energy and latency, and require identical ARC items, token identities and protocol. They are empirical frontiers among measured candidates, not global optima.
- Acquisition scalar values are read from the published analyzer CSVs; raw JSONL rechecks energy eligibility and ARC item counts. The eligibility-checked frontier table recomputes dominance but does not independently recompute every published acquisition metric.
- A unique fresh BF16 baseline must match checkpoint, data/tokens, device/runtime, workload, source and quality protocol. No cross-model PPL comparison or missing-baseline subtraction is performed.
- Energy is the isolated GPU-device backend generation-request window, excluding outer host/service overhead. It is not whole-system energy or an externally calibrated power result. Ten requests, if present, are repeated performance measurements of one acquisition, not ten independent quality evaluations.
- Budgets filter observed generation-phase peaks measured under the recorded worker cap. They do not establish initialization or hard admission under each smaller cap. Memory is the maximum of allocator, reserved-allocator and sampled process peaks; NVML sampling may miss short transients.
- ARC-Easy is a subset result. Wilson intervals describe each subset proportion; they are not paired significance tests. Small accuracy or performance differences need replication before strong claims.
- The vendor Gemma QAT checkpoint targeted Q4_0 during training; these measurements apply NF4/BF16 to its exported weights. This is quantization transfer, not a controlled same-data/same-compute PTQ-versus-QAT training experiment.
- Exact measured Pareto membership is sensitive to noise. No confidence-bound dominance or search over every layer assignment was attempted.

Inputs are hashed in `input-manifest.json` (21 files); raw measurements remain in the collected session.
ARC frontier rows available: 784.
