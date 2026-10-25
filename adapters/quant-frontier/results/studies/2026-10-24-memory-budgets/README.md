# Memory-budgeted mixed-precision study — 24 October 2026

Completed on the RTX PRO 5000 Blackwell during the 18:00–20:00 IST booking. All seven proposal checkpoints finished their initial search and evaluation cycles. The dataset contains **56 distinct frozen configurations and 103 retained heldout acquisitions**. Falcon and Smol have three acquisitions per policy; Gemma original has two; vendor QAT has two except its last-four heuristic, which has one. The three native-B1 model families have one acquisition per policy.

## Deliverables

- [Academic report: seven-page PDF](report/report.pdf), [LaTeX source](report/report.tex), and [build manifest](report/build-manifest.json).
- [Initial seven-model findings and 63 PNG/PDF figures](processed/initial-all-models/FINDINGS.md); figures are in its separate `figures/` directory.
- [Repeated-acquisition findings](processed/repeated-summary/FINDINGS.md), [per-policy variability](processed/repeated-summary/policy-variability.csv), and [conditional mean frontiers](processed/repeated-summary/mean-metric-budget-frontiers.csv). Range charts are in `processed/repeated-summary/figures/`.
- [Nsight report](processed/nsight/FINDINGS.md), three PNG/PDF figures, native Systems/Compute captures and hash-verified diagnostic tables.
- [Teammate M4 comparison and next search plan](reference/COMPARISON.md).
- Five verified, weights-free raw ZIP archives under `raw/{pilot,gemma-extension,native-b1,repeats,nsight}/`; each has a checksum sidecar and collection receipt. Model weights were already cached on the server and were not transferred.

## Main observations

NF4 saves memory for every checkpoint, while its energy and latency effects depend on the model and backend. The table uses mean GPU request J/output-token, mean acquisition request p50, and worst observed serving memory. It is descriptive; two or three acquisitions do not establish statistical significance. Observed ranges are available in the variability table.

| Model | Acquisitions/control | NF4 memory saving | NF4 energy change | NF4 latency change |
|---|---:|---:|---:|---:|
| falcon3-3b | 3 | 50.4% | -19.1% | +32.9% |
| gemma3-1b | 2 | 39.8% | +23.5% | +49.9% |
| gemma3-1b-qat | 2 | 39.8% | +24.3% | +48.3% |
| granite4-micro | 1 | 46.1% | -3.4% | +62.4% |
| phi4-mini | 1 | 47.0% | -15.4% | +29.0% |
| qwen3-4b | 1 | 47.0% | -9.4% | +52.5% |
| smollm3-3b | 3 | 45.6% | -3.9% | +68.6% |

Falcon's ranked-eight mix illustrates the compromise: 4.46 GiB observed serving memory, PPL 10.506 versus BF16 10.648, mean 1.771 versus 1.904 GPU J/output-token, and mean request p50 529 versus 451 ms. ARC differs by one question; this is not evidence of better task accuracy. These are measured candidates rather than a global optimum.

Official memory comparisons retain 5/6/8/10/12 GiB; supplemental filters cover 1.5–4.5 GiB. These filter observed generation-phase peaks under a 12 GiB admission self-limit. They do not prove model initialization or execution under each smaller hard cap. Loading, evaluator and whole-worker memory remain separate.

## Validity and exclusions

The raw ledger contains 416 records: 377 complete, two unsupported old-source Qwen controls, 36 dependent skips, and one cleanup-unverified repeat. The old Qwen guard was resolved with a separately versioned native unpadded B1 evaluator and fresh controls for Qwen/Phi/Granite. Original source files remain unchanged.

An unrelated GPU process appeared during the final vendor-QAT last-four repeat. The guard stopped expansion and that acquisition is excluded. All producer processes stopped; the foreign process was not terminated. The full repeat audit correctly fails on that quarantined record; [the retained-data audit qualification](raw/repeats/retained-metric-audit.json) confirms no audit failures belong to the other 47 repeat acquisitions. Raw failures and incident evidence remain available in [GPU_SHARING_INCIDENT.json](GPU_SHARING_INCIDENT.json).

Quality uses 32768 WikiText corpus tokens and 128 ARC-Easy items at B1/C512/G64. Repeated examples do not increase accuracy sample size. PPL comparisons are within checkpoint; energy covers GPU backend generation requests rather than whole-system energy. Gemma vendor QAT targeted Q4_0; applying NF4 is transfer, not a controlled same-data PTQ–QAT training comparison. M4 process-memory, workload and power-domain definitions remain separate from CUDA results.

## Reproduction and next experiment

[SESSION_STATUS.md](SESSION_STATUS.md) records server paths, frozen source identities, commands and next steps. Future execution requires a new explicit booking configuration; nothing is scheduled automatically. The next search extension is representative TRAIN teacher-KL sensitivity, matched-memory uniform controls and a multi-choice allocator, followed by measured whole-policy validation. No knapsack, teacher-KL or agent-task experiment is claimed for this allocation.
