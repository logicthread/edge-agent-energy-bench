# Final data audit

Status: **passed**; **7,666 assertions, 0 failures**.

Final archive: **48,844,127 bytes**, **919 payload files plus manifest**. SHA256 `f4e032381897e489187b385575c2d6d0e2eade940ef825368f041f262b7f38b9`. CRC, member SHA256, safe paths, byte-identical extraction and no-extra-file checks passed.

## Production ledger

| Cohort | Completed acquisitions |
|---|---:|
| primary | 42 |
| campaigns/batch-quality | 24 |
| campaigns/counterbalanced | 16 |
| campaigns/long-context | 14 |
| **Total** | **96 acquisitions / 960 performance requests** |

All canonical phase rows exactly match `all-measurements.jsonl`; consolidated/diagnostic copies were excluded. Each configuration/task/spec/run identity, source/runtime/protocol, ten repeat IDs, token denominator, 32,767 PPL targets, 128 ARC items, 12 GiB cap and recorded GPU isolation passed. All 960 whole-request windows are valid. Production request intervals do not overlap each other or recorded profiler/energy-validation intervals. This confirms recorded isolation, not an external power calibration.

The source cohorts remain separate: 72 original-source acquisitions and 24 actual matching-batch quality acquisitions. Exactly eight primary B4/B16 points retain B1 quality and remain excluded from quality frontiers. Matching-batch forward/filler evidence was checked for all 24 supplemental points. Execution-mode labels intentionally distinguish these cohorts; the batch evaluator adds its recorded protocol marker.

The C2048 plan completed 14 of 20 candidates. Six have no job/checkpoint: gemma3-1b/fp8_dynamic, gemma3-1b/int8, gemma3-1b-qat/bf16, gemma3-1b-qat/fp8_dynamic, gemma3-1b-qat/int8, gemma3-1b-qat/nf4.

## Diagnostics

- Whole-request validation: **24 eligible blocks, 270 requests, 17,280 output tokens**, identical primary output hashes, 5.315–22.265 seconds per block. Scope remains whole-request only; three blocks share one load.
- Nsight: **10 Systems captures and native reports; seven usable Compute captures and SHA-verified native reports; one Compute timeout with verified cleanup; two intentional Systems-only captures**. Profile energy/latency stays excluded from production frontiers. The timeout retains an additional 1,644-byte partial `.ncu-rep`, so eight raw Compute files exist but only seven are usable.

## Final cleanup and retrieval

Export held all five writer locks, found no writers, and reviewed **1,428 recorded process identities**. All **35 guardian files** report verified cleanup and no surviving owned process/GPU targets, with completion before export and cutoff. Export NVML and the later collector snapshot both show an empty GPU. All collector-recorded processes are absent, the receipt is verified, and `critical_cleanup_unverified=false`.

Export began 2026-10-18T23:39:45.410240+05:30; collector receipt 2026-10-18T23:40:24.082498+05:30. This independently checks archived evidence; no new SSH or live GPU query was performed.

## Limits

- Short-window prefill/decode allocation remains provisional despite valid whole-request windows.
- The eight primary B4/B16 quality mismatches remain performance-only; 24 matching-batch acquisitions form a separate eligible source cohort.
- Three long-window blocks share one model load; thermal/order/reload systematic uncertainty is not covered by request bootstrap intervals.
- Vendor Gemma QAT is an uncontrolled format-transfer comparison; INT8 resident-weight scale accounting remains a lower bound.
