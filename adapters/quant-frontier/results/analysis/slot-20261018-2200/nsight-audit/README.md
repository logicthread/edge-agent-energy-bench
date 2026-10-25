# SmolLM3 BF16–NF4 Nsight audit

This audit uses the verified primary archive from the **18 October 2026** session, B1/C512/64 generated tokens, RTX PRO 5000 Blackwell. Raw files remain in `results/remote/slot-20261018-2200/unpacked/`.

## Integrity and workload checks

**All 364 checks passed**, including the ZIP SHA-256/size/CRC, all **306 bundle files**, exact copies of production rows and frozen job specifications, configuration hashes, model/data identities, and collector/guardian/workload source hashes. Both Systems, Systems statistics, and Compute commands returned zero with recorded cleanup verification and no surviving owned processes or GPU contexts.

The matched production package digest is `0c88507817a78c30b0fa768a086ff926431bd78a000e3946cb903850cd8249fe`. Both captures used two complete 64-token warmups. Compute used `app-range`, `decode/`, `application-only`, cache control `none`, and clock control `none`. Systems used CUDA/NVTX with CUDA profiler API capture control. Exact commands, identities, hashes, and every check are in [audit.json](audit.json); the full verified bundle inventory is [verified-inputs.json](verified-inputs.json).

| Native report SHA-256 | BF16 | NF4 |
|---|---|---|
| Compute | `9e65ba7b…a4a573ab` | `5a28538e…a75762f0` |

Native Compute hashes match the profile metadata. Native Systems reports and all CSVs match their bundle-manifest hashes. This audit independently parses the exported CSV values; it does **not** re-import native files using NVIDIA tools. The original recorded Systems statistics command links the native report to its summaries. There is no exported SQLite database for independent per-phase kernel attribution.

## Measured results

| Measurement | BF16 | NF4 | NF4 change |
|---|---:|---:|---:|
| DRAM read bytes / profiled decode token | 6,182,018,304 | 2,020,498,688 | −67.32% |
| DRAM write bytes / profiled decode token | 39,911,680 | 75,619,584 | +89.47% |
| Total DRAM bytes / profiled decode token | 6,221,929,984 | 2,096,118,272 | **−66.31%** |
| Resident weights + quantization metadata | 6.150 GB | 1.977 GB | −67.86% |
| Systems kernel instances, full captured request | 90,084 | 122,592 | **+36.09%** |
| Systems summed kernel GPU duration | 485.46 ms | 362.86 ms | −25.26% |
| Systems decode NVTX wall duration | 658.03 ms | 1167.74 ms | +77.46% |
| **Unprofiled** median request latency | 526.34 ms | 888.92 ms | **+68.89%** |
| **Unprofiled** mean decode duration / request | 505.76 ms | 866.25 ms | +71.28% |
| **Unprofiled** raw GPU decode energy / token | 1.9220 J | 1.7231 J | **−10.35%** |
| **Unprofiled** mean whole-request energy | 123.26 J | 112.30 J | −8.89% |
| **Unprofiled** aggregate decode average GPU power | 239.41 W | 125.32 W | −47.66% |

GB means decimal bytes here. Values and complete provenance are in [comparison.csv](comparison.csv).

Compute counts exactly **one cached decode step/token** after a 512-token prefill. Systems captures **one prefill plus 63 cached decode steps**. Production energy/latency aggregate ten unprofiled requests, using ten fixed prompt offsets and decode contexts that grow from 512 onward. These measurements share configuration and model identity but measure different executions and scopes.

## Kernel evidence

| Observed symbol category, entire Systems capture | BF16 launches / GPU sum | NF4 launches / GPU sum |
|---|---:|---:|
| cuBLAS GEMV | 15,940 / 370.78 ms | 64 / 27.26 ms |
| `kgemm_4bit_inference_naive` | 0 | 15,876 / 165.68 ms |
| `kDequantizeBlockwise` | 0 | 16,380 / 33.33 ms |
| Flash attention | 4,608 / 17.98 ms | 4,608 / 17.92 ms |

NF4 includes 16,128 float blockwise dequantization calls plus 252 BF16 blockwise dequantization calls; these symbols do not imply that all 4-bit weights are expanded for every decode step. Another float-add kernel contributes 16,128 calls / 22.22 ms. Full symbols, counts, and durations are retained in [kernels.csv](kernels.csv), with deterministic lexical groups in [kernel-categories.csv](kernel-categories.csv).

The smaller NF4 kernel-duration sum and larger wall duration are both real observations in the instrumented traces. A kernel sum excludes intervals between kernels; it is neither request latency nor proof of SM occupancy. The summaries include prefill and lack timestamps/stream overlap information, so their difference from NVTX wall time cannot be assigned exactly to CPU launches, synchronization, or idle GPU time. The 64 device-to-host copies agree with one token-ready copy per generated token; their GPU copy durations alone exclude synchronization wait.

## Why traffic and energy savings differ

**Measured accounting:** across unprofiled decode windows, NF4 uses `0.5234 ×` BF16's aggregate average power for `1.7128 ×` its duration. Their product is `0.8965 ×` energy. This directly explains the observed 10.35% reduction without assigning energy to individual hardware components. Average power is calculated from cumulative device energy divided by duration, not from a power-sampling trace.

**Supported inference:** quantized weight traffic falls substantially, while additional dequantization/scale processing and many kernel launches change the execution path. Time-dependent device costs continue during the longer request. The measured idle-power estimate alone corresponds to 0.452 versus 0.806 J/decode token, illustrating why longer execution can erode savings. That subtraction is an estimate and does not measure a physical energy rail. The current data cannot establish the joules spent specifically on DRAM, arithmetic, dequantization, clocks, or host-related gaps.

The effective NF4 resident representation is **5.142 bits/original weight**, including metadata and unquantized tensors, rather than uniformly four bits. Its 66.31% traffic saving is close to the measured 67.86% resident-byte saving. This is consistent with reduced weight traffic dominating the byte difference; the counters alone cannot isolate weight reads from KV cache, activations, and metadata.

## Limits and reporting guidance

- Report unprofiled latency/energy on frontiers. Keep Nsight timing and byte counters as separate diagnostic evidence. The Compute app-range span includes instrumentation/interkernel gaps; bytes divided by that span is **not measured hardware memory bandwidth**.
- Each recipe has one Compute range. Logs explicitly warn about uncontrolled caches and unmodified clocks; no counter confidence interval is available.
- NVML reports GPU-device cumulative energy and has not been checked against an external meter. Decode deltas are valid for all ten requests, with energy CVs of 7.88% / 6.59%. Short per-request prefill deltas are valid only 1/10 / 3/10 times. Prefer the separately amplified prefill measurement for prefill energy; whole-request energy provides a useful boundary-granularity cross-check.
- BF16 ran before NF4, with production temperatures 33–37°C versus 41–43°C. These two rows alone do not settle order/thermal effects. Counterbalanced production controls are appropriate for small energy differences.
- This is a B1/C512 result for these exact kernels. Do not generalize the energy advantage to B4/B16, longer context, or other devices without measurements.

Reproduce this local audit from the repository root:

```sh
python results/analysis/slot-20261018-2200/nsight-audit/audit.py
```
