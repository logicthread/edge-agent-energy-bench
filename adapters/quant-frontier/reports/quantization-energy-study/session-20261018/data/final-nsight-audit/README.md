# Final Nsight audit and kernel findings

## Verification

**All 1,155 checks passed** for the final 18 October 2026 archive: **919 payload files, 10 successful Systems captures/statistics exports, and 7 successful Compute captures**. Final ZIP SHA-256:

`f4e032381897e489187b385575c2d6d0e2eade940ef825368f041f262b7f38b9`

The audit independently verifies ZIP size/SHA/CRC, every bundle member, exact canonical production row/spec copies, configuration IDs, collector/guardian/workload/helper source hashes, warmups, workload scopes, native/CSV hashes, replay commands, and cleanup guards. Recorded guards report no surviving owned processes or GPU contexts, including the bounded Smol INT8 timeout. No parser/provenance discrepancy was found.

All eight B1 profiles use the original `0c885…` production source. The two B4 profiles join the later matched-batch `690b…` source. Their actual canonical task/config/spec identities are preserved; B4 profiles are not joined to the earlier exploratory B4 results.

## Measurement scopes

- **Compute:** `app-range`, NVTX `decode/`, application-only, one cached decode step after C512 prefill, after two complete 64-token warmups. Traffic is read+write bytes divided by **one profiled output token** at B1. It is not average traffic over all 64 generated tokens and must not be multiplied into a full-request energy estimate.
- **Systems:** CUDA/NVTX capture of one prefill plus 63 cached decode steps, producing 64 tokens at B1 or 256 at B4. Kernel counts and sums below cover that entire captured request.
- **Production:** ten separate unprofiled requests. Reported latency is their median; whole-request energy is raw GPU-device NVML energy divided by generated output tokens. Profiling durations are excluded from production comparisons/frontiers.

## Four-format B1 results

GB means decimal gigabytes. `GPU kernel sum` is instrumented duration summed across kernel instances, not request wall time.

| Model | Format | DRAM GB/profiled decode output token | Kernels/full captured request | GPU kernel sum | Unprofiled median request | Whole-request J/output token |
|---|---|---:|---:|---:|---:|---:|
| SmolLM3 | BF16 | 6.2219 | 90,084 | 485.46 ms | 526.34 ms | 1.9259 |
| SmolLM3 | NF4 | 2.0961 | 122,592 | 362.86 ms | 888.92 ms | 1.7547 |
| SmolLM3 | INT8 | **Unavailable: timeout** | 227,362 | 558.33 ms | 2196.42 ms | 3.0900 |
| SmolLM3 | Dynamic FP8 | 3.4656 | 106,176 | 457.27 ms | 1415.85 ms | 2.3095 |
| Falcon3 | BF16 | 5.7201 | 59,116 | 417.98 ms | 449.82 ms | 1.9193 |
| Falcon3 | NF4 | 2.2011 | 78,982 | 293.57 ms | 594.20 ms | 1.6106 |
| Falcon3 | INT8 | 3.3861 | 195,917 | 512.30 ms | 1834.46 ms | 3.0477 |
| Falcon3 | Dynamic FP8 | 3.3746 | 68,928 | 358.95 ms | 965.52 ms | 1.9132 |

### What the actual kernels establish

**NF4:** B1 traffic falls **66.31% for Smol** and **61.52% for Falcon**, while the traces use `kgemm_4bit_inference_naive` plus blockwise dequantization/scale processing. Kernel counts increase despite smaller summed GPU kernel durations. These measurements support lower memory traffic, with a different execution path and higher wall latency.

**Dynamic FP8:** `_w8a8_block_fp8_matmul` and `act_quant_kernel` are both present: 16,128 instances of each for Smol and 9,856 for Falcon. This directly shows activation quantization work accompanying FP8 matmul. Smol traffic falls **44.30%**, yet unprofiled latency rises **169.00%** and whole-request energy rises **19.92%** versus BF16. Falcon traffic falls **41.00%**, latency rises **114.64%**, and whole-request energy changes only **−0.32%**, a near tie rather than a demonstrated substantial energy gain.

**INT8:** Falcon INT8 and FP8 have nearly equal first-step DRAM traffic, **3.3861 versus 3.3746 GB/token**, but INT8 has **195,917 versus 68,928 kernel launches**, **1834.46 versus 965.52 ms** production latency, and **3.0477 versus 1.9132 J/output** whole-request energy. Signed 8-bit GEMMs, `kInt8VectorQuant`, and many copy/index kernels are visible. The Smol log also records the library casting BF16 inputs to FP16 during quantization. Nominal weight precision alone does not describe the executed operations.

These are measured associations. The summaries do not allocate joules to individual kernels or prove a specific CPU/GPU bottleneck.

## B4 NF4 changes its matrix path

The two matched-source B4 captures provide the clearest explanation to investigate for the batch-dependent energy reversal.

| Smol NF4 symbol evidence | B1 | B4 |
|---|---:|---:|
| `kgemm_4bit_inference_naive` instances | **15,876** | **0** |
| BF16 `kDequantizeBlockwise` instances | **252** | **16,128** |
| BF16 blockwise dequantization GPU sum | **4.22 ms** | **269.76 ms** |
| Float blockwise dequantization instances | 16,128 | 16,128 |

The B4 trace uses BF16 tensor-op GEMM kernels alongside repeated BF16 blockwise dequantization. The dense BF16 WMMA kernel has 15,940 instances in both B4 recipes. The NF4 path's BF16 blockwise dequantization alone contributes **34.36%** of its summed kernel duration. Because these are aggregate summaries, precise per-kernel ordering/dataflow is not independently reconstructed here.

| Matched-source B4, C512 | BF16 | NF4 | NF4 change |
|---|---:|---:|---:|
| Full-request kernel instances | 94,548 | 142,932 | +51.17% |
| Summed GPU kernel duration | 639.01 ms | 785.06 ms | **+22.85%** |
| Unprofiled median request latency | 682.52 ms | 1247.36 ms | +82.76% |
| Unprofiled whole-request J/output | 0.59479 | 1.04748 | **+76.11%** |

At B1, NF4's kernel-duration sum was **25.26% below** BF16; at B4 it is **22.85% above** BF16. The measured symbol/count change is consistent with B4 losing the specialized small-batch 4-bit inference path and paying repeated dequantization costs around dense GEMMs. This is direct evidence of a kernel-path transition; attributing the entire energy reversal to that transition remains an inference.

**B4 DRAM traffic was not collected.** Both profiles intentionally contain `ncu.reason=not_requested_time_budget`; their successful Systems evidence must not be presented as Compute evidence.

## Missing counter and limits

Smol INT8 Compute hit its bounded deadline after **72.24 s**, with no profiled range recorded. The guardian verified cleanup. Its Systems capture succeeded, and Falcon INT8 Compute succeeded in **113.98 s**. The timeout does not establish unsupported hardware, zero traffic, or a replay-filter defect; the logs do not identify the exact stalled stage. Generic child-process warning text is not proof that changing target-process flags would fix it.

All Compute logs warn that caches and clocks were not controlled. There is one counter range per successful recipe, with no repeat confidence interval. App-range duration includes instrumentation/interkernel gaps and is not a measured hardware memory-bandwidth denominator. Systems kernel sums exclude intervals between launches and do not establish occupancy or causal energy components.

The separate [cross-protocol audit](../cross-protocol-performance-audit/README.md) demonstrates short phase-counter allocation sensitivity despite identical generated tokens. Positive split-decode deltas remain **unvalidated physical phase estimates**. Whole-request energy and the longer-window validation should accompany them; neither constitutes external-meter calibration.

## Reproduction and artifacts

```sh
python results/analysis/slot-20261018-2200/final-nsight-audit/audit.py \
  --raw results/remote/slot-20261018-2200/unpacked
```

[audit.json](audit.json) contains every check and artifact hash; [profiles.csv](profiles.csv), [kernels.csv](kernels.csv), and [phases.csv](phases.csv) retain exact values and full kernel names. The audit used local CPU parsing only and left raw files unchanged. Native reports were hash-verified, with no independent NVIDIA-tool re-import.
