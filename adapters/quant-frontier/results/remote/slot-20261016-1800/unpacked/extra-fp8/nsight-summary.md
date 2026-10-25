# Nsight diagnostics

Systems traces report CUDA kernel and transfer durations and NVTX phase spans. Kernel and transfer totals sum GPU activities; overlapping activities can make these totals exceed elapsed time. NVTX spans are host wall time around labeled work, including synchronization.
Memory activity CSV includes memcpy and memset separately. Summary transfer totals include memcpy only.

Compute DRAM counters describe the first decode step when its counter collection succeeds. Missing or timed out counters remain unavailable. These separate diagnostic profiles do not supply timing or energy to the benchmark frontier. Accuracy, energy and latency below come from the unprofiled benchmark joined by exact task and configuration IDs. GPU energy covers the device. Pilot accuracy is not a full benchmark score.
Recovered Compute counters are accepted only from matching task identities with verified native-report SHA256 and CSV values. Counter method, source and original status remain in the summary CSV.
Range replay and app-range replay are different diagnostic methods. Reported range duration can include interkernel and profiler gaps; its derived GB/s is not production bandwidth or benchmark latency.

[Summary CSV](nsight-summary.csv) · [Kernel CSV](nsight-kernels.csv) · [Transfer CSV](nsight-transfers.csv) · [Phase CSV](nsight-phases.csv)

| Model / recipe | Systems | Compute | PPL / ΔPPL | ARC acc_norm | Decode J/token | Request p50 ms | Task |
|---|---|---|---:|---:|---:|---:|---|
| smollm3-3b / fp8_dynamic | complete | complete | 9.811 / 0.02829 | 0.8125 | 2.091 | 1416 | [0c4db38738](nsight/0c4db387384555fb88f4f36798c61805603532789b97d0ad3ea533f4d23f0f1a/profile.json) |
| smollm3-3b / bf16 | complete | complete | 9.783 / 0 | 0.7969 | 1.869 | 526.4 | [2c44a14ebd](nsight/2c44a14ebd5d33944348e20ef03842e929b500c7701e7b9d277a579aeb9c2ad2/profile.json) |
| smollm3-3b / nf4 | complete | complete | 10.43 / 0.6427 | 0.7188 | 1.554 | 893.6 | [989fe90864](nsight/989fe9086481132853456709e8bca2651885896991fafab38ff52f0e4694f87b/profile.json) |

## Diagnostic activity totals

| Model / recipe | Kernels ms (calls) | Transfers ms (calls) | NVTX prefill ms | NVTX decode ms | First-step DRAM GB/token | Profiled range diagnostic rate (GB/s) |
|---|---:|---:|---:|---:|---:|---:|
| smollm3-3b / fp8_dynamic | 456.9 (106176) | 0.03424 (64) | 66.15 | 1650 | 3.464 | 20.18 |
| smollm3-3b / bf16 | 483.2 (90084) | 0.0232 (64) | 26.05 | 647.2 | 6.223 | 56.07 |
| smollm3-3b / nf4 | 362.3 (122592) | 0.03005 (64) | 27.74 | 1184 | 2.097 | 12.9 |

## Collection and matching notes

- `2c44a14ebd5d33944348e20ef03842e929b500c7701e7b9d277a579aeb9c2ad2`: Systems capture recovered from verified separate replay; original status preserved
