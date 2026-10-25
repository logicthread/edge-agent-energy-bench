# Nsight diagnostics

Systems traces report CUDA kernel and transfer durations and NVTX phase spans. Kernel and transfer totals sum GPU activities; overlapping activities can make these totals exceed elapsed time. NVTX spans are host wall time around labeled work, including synchronization.
Memory activity CSV includes memcpy and memset separately. Summary transfer totals include memcpy only.

Compute DRAM counters describe the first decode step when its counter collection succeeds. Missing or timed out counters remain unavailable. These separate diagnostic profiles do not supply timing or energy to the benchmark frontier. Accuracy, energy and latency below come from the unprofiled benchmark joined by exact task and configuration IDs. GPU energy covers the device. Pilot accuracy is not a full benchmark score.
Recovered Compute counters are accepted only from matching task identities with verified native-report SHA256 and CSV values. Counter method, source and original status remain in the summary CSV.
Range replay and app-range replay are different diagnostic methods. Reported range duration can include interkernel and profiler gaps; its derived GB/s is not production bandwidth or benchmark latency.

[Summary CSV](nsight-summary.csv) · [Kernel CSV](nsight-kernels.csv) · [Transfer CSV](nsight-transfers.csv) · [Phase CSV](nsight-phases.csv)

| Model / recipe / workload | Systems | Compute | PPL / ΔPPL | ARC acc_norm | Request GPU J/output token | Request p50 ms | Task |
|---|---|---|---:|---:|---:|---:|---|
| smollm3-3b / bf16 B1/C512 | complete | complete | 9.783 / 0 | 0.7969 | 1.926 | 526.3 | [13da26041c](nsight/13da26041ca27ebdcfcea6919059c7af8bf225e12567177fc61ad69909fda332/profile.json) |
| falcon3-3b / nf4 B1/C512 | complete | complete | 11.02 / 0.3745 | 0.7578 | 1.611 | 594.2 | [396afc231e](nsight/396afc231e8f923af2af979bbb6b664543664ac73eb101ff369c1bcaf478ebe7/profile.json) |
| smollm3-3b / fp8_dynamic B1/C512 | complete | complete | 9.811 / 0.02829 | 0.8125 | 2.309 | 1416 | [621188ae89](nsight/621188ae896c887d12f5994f82a2df2a3b7cf01eeb00fec44be76fc2b20fe7b3/profile.json) |
| smollm3-3b / int8 B1/C512 | complete | timed_out | 9.822 / 0.03923 | 0.8047 | 3.09 | 2196 | [6c19b6bb56](nsight/6c19b6bb5635aa16ca5cbfa53644da78ad8868d23e56a8e21df28b2ea86c76f5/profile.json) |
| falcon3-3b / fp8_dynamic B1/C512 | complete | complete | 10.82 / 0.1723 | 0.7578 | 1.913 | 965.5 | [a19b6781a7](nsight/a19b6781a774e3e4e30121688830f4feda610bdfdf6a7bad5353a8649b0b8c4c/profile.json) |
| smollm3-3b / bf16 B4/C512 | complete | not_requested_time_budget | 9.782 / 0 | 0.8125 | 0.5948 | 682.5 | [ad3dece41c](nsight/ad3dece41c1d88f0ede64a923383116fb597e5254af134d0254224fa20bb2625/profile.json) |
| falcon3-3b / int8 B1/C512 | complete | complete | 10.82 / 0.1717 | 0.75 | 3.048 | 1834 | [afb3cbe2ac](nsight/afb3cbe2ac4b5411ad2f28b3e566f6339bc54e2bdd1ad444fed7b6abe59bb6ab/profile.json) |
| smollm3-3b / nf4 B4/C512 | complete | not_requested_time_budget | 10.42 / 0.6408 | 0.7266 | 1.047 | 1247 | [e8c0d048ca](nsight/e8c0d048ca8e267e386297744a309d2ba8b77dcb58bfa8f403da71ea33645ccd/profile.json) |
| smollm3-3b / nf4 B1/C512 | complete | complete | 10.43 / 0.6427 | 0.7188 | 1.755 | 888.9 | [ebab847669](nsight/ebab8476698717372b0093e3d75469372c5de731ebca85ade487a37ca4afb63a/profile.json) |
| falcon3-3b / bf16 B1/C512 | complete | complete | 10.64 / 0 | 0.75 | 1.919 | 449.8 | [fb18301223](nsight/fb183012237ed8cb835dad023921dfe836f66c5dc7487226f2b04a087c186a85/profile.json) |

## Diagnostic activity totals

| Model / recipe | Kernels ms (calls) | Transfers ms (calls) | NVTX prefill ms | NVTX decode ms | First-step DRAM GB/token | Profiled range diagnostic rate (GB/s) |
|---|---:|---:|---:|---:|---:|---:|
| smollm3-3b / bf16 B1/C512 | 485.5 (90084) | 0.0239 (64) | 22.73 | 658 | 6.222 | 44.56 |
| falcon3-3b / nf4 B1/C512 | 293.6 (78982) | 0.03334 (64) | 23.6 | 788 | 2.201 | 26.44 |
| smollm3-3b / fp8_dynamic B1/C512 | 457.3 (106176) | 0.03386 (64) | 66.52 | 1660 | 3.466 | 17.03 |
| smollm3-3b / int8 B1/C512 | 558.3 (227362) | 8.329 (21282) | 71.35 | 2845 | unavailable | unavailable |
| falcon3-3b / fp8_dynamic B1/C512 | 358.9 (68928) | 0.03434 (64) | 45.5 | 1123 | 3.375 | 25.68 |
| smollm3-3b / bf16 B4/C512 | 639 (94548) | 0.02243 (64) | 68.61 | 683.5 | unavailable | unavailable |
| falcon3-3b / int8 B1/C512 | 512.3 (195917) | 10.47 (23506) | 51.83 | 2399 | 3.386 | 12.65 |
| smollm3-3b / nf4 B4/C512 | 785.1 (142932) | 0.02224 (64) | 74.08 | 1537 | unavailable | unavailable |
| smollm3-3b / nf4 B1/C512 | 362.9 (122592) | 0.02944 (64) | 28.71 | 1168 | 2.096 | 13.73 |
| falcon3-3b / bf16 B1/C512 | 418 (59116) | 0.02304 (64) | 19.05 | 452 | 5.72 | 65.37 |

## Collection and matching notes

- `6c19b6bb5635aa16ca5cbfa53644da78ad8868d23e56a8e21df28b2ea86c76f5`: DRAM counters unavailable (timed_out)
- `ad3dece41c1d88f0ede64a923383116fb597e5254af134d0254224fa20bb2625`: DRAM counters unavailable (not_requested_time_budget)
- `e8c0d048ca8e267e386297744a309d2ba8b77dcb58bfa8f403da71ea33645ccd`: DRAM counters unavailable (not_requested_time_budget)
