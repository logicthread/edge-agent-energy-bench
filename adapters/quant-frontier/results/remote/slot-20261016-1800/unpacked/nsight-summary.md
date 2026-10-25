# Nsight diagnostics

Systems traces report CUDA kernel and transfer durations and NVTX phase spans. Kernel and transfer totals sum GPU activities; overlapping activities can make these totals exceed elapsed time. NVTX spans are host wall time around labeled work, including synchronization.
Memory activity CSV includes memcpy and memset separately. Summary transfer totals include memcpy only.

Compute DRAM counters describe the first decode step when its counter collection succeeds. Missing or timed out counters remain unavailable. These separate diagnostic profiles do not supply timing or energy to the benchmark frontier. Accuracy, energy and latency below come from the unprofiled benchmark joined by exact task and configuration IDs. GPU energy covers the device. Pilot accuracy is not a full benchmark score.
Recovered Compute counters are accepted only from matching task identities with verified native-report SHA256 and CSV values. Counter method, source and original status remain in the summary CSV.
Range replay and app-range replay are different diagnostic methods. Reported range duration can include interkernel and profiler gaps; its derived GB/s is not production bandwidth or benchmark latency.

[Summary CSV](nsight-summary.csv) · [Kernel CSV](nsight-kernels.csv) · [Transfer CSV](nsight-transfers.csv) · [Phase CSV](nsight-phases.csv)

| Model / recipe | Systems | Compute | PPL / ΔPPL | ARC acc_norm | Decode J/token | Request p50 ms | Task |
|---|---|---|---:|---:|---:|---:|---|
| falcon3-3b / bf16 | complete | complete | 10.64 / 0 | 0.75 | 1.657 | 452.8 | [5ee56ed045](runs/falcon3-3b/nsight/5ee56ed045801314e3edcdda57e6a57e19def26ce1568d234858716692999205/profile.json) |
| falcon3-3b / nf4 | complete | timed_out | 11.02 / 0.3745 | 0.7578 | 1.494 | 715.5 | [e23a06d3a9](runs/falcon3-3b/nsight/e23a06d3a9538f15d354a4e4a863ac42a9af4f49c1446cbb6a8cf8271045d0f3/profile.json) |
| gemma3-1b / nf4 | complete | complete | 39.04 / 6.749 | 0.6562 | 1.368 | 1035 | [1416ca6daa](runs/gemma3-1b/nsight/1416ca6daa56dfa4e66dd425d0e9f777a1141247f595427ca1d84de1c19a1970/profile.json) |
| gemma3-1b / bf16 | complete | complete | 32.29 / 0 | 0.7188 | 1.172 | 775.8 | [c9c8c54997](runs/gemma3-1b/nsight/c9c8c54997766aa2cc0c1ec842e5c6bf46cadcfb6bfd16b13884e1036d352b9d/profile.json) |
| gemma3-1b-qat / bf16 | complete | complete | 37.09 / 4.799 | 0.6719 | 1.095 | 697.1 | [7ac5591993](runs/gemma3-1b-qat/nsight/7ac55919937727569fd350b90bd0365c8ee6a5294e6ea09edcfe10360466fc54/profile.json) |
| gemma3-1b-qat / nf4 | complete | complete | 40.06 / 7.767 | 0.6406 | 1.424 | 1022 | [9942aa63b3](runs/gemma3-1b-qat/nsight/9942aa63b38919851451986b50bc36010d5add679af5e39d4d262d317cce50c7/profile.json) |
| granite4-micro / bf16 | complete | timed_out | 11.97 / 0 | 0.7969 | 1.971 | 579 | [9110a9addf](runs/granite4-micro/nsight/9110a9addf2b3b04c9019d1e61a3c6452f0d75069ac878455618c320bf424bfa/profile.json) |
| granite4-micro / nf4 | complete | timed_out | 12.53 / 0.5575 | 0.7734 | 2.053 | 1114 | [f5564a2869](runs/granite4-micro/nsight/f5564a2869adffb83fac30d9a4374750b1b514dbb463b912869badce80af62b5/profile.json) |
| phi4-mini / bf16 | complete | timed_out | 10.34 / 0 | 0.8594 | 2.199 | 597.2 | [8827feadc3](runs/phi4-mini/nsight/8827feadc3f53ee075bdb78cf7ec3084b0cd519d4ebf0ccf8dcbb63e31803448/profile.json) |
| phi4-mini / nf4 | complete | timed_out | 11.55 / 1.21 | 0.8281 | 2.038 | 866.5 | [8c42503231](runs/phi4-mini/nsight/8c425032317da734e4c9fbcbc2a28feff59497881e1f1126d180bd7e84112b1b/profile.json) |
| qwen3-4b / bf16 | complete | timed_out | 14.51 / 0 | 0.8125 | 2.596 | 708.9 | [12c5ba418e](runs/qwen3-4b/nsight/12c5ba418e2b64abc2083814e2a0700effb3329fb22f311b93c9623c1958b4a5/profile.json) |
| qwen3-4b / nf4 | complete | timed_out | 15.64 / 1.13 | 0.75 | 2.254 | 1085 | [a9cf21443b](runs/qwen3-4b/nsight/a9cf21443b0e0e99f4060404128dbae65b0da410d1447b6aa5aba0685ee71e28/profile.json) |
| smollm3-3b / nf4 | complete | complete | 10.43 / 0.6427 | 0.7188 | 1.621 | 900.8 | [867763e565](runs/smollm3-3b/nsight/867763e565450a7842c6f63601918184d5c5ce4388dd8c50b1f3d9ae532352d2/profile.json) |
| smollm3-3b / bf16 | complete | complete | 9.783 / 0 | 0.7969 | 1.959 | 538.6 | [b11d90ef6e](runs/smollm3-3b/nsight/b11d90ef6ed48e702f59df1bf3c0b05279534b0116a0f00648d0132c8329de3b/profile.json) |

## Diagnostic activity totals

| Model / recipe | Kernels ms (calls) | Transfers ms (calls) | NVTX prefill ms | NVTX decode ms | First-step DRAM GB/token | Profiled range diagnostic rate (GB/s) |
|---|---:|---:|---:|---:|---:|---:|
| falcon3-3b / bf16 | 417.7 (59116) | 0.02307 (64) | 18.96 | 450.7 | 5.736 | 842.8 |
| falcon3-3b / nf4 | 293.2 (78982) | 0.03322 (64) | 23.69 | 836.9 | unavailable | unavailable |
| gemma3-1b / nf4 | 322.8 (170564) | 0.03094 (64) | 36.73 | 1602 | 1.035 | 4.73 |
| gemma3-1b / bf16 | 329.8 (148724) | 0.03248 (64) | 17.6 | 991.1 | 2.07 | 11.16 |
| gemma3-1b-qat / bf16 | 329.6 (148724) | 0.0328 (64) | 17.45 | 991.8 | 2.069 | 9.573 |
| gemma3-1b-qat / nf4 | 322.9 (170564) | 0.0312 (64) | 29.04 | 1367 | 1.033 | 4.878 |
| granite4-micro / bf16 | 527.9 (101376) | 0.04701 (128) | 25.5 | 822.7 | unavailable | unavailable |
| granite4-micro / nf4 | 398.6 (132336) | 0.05706 (128) | 31.82 | 1378 | unavailable | unavailable |
| phi4-mini / bf16 | 555.8 (83456) | 0.04554 (128) | 25.24 | 740.5 | unavailable | unavailable |
| phi4-mini / nf4 | 384.1 (99968) | 0.05693 (128) | 31.4 | 1138 | unavailable | unavailable |
| qwen3-4b / bf16 | 656.9 (132708) | 0.02474 (64) | 30.69 | 917.4 | unavailable | unavailable |
| qwen3-4b / nf4 | 486.3 (165216) | 0.03475 (64) | 36.98 | 1436 | unavailable | unavailable |
| smollm3-3b / nf4 | 362.3 (122592) | 0.03005 (64) | 34.62 | 1287 | 2.099 | 11.07 |
| smollm3-3b / bf16 | 483.6 (90084) | 0.02394 (64) | 22.38 | 755.6 | 6.224 | 50.42 |

## Collection and matching notes

- `5ee56ed045801314e3edcdda57e6a57e19def26ce1568d234858716692999205`: NCU counters recovered from verified native report; original status preserved
- `e23a06d3a9538f15d354a4e4a863ac42a9af4f49c1446cbb6a8cf8271045d0f3`: DRAM counters unavailable (timed_out)
- `1416ca6daa56dfa4e66dd425d0e9f777a1141247f595427ca1d84de1c19a1970`: NCU counters recovered from verified native report; original status preserved; Systems capture recovered from verified separate replay; original status preserved
- `c9c8c54997766aa2cc0c1ec842e5c6bf46cadcfb6bfd16b13884e1036d352b9d`: NCU counters recovered from verified native report; original status preserved
- `7ac55919937727569fd350b90bd0365c8ee6a5294e6ea09edcfe10360466fc54`: NCU counters recovered from verified native report; original status preserved
- `9942aa63b38919851451986b50bc36010d5add679af5e39d4d262d317cce50c7`: NCU counters recovered from verified native report; original status preserved
- `9110a9addf2b3b04c9019d1e61a3c6452f0d75069ac878455618c320bf424bfa`: DRAM counters unavailable (timed_out)
- `f5564a2869adffb83fac30d9a4374750b1b514dbb463b912869badce80af62b5`: DRAM counters unavailable (timed_out)
- `8827feadc3f53ee075bdb78cf7ec3084b0cd519d4ebf0ccf8dcbb63e31803448`: DRAM counters unavailable (timed_out)
- `8c425032317da734e4c9fbcbc2a28feff59497881e1f1126d180bd7e84112b1b`: DRAM counters unavailable (timed_out)
- `12c5ba418e2b64abc2083814e2a0700effb3329fb22f311b93c9623c1958b4a5`: DRAM counters unavailable (timed_out)
- `a9cf21443b0e0e99f4060404128dbae65b0da410d1447b6aa5aba0685ee71e28`: Systems capture recovered from verified separate replay; original status preserved; DRAM counters unavailable (timed_out)
- `867763e565450a7842c6f63601918184d5c5ce4388dd8c50b1f3d9ae532352d2`: NCU counters recovered from verified native report; original status preserved
- `b11d90ef6ed48e702f59df1bf3c0b05279534b0116a0f00648d0132c8329de3b`: NCU counters recovered from verified native report; original status preserved
