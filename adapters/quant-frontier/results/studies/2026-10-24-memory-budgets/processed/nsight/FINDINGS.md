# Mixed-policy Nsight diagnostics

Three predeclared Falcon3-3B policies; B1/C512/G64. Exact task, configuration, spec, policy and source-row hashes are retained in the CSV.

- **Uniform BF16**: first-decode DRAM traffic 5.722 GB/token; Systems 59,116 kernel calls and 417.74 ms summed GPU kernel duration; NVTX prefill/decode 19.00/451.33 ms.
- **Uniform NF4**: first-decode DRAM traffic 2.203 GB/token; Systems 78,982 kernel calls and 293.49 ms summed GPU kernel duration; NVTX prefill/decode 23.52/749.00 ms.
- **Mixed: ranked 8 BF16 blocks**: first-decode DRAM traffic 3.499 GB/token; Systems 71,758 kernel calls and 339.55 ms summed GPU kernel duration; NVTX prefill/decode 22.02/679.02 ms.

The memory counters cover one first decode step, not an average across the complete generation. Systems covers the traced prefill and 63 decode steps after two warmups. Summed kernel durations are diagnostic GPU activity time, not end-to-end latency and may overlap across streams. NVTX ranges are instrumented host wall intervals.

App-range GPU spans contain launch and instrumentation gaps. No hardware bandwidth or saturation estimate is reported. Caches and clocks were uncontrolled; these are individual diagnostic acquisitions. A lower DRAM byte count alone does not establish lower energy or latency.

Columns prefixed `unprofiled_reference_` come from exact hash-matched original benchmark rows copied into the diagnostic collection. No profiler energy or timing is added to a benchmark frontier. Production records remain unchanged.
