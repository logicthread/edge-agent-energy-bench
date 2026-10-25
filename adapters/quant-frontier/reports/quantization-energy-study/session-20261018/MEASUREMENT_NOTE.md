# Measurement interpretation update — 18 October 2026

Status: **FINAL**. This note updates interpretation; earlier reports and raw measurements remain preserved.

## Preferred energy window

The supplement uses `request_gpu_j_per_output_token = sum(total_energy.raw_j) / sum(output_tokens)`. This is GPU-device counter energy over backend generation (prefill plus decode), excluding outer host/H2D and service overhead. It is neither end-to-end service energy nor an externally calibrated quantity. Request frontiers minimize ΔPPL, this energy ratio, and unprofiled request latency within the same source/protocol/hardware/data group. ARC and memory are separate dimensions.

## Evidence for phase-allocation sensitivity

Falcon NF4 B1 generated the same sequences for all ten matched requests, with median latency 594.202 versus 594.532 ms across source-separated acquisitions. Decode energy changed 1.6361206 to 1.3770159 J/token (−15.84%). Mean prefill counter allocation changed 0 to 17.3792 J/request, while decode fell 16.3236 J/request. Mean whole backend-request energy changed 103.0756 to 104.1312 J (+1.02%). The performance code path was unchanged. This strongly suggests boundary/counter-allocation sensitivity; it does not prove its physical mechanism. A positive decode counter delta does not establish accurate phase attribution.

## Limits and retained evidence

Existing split-decode frontiers and tables are retained as exploratory phase estimates. Zero or unresolved short-prefill windows are unavailable, not zero energy; amplified-prefill results use separate longer windows. An idle counter observation found roughly 101.6 ms update spacing, which is an observation rather than calibration or a universal inference error bound. Within-job bootstrap intervals omit cadence, boundary aliasing and other systematic bias. Longer-window validation is reported separately when acquired and cannot by itself establish external accuracy. Exact request/decode exports and source manifests are included under `data/`.
