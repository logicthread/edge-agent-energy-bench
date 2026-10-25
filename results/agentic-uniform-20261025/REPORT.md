# Uniform quantization on 200 short agentic tasks

All results below were measured on the RTX PRO 5000 Blackwell using the same frozen 200-task dataset. MiniCPM5 is from the updated team roster; SmolLM3 is a supplementary cached checkpoint. Exactly four quiet configurations completed 200 tasks each, with valid energy for every task. No mixed-layer quantization was used.

| Model | Recipe | Correct / 200 | Accuracy | Median latency (ms) | GPU J/request | Amortized GPU J/success | Peak process GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-2B | BF16 | 120 | 60.0% | 167.27 | 38.23 | 63.72 | 5.14 |
| MiniCPM5-2B | NF4 | 82 | 41.0% | 354.27 | 47.36 | 115.51 | 2.57 |
| SmolLM3-3B | BF16 | 78 | 39.0% | 183.15 | 57.73 | 148.03 | 6.22 |
| SmolLM3-3B | NF4 | 70 | 35.0% | 394.51 | 67.05 | 191.57 | 3.40 |

## Findings

- MiniCPM5-2B: NF4 changed accuracy by -19.0 percentage points, median latency by 2.12×, and GPU energy/request by 23.9%. Observed process memory fell by 50.0%.
- SmolLM3-3B: NF4 changed accuracy by -4.0 percentage points, median latency by 2.15×, and GPU energy/request by 16.1%. Observed process memory fell by 45.4%.
- For MiniCPM5, BF16 solved 44 tasks that NF4 missed; NF4 solved six tasks that BF16 missed. Both solved 76. These are paired observations on 200 distinct questions, not 400 independent questions.
- Lower memory did not imply lower latency or energy in these tested NF4 deployments. The results concern bitsandbytes NF4 on this GPU; they do not establish how GPTQ, AWQ, native FP8, NVFP4, GGUF or another device performs.
- MiniCPM5 category accuracy changed from 80% to 70% for formatting, 62% to 48% for workspace, 44% to 20% for context tracking, and 54% to 26% for unsupported requests. Exact JSON/value failures dominate; this is a contract-following benchmark, not a claim about general language ability.

## Methods and limits

- Dataset: exactly 50 tasks per category. Raw prompt bounds are 78–140 MiniCPM tokens; its native chat template yields 91–153 input tokens. Other historical tokenizer bounds and hashes are saved with the dataset.
- Greedy generation, batch one, disabled thinking where supported, maximum 256 output tokens. Native chat templates and tokenizer revisions are recorded. Vendor BFCL/tau results are not directly comparable to this custom score.
- Scores: 150 strict structural-JSON tasks, 11 bounded read-only SQLite fixtures, 11 POSIX ERE fixtures, and 28 Bash/Git canonical syntax checks. The latter are stricter than complete semantic equivalence. Model-generated shell commands were never executed on the host.
- Energy: raw cumulative NVML GPU-device energy over repeated fresh backend generation requests, including prefill/decode and host gaps within each block; excludes loading, grading, tool execution and whole-system energy. Block outputs were checked against primary token IDs. Primary latency and accuracy use the separate single request.
- Mini recipes share one-second minimum energy blocks; Smol recipes share half-second blocks. Compare recipes within their matched protocol. Do not pool these windows or the earlier transfer-overlap run into one energy average.
- One independent model-load acquisition per quiet recipe, in fixed BF16-then-NF4 order; no counterbalanced reload study or external-meter calibration was performed. Energy repetitions do not enlarge the accuracy sample. The 200 synthetic tasks do not represent all production traffic.
- No quiet task hit the execution deadline. Smol BF16 reached the 256-token cap on one task and NF4 on three; those remain scored under the fixed output budget. Mini reached no output limits.
- Peak memory is the largest sampled NVML process allocation during this workload, including measurement/runtime overhead. It is not checkpoint file size or a guaranteed peak for longer contexts.
- The first Mini warm-up failed because token_type_ids were unsupported. Its zero-attempt acquisition is retained without an accuracy score. The corrected runner was frozen for both successful Mini recipes.
- The earlier Smol transfer-overlap run completed 200 tasks at 39%, but only 66 energy windows were valid; its valid-subset energy average is not a full-dataset estimate. Its recorded source hash is retained, but exact historical source bytes were not recovered. All four quiet runs have the exact frozen source snapshot.

## Remaining updated-roster coverage

MiniCPM5-2B is the only updated-roster model tested here. LFM2.5-2.6B, Granite 4.2 3B, Nemotron 3 Nano 4B and Qwen3-8B have pinned publisher revisions but no measurements on this dataset yet. Qwen3-8B BF16 weights alone exceed the 12 GiB allowance; a quantized run requires separate admission. Nemotron needs review of its custom model code/dependencies.

## Reproduce and inspect

```bash
python scripts/analyze_agentic_uniform.py \
  --collected results/agentic-uniform-20261025/server \
  --output results/agentic-uniform-20261025/analysis
```

- Dataset: `benchmarks/edge_tasks/tasks-200.json`; dataset/fixture/source hashes are recorded in each run.
- Raw immutable server export: `metrics-final-20261025.zip`, 609,034 bytes, 53 SHA-verified payload files. SHA-256: `cf0591ef49267819bc31a9da64c2cf001cb8c0904c9b8bd6704488396a12df04`.
- `analysis/figures/`: PNG and PDF plots, separate from CSV dataframes.
- `analysis/dataframes/matched-precision-comparisons.csv`: only pairs matching model/checkpoint, source, dataset, fixture, runtime, template, ordering, device and energy protocol.
- `SESSION_HANDOFF.json` and `collection-verification.json`: cleanup, coverage and integrity evidence.
- GPU work ended at 21:49:03 IST on 25 October 2026, before the 21:50 stop. All owned producers stopped; SSH and transfer helpers were closed. No later automatic run is scheduled.
