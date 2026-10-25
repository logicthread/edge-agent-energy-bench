# Live benchmark status

Updated: 2026-10-25 21:53 IST. This file records confirmed milestones; it does not control execution.

## Allocation and scope

- Booking ends at 22:00 IST; GPU execution stops at 21:50 for export.
- Allowed process-memory cap: 12 GiB.
- Uniform BF16 and NF4 only. Mixed-layer quantization is deferred.
- All current work is in `edge-agent-energy-bench-unified`, branch `integration/m4-rtx-unified`.
- Code, frozen dataset, model pins and documentation are committed as `b88bf4c` (`Add uniform quantization evaluation on200agentictasks`). Final raw results are collected and verified locally; their Git integration is handled by the primary agent.
- Forty-five CPU tests passed, including the real tiny-Llama generation regression. The parent repository's `.gitignore` edit remains uncommitted as requested.

## Completed quiet acquisitions

| Model | Recipe | Correct / tasks | Accuracy | Valid energy | Median request latency | Mean GPU J/request | Energy block |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-2B | BF16 | 120 / 200 | 60.0% | 200 / 200 | 167.27 ms | 38.232 | 1.0 s |
| MiniCPM5-2B | NF4 | 82 / 200 | 41.0% | 200 / 200 | 354.27 ms | 47.359 | 1.0 s |
| SmolLM3-3B | BF16 | 78 / 200 | 39.0% | 200 / 200 | 183.15 ms | 57.733 | 0.5 s |
| SmolLM3-3B | NF4 | 70 / 200 | 35.0% | 200 / 200 | 394.51 ms | 67.049 | 0.5 s |

These are 800 task evaluations across four configurations of the same 200 distinct tasks, not 800 independent accuracy questions. These are custom-dataset pilot results. Compare each matched pair within its measurement cohort; energy is GPU-device energy, not whole-system energy.

## Confirmed milestones

- The dataset contains exactly 200 tasks, 50 per category, with 50 workspace fixture definitions.
- Fourteen dataset checks passed, including executable checks for all 50 known workspace gold answers. Runner/scorer CPU checks passed, including all 200 gold answers and the real tiny-Llama generation regression.
- SmolLM3-3B BF16 completed all 200 tasks at 21:11:24: **78/200 correct (39%)**. Category accuracy: formatting 70%, multi_turn 44%, workspace 34%, rejection 8%. Median request latency: 171 ms. Energy is valid for 66/200 requests; 134 windows shorter than 0.2 seconds are flagged invalid, not reported as zero energy.
- MiniCPM5-2B finished downloading locally and passed the publisher's full weight SHA-256 check.
- All 76 MiniCPM5 parts reached the server; remote assembly and publisher SHA-256 verification completed at 21:19:40. The model is ready on the server.
- SSH reconnected at 21:25:07 using a fresh connection after the university network returned. The completed SmolLM3 summary has been retrieved. MiniCPM5 BF16 acquisition `minicpm5-bf16-quiet-01` failed during warm-up before any scored task: the tokenizer emitted `token_type_ids`, which Llama generation rejects. The raw initialization failure is retained; it is **not a 0% model-accuracy result**. The testing agent filtered that unsupported input and passed a tiny-Llama CPU regression before launching fresh BF16 `-02` and NF4 acquisitions with the same corrected source. No dataset or gold answers changed.
- The corrected MiniCPM BF16 `-02` acquisition is **complete: 120/200 correct (60.0% accuracy)**. Amplified energy is valid for all 200 requests; median unamplified request latency is 167.27 ms. The real tiny-Llama generation regression passed before this corrected source was frozen. Mean amplified GPU energy is 38.232 J/request. Amortized energy is 63.720 J/success, including failed-attempt energy. Category accuracy: formatting 80%, multi_turn 44%, rejection 54%, workspace 62%. Its complete raw directory is now local at `results/agentic-uniform-20261025/server/minicpm5-bf16-quiet-02`.
- Uniform MiniCPM NF4 is **complete: 82/200 correct (41.0% accuracy)**, with valid amplified energy for all 200 requests. Median primary request latency is 354.27 ms and mean GPU energy is 47.359 J/request. Both Mini recipes used the same corrected frozen source, task dataset and one-second energy protocol. These are custom-dataset pilot scores, not BFCL or vendor benchmark scores.
- The supplementary quiet SmolLM3 pair is complete: BF16 78/200 (39.0%), NF4 70/200 (35.0%), both with 200/200 valid energy. Its final NF4 process exited successfully at 21:49:03, before the controller cutoff at 21:49:30.
- **Owned GPU cleanup was confirmed at 21:51:27:** no owned benchmark producer remains. No further GPU work will start. Another user's subsequent GPU process was left untouched.
- Final metrics archive created: 609,034 bytes, 53 payload files; SHA-256 `cf0591ef49267819bc31a9da64c2cf001cb8c0904c9b8bd6704488396a12df04`. **The archive is now local and independently verified**: `results/agentic-uniform-20261025/metrics-final-20261025.zip`. All 53 payload files passed SHA-256 and byte-count checks; no model weights or dependency bundles are included. Raw acquisition directories are under `results/agentic-uniform-20261025/server/`, and `collection-verification.json` records the checks and owned-producer cleanup.
- SmolLM3 raw results and summary are now copied locally under `results/agentic-uniform-20261025/server/smollm3-bf16-overlap-01`.

## Next actions

1. Final copy and independent archive/payload verification are complete before 22:00.
2. Analyze the four completed quiet acquisitions, preserving their matched energy protocols and keeping the initial transfer-overlap run separate.
3. Preserve raw responses, the warm-up failure, input hashes, source identities and exclusion flags with the report. No further GPU work is scheduled.

The initial SmolLM3 acquisition is a supplementary cached-model run with transfer overlap; the later quiet Smol pair is a separate cohort. Keep its energy/timing cohort separate from quiet MiniCPM runs. The reported 39% is measured on this custom 200-task benchmark, not BFCL or tau-bench. Its short-window energy coverage is insufficient for a complete per-task energy comparison.

## Frozen input identities

- Dataset SHA-256: `cbb8f49062b98a5653f3c1f5679b99470f150c6090c4b66e641dc708be40657d`.
- Workspace fixtures SHA-256: `cad079324bb0bcc31b9bd9b350706acd3dd0deea2a447a7c28e0f167df4e859e`.
- MiniCPM5 checkpoint: `openbmb/MiniCPM5-2B`, revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52`.

Status coordination is complete for this booking. Milestone KDE notifications were sent, including local export verification. Only the testing agent owns SSH, transfers, and GPU launches; it checks existing processes before starting another worker.
