# What a unified report can compare

Hardware detection chooses a runnable software configuration. It cannot make two
different measurement protocols equivalent. A unified report should show common
models and labelled device/backend panels, then reserve cross-device ratios for
measurements with aligned inputs and energy boundaries.

| Difference | Existing observations | Consequence |
|---|---|---|
| ARC questions | Earlier M4/CUDA ARC128 cohorts overlap in only two item IDs | Absolute accuracy differences cannot be attributed to hardware. |
| ARC scoring | M4 `acc_norm` divides likelihood by UTF-8 bytes; CUDA divides by continuation tokens. Joint vs separate prompt/answer tokenization also differs. | Identical column names do not identify identical accuracy metrics. Saved M4 correctness alone cannot recover per-choice likelihoods. |
| Energy window | M4 headline is decode-only IOReport GPU energy; CUDA headline includes prefill and decode over the generation request. | Do not divide these values to claim a hardware energy advantage. PSTR whole-system energy is a separate scope again. |
| Memory | M4 shares unified memory and records physical footprint plus allocator peaks; CUDA records device process/allocator peaks. | Keep each memory scope named. An identical numeric GiB budget does not establish equivalent isolation. |
| Repetition | M4 visible files have three requests per model load; CUDA includes independent acquisitions with ten requests each. | Requests are nested observations, not independent retraining or reload repetitions. Repeated accuracy on the same questions does not increase dataset size. |
| Runtime | MPS NF4, CUDA NF4, MLX affine and GGUF kernels differ; prefill logits handling also differs. | A deployment-stack comparison is possible; a claim isolating hardware alone needs additional controls. |

The latest fetched M4 reproduction commit is recorded in `import-manifest.json`.
It adds MLX and llama.cpp timed data beyond the earlier review preserved under
`adapters/quant-frontier/results/references/m4-repository-20261025/`. That review's
"missing results" counts describe its earlier commit, not the new checkout.
GGUF quality uses a different PPL/tokenization/window protocol and has no ARC.
Compare its PPL change against its own GGUF BF16 baseline.

Other limitations remain visible: historical M4 NF4 effective bits use a packed
parameter-count denominator in the upstream summary; the earlier audit supplies
the arithmetic correction without modifying raw records. Main-study policy selection
uses evaluation proxies, so those KL gains are exploratory/in-sample evidence.
Thermal, clock-state, cooldown, contamination and sensor validity flags need to be
retained. The CUDA October 24 catalog uses 103 retained acquisitions and excludes
the quarantined acquisition; its raw evidence and exclusion audit are preserved.

For the next shared run, freeze exact checkpoint/tokenizer/data revisions, item IDs,
prompt/token fixtures, scoring formula, output length, batch/context, repetition
unit, energy interval, memory scope and a disjoint selection/evaluation split.
Save per-choice log-likelihoods plus byte/token lengths so both ARC conventions can
be recomputed. Larger held-out accuracy sets and uncertainty intervals are preferable
to overinterpreting tiny ARC128 differences.

Gemma's vendor QAT checkpoint does not establish identical continuation-training
examples or compute to the original checkpoint. NF4 applied to Q4_0-trained weights
is format transfer. Label those comparisons honestly; the adapter does not make
them a controlled same-data PTQ-versus-QAT training experiment.

`scripts/catalog_results.py` produces a common CSV with these scopes attached.
It deliberately does not compute a pooled cross-device Pareto frontier. Existing
within-cohort frontier tools and report figures are retained unchanged.
