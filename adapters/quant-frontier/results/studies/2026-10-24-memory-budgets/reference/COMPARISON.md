# Reference: teammate's Apple M4 study

Source: [19 October progress report](/home/doink/pai/2026-10-19_progress_report.docx), SHA256 `90a33547d0aae639db2d84be22a1eca3ac64a99f2b10cd8961d4900ee408935c`. This comparison uses the supplied report; its raw runs and calibration implementation have not been independently audited here.

## Findings that inform our adapter

The report describes sensitivity profiling followed by a multi-choice knapsack allocator over Q3–Q8 and, for LFM, F16. It reports 29–51% lower agent-text KL for selected matched-byte LFM/Qwen comparisons, with little or inconsistent benefit for Granite. Its search covers more precision choices than our current NF4/BF16 block ranking. Both approaches still need measured combined-policy quality, memory and energy: isolated sensitivities do not establish an additive model of the complete network.

Matched-memory uniform controls are particularly useful. They help distinguish an allocation improvement from simply spending more bytes. His observation that a Qwen recipe improves agent-text KL while worsening WikiText KL also argues for representative calibration data. Our present WikiText-only selection cannot establish the best allocation for agent tasks.

His reported tied-embedding placement fix saves 0.2–0.5 GB with byte-identical output. Storage aliasing and runtime duplication should therefore be audited before attributing every memory gain to precision. This does not establish that our CUDA models have the same duplication.

His MPS reproduction reports substantially increased NF4 decode energy despite smaller weights. Our CUDA measurements also show that smaller weights do not guarantee lower energy or latency. This supports evaluating **hardware, runtime, kernels and quantization together**. It does not isolate a hardware-only causal effect. The suspected unfused Apple NF4 expansion remains a hypothesis in his report.

## Comparisons requiring alignment

| Dimension | Teammate report | Current RTX study |
|---|---|---|
| Main roster | LFM2.5, Qwen3.5, Gemma 4 E2B, Granite H | Proposal's seven checkpoints; five overlap his separate reproduction |
| Memory | Process physical footprint, 8K context, decimal GB | GPU serving/load/evaluator peaks, C512, GiB |
| Energy | IOReport GPU/DRAM; SMC system energy above idle | NVML GPU-device absolute request energy |
| Quality reference | BF16 for LFM; Q8 for some KL studies | Fresh same-checkpoint BF16 for every model |
| Workload | Agent tasks plus separate reproduction workloads | Fixed B1/C512/G64, WikiText PPL and 128 ARC-Easy items |

These are separate experiment groups, not a joint Pareto frontier. Four decimal GB is approximately 3.725 GiB, before headroom; unit conversion alone cannot reconcile the memory scopes. His reported 31 pJ/byte DRAM calibration must not be applied to our Nsight traffic to estimate RTX DRAM energy. Neither that report's calibration nor our device counters provide external whole-system validation.

## Next implementation step

1. Add streaming BF16-teacher KL and top-1 agreement on disjoint representative TRAIN text, while retaining heldout PPL and task accuracy. Keep teacher/reference identities explicit.
2. Extend the current two-choice block search to a hardware-supported multi-choice allocator. Validate actual recipe storage and serving peaks, including workspace and context; static tensor bytes are not deployment memory.
3. Compare recipes at matched memory and benchmark end-to-end energy and latency. A KL-minimizing knapsack is not itself an energy optimizer.
4. Add a larger agent-task evaluation with checked outcomes. Define energy per success as total attempt energy divided by successes, including failed-attempt cost and handling zero successes explicitly.

The reported ten-task, single-repeat success differences are preliminary; our 128-item ARC subset also has limited resolution. Today's layer policies remain frozen. No KL search, knapsack allocation or new agent-task experiment is claimed for this run.
