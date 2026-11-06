# Evaluation 1 — presentation guide

Present slides 1–12 in ten minutes. Slides 13–16 are backup material for the five-minute discussion.
Timing and a full script are in `speaker-notes.md` and the PowerPoint notes pane.

## Rubric coverage

| Criterion | Slides | Evidence |
|---|---|---|
| Problem, Goal & Novelty (6) | 1–3 | Decision problem, constrained objective, device-aware contribution and implementation status |
| Baseline & Initial Experiments (6) | 4–9 | Frozen tasks, completed coverage, RTX frontier, latency/memory, PTQ/QAD and M4 thinking comparison |
| Proposed Approach (6) | 3, 10–12 | Detect/configure/measure/select pipeline, failure-driven ablation, feasibility and quality constraints |
| Experimental Plan & Clarity (7) | 10–12 | Matched precision ladders, controls, separate development/evaluation, independent repeats and success criteria |

## Likely questions

**What exactly is the baseline?**
The completed baseline is a set of fixed published Q4 deployments on the same task list.
It establishes current deployment performance. Each model's own BF16/F16 baseline is still
required before attributing improvements to reduced precision; that experiment is planned.

**What is new if you use existing models and quantizers?**
The proposed contribution is an adapter that pairs real task outcomes with hardware-specific
resource measurements and returns feasible Pareto choices. The task-level measurement,
provenance and decision workflow are the contribution; we do not claim a novel quantizer.
Recommendation quality on untouched tasks remains to be validated.

**Why task accuracy rather than perplexity?**
The current problem is useful agent execution. Official checkers verify tool arguments,
trajectories or simulator state; perplexity alone does not test those behaviors. Perplexity
can be a supplementary within-model diagnostic. Overall accuracy depends on the fixed
100/30/20 task mixture, so the deck also reports separate task families.

**Did QAD beat PTQ?**
It achieved six additional successes (+4 percentage points), with about 11% higher energy
and latency in this acquisition. There were 13 QAD-only and 7 PTQ-only successes; the exact
two-sided McNemar p-value is approximately 0.263. This is a pilot signal, not established
superiority, and the published artifacts do not constitute controlled same-data QAT training.

**Which device is more energy efficient?**
The current energy boundaries do not support a direct device ratio. M4 is above-idle
SoC+DRAM; RTX is gross GPU-board energy. Report separate frontiers until boundaries align.

**Is 150 tasks enough to establish a 1–2 point accuracy loss?**
Not reliably in general. A 150-task pass has 0.67-point granularity and sizable uncertainty.
Use matched task intervals, specify the allowed loss before testing, and expand the untouched
test set if that bound cannot be resolved. Repeating greedy inference does not add new tasks.

**What happens if a task fails?**
It remains in the accuracy denominator and its energy remains in the energy total. Report
successes per total joules or total joules per success; do not drop failed-task costs.
Incomplete configurations remain labelled and are excluded from the primary frontier.

**What is the most important next run?**
Finish LFM's BF16/Q8/PTQ-Q4/QAD-Q4 matrix, then validate repeats and proceed to the next
model. Verify lineage and runtime equivalence first. Complete comparisons take priority over
adding more isolated Q4 model points.
