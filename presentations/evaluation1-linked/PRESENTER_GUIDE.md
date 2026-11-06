# Presenter guide

Use all 15 slides for the ten-minute talk. The conclusion is now the final page.
Architecture is on page 5; the full result table is on page 11; the experimental roadmap is on page 14.
The main story is **useful work per joule**, constrained by quality, latency and memory.

## One-sentence answer to the rubric's key question

We aim to reduce joules per successful tool-using task against a fixed published-Q4 baseline,
using hardware-aware configuration and training-free inference policies, and will validate
that improvement with paired task checks, memory/latency limits and repeated energy acquisitions.

## Numbers worth remembering

- Shared benchmark: **150 tasks = 100 BFCL single + 30 BFCL multi + 20 tau2 telecom solo**.
- **Nine complete settings**: four M4 and five RTX. Qwen RTX is partial and excluded.
- M4 LFM QAD: **68.7%, 552 J/task, 803 J/success, 1.92 GiB**.
- RTX LFM QAD: **70.7%, 1,372 J/task, 1,941 J/success, 2.21 GiB**.
- MiniCPM M4 thinking on/off: **+14 accuracy points, 7.2× energy/task, 5.6× J/success**;
  retain the session/charging caveat.
- RTX LFM QAD/PTQ: **+4 points, +11% energy/task, p=0.263**, identical memory.
- LFM RTX telecom strict successes: **0/20 both**. ENV-only diagnostics: **15/20 PTQ,
  14/20 QAD**; different checks, never substitute for accuracy.
- **87–96%** of generated tokens are reasoning in the three M4 thinking-on runs.
- **47–53%** of M4 task energy is concentrated in the costliest 10% of tasks.

## Likely questions

**What is novel?**
The contribution is the combined measurement/selection workflow: deterministic agent task
checks, actual process memory, controlled thermal state on the laptop, and hardware-specific
frontiers. Existing work already studies LLM energy and successful-goal metrics; we do not
claim to invent those ideas or a new quantizer.

**Which baseline is completed?**
The fixed published-Q4, thinking-on, unconstrained deployment. MiniCPM thinking-off and
LFM PTQ/QAD are initial ablations. BF16/Q8 comparisons on this task workload are pending.
An earlier reproduction used a different model roster/workload; keep it labelled historical.

**Which model should I choose?**
It depends on the quality/resource requirement. LFM is attractive for cost and memory;
Granite has the highest observed strict accuracy; MiniCPM thinking-off is cheapest on M4
but only 51.3% accurate. Use feasibility constraints before optimizing J/success.

**Why not just J/token?**
A model may produce more tokens or fail after a long trajectory. J/success includes the
energy spent on both successful and failed tasks and therefore reflects useful completion.
Keep the explicit task success floor to prevent a cheap low-quality setting from winning.

**Why is telecom zero for LFM?**
The observed trajectories end with protocol errors, often after reaching a correct environment
state. ENV-only replay is a diagnostic and relaxes requirements; it cannot replace official
success. Constrained tool calls are a planned intervention, not a guaranteed fix.

**Can you say M4 beats RTX on energy?**
No direct joule ratio: M4 is above-idle system PSTR task energy (including display/SSD contributions); RTX is raw GPU-board sequence
energy and excludes the host CPU. Compare configurations within each device.

**Does p > 0.05 show that accuracy is preserved?**
No. Specify a tolerated loss before testing and require the paired uncertainty bound to stay
within it. Otherwise the result may simply lack statistical power. Overlapping individual
Wilson intervals do not prove equivalence either.

**Do three passes on 400 tasks give n=1200 for accuracy?**
No. Those are repeated observations on 400 distinct tasks. Repeated acquisitions help energy
and thermal variability; task-level accuracy uncertainty still depends on distinct tasks and
sampling design. Protect unseen tasks from tuning and report the already examined subset.

**Why is the memory residual about 0.18 GiB?**
It is the measured peak minus approximate weights and analytically computed KV. It includes
runtime/other memory and estimation error. It is not an independently validated universal
constant or proof of phone fit.

**What is actually implemented?**
Hardware detection/configuration, shared task drivers and official checkers, energy/memory
collection, raw-result archiving and Pareto reporting exist. Validated automatic policy
selection for the current roster and the new inference-policy ablations are proposed work.

**Why should the approach work?**
The baseline identifies substantial reasoning volume, protocol failures and KV memory costs.
The proposed levers target those measured costs. Quality loss, semantic errors and runtime
overhead could erase the benefit, which is why each intervention is paired with controls.

**What is the minimum next experiment?**
Complete LFM's matched precision ladder and current PTQ/QAD comparisons, plus focused
thinking-budget and tool-call-constraint pilots on appropriate models. Change one factor at
a time; prioritize full comparisons over new isolated models. Phone, concurrency and
speculative-decoding experiments follow the core study.

## How to present the distributions

Say **average / median / p90** in that order. P90 means the estimated 90th percentile
of task cost under this particular 100/30/20 workload mixture, not a 90% confidence bound.
All failed tasks are retained. For example:

- M4 Granite latency: **195.7 / 20.2 / 630.4 seconds**.
- RTX LFM QAD latency: **4.58 / 0.67 / 14.09 seconds**.
- RTX LFM PTQ latency: **4.13 / 0.71 / 12.13 seconds**.

QAD's lower median than PTQ does not imply a lower average or tail. Heavy trajectories
can reverse the ranking. Show all three statistics before proposing a latency budget.
Use the nine-row table on slide 11 for all complete configurations.

For RTX, distinguish the full-sequence energy budget from individual task-energy windows.
The latter have 146–150 valid rows per setting. Differences between their averages are
expected; never silently replace the primary full-sequence average. Memory is a configuration
peak and J/success is an aggregate; do not invent their task percentiles. Decode statistics
summarize per-task median speeds and power statistics summarize per-task mean power.

Telecom failure analysis is now one point on approach slide 10. Energy concentration is
one point on reasoning slide 8. Cross-device agreement is one point on results slide 6.
The detailed core ablations and later extensions share slide 14. References and
measurement caveats remain in speaker notes and the source audit, without separate slides.

## Architecture explanation for page 5

- **MiniCPM5-2B:** dense Transformer, 42 attention/feed-forward blocks; 16 query heads,
  2 KV heads, 128-dimensional heads.
- **LFM2.5-2.6B:** hybrid, 22 short-convolution blocks and 8 attention blocks; 32 query
  heads, 8 KV heads, 64-dimensional heads. PTQ and QAD have the same topology.
- **Granite 4.2 3B:** dense Transformer, 40 attention/feed-forward blocks; 40 query heads,
  8 KV heads, 64-dimensional heads. Do not confuse it with Granite 4.0-H.
- **Nemotron 3 Nano 4B:** 42 mixer stages: 21 Mamba-2, 4 attention and 17 standalone MLP;
  attention uses 40 query heads, 8 KV heads, 128-dimensional heads. These are stage counts,
  unlike Transformer blocks that include attention and feed-forward sublayers.
- **Qwen3-8B:** dense Transformer, 36 attention/feed-forward blocks; 32 query heads,
  8 KV heads, 128-dimensional heads. Current-phase results are partial (108 attempts).

GQA means grouped-query attention: multiple query heads share key/value heads, reducing
attention KV storage. At 16K/f16, the attention-only KV components are 0.66, 0.25, 1.25,
0.25 and 2.25 GiB respectively. Do not interpret these as full model footprints or all-state
memory; hybrids also maintain recurrent/convolution state. Architecture helps explain
memory behavior, but does not isolate a causal energy advantage in the current experiments.
