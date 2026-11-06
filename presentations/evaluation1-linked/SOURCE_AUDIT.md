# Source audit and presentation decisions

All four Google documents in `/home/doink/pai/links.txt` were read in full. Text snapshots,
original URLs and SHA-256 hashes are in `sources/`. The supporting report branch was fetched
read-only at `30c4cf8a72dfb629e940d8c3b210df80207cfd46`; its reports, metrics, chart source
and all 36 figures are preserved under `sources/report-branch/`. It was not merged into the
working branch. None of the Google documents or historical measurements was modified.

The deck follows the report's current question: how to reduce energy per successful agentic
task within quality, latency and memory constraints. It retains the hardware adapter and
quantization study, but does not present the entire project as an unfinished BF16 ladder.
The completed baseline is the controlled published-Q4 deployment; BF16/Q8 and inference-policy
comparisons are planned work. Layer-wise mixed quantization remains outside current scope.

## Quantitative checks

- M4: filter `tasks.csv` to `in_subset=True`; exactly 150 unique task IDs in each of four
  settings, 600 task rows. Recomputed energy, success, latency, reasoning counts and tail share
  match the corresponding report-branch metrics.
- RTX: five complete configurations, 150 tasks each. The additional Qwen acquisition has
  108 attempts and is excluded from complete-config plots. The full file has 858 attempts.
- RTX primary energy uses `configuration-summary.csv`'s validated **sequence** counter total,
  including inter-task gaps. Do not substitute an available-case mean over only the valid
  individual task windows. These are different boundaries and denominators.
- Paired MiniCPM M4 on/off: 26 on-only and 5 off-only successes; exact two-sided McNemar
  p = 0.0001921952. The session/charging caveat remains; this is not a controlled repeatable
  energy-effect estimate.
- Paired RTX LFM QAD/PTQ: 13 QAD-only and 7 PTQ-only successes; p = 0.2631759644.
- Cross-device agreement: Granite 137/150; LFM QAD 141/150; MiniCPM 138/150.
- LFM telecom: official strict success is 0/20 for both RTX variants. ENV-only diagnostics
  are 15/20 PTQ and 14/20 QAD; they bypass termination gating and omit ACTION/COMMUNICATE
  requirements. They cannot replace official accuracy.
- Generated CSVs and `verified-statistics.json` retain the exact numbers used in plots.

## Wording/statistics corrected from the draft documents

| Draft claim | Treatment in the presentation |
|---|---|
| F1: LFM QAD is cheapest on both devices | Qualified to the common thinking-on models. RTX PTQ is cheaper than QAD; M4 MiniCPM thinking-off is cheaper at much lower accuracy. |
| F2: overlapping CIs establish a statistical tie; accuracy transfers | Report uncertainty and 91–94% observed agreement. Neither interval overlap nor a nonsignificant difference test proves equivalence or transferable accuracy. |
| F4: multiply mean output tokens by median J/token | Use measured token volume and cost separately. A mean times a median is not an exact aggregate decomposition. A task's total energy also includes prefill/tool intervals. |
| F8: telecom failures establish no reasoning inability; constrained output fixes them | Present the observed protocol failure and partial ENV-only success. Grammar is an intervention to test, not a guaranteed semantic fix. |
| F14: weights + KV + a fitted 0.18 GiB predicts footprint accurately | Label the remainder as measured total minus estimates. This is an accounting decomposition, not independent validation of a universal memory predictor. |
| F15/F17: extrapolated context/phone memory | Not presented as measurements. Mobile studies remain future work; device allocation and runtime overhead need measurement. |
| F19: Q4 beats Q8 on these agent tasks | No such current-protocol experiment completed. Bandwidth arguments motivate the precision ladder; they do not replace it. |
| F20: GGUF never uses low-precision tensor hardware | Avoid this blanket assertion. Storage format does not determine arithmetic path; kernels vary by backend, operation, batch and device. Native-format claims require runtime/kernel verification. |
| F12: Qwen vs LFM single-turn uses 977 vs 273 J | Not used in the main deck. The validated sequence boundary is 977.598 vs 266.798 J/task; 273 is a different available-case mean. Qwen's parent acquisition is partial. |
| S1: p > 0.05 proves no accuracy loss | Replace with a predeclared quality margin and a paired confidence-bound/non-inferiority requirement. |
| S12: 400 tasks and repetitions guarantee CI width <5 points | Do not promise this. Around 70% accuracy, a marginal 95% interval at n=400 is roughly 9 points wide. Repeating the same tasks does not create new independent accuracy examples. |
| Full 400-task set as untouched confirmation | The 150-task pilot has already informed the approach. Protect new tasks from tuning, report old and new subsets separately, and use development sets for policy selection. |
| “Best official” vendor quantization | Describe the actual published Q4 baseline, without asserting it was proven best across all vendor formats. |
| RTX memory SKU uncertain (48/72 GB) | Use the 48 GB device recorded in the acquisition preflight. |

## Measurement and interpretation limits retained

M4 energy is lag-corrected PSTR above the measured idle floor; RTX energy is gross GPU-board
energy. Cross-device joule ratios and a pooled energy frontier are omitted. External meter
validation is still open. The M4 MiniCPM session mix and RTX warmup/transfer overlap remain
visible. Quality intervals describe task outcomes, not repeated acquisition variation.
Published QAD/PTQ checkpoints are not a controlled same-data training experiment.

## Literature use

The literature document informs positioning and the menu of future interventions. The deck
uses checked primary pages for ML.ENERGY, BFCL, tau2-bench and s1. It does not repeat unchecked
phone specifications, vendor speedups as measured energy gains, or a claim that the metric
is entirely novel. Links are in `references.md` and speaker notes; the separate reference slide was removed as requested.

## Requested distribution and slide revision

Recomputed average, median and p90 directly from the frozen task CSVs, including failures.
The generated `data/task-distributions.csv` contains 73 configuration/metric rows:
48 M4 rows (12 metrics × 4 settings) and 25 RTX rows (5 metrics × 5 settings).
Quantiles use pandas linear interpolation. Source-column names, units and coverage are
recorded alongside each summary. No quantiles are computed from configuration aggregates.

RTX task-energy percentiles exclude invalid windows explicitly (146, 147, 147, 150, 150),
while the primary mean J/task and J/success still use the validated complete sequence total.
M4 task-energy summaries retain all 150 rows per setting. Peak memory, strict accuracy and
aggregate J/success are not presented as per-task distributions. P90 is not an error bar.

The PSTR label is corrected to **Mac system energy above idle** throughout the generated
presentation. `DECISIONS.md` D-035 describes PSTR as a system signal including display/SSD;
therefore the earlier “SoC+DRAM” label was too narrow. This does not change any raw joules.

The slide reduction preserves caveats in context and references in notes and separate files.
A rendering issue in the editable PowerPoint was also corrected: paragraph font/size/color
now apply to every paragraph, independent of whether it has a hyperlink. The PDF and PPTX
share the same slide content/layout. Neither an actual PowerPoint render nor an external
power-meter validation is claimed.

## Architecture and final ordering revision

The former page 10 (quality-preservation criteria) was removed; the conclusion moved from
page 11 to the last page. All visible “Backup” labels and the requested slide-4 callout
were removed. A new architecture overview follows measurement setup as page 5; the deck
remains 15 pages and is retimed to ten minutes as a single presentation sequence.

All five architecture configurations were retrieved from the pinned official Hugging Face
revisions listed in `configs/agentic-models.json` and matched against local JSON content.
Copies and SHA-256 digests are in `sources/model-architecture/` and
`data/model-architectures.json`. Nemotron's official implementation maps M → Mamba-2,
* → attention, and - → MLP; counting its pattern gives 21/4/17 stages (42 total).
The earlier literature document left the Mamba count unverified; the new slide uses this
verified derivation, not a guessed count or the different 30B Nemotron architecture.

KV values are analytical attention-cache sizes at context 16,384, batch/slot one and f16.
They exclude recurrent/convolution state, weights and runtime allocations. They are not
new empirical memory measurements. Qwen retains the partial-run qualification.
