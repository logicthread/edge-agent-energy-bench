# Evaluation I peer-project review

Reviewed 11 November 2026. Scope: the supplied course SharePoint **Eval I** folder.

## Coverage and evidence boundary

The folder was accessible through its anonymous shared-link permissions. All **30 files** were inventoried: **29 nonempty decks**, one empty `Presentation.pptx`, and no subfolders. The nonempty uploads contain **492 slide/page instances**, including repeated documents, revisions and animation frames. There are 27 byte-unique nonempty files. After grouping duplicate uploads and project variants, they represent **24 project groups including our Team 05**; one group's team number is not stated in the deck.

Every usable file was downloaded and text-extracted; all deck/page outlines were screened for relevance. The directly relevant energy decks and adjacent edge/KV projects were read in detail. Sparse/image-based PDF pages were additionally OCR-processed (42 pages, including duplicated animation frames), and key result slides were visually checked. The full file inventory records source URLs, sizes, page counts and SHA-256 hashes.

**These are claims reported in the mid-evaluation slides.** No peer result was reproduced, no peer source repository was audited, and planned final-evaluation work must not be described as completed. Retrieval on 11 November does not mean these slides document each team's latest November progress. Peer power/energy scopes, models and tasks differ; the numbers below are not a cross-team performance leaderboard.

The downloaded peer slides and extracted/OCR text remain in the ignored local directory `artifacts/team-presentation-review-20261111/`. They are not copied into our tracked results or presented as our work. Review metadata is in [the inventory CSV](peer-eval1-inventory-20261111.csv).

## Executive assessment

The strongest direct overlaps are **Teams 01, 02, 03, 04 and 09**. **Teams 16 and 21** are particularly close to our adapter/edge framing; Teams 17, 19 and 20 supply important quantization/runtime controls. Team 25 shows a useful energy/quality pipeline experiment.

Our strongest distinguishing feature in these decks is **strict successful completion of multi-step tool-using tasks on quantized local models**, with separate M4/RTX deployment scopes. Most close teams optimise tokens, mathematical answers, kernels, memory feasibility, or another modality. This is a distinction within the reviewed class projects, not a claim of worldwide research novelty.

Our main gap for the final evaluation is a controlled improvement beyond the benchmark: a specific intervention, strong matched baseline, ablations, protected evaluation and independent acquisitions. Several peers already show that smaller/faster/lower-power does not automatically imply a better complete application.


## Directly overlapping energy projects

### Team 01 — decode energy and hardware controls

They study Qwen2.5-3B in vLLM using FP8 KV, speculative decoding, power caps and SM-clock locking. Reported controls show that lowering a power cap can save prefill energy while leaving decode energy almost unchanged; clock locking affects both. Their RTX PRO 6000 example reports 0.84× decode energy at 0.82× speed around 1545 MHz. Their summary reports 0.77× on RTX PRO 5000, and a combined configuration at 0.59× energy with only two repetitions.

FP8 KV savings grow at large context/batch, reaching a reported 0.63× J/token at 32K×32, with a perplexity trade-off. Speculation can also become slower and more expensive at long context.

**Implication:** static cap/clock sweeps, generic speculation, or KV compression alone would overlap strongly. Their useful lesson is a matched control and a measured energy–latency curve. Their serving tokens/code-editing scope differs from our strict agent outcomes. Hardware-management controls would also need administrator permission on shared machines.

Sources: [Team01.pdf, p. 5](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team01.pdf#page=5); [Team01.pdf, p. 10](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team01.pdf#page=10).


### Team 02 — reasoning energy and component attribution

This is the closest overlap with our thinking-budget idea. They use Qwen3-8B BF16 on the same RTX PRO 5000 hardware class, with a 30-problem MATH-500 pilot and three trials. Their slide reports thinking-off/on at 606/3,794 output tokens and 3.0/19.8 kJ per answer, while both score 90% on those 30 problems. They also report token cost growing from 5.03 to 5.68 J along a long trace.

The `team02_new.pdf` version prioritises component energy versus trace position, then correct/wrong-answer attribution, and treats thinking-budget experiments as a later component. The other upload puts budget truncation first; both were inspected.

**Implication:** a thinking on/off graph or static budget sweep is already covered. We can differentiate through tool feedback, protocol failures, recovery and quantization-conditioned decisions under strict agent success. Their percentage-of-natural-trace budgets are useful offline analysis but would require unavailable future length if directly used as an online policy.

Sources: [team02_new.pdf, p. 5](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team02_new.pdf#page=5); [team02_new.pdf, p. 7](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team02_new.pdf#page=7).


### Team 03 — kernel energy versus speed

They change softmax and LayerNorm kernels one optimisation at a time on an L40S, at DRAM-sized and L2-sized inputs. Their slides report energy-counter linearity near 2×, typical 1.4% repeatability variation, and sampler overhead below 1%. They also report that the clock giving minimum energy changes with data size: 900 MHz for large inputs versus 2100 MHz for L2-sized inputs. One comparison saves 19% energy at about 4% extra time.

**Implication:** profiling and sensor validation are part of the evidence, not just decoration. We should strengthen counter-window/overhead checks and repeated acquisitions, but their microkernel optimum cannot be transferred to our agent trajectories. The clock experiment is already represented in the class.

Sources: [Team03.pdf, p. 5](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team03.pdf#page=5); [Team03.pdf, p. 6](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team03.pdf#page=6).


### Team 04 — lifecycle energy under a quality constraint

They optimise adaptation/setup plus serving energy on T4 for MNLI and XSum, using the model `E_setup + N × e_request`. They include retained training, conversion and a load in setup, with repeated serving blocks. Their decision maps report a switch near 42,000 MNLI requests at one quality cut, and around 63,800 XSum requests when a student's setup cost is repaid. Those are projected break-even points from measured slopes, with narrow quality margins explicitly noted.

**Implication:** a quality-constrained “choose the cheapest configuration” interface already has a close class analogue. Our adapter should additionally demonstrate agent feedback and a concrete policy improvement. Their accounting suggests a useful secondary experiment for us: include profiling/calibration and loading costs, then report the request volume needed to amortise them. We should not copy their numerical break-even points.

Sources: [team04.pdf, p. 5](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team04.pdf#page=5); [team04.pdf, p. 7](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team04.pdf#page=7).


### Team 09 — energy-optimal speculative decoding

They report 7,488 generations across three draft-length sweeps, using Qwen2.5 targets/drafter, GSM8K, T4 and RTX PRO 5000. A token-identical greedy-output gate controls correctness relative to each target's plain decoding. Their fastest and lowest-energy draft lengths differ in all three sweeps; selecting the fastest costs a reported 36.6%, 14.0% and 6.9% more energy, respectively. These are per-token, above-idle GPU results.

They propose replay-based component attribution and prediction of energy-optimal draft length; that part remains next-phase work. Their phase meter is not presented as kernel-level Nsight attribution.

**Implication:** energy-optimal speculative length is already a specific peer contribution. Their paired prompt ordering and correctness gate are useful experimental practices. Our task success is broader than exact output agreement or tokens/s, and our RTX gross-energy boundary differs from their above-idle one.

Sources: [Team09.pdf, p. 4](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team09.pdf#page=4); [Team09.pdf, p. 8](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team09.pdf#page=8).


## Closest adjacent projects

| Team | What their slides show | Consequence for our choices |
|---|---|---|
| 16 | KV dtype/context/batch feasibility harness, NIAH and perplexity quality gates, measured memory/OOM crossover tables. The closing roadmap still lists energy measurement. | “Detect hardware and sweep memory/quality” alone is not a distinctive final contribution. We have stronger current task-energy evidence; they have explicit feasible/infeasible regions. |
| 17 | AWQ decode bottleneck on Turing; INT8 KV reduces load-only time but not full attention latency in their baseline. | Smaller cache does not establish faster or lower-energy inference; backend/kernel controls matter. |
| 19 | Sensitive-head KV bit allocation and held-out checks. A strong KIVI-style uniform 3–4-bit control removes much of the apparent need for mixed bits. Fused mixed-bit kernel work is proposed. | Do not reintroduce heterogeneous KV precision as our novelty. Use strong uniform-format controls and measure full execution overhead. |
| 20 | Hard KV eviction can retain near-baseline perplexity yet lose passkey retrieval. Simulated INT2 soft eviction restores retrieval; fused execution is proposed. | Task success must accompany generic quality proxies. Their quality result is not yet a measured fused-kernel energy result. |
| 21 | LFM2.5-VL GPU graph/fusion/streaming-kernel results: reported 1.75–2.7× decode speed and 30–58% less energy per word; Jetson evaluation planned. | Cross-device edge framing alone is insufficient. Their result is VLM kernel execution; ours can target quantized multi-step decision behaviour. |
| 25 | Omni-modal retrieval: visual token budgets reduce measured dev-tier GPU energy; overlap is a further pipeline intervention. | Shows how to connect a cost-reduction knob to task quality. CPU-decode/GPU overlap and video retrieval differ from serial text-agent interaction. |

Sources: [Team16.pdf, p. 30](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team16.pdf#page=30); [Team17.pptx, p. 5](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team17.pptx#page=5); [Team_19.pptx, p. 23](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team_19.pptx#page=23); [Team20.pdf, p. 12](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team20.pdf#page=12); [Team21.pdf, p. 16](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team21.pdf#page=16); [team25.pdf, p. 5](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team25.pdf#page=5).

Team 16's example reports Mistral INT8/INT4 fitting an 8K×4 configuration where its BF16 cache path OOMs, but the result tables do not supply completed energy values. Team 19's 32K×8 example reports naive HF INT4 at 139.4 ms/token versus 53.8 for HF BF16; a fused vLLM FP8 path is 20.2 versus 26.1 ms/token on its matched vLLM BF16 path. Team 20 explicitly labels its quality experiment as simulated INT2. These qualifications prevent a misleading “all low-bit methods save energy” conclusion.

Team 21's small observed benchmark differences and nonsignificant McNemar tests do not establish quality equivalence; the same statistical caution applies to our report. Team 25 reports 0.33× dev-tier energy at 0.5 fps with changed embeddings and a retrieval-quality check; this is a workload-specific trade-off, not a general energy-preserving transformation.


## Other projects screened

Team 10 adds energy to a DDSP harmonic-synthesizer optimisation study; its baseline comparison is a PyTorch port versus the compiled angular path, not the proposed custom kernel. Team 11 reports 12% less training-step energy for sparse-autoencoder kernels against its OpenAI-kernel reference. Team 14 includes energy per streaming-speech chunk in its planned megakernel evaluation. These are relevant methods examples, but different application scopes.

Teams 12/13 target diffusion quantization overhead; Team 18 targets low-precision GEMV. Teams 06/24 and the unnumbered “Draft First, Decode Later” deck address speculative-decoding verification, target training or asynchronous branch scheduling. Team 15 studies a decision-model inference engine. Team 22 targets multi-GPU gradient synchronisation; Team 23 targets exact early-exit serving of looped models. None makes our existing multi-step BFCL/telecom task-energy experiment redundant, but they reinforce the need to identify a specific mechanism and compare against strong runtime baselines.

A project-by-project source map follows; “reported” means stated in these slides, not independently verified here.


| Project | Topic | Overlap | Status described in slides | Source |
|---|---|---|---|---|
| Team 01 | LLM decode J/token; FP8 KV, speculation, clocks and power caps | Direct energy overlap | Measured sweeps on multiple GPUs; code-editing evaluation planned | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team01.pdf#page=1) |
| Team 02 | Component energy of Qwen3-8B thinking; MATH-500 | Closest reasoning overlap | 30-problem on/off baseline; component attribution and budget experiments proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team02_new.pdf#page=1) |
| Team 03 | Softmax/LayerNorm kernel energy versus speed | Direct measurement overlap | Kernel ladders, sensor checks and clock sweeps reported | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team03.pdf#page=1) |
| Team 04 | Quality-constrained lifecycle energy of adaptation and serving | Direct decision-system overlap | T4 serving/setup measurements and extrapolated request-volume decision maps | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team04.pdf#page=1) |
| Team 05 (ours) | Energy per successful quantized agentic task on M4 and RTX | Our reference | Nine complete settings; adaptive deployment policy proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team05.pdf#page=1) |
| Team 06 | Exact speculative decoding with low-precision verification | Adjacent inference systems | Speculation baselines measured; fused/certified INT8 verification proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team06.pdf#page=1) |
| Team 09 | Energy-optimal draft length for speculative decoding | Direct energy overlap | Three complete sweeps; component attribution/prediction proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team09.pdf#page=1) |
| Team 10 | DDSP harmonic synthesis, numerical error, fusion | Secondary energy metric | PyTorch/compiler baselines measured; custom fused kernel proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team10.pdf#page=1) |
| Team 11 | Sparse autoencoder training kernels | Secondary energy metric | Reported speed and energy improvements on cached activation training | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team11.pdf#page=1) |
| Team 12 | Accelerating PTQ4DiT with offline transformations and fused kernels | Adjacent quantization systems | Baseline quantization/dequantization bottleneck; kernel implementation/ablations planned | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team12.pptx#page=1) |
| Team 13 | Fused AdaLN and NVFP4 activation quantization for diffusion | Adjacent quantization systems | Stock NVFP4 bottleneck measured; fused quantization kernel proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team13.pdf#page=1) |
| Team 14 | Persistent megakernels for streaming speech recognition | Secondary energy metric | Launch/memory bottleneck analysis; persistent encoder approach proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team14.pdf#page=1) |
| Team 15 | MegaJulia decision-model inference engine | Adjacent agent/decision inference | CPU/GPU baselines and layer-kernel results; full megakernel proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team15.pdf#page=1) |
| Team 16 | Quality-gated KV quantization feasibility harness | Close adapter/memory overlap | Memory/quality crossover tables; energy measurement remains on roadmap | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team16.pdf#page=1) |
| Team 17 | AWQ decode-attention bottleneck and INT8 KV on Turing | Adjacent quantization systems | INT8 memory/latency controls and SIMT smoke test; full kernel work planned | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team17.pptx#page=1) |
| Team 18 | Fused BF16/FP8/INT4 GEMV for batch-one decode | Adjacent kernel systems | Gated kernel benchmarks on Ada/GB10; other GPU coverage qualified | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team18.pdf#page=1) |
| Team 19 | Per-head heterogeneous KV precision and fused execution cost | Close memory/quantization overlap | Head sensitivity/quality and uniform-backend controls; mixed-bit kernel proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team_19.pptx#page=1) |
| Team 20 | KV eviction failure and compressed soft eviction | Close memory/quality overlap | Retrieval/quality results with simulated INT2; fused two-tier kernel proposed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team20.pdf#page=1) |
| Team 21 | LFM2.5 vision-language inference on GPUs and Jetson | Closest edge optimisation overlap | GPU kernel/graph improvements reported; Jetson work planned | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team21.pdf#page=1) |
| Team 22 | PCIe multi-GPU gradient synchronisation | Different primary topic | Scheduling/compression results; quality validation follow-up listed | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/Team_22.pdf#page=1) |
| Team 23 | Exact early-exit serving of looped LLMs | Adjacent adaptive inference | Full-depth and multi-GPU baselines; lazy/deferred execution designs | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team23_eval1.pdf#page=1) |
| Team 24 | Target fine-tuning and smarter speculative acceptance | Adjacent speculative inference | DFlash baseline and initial fine-tuning; further policy work planned | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team24.pdf#page=1) |
| Team 25 | Visual token budgeting and CPU/GPU overlap for retrieval | Energy plus pipeline optimisation | Dev-tier token-budget results; overlap/full-tier final measurements planned | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/team25.pdf#page=1) |
| Team number not stated | Draft First, Decode Later: asynchronous speculative decoding | Adjacent speculative inference | Partial-prefix publication and branch scheduling proposal; distinguish cited prior performance | [Deck, p. 1](https://iiitaphyd-my.sharepoint.com/personal/girish_varma_iiit_ac_in/Documents/AI%20Accel%20Course%20Project/Eval%20I/First_Eval_PPT.pdf#page=1) |


## What this changes for our final project

### Avoid a final claim built only on a common knob

- Static thinking caps/on-off: directly overlaps Team 02's planned budget study.
- Power caps/clocks: directly overlaps Teams 01/03.
- Generic KV precision feasibility: directly overlaps Team 16.
- Heterogeneous KV precision and soft eviction: directly overlaps Teams 19/20 and conflicts with our current decision to leave mixed quantization aside.
- Speculative draft-length selection: directly overlaps Team 09.
- A measurement dashboard or hardware detector alone: useful infrastructure, but several peers already propose decision tools or harnesses.

These can be controls, implementation components or credited comparisons; they should not be the whole novelty claim.

### Recommended distinguishing experiment

**Measure and reduce the energy of completing quantized, multi-step agent tasks by controlling reasoning at tool boundaries using observable feedback.**

Use a fixed model/weight-precision configuration per deployment, with a lightweight controller selecting supported reasoning budgets after actual tool observations. Calibrate energy cost by hardware, precision and context. Judge the complete task using the unchanged strict checker; include failed attempts, recovery and controller overhead in the declared scope. On RTX, record controller CPU runtime separately because the current energy counter excludes host CPU energy.

Research questions:

1. Does feedback-aware allocation improve strict-success/energy trade-offs beyond the best fixed budget selected on development tasks?
2. Does hardware/precision-specific calibration improve decisions over the same controller using a token-cost proxy?
3. When low-bit execution changes trajectories, are energy savings retained after repeated calls, protocol failures and recovery are counted?

Start with MiniCPM Q4/Q8 and supported reasoning controls. Treat LFM's protocol issue as a separate ablation; fix any template/parser defect before establishing the experimental baseline. Use development tasks to design the policy, then freeze it and evaluate protected task IDs. The existing 150-task pilot has already influenced design and cannot be described as untouched confirmation.

Controls: unrestricted inference; strongest fixed budget; token-based adaptive policy with matched observable features; proposed energy-aware policy. Remove feedback, precision calibration and device calibration separately. A policy that merely fails earlier is not a win: require a predeclared quality-loss criterion plus latency/memory constraints, and report uncertainty/inconclusive cases.

A secondary systems result can include the one-time profiling cost and show when serving savings repay calibration. That question is inspired by Team 04's accounting; apply it to our actual deployment costs rather than reusing their adaptation experiment.

### Practices worth adopting

- Team 03: validate counter repeatability, measurement overhead and operating-state sensitivity.
- Team 09: compare configurations on paired task ordering and keep interruption/resume coverage balanced.
- Teams 01/21: connect an intervention to a measured bottleneck and a strong runtime anchor.
- Team 19: test whether the apparent benefit survives a stronger uniform-format baseline.
- Team 20: retain application-level checks when perplexity appears unchanged.
- Team 25: change one optimisation at a time and pair energy changes with workload fidelity.

The defensible final outcome is a measured quality-constrained improvement, including its overhead and failure cases. This review establishes classroom overlap; a broader literature review is still required before claiming research novelty.

## Provenance and limitations

- File inventory: [CSV](peer-eval1-inventory-20261111.csv).
- Local originals/extracted text/OCR and machine-readable manifests: `artifacts/team-presentation-review-20261111/` (ignored).
- Two exact duplicate pairs: Team 13 and its descriptive NVFP4 upload; Team 25 and its descriptive retrieval upload.
- Team 16 has a named PDF, descriptive PDF and PPTX variants; their repeated animation frames are not separate experiments.
- Team 02 has two PDF variants with a meaningful change in proposed priorities; both were checked.
- One empty upload was not reviewable; no missing content was inferred from it.
- Only materials in the supplied folder were reviewed. Listed repositories, raw traces, unpublished November progress and statistical calculations were not independently audited.

