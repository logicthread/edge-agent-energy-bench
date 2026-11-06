from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import textwrap
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
slides=[
('Energy-aware local agents','Problem, baseline & experimental plan', ['Hardware-aware model and quantization selection for useful agent tasks','Apple M4 + NVIDIA RTX PRO 5000 Blackwell','Evaluation 1 • 28 October 2026 • 10-minute presentation'],None,'0:30. Our goal is successful agent tasks under resource constraints. Results are a pilot, not a finished quantization study.'),
('The problem: smaller does not always mean better','Problem, goal & novelty • 6 marks', ['Local agents must balance task success, energy, latency and memory.','A smaller checkpoint can generate longer trajectories and consume more energy.','Goal: minimize energy per task subject to accuracy, latency and memory limits.','Contribution: a hardware-aware adapter and reproducible, task-level Pareto selection.'],None,'0:55. Novelty is the integrated task-level measurement and selection workflow; we do not claim a new quantization algorithm.'),
('A measurable research question','What improves, compared with what?', ['Can hardware-specific quantization reduce energy while preserving agent task success?','Deployment baseline: completed fixed Q4 configurations using the same frozen tasks.','Quantization baseline: each model’s own BF16/F16 checkpoint — still to be measured.','Success criterion: a repeatable energy reduction under a predeclared accuracy-loss tolerance and resource budget.'],None,'0:50. Be explicit: deployment baselines are complete; full-precision baselines needed for quantization-effect claims are pending. Select tolerance before the next experiment, for example 2 percentage points.'),
('Completed experiment: a shared task protocol','Baseline & initial experiments • 6 marks', ['150 frozen tasks: 100 BFCL single-turn + 30 BFCL multi-turn + 20 tau2 telecom solo.','Official deterministic checkers; strict success / total tasks defines accuracy.','16K context, greedy decoding, f16 KV; cache reset between tasks.','RTX: five complete configurations; Qwen partial (108 attempts), excluded from primary ranking.','M4: four completed subset comparisons, including MiniCPM thinking on/off.'],None,'0:55. These are subset results, not official full leaderboard scores. M4 thinking-off is extracted from a larger run; MiniCPM thinking-on spans sessions.'),
('RTX baseline: the observed tradeoff','Five complete configurations • 150 tasks each', [],'accuracy-energy.png','0:55. LFM PTQ: 66.7%, 1236 J/task, 4.13 s. LFM QAD: 70.7%, 1372 J/task, 4.58 s. Granite: 71.3%, 4369 J/task, 14.59 s. MiniCPM: 66.7%, 3552 J/task. Nemotron: 62%, 2341 J/task. Energy is sequence-average GPU energy. These are descriptive single-pass points.'),
('Accuracy depends strongly on task family','Single-turn success does not imply reliable multi-step agents', [],'accuracy-by-family.png','0:45. Discuss family-specific performance rather than relying only on overall accuracy. Long trajectories, context overflow and completion protocol errors matter.'),
('Memory is measured alongside energy','RTX sampled GPU-process peak • not checkpoint file size', [],'energy-memory.png','0:40. LFM 2.21 GiB, MiniCPM 2.42, Nemotron 3.28, Granite 3.67. Sampling starts after load and misses transient loading peaks. Pareto selection uses measured memory, not download size.'),
('M4 provides an independent deployment baseline','Same frozen tasks • different measurement boundary', ['Granite Q4: 72.0% success; 1,991 J/task; 3.52 GiB.','LFM QAD Q4: 68.7%; 552 J/task; 1.92 GiB.','MiniCPM Q4 thinking on: 65.3%; 1,370 J/task.','MiniCPM Q4 thinking off: 51.3%; 191 J/task.','Thinking gains 14 points here, with about 7.2× energy; repeat under matched session conditions.'],None,'1:00. M4 uses idle-subtracted SMC PSTR SoC+DRAM energy and process physical footprint. RTX uses gross GPU board energy and GPU-process memory. Do not compute cross-device energy ratios. MiniCPM on spans sessions including charging; off was extracted from the larger protocol.'),
('Two findings guide the next experiments','Promising signals, with clear limits', ['LFM QAD vs PTQ on RTX: +4 accuracy points for ~11% more energy and latency; same peak memory.','Published QAD/PTQ checkpoints are not a controlled same-training-data experiment.','Telecom: LFM PTQ strict success 0/20, but environment-only goal completion 15/20.','Keep strict success primary; report goal completion and protocol compliance separately.'],None,'0:55. QAD had 13 uniquely successful tasks versus 7 for PTQ. No significance claim from one run. Environment diagnostic bypasses termination gating and excludes other requirements; it is not replacement accuracy.'),
('Proposed adapter: measure, filter, select','Proposed approach • 6 marks', ['Detect hardware, memory capacity and available energy counters.','Select compatible runtime and published quantization configuration.','Run identical tasks; save transcripts, latency, energy, memory and provenance.','Filter configurations by memory, latency and minimum accuracy.','Return nondominated choices, with measurement scope and uncertainty.'],None,'0:55. Detection/configuration and collection infrastructure exist. Broad validated automatic selection is the next integration target. Runtime/kernel compatibility must be tested; a downloaded checkpoint is not a validated configuration.'),
('Next run: complete matched comparisons first','Experimental plan & clarity • 7 marks', ['Priority 1: LFM2.5 BF16, Q8_0, PTQ Q4_0, QAD Q4_0.','Priority 2: MiniCPM F16/Q8/Q4; then Granite BF16/Q8/Q4.','Hold tasks, checkpoint lineage, runtime, context, cache and decoding fixed.','Report accuracy-point change and energy/latency/memory ratios to each model’s baseline.','Aim for ≥3 independent acquisitions; randomized order, warmup and thermal records.'],None,'0:55. Finish one model’s matrix before broadening. Weights for these comparisons are locally staged. Full-precision models are 16-bit baselines, not FP32. Keep runtime-version changes as separate experiments.'),
('Ablations and evidence needed for the final claim','A feasible study with explicit limits', ['Primary ablations: thinking budget and constrained tool-call decoding.','Secondary: cache policy and KV precision, only after matched model comparisons.','Use paired task outcomes, paired confidence intervals and run-level energy variation.','Preserve failures, timeouts and incomplete runs; report per-family results.','Deliverable: reproducible Pareto curves and a resource-constrained recommendation, backed by raw records.'],None,'0:45. Total talk approximately ten minutes. One pass does not establish repeatability. Failed tasks consume energy and remain in the denominator. Bootstrap task differences and retain acquisition-level uncertainty; do not use overlapping marginal intervals as a significance test.'),
('Appendix: provenance and interpretation','Sources and measurement boundaries', ['RTX: results/phase1-rtx-20261027/FINDINGS.md and verified raw ZIP archives.','M4: results/2026-10-27_phase1_m4/{FINDINGS.md,tasks.csv,runs.json}.','Repository snapshot: 3680648; frozen subset_150; llama.cpp b11146.','RTX energy includes device idle during CPU tools; excludes host CPU and model load.','M4 energy is above run-specific idle; cross-device energy comparison needs aligned boundaries.'],None,'Backup slide. M4 report contains statements superseded by our RTX run; this deck uses the actual RTX results. No BF16 or Q8 benchmark is claimed complete.')]
plt.rcParams.update({'font.family':'DejaVu Sans'})
with PdfPages(OUT/'evaluation1.pdf') as pdf:
 for i,(title,sub,bullets,plot,notes) in enumerate(slides):
  fig=plt.figure(figsize=(16,9),facecolor='#101b2d')
  fig.text(.055,.89,title,color='white',size=27,weight='bold')
  fig.text(.055,.825,sub,color='#60d5ca',size=16)
  if plot:
   ax=fig.add_axes([.08,.13,.84,.64]);ax.imshow(plt.imread(ROOT/'results/phase1-rtx-20261027/plots'/plot));ax.axis('off')
  else:
   y=.71
   for b in bullets:
    wrapped=textwrap.fill(b,100)
    fig.text(.065,y,'• '+wrapped,color='#e5edf6',size=21,va='top',linespacing=1.5)
    y-= .105+.044*(len(wrapped.splitlines())-1)
  fig.text(.055,.035,'EDGE AGENT ENERGY BENCH  |  EVALUATION 1',size=10,color='#8fa7c4')
  fig.text(.93,.035,str(i+1),size=12,color='#8fa7c4')
  pdf.savefig(fig,facecolor=fig.get_facecolor());fig.savefig(OUT/f'slide-{i+1:02}.png',dpi=110,facecolor=fig.get_facecolor());plt.close(fig)
(OUT/'speaker-notes.md').write_text('\n\n'.join(f'## {i+1}. {s[0]}\n\n{s[4]}' for i,s in enumerate(slides)))
try:
 from pptx import Presentation
 from pptx.util import Inches
 prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
 for i,s in enumerate(slides):
  slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.shapes.add_picture(str(OUT/f'slide-{i+1:02}.png'),0,0,width=prs.slide_width,height=prs.slide_height);slide.notes_slide.notes_text_frame.text=s[4]
 prs.save(OUT/'evaluation1.pptx')
except ImportError: pass
print(OUT)
