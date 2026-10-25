const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, HeadingLevel, AlignmentType,
  WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber,
} = require("docx");

const FONT = "Arial";
const W = 9360; // content width, US Letter with 1" margins
const P = (text, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts, children: runs(text) });
function runs(text) {
  // **bold** segments
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((s) =>
    s.startsWith("**") ? new TextRun({ text: s.slice(2, -2), bold: true, font: FONT }) : new TextRun({ text: s, font: FONT }));
}
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 320, after: 160 }, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120 }, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, spacing: { after: 60 }, children: runs(t) });
const NOTE = (t) => new Paragraph({ spacing: { after: 160 }, children: [new TextRun({ text: t, italics: true, size: 18, color: "555555" })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths) {
  const sum = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.round((x * W) / sum));
  w[w.length - 1] += W - w.reduce((a, b) => a + b, 0);
  const cell = (t, i, head) => new TableCell({
    borders, width: { size: w[i], type: WidthType.DXA },
    shading: head ? { fill: "E8EEF7", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.LEFT,
      children: [new TextRun({ text: String(t), bold: head, size: 17, font: FONT })] })],
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((t, i) => cell(t, i, false)) }))],
  });
}
const gap = () => new Paragraph({ spacing: { after: 120 }, children: [] });

const children = [
  new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Edge Agent Energy Benchmark", bold: true, size: 40 })] }),
  new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Progress report: energy calibration, 4 GB mixed-precision study, and reproduction of a quantization-tradeoffs paper on the Apple M4", size: 24, color: "444444" })] }),
  new Paragraph({ spacing: { after: 240 }, children: [new TextRun({ text: "19 October 2026 · MacBook Air M4 (16 GB, fanless) · repo logicthread/edge-agent-energy-bench", size: 18, color: "666666" })] }),

  H1("1. Summary"),
  B("**Energy measurement works on the M4.** The IOReport DRAM channel tracks memory traffic (calibrated at 30.9–31.1 pJ/byte, stable across 8 runs), so per-token energy can be split into DRAM and compute without an external meter."),
  B("**All four roster models now fit the same 4 GB budget** (≤ 3.6 GB measured peak with 10% headroom): LFM2.5 3.563 GB, Granite 3.568 GB, Qwen3.5 3.555 GB, Gemma 4 E2B 3.399 GB."),
  B("**Choosing precision per layer beats uniform quantization at the same size.** At matched bytes the sensitivity-guided (knapsack) recipe cut agent-text KL divergence by 29–51% for LFM2.5 and Qwen3.5; little or no gain for Granite."),
  B("**On real agent tasks**, the 4 GB recipes matched or beat the vendor quantizations on success for Qwen3.5 and Gemma at lower energy per success; for LFM2.5 extra precision raised success but cost energy (10 tasks, 1 repeat: coarse)."),
  B("**Paper reproduction:** the quality results of “Energy, Accuracy, and Latency Tradeoffs of LLM Quantization” reproduce on the M4 to within 0.03 PPL for all five models. The energy result does not: bitsandbytes NF4 saves 7–17% decode energy on the paper’s NVIDIA GPU but costs 3–4× more on the M4."),

  H1("2. Setup"),
  table(["Item", "Value"], [
    ["Host", "MacBook Air M4, 16 GB unified memory, fanless, macOS 15.5"],
    ["Energy probes", "IOReport energy-model channels (GPU, DRAM, CPU …) and SMC PSTR (whole system), sampled every ~0.27 s; no external meter yet (decision D-036 open)"],
    ["Runtimes", "llama.cpp b11146 (Metal); PyTorch 2.8.0 MPS + Transformers 4.57.1 + bitsandbytes 0.50.2; MLX 0.32.4 / mlx-lm 0.32.2"],
    ["Roster (main study)", "LFM2.5-2.6B (vendor QAD Q4_0), Gemma 4 E2B (vendor QAT Q4_0), Qwen3.5-4B (unsloth Q4_K_M), Granite-4.0-H-Micro (vendor Q4_0)"],
    ["Agent tasks", "10 deterministic personal-files tasks, programmatic checkers; temperature 0"],
    ["Memory metric", "Peak process physical footprint at 8K context, near full (kernel lifetime maximum), not file size"],
  ], [2200, 7160]),

  H1("3. Earlier work: calibration and AC campaigns (15–16 Oct)"),
  B("Calibration checks C1–C4 pass: the DRAM channel tracks DRAM traffic. DRAM 30.9–31.1 pJ/byte; memory subsystem 67.9–69.9 pJ/byte; GPU 2.6–2.9 pJ/FLOP."),
  B("**Heat lowers energy per task on this fanless machine.** Heat-soaked runs did identical work (same tokens, same outcomes) for 11–19% less total task energy (Granite 25%), at 5–17% longer latency: throttled clocks are more efficient."),
  B("An unexplained 20–25% slow-clock window (01:18–02:45 on 16 Oct) showed the same effect without heat. Short llama-bench numbers do not reveal the clock state long agent runs get; per-step decode speed is now logged with every task."),
  B("Display backlight confound found and removed (unattended runs now at brightness 0)."),
  table(["Model (vendor quant)", "Success (cool, 3 repeats)", "J per success", "Peak footprint"], [
    ["LFM2.5-2.6B", "21/30", "695", "2.12 GB"],
    ["Qwen3.5-4B", "21/30", "800", "3.92 GB"],
    ["Granite-4.0-H-Micro", "12/30", "344", "2.48 GB"],
    ["Gemma 4 E2B", "18/30", "1307", "4.00 GB"],
  ], [3000, 2400, 1900, 2060]),
  NOTE("J per success = system energy above the cool-idle floor, per successful task (2026-10-16 campaign, brightness 0)."),

  H1("4. Mixed precision to a common 4 GB footprint (17 Oct)"),
  H2("4.1 Method"),
  B("Sensitivity profiling: quantize one tensor group or one block at a time to Q4_K (everything else Q8_0) and measure KL divergence and top-1 agreement vs the reference on wikitext and on 40 rebuilt agent transcripts."),
  B("Knapsack allocator: assign Q3_K…Q8_0 (and F16 for LFM) per unit to minimise predicted KL under an exact byte budget; sizes verified with llama-quantize --dry-run; every recipe’s real KL then measured."),
  B("Reference: BF16 for LFM2.5; Q8_0 for Granite and Qwen (BF16 download was too slow); Gemma squeezed from the vendor file, all QAT layers kept bit-identical."),
  B("**Free memory found:** tied embeddings were held twice by llama.cpp (input lookup + output head). One placement flag removes the duplicate with byte-identical output: −0.2 to −0.5 GB (Qwen 3.92 → 3.39 GB)."),
  H2("4.2 Equal memory achieved"),
  table(["Model", "Vendor quant peak", "4 GB recipe", "Recipe peak"], [
    ["LFM2.5-2.6B", "1.91 GB", "knapsack: 85% Q8_0, 15% F16", "3.563 GB"],
    ["Granite-4.0-H-Micro", "2.30 GB", "knapsack Q6_K/Q8_0 (uniform Q8_0 = 3.85 GB, too big)", "3.568 GB"],
    ["Qwen3.5-4B", "3.39 GB (after dedup)", "knapsack Q4–Q8 (uniform Q6_K = 4.11 GB, too big)", "3.555 GB"],
    ["Gemma 4 E2B", "4.00 GB", "per-layer embedding table Q6_K → Q4_K, QAT layers untouched", "3.399 GB"],
  ], [2100, 1700, 3860, 1700]),
  H2("4.3 Mixed vs uniform at the same bytes (agent-text KL, lower is better)"),
  table(["Bytes point", "LFM2.5 uniform → knapsack", "Granite", "Qwen3.5"], [
    ["Vendor size", "0.383 → 0.213 (−44%)", "0.038 → 0.034", "0.334 → 0.162 (−51%)"],
    ["Q5_K size", "0.132 → 0.094", "0.0105 → 0.0115 (no gain)", "0.169 → 0.116"],
    ["Q6_K size", "0.039 → 0.026", "0.0041 → 0.0034", "0.061 → 0.030"],
    ["4 GB fill", "Q8_0 0.0048 → 0.0026", "0.0009", "0.111"],
  ], [1800, 2600, 2300, 2660]),
  NOTE("Uniform at vendor size = llama.cpp Q4_K_M with the same imatrix. Granite/Qwen KL is vs Q8_0, so not comparable in absolute terms to LFM2.5. For Qwen the Q5_K-size recipe is better on agent text but worse on wikitext (0.017 vs 0.011)."),
  B("Sensitivity is concentrated in the first ~6 blocks and in attention, which is ~1.5% of LFM2.5’s bytes but costs as much quality at Q4 as all of ffn_down."),
  H2("4.4 Agent tasks and energy (on AC)"),
  table(["Model", "Recipe", "Success", "J per success", "Decode tok/s"], [
    ["Qwen3.5-4B", "vendor Q4_K_M", "7/10", "722", "19.0"],
    ["Qwen3.5-4B", "4 GB knapsack", "8/10", "596", "17.4"],
    ["Gemma 4 E2B", "vendor QAT", "6/10", "1230", "42.8"],
    ["Gemma 4 E2B", "PLE Q4_K", "7/10", "1055", "43.7"],
    ["LFM2.5-2.6B", "vendor QAD Q4_0", "7/10", "651", "45.6"],
    ["LFM2.5-2.6B", "knapsack at vendor size", "9/10", "933", "29.2"],
    ["LFM2.5-2.6B", "4 GB knapsack", "8/10", "900", "22.6"],
    ["Granite-H-Micro", "vendor / any recipe", "4/10", "334 (vendor)", "32.6"],
  ], [2000, 2700, 1300, 1700, 1660]),
  NOTE("10 tasks × 1 repeat: ±1 success is within noise. In 6 of 14 runs the cooldown never registered cool because one SMC sensor sat at a fixed value (72.06 / 70.27 °C) while the mean was normal; flagged."),

  H1("5. Reproducing “Energy, Accuracy, and Latency Tradeoffs of LLM Quantization”"),
  P("The paper (Quant Frontier project, 17 Oct 2026) measured bf16 vs bitsandbytes NF4 (and FP8 for SmolLM3) on an NVIDIA RTX PRO 5000 Blackwell for five models, with WikiText-2 perplexity, 128 ARC-Easy items, and a 512-in / 64-out timed workload. We run the same protocol on the M4 with their exact software pins where possible (group T), plus M4-native formats: MLX (group X) and llama.cpp (group L). Work is on branch energy-accuracy-and-latency-tradeoffs-of-llm-quantization."),
  H2("5.1 Quality reproduces"),
  table(["Model", "bf16 PPL (M4)", "NF4 ΔPPL (M4)", "NF4 ΔPPL (paper)", "ARC acc_norm bf16 → NF4 (M4)"], [
    ["SmolLM3-3B", "9.782 (paper 9.783)", "+0.632", "+0.643", "79.69 → 72.66"],
    ["Falcon3-3B", "10.647", "+0.355", "+0.374", "76.56 → 76.56"],
    ["Granite-4.0-micro", "11.971", "+0.553", "+0.558", "77.34 → 75.00"],
    ["Phi-4-mini", "10.349", "+1.179", "+1.210", "85.16 → 84.38"],
    ["Qwen3-4B", "14.510", "+1.108", "+1.130", "78.91 → 79.69"],
  ], [1900, 1900, 1500, 1600, 2460]),
  B("SmolLM3 bf16 matches the paper to 4 decimals (9.7823 vs 9.7827) and ARC exactly (79.69%). Under the paper’s +0.5 PPL budget only Falcon3 NF4 qualifies, as in the paper."),
  B("FP8 is not runnable on the M4: Transformers 4.57.1 refuses before loading (“No GPU or XPU found. A GPU or XPU is needed for FP8 quantization.”)."),
  H2("5.2 Energy does not reproduce"),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(process.env.CHART || __dirname + "/nf4_energy.png"), transformation: { width: 600, height: 283 } })] }),
  table(["Model", "Decode GPU J/token bf16 → NF4", "System J/token", "Request latency", "Peak memory (MPS)"], [
    ["SmolLM3", "0.586 → 1.900 (+225%)", "+196%", "+110% (paper +67%)", "−27% (paper −55%)"],
    ["Falcon3", "0.554 → 1.717 (+210%)", "+168%", "+103% (+58%)", "−17% (−50%)"],
    ["Granite-micro", "0.479 → 1.979 (+313%)", "+287%", "+128% (+92%)", "−22% (−54%)"],
    ["Phi-4-mini", "0.771 → 2.323 (+201%)", "+165%", "+96% (+45%)", "−40% (−55%)"],
    ["Qwen3-4B", "0.918 → 2.712 (+195%)", "+172%", "+97% (+53%)", "−23% (−54%)"],
  ], [1600, 2400, 1400, 2000, 1960]),
  B("Decode speed roughly halves (e.g. SmolLM3 12.0 → 5.2 tok/s) and DRAM energy per token doubles even though NF4 weights are smaller. This is consistent with bitsandbytes’ Apple backend expanding NF4 to bf16 for each matmul rather than running a fused 4-bit kernel (not yet confirmed in the source)."),
  B("Repeat spread is tight (GPU J/token 95% interval ≈ ±1% across 3 repeats). Several cooldowns hit the same stuck-sensor pattern as in §4; flagged."),
  B("Conclusion so far: the paper’s caution that byte reduction does not predict energy holds, and much more strongly on the M4 with this implementation. Under their quality budget the energy-optimal choice on the M4 is bf16 for every model (the paper chose Falcon3 NF4)."),
  H2("5.3 M4-native MLX formats: quality"),
  table(["Model", "MLX bf16 ΔPPL vs PyTorch bf16", "MLX 8-bit ΔPPL", "MLX 4-bit ΔPPL", "NF4 ΔPPL"], [
    ["SmolLM3", "+0.001", "+0.014", "+1.916", "+0.632"],
    ["Falcon3", "−0.001", "+0.052", "+0.234", "+0.355"],
    ["Granite-micro", "−0.008", "+0.050", "+1.506", "+0.553"],
    ["Phi-4-mini", "+0.283 (implementation gap)", "+0.360", "+11.68 (PPL 22.0)", "+1.179"],
    ["Qwen3-4B", "−0.006", "−0.083", "+0.881", "+1.108"],
  ], [1700, 2500, 1600, 1860, 1700]),
  B("MLX 8-bit (group 64) is near-lossless and stands in for the paper’s FP8 (+0.03 on SmolLM3), which cannot run here."),
  B("MLX 4-bit is model-dependent: better than NF4 for Falcon3 and Qwen3, much worse for SmolLM3, Granite and especially Phi-4-mini. Likely factors: MLX also quantizes the (tied) embedding/output head, NF4 keeps it in bf16; group-64 affine vs NF4."),
  B("Phi-4-mini’s MLX bf16 does not match PyTorch bf16 (+0.28 PPL; the other four agree within 0.01). Suspected rotary-embedding (LongRoPE) handling in mlx-lm; under investigation."),

  H1("6. Open issues and next steps"),
  B("**Remaining reproduction slots** (≈ 5.5 h): MLX energy runs (slots 7–9, charger, machine idle), llama.cpp conversion + quality (10–11), llama.cpp energy runs (12–13). These answer whether a native 4-bit kernel on the M4 saves energy where NF4 did not."),
  B("Audit the NF4 bits-per-parameter figure (ours 9.5–11.4 vs paper 5.0–7.7): our weight count likely includes an extra bf16 copy of the embedding/head."),
  B("Investigate the Phi-4-mini MLX bf16 gap; until then compare its MLX 8/4-bit to MLX bf16."),
  B("Gemma-3-1B pair (original + QAT) needs a Hugging Face token (gated repos)."),
  B("Stuck SMC sensor: make the cooldown rule use the sensor mean or exclude the frozen key."),
  B("Main study: more tasks/repeats (or a BFCL subset) before ranking recipes by success; decisions D-054–D-068 await approval; external meter (D-036) still open."),

  H1("7. Where to find things"),
  table(["What", "Location"], [
    ["Calibration + AC campaigns", "results/2026-10-15_ac_campaign/, results/2026-10-16_ac_campaign_bright0/ (notes.md first)"],
    ["4 GB mixed-precision study", "results/2026-10-17_mixed_precision_4gb/ (kl.jsonl, footprint_*, energy/report.md), tools/quant/"],
    ["Paper reproduction", "branch energy-accuracy-and-latency-tradeoffs-of-llm-quantization: repro/ (PLAN.md, DEVIATIONS.md R-001…R-011), results/2026-10-17_repro_quant_tradeoffs/summary.md"],
    ["Design decisions", "DECISIONS.md (D-001 … D-068)"],
    ["Dashboard", "docs/dashboard/index.html (main branch)"],
  ], [2400, 6960]),
  NOTE("Every number in this report comes from a logged run in the repository; absolute energy values are not comparable across the different experiment groups (different runtimes, flags and power states)."),
];

const doc = new Document({
  creator: "Edge Agent Energy Bench",
  title: "Edge Agent Energy Bench — progress report",
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: FONT, color: "1F3A5F" }, paragraph: { spacing: { before: 320, after: 160 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 23, bold: true, font: FONT, color: "2A4A73" }, paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "Page ", size: 16, color: "888888" }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "888888" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = process.argv[2];
  fs.writeFileSync(out, buf);
  console.log("wrote", out, buf.length, "bytes");
});
