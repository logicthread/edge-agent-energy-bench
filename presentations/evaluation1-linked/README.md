# Evaluation 1 — presentation based on links.txt

Open **presentation.pptx** for editable slides or **presentation.pdf** for the portable version.
There are **15 slides timed for 10 minutes**, with the **conclusion on page 15**.
All slides form one sequence; there is no separate backup section. Page 5 describes the
architectures of all five models with current-phase data, including partial Qwen results.

The deck was rebuilt around all four supplied Google documents: the findings catalog,
project report, background/Q&A guide, and literature research. Numbers are checked against
committed task records and the supporting report branch, not copied without checking.

## Files

- `presentation.pptx`: native editable text, table cells, cards and diagrams; embedded plots;
  speaker notes with source links.
- `presentation.pdf`: fixed-layout portable export.
- `speaker-notes.md`: suggested script, timing and source references per slide.
- `PRESENTER_GUIDE.md`: rubric map, key facts and concise Q&A preparation.
- `SOURCE_AUDIT.md`: source checks and corrections to statistical/measurement claims.
- `overview.png`: visual index of all 15 slides.
- `figures/`: standalone PNG and SVG plots.
- `data/`: regenerated summaries, paired checks and source hashes.
- `data/task-distributions.csv`: task-level average, median, p90 and valid counts.
- `REVISIONS.md`: mapping from previous slide numbers to the current deck.
- `data/model-architectures.json`: composition, head counts, computed attention KV and provenance.
- `sources/model-architecture/`: pinned official configuration snapshots and the Nemotron block mapping.
- `sources/`: snapshots of the four linked documents and the supporting report branch.

## Rubric coverage

| Criterion | Main slides |
|---|---|
| Problem, Goal & Novelty — 6 marks | 1–2, 10 |
| Baseline & Initial Experiments — 6 marks | 3–9, 11–13 |
| Proposed Approach — 6 marks | 10 |
| Experimental Plan & Clarity — 7 marks | 14–15 |

## Rebuild

From the unified repository root, with matplotlib, numpy, pandas, Pillow and python-pptx:

```bash
python presentations/evaluation1-linked/build.py
```

The build reads the local raw result tables and snapshotted report metrics, validates the
key denominators and paired statistics, regenerates plots, and creates both formats from a
shared slide layout. It does not execute any remote benchmark or download models.
Use DejaVu Sans on the presentation machine or use the PDF to preserve font appearance.

Historical result files and the source documents are unchanged. The PowerPoint text and
shapes are editable; charts also have SVG exports and reproducible data. `validation.json`
records timing, source hashes and layout checks.

## Distribution definitions

Continuous task metrics include arithmetic average, median and p90 over the same 150-task
workload, including failures. P90 uses linear interpolation; it describes workload spread,
not a confidence interval or repeated-run uncertainty. Decode-rate summaries aggregate
per-task median rates; power summaries aggregate per-task mean power.

RTX task-energy distributions use only valid windows: MiniCPM 146/150, LFM PTQ and QAD
147/150 each, Granite and Nemotron 150/150. No missing values are imputed. The full-run
sequence energy remains the primary budget/J-success measure and includes inter-task gaps;
it cannot supply per-task percentiles. Every M4 task-energy distribution has 150 valid rows.
Memory remains the measured configuration peak; J/success and accuracy remain aggregates.
These quantities do not support meaningful per-task mean/median/p90 triplets.

The M4 energy label is **system energy above idle measured using PSTR**, which can include
display/SSD. It is not an isolated SoC+DRAM rail. Source documents remain unchanged.

## Architecture coverage

The architecture slide covers MiniCPM5-2B, LFM2.5-2.6B, Granite 4.2 3B, Nemotron 3 Nano 4B
and Qwen3-8B. Official pinned checkpoint configs were verified against the locally staged
copies. Nemotron's 21 Mamba-2 / 4 attention / 17 MLP stage counts are derived from its
42-character block pattern and official implementation; they are not directly comparable
to full Transformer blocks. Computed f16 attention-KV sizes at 16K exclude weights,
recurrent/convolution state and runtime buffers. Qwen is marked partial and remains
excluded from the completed 150-task frontier. No new benchmark measurements were added.
