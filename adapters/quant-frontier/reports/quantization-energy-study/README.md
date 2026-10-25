# Academic report

## Follow-up and measurement correction

The October 18 follow-up is in [`session-20261018/`](session-20261018/). Use its final supplement and `MEASUREMENT_NOTE.md` for the current analysis. Short prefill/decode energy attribution is sensitive to NVML counter update cadence; the follow-up ranks configurations by whole-generation GPU joules per output token and reports the longer-window consistency check. This does not establish externally calibrated energy. The October 16 `report.pdf` and its source ZIP below are preserved historical artifacts.

## Original October 16 report

`report.pdf` is the compiled report; `report.tex` and `references.bib` are editable sources. Figures are compact publication layouts regenerated from the verified DataFrames and saved as vector PDFs and PNGs; original analysis SVGs are retained. Tables are generated from the measured CSVs rather than manually transcribed.

From the repository root, refresh data, verify analysis hashes, recompute frontier membership, and compile:

```bash
.venv/bin/python scripts/build_academic_report.py
```

Dependencies: Python packages in `requirements/analysis.txt`, `rsvg-convert`, and a LaTeX installation with `latexmk`, pdfLaTeX, BibTeX, and the packages named in `report.tex`.

To compile the self-contained source archive, extract it and run from its report directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

`data/` includes all seventeen configuration aggregates, profiler summaries, pinned model/dataset revisions, and independently recomputed frontier and quality-budget decisions. The original raw measurements remain in the separately verified results archive. `build-manifest.json` records data and PDF hashes; `report-source.zip` packages the PDF and buildable LaTeX source without model weights or credentials.
