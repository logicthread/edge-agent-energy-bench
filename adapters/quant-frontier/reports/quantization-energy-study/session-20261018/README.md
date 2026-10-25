# Session supplement — 18 October 2026

Status: **FINAL**. Configuration acquisitions: 96.

- report.pdf: verified compiled supplement (when compilation enabled).
- [MEASUREMENT_NOTE.md](MEASUREMENT_NOTE.md): request-energy interpretation and correction to exploratory phase estimates.
- report.tex, figures/, data/: self-contained source and exact numerical inputs.
- build-manifest.json: source/figure/PDF hashes and verification results.
- session-supplement-source.zip: source package with per-member hashes and ZIP verification sidecar.

Rebuild the packaged document with `latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex`. Python is unnecessary for this compile; all referenced vector figure PDFs and tables are included. The builder is retained under scripts/ for numerical/figure regeneration.

This report prefers generation-request GPU energy (backend prefill+decode window), excludes outer host/H2D/service overhead, and is not externally calibrated. Separate source/campaign groups, within-context baselines and independent load-pair counts are preserved. Request repeats are not pooled into independent hardware trials. The prior report and verified raw inputs are unchanged.
