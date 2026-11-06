# Evaluation 1 presentation, revised

Open **evaluation1.pptx** for presenting or editing; use **evaluation1.pdf** for a portable copy.
The deck has 12 main slides (10 minutes) and 4 backup slides. Speaker notes are embedded in
PowerPoint and also available in `speaker-notes.md`.

Text, tables, cards, and diagrams are native, editable PowerPoint objects. Scientific plots
are embedded PNGs with standalone SVG versions under `assets/`. Fonts use DejaVu Sans;
install that font on the presentation machine or use the PDF to preserve appearance.

All numbers come from repository records, not web/vendor tables. The deck distinguishes
completed deployment baselines from pending within-model precision baselines and keeps
M4/RTX energy boundaries separate. It makes no controlled same-data QAT claim.

Rebuild from the repository root:

```bash
python presentations/evaluation1-v2/build.py
```

Python dependencies: matplotlib, numpy, pandas, Pillow, python-pptx.
`provenance.json` records source hashes, repository revision, timing, and layout checks.
`m4-subset-summary.csv` is computed from the same 150 task IDs per M4 setting.
Historical measured sources and raw results are not modified by this build.
