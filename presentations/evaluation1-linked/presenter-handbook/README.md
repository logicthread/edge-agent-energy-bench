# Presenter handbook

Use **handbook.pdf** to study or print, **handbook.docx** to edit in Word, or
**handbook.md** for the searchable source. `presenter-handbook.zip` includes all three,
the validation receipt and the source summary tables. **rehearsal-script.md** extracts
only the short speaking script and timing for each slide.

The handbook follows the final **15-slide** deck: architecture on page 5, complete results
on page 11, conclusion on page 15. Each slide has a short speaking script, an explanation
of its terms and evidence, a likely question and a transition. Later sections explain
metrics, quantization and statistics, provide a 32-question answer bank, and retain
full numerical reference tables and sources. The quoted scripts are the rehearsal path;
the rest is study and question preparation.

Build from the repository root:

```bash
python presentations/evaluation1-linked/presenter-handbook/build_handbook.py
```

Dependencies: Python with pandas; Pandoc; XeLaTeX; DejaVu Sans fonts; and Poppler's
`pdfinfo`/`pdftotext` for checks. The existing local environment supplies these.
The build reads existing results and the final deck; it runs no model benchmarks.

Edit `content.md` for prose. The builder fills numerical tables from the presentation's
data, verifies all 15 slide titles/order, renders PDF and DOCX, and records input/output
hashes in `handbook-validation.json`. Keep the source deck fingerprint with the handbook
so it can be identified if the presentation changes later.
