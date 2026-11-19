# Evaluation 1 — four-page Typst preview

Open **[preview.pdf](preview.pdf)** to inspect the result. All text, tables,
cards and layout are native Typst; the two original scientific plots are embedded
as vector SVGs. The editable entry point is **[preview.typ](preview.typ)**.

The pages recreate representative material from the final approved deck in
`../evaluation1-linked/`: title (page 1), measured baseline (page 3), architectures
(page 5), and energy–accuracy results (page 6). The baseline also condenses the
objective and energy-scope definitions from pages 2 and 4. The navy/teal palette,
DejaVu Sans font and 16:9 slide format follow that deck.

This is a visual preview of the **historical 150-task study**. It does not replace
the approved presentation or incorporate measurements on the new 300-task dataset.
Energy scopes, task-energy coverage, mean/median/p90 summaries and partial Qwen
coverage are preserved. `provenance.json` records source and output hashes.

## Rebuild

With a Typst CLI installed, compile the checked-in source and assets directly:

```bash
typst compile presentations/evaluation1-typst-preview/preview.typ
```

To refresh the small data snapshot and vector plots from the approved deck and
compile through Python, run from the repository root:

```bash
python3 -m venv .tools/typst-preview-env
.tools/typst-preview-env/bin/python -m pip install typst==0.15.2
.tools/typst-preview-env/bin/python presentations/evaluation1-typst-preview/build.py
```

No remote Typst packages, model weights or GPU access are required. The local
compiler environment is ignored by Git. `overview.png` and `slide-01.png` through
`slide-04.png` provide raster previews; the PDF retains vector text and plots.
