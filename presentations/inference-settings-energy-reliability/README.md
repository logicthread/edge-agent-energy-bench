# Inference settings — LFM M4 measured results

Open **[inference-settings-energy-reliability.html](inference-settings-energy-reliability.html)**.
For the final shareable copy with all presenter notes removed, use
**[team05.html](team05.html)**. The original presentation retains its notes.
Five evidence slides remain immediately before the original closing slide:

1. Six standalone/reference/control settings, with all ST200 metrics.
2. Four additional mixture/control settings and their comparison boundaries.
3. KV precision, paired reliability changes, energy and matched post-load memory.
4. Prompt-lookup acceptance versus actual end-to-end overhead.
5. Supported inferences, missing interventions and publication limitations.

The detailed MT50 slide was removed at the owner's request; its measurements
remain preserved in the analysis report. Requested on-slide source footers and
the KV explanatory footer were removed; provenance remains in the report/notes.

Each added slide has embedded presenter notes: press **P** in the presentation.
They are also available in [lfm-presenter-notes.md](lfm-presenter-notes.md).
All current notes are exported in [presenter-notes.md](presenter-notes.md).
The owner's latest edits add two introductory slides, remove the former workload
slide, revise the mechanism/protocol/interaction material, and shorten only the
original slides 10–13 and their attached deep dives. Those four main slides are
now numbered 11–14. See [REVISIONS.md](REVISIONS.md) for the complete map.
Arrow keys advance slides; **G** opens the overview. The original closing slide
remains last, now page 20. The measured-results section still describes the
actual Edge BFCL 250 campaign (ST200 + MT50).

The deck is self-contained: fonts, plots and player are embedded. The user's
original `/home/doink/pai/inference-settings-energy-reliability.html` is updated
to match this repository copy. `source-deck.html` preserves its original input.
`owner-deck.json` captures the owner's deck immediately before these revisions,
including subsequent edits to the LFM notes and hybrid slide. Rebuilding applies
the requested revisions to that snapshot while using the original HTML shell.
No benchmark, GPU polling or model execution was started.

## Evidence and rebuild

See [the findings report](../../results/analysis-lfm-m4-20261121/REPORT.md),
configuration/contrast CSVs, source hashes and plots under
`results/analysis-lfm-m4-20261121/`. The original campaign exports are unchanged.
Analysis uses committed compact records; original PSTR traces are not reprocessed.

From the repository root, using Python with NumPy, pandas and Matplotlib:

```bash
python presentations/inference-settings-energy-reliability/analyze_lfm.py
python presentations/inference-settings-energy-reliability/build_results_slides.py
```

Add `--sync /path/to/inference-settings-energy-reliability.html` to the second
command to refresh another copy. No web downloads are needed. Source hashes,
slide IDs and note checks are recorded in `validation.json`.

Optional browser rendering checks use Node.js and an existing Chromium-family
browser, with no npm dependencies and an isolated profile under ignored `work/`:

```bash
SLIDE_BROWSER=brave node presentations/inference-settings-energy-reliability/render_check.cjs
# Include the edited earlier slides and both new introduction slides:
SLIDE_BROWSER=brave node presentations/inference-settings-energy-reliability/render_check.cjs --revised
```

This writes screenshots under `previews/` and geometry checks to
`render-validation.json`. `overview.png` is a visual index of the six additions.
`revisions-overview.png` previews the two introductions and key content revisions.
The two new introductions describe motivation and future techniques, not measured
LFM energy savings. Primary references and scope notes are in
[revision-references.md](revision-references.md).
