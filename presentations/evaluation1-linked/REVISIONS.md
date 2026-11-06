# Current slide revision map

This table refers to the **previous 15-slide deck**. The updated presentation has 15 slides
in one ten-minute sequence, with no Backup labels and the conclusion last.

| Previous page | Current page | Change |
|---|---|---|
| 1–3 | 1–3 | Retained. |
| 4 | 4 | Removed the requested “Separate device frontiers…” line and its banner. |
| New | 5 | Architecture overview of all five measured models; Qwen clearly marked partial. |
| 5–9 | 6–10 | Retained findings and approach, including mean/median/p90 summaries. |
| 10 | — | Removed the quality-preservation criteria slide. |
| 12 | 11 | Full results/distribution table; Backup label removed. |
| 13 | 12 | QAD/PTQ comparison; Backup label removed. |
| 14 | 13 | Historical runtime results; Backup label removed. |
| 15 | 14 | Controlled ablations and extensions; Backup label removed. |
| 11 | 15 | Conclusion moved to the final page. |

The new architecture data is sourced from pinned official configs, with snapshots and hashes
included in the package. All quantitative benchmark results remain unchanged.

---

# Earlier revision (superseded numbering)

The references below use the original 22-slide deck numbers requested by the user.
The revised deck contains **11 main slides (600 seconds) + 4 backups**.

| Original | Revised | Action |
|---|---|---|
| 1–4 | 1–4 | Kept; corrected PSTR scope and clarified simulated cellular internet task. |
| 5 + 18 | 5 | Results retain frontiers; add energy/latency triplets and a single cross-device agreement point. |
| 6 | 6 | Keep memory decomposition; no invented percentiles for configuration peaks. |
| 7 + 17 | 7 | Add output/decode average, median and p90; fold energy concentration into one point. |
| 8 | 8 | Thinking comparison adds energy distributions and latency triplets. |
| 9 + 10 + main point from 11 | 9 | Adapter/approach with one telecom diagnostic point and one experimental-plan point. |
| 12 | 10 | Quality-preservation and repeated-acquisition plan. |
| 13 | 11 | Closing slide. |
| 14 + 16 | 12 | One complete results table with average/median/p90, J/success bars and deployment criterion. |
| 15 | 13 | QAD/PTQ comparison adds energy and latency triplets. |
| 19 | 14 | Historical runtime experiment retained separately. |
| 20 + detail from 11 | 15 | One combined core-ablation and later-extension roadmap. |
| 21 | — | Removed standalone limitations slide; relevant caveats retained in notes and context. |
| 22 | — | Removed standalone references slide; source footers, notes and references.md retained. |

## Statistics

Triplets use **average / median / p90**. Task energy, latency, output/reasoning tokens,
throughput and task-mean power receive these summaries where available. Full data and
coverage are in `data/task-distributions.csv`. Memory stays a configuration peak; accuracy
and J/success stay aggregates. RTX task-energy percentiles are based on valid individual
windows, not the full-sequence counter used for the primary energy budget.
