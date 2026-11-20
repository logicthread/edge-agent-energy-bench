# M4b configuration study: acquisition status

Use `campaign-index.json` for the explicitly admitted single-turn acquisitions.
Do not collect every directory whose historical summary says `eligible=true`.
Original records remain unchanged, including early analysis flags that predate
the exclusion of an acquisition.

- `lfm25-S0-20261120-045733` is **excluded**: its full acquisition failed deadline
  classification. Use the independent `lfm25-S0-20261120-061726` replacement.
- `lfm25-S4-execution_FAILED_export_path` is an incomplete duplicate export of
  the same acquisition as `lfm25-S4-execution`. Count the canonical export once.
- `development/` and `admissions/` contain development evidence, not evaluation
  scores. Speculative admission evidence is model-specific.

All canonical reports keep single-turn and multi-turn metrics separate. S0/S4
also contain previously completed MT50 data; current later recipes schedule
ST200 only. Do not pool acquisitions. Memory is an acquisition-level process
physical-footprint peak, so the old full ST+MT scope differs from ST-only scope.
Energy is raw PSTR system energy, without idle subtraction. The operator waived
the full stability gate; thermal differences remain a limitation. Speculation is
target-verified prompt/history lookup, not a neural draft-model experiment.

Raw power, task and transcript archives stay local at the paths recorded in each
compact receipt. The receipts hash those originals and exported files. Failed
archives stay preserved and excluded; no original result is repaired in place.
