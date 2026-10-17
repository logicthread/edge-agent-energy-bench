# Scores: run 2026-10-17_mixed_precision_4gb/energy/lfm__ks_fill36

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lfm__ks_fill36 | study | **8/10** | 3/3 | 4/5 | 1/2 | wrong_outcome 2 | 4.4 | 22.2 | 38190 / 14806 | 691 | 3.284 |

## Per task

| Task | lfm__ks_fill36 |
|---|---|
| T01_march_invoices | fail: wrong_outcome |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | pass |
| T06_action_items | pass |
| T07_latest_resume | pass |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | pass |
| T10_dedupe_photos | pass |

## Failure details

- **lfm__ks_fill36 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=7, malformed=0, tool errors=1): missing=['/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/doc_88.pdf', '/Downloads/scan_0012.pdf']
- **lfm__ks_fill36 / T08_count_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
