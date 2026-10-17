# Scores: run 2026-10-17_mixed_precision_4gb/energy/lfm__vendor

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lfm__vendor | vendor-QAT/QAD | **7/10** | 3/3 | 3/5 | 1/2 | wrong_outcome 3 | 4.8 | 47.1 | 43584 / 13994 | 328 | 1.778 |

## Per task

| Task | lfm__vendor |
|---|---|
| T01_march_invoices | fail: wrong_outcome |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | fail: wrong_outcome |
| T06_action_items | pass |
| T07_latest_resume | pass |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | pass |
| T10_dedupe_photos | pass |

## Failure details

- **lfm__vendor / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=3): missing=['/Taxes/2026/2026-03-12_bluefin-telecom.pdf']; unexpected=['/Downloads/scan_0012.pdf']
- **lfm__vendor / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=6, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-03-14_101500.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/20251231_235959.jpg', '/Camera/20260314_101500.jpg', '/Camera/20260402_183012.jpg']
- **lfm__vendor / T08_count_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=0): answer=2.0 expected=3
