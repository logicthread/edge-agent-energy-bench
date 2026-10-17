# Scores: run 2026-10-17_mixed_precision_4gb/energy/gemma__vendor

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma__vendor | vendor-QAT/QAD | **6/10** | 3/3 | 3/5 | 0/2 | wrong_outcome 4 | 6.9 | 43.0 | 53947 / 26919 | 634 | 3.493 |

## Per task

| Task | gemma__vendor |
|---|---|
| T01_march_invoices | fail: wrong_outcome |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | pass |
| T06_action_items | pass |
| T07_latest_resume | pass |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | fail: wrong_outcome |
| T10_dedupe_photos | fail: wrong_outcome |

## Failure details

- **gemma__vendor / T01_march_invoices** (wrong_outcome, end=finish, steps=6, malformed=0, tool errors=0): missing=['/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/doc_88.pdf', '/Downloads/invoice_acme_2026-03-04.pdf', '/Downloads/scan_0012.pdf']
- **gemma__vendor / T08_count_invoices** (wrong_outcome, end=finish, steps=8, malformed=0, tool errors=0): answer=2.0 expected=3
- **gemma__vendor / T09_cafe_receipts** (wrong_outcome, end=finish, steps=11, malformed=0, tool errors=0): missing=['/Downloads/brew_cafe_invoice.pdf', '/Expenses/Food/r_0925.pdf']; unexpected=['/Downloads/r_0925.pdf', '/Expenses/Food/brew_cafe_invoice.pdf']
- **gemma__vendor / T10_dedupe_photos** (wrong_outcome, end=finish, steps=10, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/goa_sunset (1).jpg']; unexpected=['/Pictures/goa_sunset (1).jpg']
