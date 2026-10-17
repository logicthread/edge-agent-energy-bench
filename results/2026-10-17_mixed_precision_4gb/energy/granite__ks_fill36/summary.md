# Scores: run 2026-10-17_mixed_precision_4gb/energy/granite__ks_fill36

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| granite__ks_fill36 | study | **4/10** | 2/3 | 2/5 | 0/2 | wrong_outcome 6 | 5.4 | 20.8 | 50637 / 1984 | 120 | 4.501 |

## Per task

| Task | granite__ks_fill36 |
|---|---|
| T01_march_invoices | fail: wrong_outcome |
| T02_sort_by_type | fail: wrong_outcome |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | pass |
| T06_action_items | pass |
| T07_latest_resume | fail: wrong_outcome |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | fail: wrong_outcome |
| T10_dedupe_photos | fail: wrong_outcome |

## Failure details

- **granite__ks_fill36 / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=2): missing=['/Downloads/invoice_acme_2026-02-11.pdf', '/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-21_zenith-office-supplies.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/Invoice-Zenith.pdf', '/Downloads/doc_88.pdf'
- **granite__ks_fill36 / T02_sort_by_type** (wrong_outcome, end=stopped_without_finish, steps=3, malformed=0, tool errors=0): missing=['/Pictures/beach.jpg']; unexpected=['/Downloads/beach.jpg']
- **granite__ks_fill36 / T07_latest_resume** (wrong_outcome, end=finish, steps=7, malformed=0, tool errors=2): missing=['/Resume/Archive/resume_v3_final.docx']; unexpected=['/Resume/resume_v3_final.docx']
- **granite__ks_fill36 / T08_count_invoices** (wrong_outcome, end=finish, steps=5, malformed=0, tool errors=0): answer=1.0 expected=3
- **granite__ks_fill36 / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=8, malformed=0, tool errors=0): missing=['/Downloads/brew_cafe_invoice.pdf', '/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/brew_cafe_invoice.pdf', '/Expenses/Food/r_0918.pdf']
- **granite__ks_fill36 / T10_dedupe_photos** (wrong_outcome, end=stopped_without_finish, steps=13, malformed=0, tool errors=0): missing=['/Pictures/fort.jpg', '/Pictures/goa_sunset.jpg']; unexpected=['/Pictures/Duplicates/fort.jpg', '/Pictures/Duplicates/goa_sunset.jpg']
