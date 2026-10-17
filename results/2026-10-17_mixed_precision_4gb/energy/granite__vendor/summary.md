# Scores: run 2026-10-17_mixed_precision_4gb/energy/granite__vendor

Device: Mac16,12 / Apple M4 / macOS-15.5-arm64-arm-64bit-Mach-O. Runtime: llama.cpp 0.5.0-dev (build 11146, commit 7fe450e19). Temperature 0.0, max 20 steps per task. No energy measured.

| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| granite__vendor | vendor-PTQ | **4/10** | 3/3 | 1/5 | 0/2 | wrong_outcome 6 | 4.3 | 31.8 | 38761 / 1805 | 70 | 3.928 |

## Per task

| Task | granite__vendor |
|---|---|
| T01_march_invoices | fail: wrong_outcome |
| T02_sort_by_type | pass |
| T03_bill_amount | pass |
| T04_make_structure | pass |
| T05_photo_rename | fail: wrong_outcome |
| T06_action_items | pass |
| T07_latest_resume | fail: wrong_outcome |
| T08_count_invoices | fail: wrong_outcome |
| T09_cafe_receipts | fail: wrong_outcome |
| T10_dedupe_photos | fail: wrong_outcome |

## Failure details

- **granite__vendor / T01_march_invoices** (wrong_outcome, end=stopped_without_finish, steps=4, malformed=0, tool errors=3): missing=['/Downloads/invoice_acme_2026-02-11.pdf', '/Downloads/receipt_brew_2026-03-15.pdf', '/Taxes/2026/2026-03-04_acme-corp.pdf', '/Taxes/2026/2026-03-12_bluefin-telecom.pdf', '/Taxes/2026/2026-03-21_zenith-office-supplies.pdf', '/Taxes/2026/2026-03-29_kite-cloud.pdf']; unexpected=['/Downloads/In
- **granite__vendor / T05_photo_rename** (wrong_outcome, end=stopped_without_finish, steps=3, malformed=0, tool errors=0): missing=['/Camera/2025-12-31_235959.jpg', '/Camera/2026-04-02_183012.jpg']; unexpected=['/Camera/IMG_20251231_235959.jpg', '/Camera/IMG_20260314_101500.jpg', '/Camera/IMG_20260402_183012.jpg']; changed=['/Camera/2026-03-14_101500.jpg']
- **granite__vendor / T07_latest_resume** (wrong_outcome, end=finish, steps=7, malformed=0, tool errors=0): missing=['/Resume/resume_v4.docx']; unexpected=['/Resume/Archive/resume_v4.docx']
- **granite__vendor / T08_count_invoices** (wrong_outcome, end=finish, steps=3, malformed=0, tool errors=0): answer=1.0 expected=3
- **granite__vendor / T09_cafe_receipts** (wrong_outcome, end=stopped_without_finish, steps=7, malformed=0, tool errors=0): missing=['/Downloads/r_0918.pdf']; unexpected=['/Expenses/Food/r_0918.pdf']
- **granite__vendor / T10_dedupe_photos** (wrong_outcome, end=stopped_without_finish, steps=9, malformed=0, tool errors=0): missing=['/Pictures/Duplicates/IMG_fort_backup.jpg', '/Pictures/Duplicates/goa_sunset (1).jpg', '/Pictures/Duplicates/goa_sunset copy.jpg']; unexpected=['/Pictures/IMG_fort_backup.jpg', '/Pictures/goa_sunset (1).jpg', '/Pictures/goa_sunset copy.jpg']
