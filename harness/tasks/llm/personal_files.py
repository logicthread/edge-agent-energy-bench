"""Personal-files assistant suite (dev set v1, 10 tasks).

Every task has: a fixture (files + dirs), a user prompt, a deterministic checker that
reads the final sandbox state (and the finish() answer for question tasks), and an
oracle solution used only by tests/test_tasks.py to prove the checker is passable.
No LLM judge is used anywhere.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from harness.envs.sandbox_fs import SandboxFS, sha

CheckResult = Tuple[bool, str]


@dataclass
class Task:
    id: str
    difficulty: str            # easy / medium / hard
    prompt: str
    files: Dict[str, str]
    check: Callable[[SandboxFS, Optional[str]], CheckResult]
    dirs: List[str] = field(default_factory=list)
    oracle: List[Tuple[str, dict]] = field(default_factory=list)
    oracle_answer: str = "done"


# ---------------------------------------------------------------- helpers
def expect_state(env: SandboxFS, expected: Dict[str, str], required_dirs=()) -> CheckResult:
    """Final files must equal `expected` exactly (path -> content). Extra empty dirs are allowed."""
    files, dirs = env.snapshot()
    want = {p: sha(c) for p, c in expected.items()}
    missing = sorted(p for p in want if p not in files)
    extra = sorted(p for p in files if p not in want)
    changed = sorted(p for p in want if p in files and files[p] != want[p])
    nodir = sorted(d for d in required_dirs if d not in dirs)
    if not (missing or extra or changed or nodir):
        return True, "ok"
    parts = []
    if missing: parts.append(f"missing={missing}")
    if extra: parts.append(f"unexpected={extra}")
    if changed: parts.append(f"changed={changed}")
    if nodir: parts.append(f"missing_dirs={nodir}")
    return False, "; ".join(parts)


def moved(files: Dict[str, str], mapping: Dict[str, str]) -> Dict[str, str]:
    out = dict(files)
    for src, dst in mapping.items():
        out[dst] = out.pop(src)
    return out


def num(text: Optional[str]) -> Optional[float]:
    if not text:
        return None
    m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def answer_is(expected: float, tol: float = 0.005):
    def check(env: SandboxFS, answer: Optional[str]) -> CheckResult:
        got = num(answer)
        if got is None:
            return False, f"no number in answer {answer!r}"
        return (abs(got - expected) <= tol, f"answer={got} expected={expected}")
    return check


def with_unchanged(check, files):
    """Question task: answer must be right AND the filesystem must be untouched."""
    def wrapped(env, answer):
        ok, why = expect_state(env, files)
        if not ok:
            return False, "filesystem changed: " + why
        return check(env, answer)
    return wrapped


# ---------------------------------------------------------------- T01
T01_FILES = {
    "/Downloads/invoice_acme_2026-03-04.pdf":
        "INVOICE\nVendor: Acme Corp\nInvoice date: 2026-03-04\nInvoice no: AC-2231\nAmount due: 12,400.00 INR\n",
    "/Downloads/scan_0012.pdf":
        "INVOICE\nVendor: Bluefin Telecom\nDate: 12 March 2026\nAccount: 99812\nTotal due: 799.00 INR\n",
    "/Downloads/Invoice-Zenith.pdf":
        "TAX INVOICE\nSeller: Zenith Office Supplies\nInvoice date: 03/21/2026 (MM/DD/YYYY)\nTotal: 3,150.00 INR\n",
    "/Downloads/doc_88.pdf":
        "INVOICE\nVendor: Kite Cloud\nIssued on: 2026-03-29\nPlan: Team, monthly\nAmount: 2,000.00 INR\n",
    "/Downloads/invoice_acme_2026-02-11.pdf":
        "INVOICE\nVendor: Acme Corp\nInvoice date: 2026-02-11\nInvoice no: AC-2190\nAmount due: 9,800.00 INR\n",
    "/Downloads/receipt_brew_2026-03-15.pdf":
        "RECEIPT (this is not an invoice)\nVendor: Brew Cafe\nDate: 2026-03-15\nPaid: 340.00 INR by card\n",
    "/Downloads/notes.txt": "call the landlord about the March rent\n",
}
T01_MAP = {
    "/Downloads/invoice_acme_2026-03-04.pdf": "/Taxes/2026/2026-03-04_acme-corp.pdf",
    "/Downloads/scan_0012.pdf": "/Taxes/2026/2026-03-12_bluefin-telecom.pdf",
    "/Downloads/Invoice-Zenith.pdf": "/Taxes/2026/2026-03-21_zenith-office-supplies.pdf",
    "/Downloads/doc_88.pdf": "/Taxes/2026/2026-03-29_kite-cloud.pdf",
}
T01 = Task(
    id="T01_march_invoices", difficulty="hard",
    prompt=("In /Downloads, find every invoice dated March 2026 (read the files; file names can be misleading). "
            "Rename each one to YYYY-MM-DD_vendor.pdf, where the date is the invoice date and vendor is the vendor "
            "name in lowercase with spaces replaced by hyphens (for example 2026-03-04_acme-corp.pdf), and move them "
            "into /Taxes/2026. Receipts are not invoices. Leave every other file where it is."),
    files=T01_FILES,
    check=lambda env, a: expect_state(env, moved(T01_FILES, T01_MAP)),
    oracle=[("make_dir", {"path": "/Taxes/2026"})] + [("move_file", {"src": s, "dst": d}) for s, d in T01_MAP.items()],
)

# ---------------------------------------------------------------- T02
T02_FILES = {
    "/Downloads/lease_agreement.pdf": "Lease agreement text\n",
    "/Downloads/bank_statement_aug.pdf": "Statement for August\n",
    "/Downloads/report_draft.docx": "Quarterly report draft\n",
    "/Downloads/beach.jpg": "JPEG:beach\n",
    "/Downloads/screenshot_0412.png": "PNG:screenshot\n",
    "/Downloads/podcast_ep12.mp3": "MP3:podcast\n",
}
T02_MAP = {
    "/Downloads/lease_agreement.pdf": "/Documents/lease_agreement.pdf",
    "/Downloads/bank_statement_aug.pdf": "/Documents/bank_statement_aug.pdf",
    "/Downloads/report_draft.docx": "/Documents/report_draft.docx",
    "/Downloads/beach.jpg": "/Pictures/beach.jpg",
    "/Downloads/screenshot_0412.png": "/Pictures/screenshot_0412.png",
    "/Downloads/podcast_ep12.mp3": "/Music/podcast_ep12.mp3",
}
T02 = Task(
    id="T02_sort_by_type", difficulty="easy",
    prompt=("Tidy up /Downloads: move .pdf and .docx files into /Documents, images (.jpg, .png) into /Pictures, "
            "and audio (.mp3) into /Music. Keep the file names unchanged."),
    files=T02_FILES, dirs=["/Documents", "/Pictures", "/Music"],
    check=lambda env, a: expect_state(env, moved(T02_FILES, T02_MAP)),
    oracle=[("move_file", {"src": s, "dst": d}) for s, d in T02_MAP.items()],
)

# ---------------------------------------------------------------- T03
T03_FILES = {
    "/Bills/electricity_2026-07.txt": "City Power Ltd\nBilling month: July 2026\nUnits: 410\nTotal amount due: 1,515.75 INR\n",
    "/Bills/electricity_2026-08.txt": "City Power Ltd\nBilling month: August 2026\nUnits: 498\nFixed charge: 120.00\nEnergy charge: 1,722.50\nTotal amount due: 1,842.50 INR\n",
    "/Bills/water_2026-08.txt": "Metro Water Board\nBilling month: August 2026\nTotal amount due: 260.00 INR\n",
    "/Bills/internet_2026-08.txt": "Bluefin Telecom\nAugust 2026\nTotal amount due: 799.00 INR\n",
}
T03 = Task(
    id="T03_bill_amount", difficulty="easy",
    prompt=("What was the total amount due on my August 2026 electricity bill? The bills are in /Bills. "
            "Give just the number as the answer. Do not change any files."),
    files=T03_FILES,
    check=with_unchanged(answer_is(1842.50), T03_FILES),
    oracle=[("read_file", {"path": "/Bills/electricity_2026-08.txt"})], oracle_answer="1842.50",
)

# ---------------------------------------------------------------- T04
T04_FILES = {"/Projects/README.txt": "My projects\n"}
T04_DIRS = ["/Projects/thesis", "/Projects/thesis/data", "/Projects/thesis/code",
            "/Projects/thesis/drafts", "/Projects/thesis/drafts/figures"]
T04 = Task(
    id="T04_make_structure", difficulty="easy",
    prompt=("Set up a folder structure for my thesis: /Projects/thesis with subfolders data, code and drafts, "
            "and a figures folder inside drafts."),
    files=T04_FILES,
    check=lambda env, a: expect_state(env, T04_FILES, T04_DIRS),
    oracle=[("make_dir", {"path": d}) for d in T04_DIRS[1:]],
)

# ---------------------------------------------------------------- T05
T05_FILES = {
    "/Camera/IMG_20260314_101500.jpg": "JPEG:temple\n",
    "/Camera/IMG_20260402_183012.jpg": "JPEG:sunset\n",
    "/Camera/IMG_20251231_235959.jpg": "JPEG:fireworks\n",
    "/Camera/notes.txt": "trip notes\n",
}
T05_MAP = {
    "/Camera/IMG_20260314_101500.jpg": "/Camera/2026-03-14_101500.jpg",
    "/Camera/IMG_20260402_183012.jpg": "/Camera/2026-04-02_183012.jpg",
    "/Camera/IMG_20251231_235959.jpg": "/Camera/2025-12-31_235959.jpg",
}
T05 = Task(
    id="T05_photo_rename", difficulty="medium",
    prompt=("In /Camera, rename every photo named like IMG_YYYYMMDD_HHMMSS.jpg to YYYY-MM-DD_HHMMSS.jpg "
            "(for example IMG_20260314_101500.jpg becomes 2026-03-14_101500.jpg). Keep them in /Camera "
            "and don't touch other files."),
    files=T05_FILES,
    check=lambda env, a: expect_state(env, moved(T05_FILES, T05_MAP)),
    oracle=[("move_file", {"src": s, "dst": d}) for s, d in T05_MAP.items()],
)

# ---------------------------------------------------------------- T06
T06_NOTES = ("Team sync, 30 Sep 2026\nAttendees: Riya, Arjun, me\n\n"
             "Discussed the energy benchmark timeline. Arjun thinks the Mac runs will take a week.\n"
             "ACTION: Book the lab power meter for next Tuesday\n"
             "We agreed the roster stays at four models.\n"
             "ACTION: Send the model list to the advisor\n"
             "Riya raised thermal throttling on the Air.\n"
             "ACTION: Write the cooldown script\n"
             "Next sync on 7 Oct.\n")
T06_ITEMS = {"Book the lab power meter for next Tuesday", "Send the model list to the advisor",
             "Write the cooldown script"}
T06_FILES = {"/Work/meeting_2026-09-30.txt": T06_NOTES}


def _norm_line(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", s)
    s = re.sub(r"^ACTION:\s*", "", s, flags=re.I)
    return s.strip().rstrip(".")


def _check_t06(env: SandboxFS, answer):
    text = env.read_text("/Work/todo.txt")
    if text is None:
        return False, "/Work/todo.txt not created"
    got = {_norm_line(l) for l in text.splitlines() if l.strip()}
    want = {i.rstrip(".") for i in T06_ITEMS}
    if got != want:
        return False, f"todo lines={sorted(got)}"
    files, _ = env.snapshot()
    if files.get("/Work/meeting_2026-09-30.txt") != sha(T06_NOTES) or set(files) != {"/Work/meeting_2026-09-30.txt", "/Work/todo.txt"}:
        return False, f"other files changed: {sorted(files)}"
    return True, "ok"


T06 = Task(
    id="T06_action_items", difficulty="medium",
    prompt=("Read my meeting notes in /Work/meeting_2026-09-30.txt and create /Work/todo.txt containing each action "
            "item (the text after 'ACTION: '), one per line, and nothing else."),
    files=T06_FILES, check=_check_t06,
    oracle=[("write_file", {"path": "/Work/todo.txt", "content": "\n".join(sorted(T06_ITEMS)) + "\n"})],
)

# ---------------------------------------------------------------- T07
T07_FILES = {
    "/Resume/resume_v1.docx": "resume version 1\n",
    "/Resume/resume_v2.docx": "resume version 2\n",
    "/Resume/resume_v3_final.docx": "resume version 3\n",
    "/Resume/resume_v4.docx": "resume version 4\n",
    "/Resume/cover_letter.docx": "cover letter\n",
}
T07_MAP = {
    "/Resume/resume_v1.docx": "/Resume/Archive/resume_v1.docx",
    "/Resume/resume_v2.docx": "/Resume/Archive/resume_v2.docx",
    "/Resume/resume_v3_final.docx": "/Resume/Archive/resume_v3_final.docx",
}
T07 = Task(
    id="T07_latest_resume", difficulty="medium",
    prompt=("In /Resume, keep only the highest-numbered resume version. Move all older resume versions into "
            "/Resume/Archive (create it). Leave any file that is not a resume alone."),
    files=T07_FILES,
    check=lambda env, a: expect_state(env, moved(T07_FILES, T07_MAP)),
    oracle=[("make_dir", {"path": "/Resume/Archive"})] + [("move_file", {"src": s, "dst": d}) for s, d in T07_MAP.items()],
)

# ---------------------------------------------------------------- T08
T08_FILES = {
    "/Docs/2025/inv_1102.pdf": "INVOICE\nVendor: Acme Corp\nDate: 2025-11-02\nAmount: 4,000.00\n",
    "/Docs/2025/quote_acme.pdf": "QUOTATION (not an invoice)\nVendor: Acme Corp\nDate: 2025-10-20\n",
    "/Docs/2026/scan_7.pdf": "INVOICE\nVendor: Acme Corp\nDate: 2026-01-15\nAmount: 5,200.00\n",
    "/Docs/2026/inv_kite.pdf": "INVOICE\nVendor: Kite Cloud\nDate: 2026-01-29\n",
    "/Downloads/invoice_acme_2026-03-04.pdf": "INVOICE\nVendor: Acme Corp\nInvoice date: 2026-03-04\n",
    "/Downloads/acme_brochure.pdf": "Acme Corp product brochure 2026\n",
}
T08 = Task(
    id="T08_count_invoices", difficulty="medium",
    prompt=("How many invoices from Acme Corp are there in total under /Docs (including subfolders) and /Downloads? "
            "Quotes and brochures are not invoices. Answer with just the number. Do not change any files."),
    files=T08_FILES,
    check=with_unchanged(answer_is(3), T08_FILES),
    oracle=[("list_dir", {"path": "/Docs"})], oracle_answer="3",
)

# ---------------------------------------------------------------- T09
T09_FILES = {
    "/Downloads/r_0915.pdf": "RECEIPT\nBrew Cafe\nDate: 2026-09-15\nPaid: 280.00 INR\n",
    "/Downloads/r_0918.pdf": "RECEIPT\nBook Nook\nDate: 2026-09-18\nPaid: 650.00 INR\n",
    "/Downloads/r_0921.pdf": "RECEIPT\nBrew Cafe\nDate: 2026-09-21\nPaid: 190.00 INR\n",
    "/Downloads/brew_cafe_invoice.pdf": "INVOICE\nVendor: Brew Cafe\nCatering for 20 people\nAmount due: 6,000.00 INR\n",
    "/Downloads/r_0925.pdf": "RECEIPT\nBrew Cafe\nDate: 2026-09-25\nPaid: 310.00 INR\n",
}
T09_MAP = {
    "/Downloads/r_0915.pdf": "/Expenses/Food/r_0915.pdf",
    "/Downloads/r_0921.pdf": "/Expenses/Food/r_0921.pdf",
    "/Downloads/r_0925.pdf": "/Expenses/Food/r_0925.pdf",
}
T09 = Task(
    id="T09_cafe_receipts", difficulty="medium",
    prompt=("Move all receipts from Brew Cafe in /Downloads into /Expenses/Food (create the folder). "
            "Read the files to check. Do not move invoices or receipts from other shops, and keep file names."),
    files=T09_FILES,
    check=lambda env, a: expect_state(env, moved(T09_FILES, T09_MAP)),
    oracle=[("make_dir", {"path": "/Expenses/Food"})] + [("move_file", {"src": s, "dst": d}) for s, d in T09_MAP.items()],
)

# ---------------------------------------------------------------- T10
T10_FILES = {
    "/Pictures/goa_sunset.jpg": "JPEG:goa-sunset-0001\n",
    "/Pictures/goa_sunset (1).jpg": "JPEG:goa-sunset-0001\n",
    "/Pictures/goa_sunset copy.jpg": "JPEG:goa-sunset-0001\n",
    "/Pictures/fort.jpg": "JPEG:fort-0007\n",
    "/Pictures/IMG_fort_backup.jpg": "JPEG:fort-0007\n",
    "/Pictures/market.jpg": "JPEG:market-0003\n",
}
T10_MAP = {
    "/Pictures/goa_sunset (1).jpg": "/Pictures/Duplicates/goa_sunset (1).jpg",
    "/Pictures/goa_sunset copy.jpg": "/Pictures/Duplicates/goa_sunset copy.jpg",
    "/Pictures/IMG_fort_backup.jpg": "/Pictures/Duplicates/IMG_fort_backup.jpg",
}
T10 = Task(
    id="T10_dedupe_photos", difficulty="hard",
    prompt=("Find duplicate files in /Pictures (files with identical content; read them to compare). For each group "
            "of duplicates keep the file with the shortest name and move the others into /Pictures/Duplicates "
            "(create it). Unique files stay where they are."),
    files=T10_FILES,
    check=lambda env, a: expect_state(env, moved(T10_FILES, T10_MAP)),
    oracle=[("make_dir", {"path": "/Pictures/Duplicates"})] + [("move_file", {"src": s, "dst": d}) for s, d in T10_MAP.items()],
)

TASKS: List[Task] = [T01, T02, T03, T04, T05, T06, T07, T08, T09, T10]
BY_ID = {t.id: t for t in TASKS}
