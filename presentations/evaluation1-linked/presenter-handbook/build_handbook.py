"""Build the presenter handbook against the frozen, final presentation."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
DECK = OUT.parent
ROOT = DECK.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def md_table(headers, rows):
    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(map(cell, headers)) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        + ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    )


def main():
    m = pd.read_csv(DECK / "data/m4-summary.csv").set_index("name")
    r = pd.read_csv(DECK / "data/rtx-summary.csv").set_index("name")
    stats = json.loads((DECK / "data/verified-statistics.json").read_text())
    architectures = json.loads((DECK / "data/model-architectures.json").read_text())
    outline = re.findall(
        r"^(\d+)\. \*\*(.+?)\*\* — (\d+) s$", (DECK / "slide-outline.md").read_text(), re.M
    )
    assert len(outline) == 15 and sum(int(row[2]) for row in outline) == 600
    assert len(m) == 4 and len(r) == 5 and r.attempted_tasks.eq(150).all()
    assert stats["thinking_paired"]["a_only"] == 26
    assert stats["qad_paired"]["a_only"] == 13
    template = (OUT / "content.md").read_text()
    headings = re.findall(r"^## Slide (\d+) — (.+)$", template, re.M)
    assert [(int(i), title) for i, title in headings] == [
        (int(i), title) for i, title, _ in outline
    ]
    scripts = re.findall(r"\*\*Say:\*\*\n\n((?:>[^\n]*\n)+)", template)
    assert len(scripts) == 15
    script_counts = [len(re.findall(r"\S+", script.replace(">", " "))) for script in scripts]

    key_facts = [
        "**Workload:** 150 = 100 BFCL single-turn + 30 BFCL multi-turn + 20 telecom; nine complete settings.",
        f"**M4 LFM QAD:** {m.loc['LFM QAD', 'accuracy']:.1f}% success, {m.loc['LFM QAD', 'j_task']:,.0f} J/task, {m.loc['LFM QAD', 'gib']:.2f} GiB peak.",
        f"**RTX LFM QAD:** {r.loc['LFM QAD', 'accuracy_percent']:.1f}% success, {r.loc['LFM QAD', 'sequence_gpu_j_per_task']:,.0f} run J/task, {r.loc['LFM QAD', 'peak_gpu_process_gib']:.2f} GiB peak.",
        f"**Thinking pilot:** MiniCPM M4 on/off = 98/77 passes; +14 points; {m.loc['MiniCPM', 'j_task'] / m.loc['MiniCPM off', 'j_task']:.1f}× observed mean task energy, with session caveat.",
        "**Telecom:** LFM strict = 0/20 for both RTX variants; relaxed ENV-only = 15/20 PTQ, 14/20 QAD.",
        "**Memory:** LFM versus Granite f16 attention KV at 16K = 0.25 versus 1.25 GiB, explained by 8 versus 40 attention layers.",
    ]
    primary, energy, latency, tokens = [], [], [], []
    configurations = []
    for device, frame, order in [
        ("M4", m, ["LFM QAD", "Granite", "MiniCPM", "MiniCPM off"]),
        ("RTX", r, ["LFM PTQ", "LFM QAD", "Granite", "MiniCPM", "Nemotron"]),
    ]:
        for name in order:
            v = frame.loc[name]
            j_task = v.j_task if device == "M4" else v.sequence_gpu_j_per_task
            j_success = v.j_success if device == "M4" else v.sequence_gpu_j_per_success
            gib = v.gib if device == "M4" else v.peak_gpu_process_gib
            accuracy = v.accuracy if device == "M4" else v.accuracy_percent
            label = f"{device} {name}"
            assert abs(j_success - j_task / (v.successes / 150)) < 1e-7
            primary.append(
                [
                    label,
                    f"{int(v.successes)}/150",
                    f"{accuracy:.1f}%",
                    f"{j_task:,.0f}",
                    f"{j_success:,.0f}",
                    f"{gib:.2f}",
                ]
            )
            energy.append(
                [
                    label,
                    int(v.energy_n),
                    f"{v.energy_mean:,.1f}",
                    f"{v.energy_median:,.1f}",
                    f"{v.energy_p90:,.1f}",
                ]
            )
            latency.append(
                [label, f"{v.latency_mean:.2f}", f"{v.latency_median:.2f}", f"{v.latency_p90:.2f}"]
            )
            configurations.append(
                {
                    "device": device,
                    "name": name,
                    "n": 150,
                    "successes": int(v.successes),
                    "run_j_task": j_task,
                    "j_success": j_success,
                    "peak_gib": gib,
                    "energy_valid_n": int(v.energy_n),
                }
            )
    for name in ["LFM QAD", "Granite", "MiniCPM", "MiniCPM off"]:
        v = m.loc[name]
        tokens.append(
            [
                name,
                f"{v.output_mean:,.0f} / {v.output_median:,.0f} / {v.output_p90:,.0f}",
                f"{v.reasoning_share:.1%}",
                f"{v.decode_task_median_mean:.1f} / {v.decode_task_median_median:.1f} / {v.decode_task_median_p90:.1f}",
            ]
        )
    raw_rtx = pd.read_csv(ROOT / "results/phase1-rtx-20261027/tasks.csv")
    families = []
    for name in ["LFM PTQ", "LFM QAD", "Granite", "MiniCPM", "Nemotron"]:
        g = raw_rtx[raw_rtx.config.eq(r.loc[name, "config"])]
        assert len(g) == g.task_id.nunique() == 150
        assert int(g.success.sum()) == int(r.loc[name, "successes"])
        counts = []
        for group, n in [("bfcl_single", 100), ("bfcl_multi", 30), ("telecom_solo", 20)]:
            sub = g[g.group.eq(group)]
            assert len(sub) == n, (group, sorted(g.group.unique()))
            counts.append(f"{int(sub.success.sum())}/{n}")
        families.append([name, *counts, f"{int(g.success.sum())}/150"])
    diag = pd.read_csv(
        ROOT / "results/phase1-rtx-20261027/diagnostics/telecom-environment-summary.csv"
    ).set_index("config")
    telecom = [
        [
            name,
            f"{int(diag.loc[r.loc[name, 'config'], 'strict_successes'])}/20",
            f"{int(diag.loc[r.loc[name, 'config'], 'environment_goal_successes'])}/20",
        ]
        for name in ["LFM PTQ", "LFM QAD", "Granite", "MiniCPM", "Nemotron"]
    ]
    timing_rows = []
    elapsed = 0
    for i, title, seconds in outline:
        start = f"{elapsed // 60}:{elapsed % 60:02}"
        elapsed += int(seconds)
        timing_rows.append([i, title, f"{seconds} s", f"{start}–{elapsed // 60}:{elapsed % 60:02}"])
    architecture_rows = [
        [
            v["model"],
            v["composition"],
            f"{v['query_heads']}/{v['kv_heads']}; d={v['head_dim']}",
            f"{v['attention_kv_f16_16k_gib']:.2f}",
        ]
        for v in architectures
    ]
    urls = dict(
        re.findall(r"^- \[([^\]]+)\]\(([^)]+)\)$", (DECK / "references.md").read_text(), re.M)
    )
    references = (
        "**Team documents:** "
        + "; ".join(
            f"[{label}]({urls[key]})"
            for key, label in [
                ("D1", "Findings catalog (D1)"),
                ("D2", "Project report (D2)"),
                ("D3", "Background and Q&A (D3)"),
                ("D4", "Literature review (D4)"),
            ]
        )
        + ".\n\n"
    )
    references += (
        "**Related work:** "
        + "; ".join(
            f"[{label}]({urls[key]})"
            for key, label in [
                ("R1", "ML.ENERGY (R1)"),
                ("R2", "BFCL (R2)"),
                ("R3", "tau-squared-bench (R3)"),
                ("R4", "s1 budget control (R4)"),
            ]
        )
        + ".\n\n"
    )
    references += (
        "**Pinned model configurations:** "
        + "; ".join(f"[{row['model']}]({row['source_url']})" for row in architectures)
        + ".\n\n"
    )
    references += "**Formats and artifact labels:** [llama.cpp quantization documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md); "
    references += (
        "[LiquidAI PTQ/QAD definitions](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF).\n"
    )
    replacements = {
        "KEY_FACTS": "\n\n".join(f"{i}. {fact}" for i, fact in enumerate(key_facts, 1)),
        "TIMING_TABLE": md_table(["Slide", "Topic", "Time", "Cumulative"], timing_rows),
        "ARCHITECTURE_TABLE": md_table(
            ["Model", "Composition", "Q/KV heads; d", "f16 KV GiB at 16K"], architecture_rows
        ),
        "PRIMARY_TABLE": md_table(
            ["Setting", "Passes", "Accuracy", "Run J/task", "J/success", "Peak GiB"], primary
        ),
        "ENERGY_TABLE": md_table(["Setting", "Valid n", "Average J", "Median J", "p90 J"], energy),
        "LATENCY_TABLE": md_table(["Setting", "Average s", "Median s", "p90 s"], latency),
        "TOKEN_TABLE": md_table(
            [
                "M4 setting",
                "Output avg / med / p90",
                "Reasoning share",
                "Decode tok/s avg / med / p90",
            ],
            tokens,
        ),
        "FAMILY_TABLE": md_table(
            ["RTX setting", "Single-turn", "Multi-turn", "Telecom strict", "Overall"], families
        ),
        "TELECOM_TABLE": md_table(["RTX setting", "Strict passes", "ENV-only diagnostic"], telecom),
        "REFERENCES": references,
    }
    text = template
    for key, value in replacements.items():
        assert text.count("{{" + key + "}}") == 1
        text = text.replace("{{" + key + "}}", value)
    assert not re.search(r"\{\{[A-Z_]+\}\}", text)
    (OUT / "handbook.md").write_text(text)
    rehearsal = "# Ten-minute presentation script\n\nUse with the final 15-slide deck. Read the scripts and allow time to point at the plots.\n\n"
    for (i, title, seconds), script in zip(outline, scripts, strict=True):
        rehearsal += f"## Slide {int(i):02} — {title}\n\n{seconds} seconds.\n\n{script}\n"
    (OUT / "rehearsal-script.md").write_text(rehearsal)
    # Render from Markdown with the existing local toolchain; no dependency installation.
    common = [
        "pandoc",
        "handbook.md",
        "--from=markdown+tex_math_dollars",
        "--standalone",
        "--toc",
        "--toc-depth=2",
    ]
    subprocess.run([*common, "--to=docx", "--output=handbook.docx"], cwd=OUT, check=True)
    pdf = subprocess.run(
        [
            *common,
            "--pdf-engine=xelatex",
            "--output=handbook.pdf",
            "--include-in-header=style.tex",
            "-V",
            "mainfont=DejaVu Sans",
            "-V",
            "sansfont=DejaVu Sans",
            "-V",
            "monofont=DejaVu Sans Mono",
            "-V",
            "fontsize=10pt",
            "-V",
            "papersize=a4",
            "-V",
            "geometry:margin=18mm",
            "-V",
            "colorlinks=true",
            "-V",
            "urlcolor=teal",
            "-V",
            "linkcolor=ink",
        ],
        cwd=OUT,
        text=True,
        capture_output=True,
    )
    (OUT / "render.log").write_text(pdf.stdout + pdf.stderr)
    if pdf.returncode:
        raise RuntimeError(pdf.stderr)
    with zipfile.ZipFile(OUT / "handbook.docx") as document:
        assert document.testzip() is None
    pdf_text = subprocess.check_output(["pdftotext", "handbook.pdf", "-"], cwd=OUT, text=True)
    for i, _title in headings:
        assert f"Slide {i}" in pdf_text
    assert "LFM QAD" in pdf_text and "ENV-only" in pdf_text
    inputs = [
        OUT / "content.md",
        OUT / "style.tex",
        Path(__file__),
        DECK / "presentation.pdf",
        DECK / "presentation.pptx",
        DECK / "slide-outline.md",
        DECK / "data/m4-summary.csv",
        DECK / "data/rtx-summary.csv",
        DECK / "data/task-distributions.csv",
        DECK / "data/verified-statistics.json",
        DECK / "data/model-architectures.json",
        DECK / "data/historical-runtime-ratios.csv",
        ROOT / "results/phase1-rtx-20261027/tasks.csv",
        ROOT / "results/phase1-rtx-20261027/diagnostics/telecom-environment-summary.csv",
    ]
    validation = {
        "slides_covered": 15,
        "talk_seconds": elapsed,
        "script_words": sum(script_counts),
        "script_words_by_slide": {
            i: count for (i, _, _), count in zip(outline, script_counts, strict=True)
        },
        "question_bank_answers": len(re.findall(r"^\*\*\d+\. ", template, re.M)),
        "configuration_rows": configurations,
        "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in inputs},
        "output_sha256": {
            p.name: digest(p)
            for p in [OUT / "handbook.md", OUT / "handbook.docx", OUT / "handbook.pdf"]
        },
    }
    (OUT / "handbook-validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    data_dir = OUT / "data"
    data_dir.mkdir(exist_ok=True)
    for name in [
        "m4-summary.csv",
        "rtx-summary.csv",
        "task-distributions.csv",
        "model-architectures.json",
        "verified-statistics.json",
    ]:
        shutil.copyfile(DECK / "data" / name, data_dir / name)
    package_files = [
        "handbook.pdf",
        "handbook.docx",
        "handbook.md",
        "rehearsal-script.md",
        "README.md",
        "handbook-validation.json",
    ]
    package_files.extend(str(p.relative_to(OUT)) for p in sorted(data_dir.iterdir()))
    with zipfile.ZipFile(OUT / "presenter-handbook.zip", "w", zipfile.ZIP_DEFLATED) as package:
        for name in package_files:
            package.write(OUT / name, name)
    print(
        json.dumps(
            {
                "slides": 15,
                "script_words": sum(script_counts),
                "qa_answers": validation["question_bank_answers"],
                "pdf_bytes": (OUT / "handbook.pdf").stat().st_size,
                "script_words_per_minute_by_slide": {
                    i: round(count * 60 / int(seconds))
                    for (i, _, seconds), count in zip(outline, script_counts, strict=True)
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
