"""Build a four-page Typst preview using the approved deck's immutable data/assets."""

from __future__ import annotations

import csv
import datetime
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path

import typst

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "evaluation1-linked"


def read_csv(name):
    with (SOURCE / "data" / name).open(newline="") as handle:
        return {row["name"]: row for row in csv.DictReader(handle)}


def triplet(row, metric, digits):
    return " / ".join(
        f"{float(row[f'{metric}_{stat}']):,.{digits}f}" for stat in ("mean", "median", "p90")
    )


def build():
    assets = OUT / "assets"
    assets.mkdir(exist_ok=True)
    m4, rtx = read_csv("m4-summary.csv"), read_csv("rtx-summary.csv")
    models = json.loads((SOURCE / "data/model-architectures.json").read_text())
    for rows in (m4, rtx):
        for name in ("LFM QAD", "Granite"):
            row = rows[name]
            assert int(float(row["latency_n"])) == 150
    family = {
        "minicpm5-2b": "Dense Transformer",
        "lfm25-26b": "Convolution / attention hybrid",
        "granite42-3b": "Dense Transformer",
        "nemotron3-nano-4b": "Mamba-2 / attention hybrid",
        "qwen3-8b": "Dense Transformer",
    }
    compositions = {
        "minicpm5-2b": "42 attention + feed-forward blocks",
        "lfm25-26b": "22 short-conv + 8 attention blocks",
        "granite42-3b": "40 attention + feed-forward blocks",
        "nemotron3-nano-4b": "21 Mamba-2 + 4 attention + 17 MLP stages",
        "qwen3-8b": "36 attention + feed-forward blocks",
    }
    data = {
        "architectures": [
            {
                "model": row["model"],
                "family": family[row["id"]],
                "composition": compositions[row["id"]],
                "heads": f"{row['query_heads']} / {row['kv_heads']}",
                "dimension": f"d = {row['head_dim']}",
                "kv": f"{row['attention_kv_f16_16k_gib']:.2f} GiB",
                "coverage": row["result_coverage"],
            }
            for row in models
        ],
        "devices": [],
    }
    for name, title, rows, coverage in [
        (
            "m4",
            "M4 · laptop-class edge",
            m4,
            "Energy and latency: all 150 tasks; system energy above idle (PSTR).",
        ),
        (
            "rtx",
            "RTX · desktop reference",
            rtx,
            "Energy windows: LFM 147/150, Granite 150/150; latency: all 150 tasks.",
        ),
    ]:
        filename = f"frontier-{name}.svg"
        shutil.copyfile(SOURCE / "figures" / filename, assets / filename)
        data["devices"].append(
            {
                "title": title,
                "figure": f"assets/{filename}",
                "coverage": coverage,
                "rows": [
                    {
                        "name": label,
                        "energy": triplet(rows[label], "energy", 0),
                        "latency": triplet(rows[label], "latency", 1),
                    }
                    for label in ("LFM QAD", "Granite")
                ],
            }
        )
    (assets / "baseline.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    timestamp = datetime.datetime(2026, 11, 20, tzinfo=datetime.UTC)
    typst.compile(str(OUT / "preview.typ"), output=str(OUT / "preview.pdf"), timestamp=timestamp)
    sources = [
        SOURCE / "presentation.pptx",
        SOURCE / "presentation.pdf",
        SOURCE / "data/m4-summary.csv",
        SOURCE / "data/rtx-summary.csv",
        SOURCE / "data/model-architectures.json",
        SOURCE / "figures/frontier-m4.svg",
        SOURCE / "figures/frontier-rtx.svg",
    ]
    manifest = {
        "source_deck": "../evaluation1-linked/presentation.pptx",
        "source_pages": [1, 3, 5, 6],
        "additional_content": "Primary objective and energy-scope definitions condensed from pages 2 and 4.",
        "historical_workload": "subset_150, not the new Edge BFCL 300 dataset",
        "new_measurements": False,
        "typst_python_version": importlib.metadata.version("typst"),
        "source_sha256": {
            str(path.relative_to(SOURCE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
        "output_sha256": hashlib.sha256((OUT / "preview.pdf").read_bytes()).hexdigest(),
    }
    (OUT / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built {OUT / 'preview.pdf'}")


if __name__ == "__main__":
    build()
