import csv
import hashlib
import json
from pathlib import Path

from pptx import Presentation

root = Path(__file__).resolve().parents[1]
out = root / "site"
source = out / "assets/slides/Final.pptx"
r = Presentation(source)
slides = []
for i, s in enumerate(r.slides, 1):
    assert not s.has_notes_slide
    slides.append(
        {
            "slide": i,
            "text": [sh.text for sh in s.shapes if sh.has_text_frame],
            "tables": [
                [[c.text for c in row.cells] for row in sh.table.rows]
                for sh in s.shapes
                if sh.has_table
            ],
        }
    )
models = [
    {
        "id": "lfm",
        "name": "LFM2.5",
        "parameters": "2.6B",
        "passes": 152,
        "tasks": 200,
        "energy": 117.4,
        "latency": 7.87,
        "memory": 2.09,
        "energySuccess": 154.5,
    },
    {
        "id": "minicpm",
        "name": "MiniCPM5",
        "parameters": "2B",
        "passes": 157,
        "tasks": 200,
        "energy": 326,
        "latency": 27.3,
        "memory": 2.29,
        "energySuccess": 415,
    },
    {
        "id": "granite",
        "name": "Granite 4.2",
        "parameters": "3B",
        "passes": 158,
        "tasks": 200,
        "energy": 339,
        "latency": 23.2,
        "memory": 3.52,
        "energySuccess": 429,
    },
    {
        "id": "nemotron",
        "name": "Nemotron 3 Nano",
        "parameters": "4B",
        "passes": 138,
        "tasks": 200,
        "energy": 170,
        "latency": 12.0,
        "memory": 4.26,
        "energySuccess": 246,
    },
    {
        "id": "qwen",
        "name": "Qwen3",
        "parameters": "8B",
        "passes": 162,
        "tasks": 200,
        "energy": 516,
        "latency": 35.47,
        "memory": 7.62,
        "energySuccess": 637,
    },
]
# Slide tables: preserve the final deck's reported values, not recomputed results.
modelids = ["minicpm", "granite", "nemotron", "qwen"]
settings = []
labels = {
    "Reference": "reference",
    "Speculation": "speculation",
    "Thinking off": "thinking-off",
    "Flash Attention": "flash-attention",
    "KV q8 + FA": "kv-q8",
    "KV q4 + FA": "kv-q4",
    "Context 8K + FA": "context-8k",
    "Hesitation suppression": "hesitation",
    "Speculation + FA": "spec-fa",
    "Speculation + KV q8 + FA": "spec-kv",
    "Thinking off + speculation": "off-spec",
    "Hesitation + thinking off": "hesitation-off",
}
energytable = slides[9]["tables"][0]
latencytable = slides[10]["tables"][0]
successtable = slides[11]["tables"][0]
for e, latency_row, j in zip(energytable[1:], latencytable[1:], successtable[1:], strict=True):
    assert e[0] == latency_row[0] == j[0]
    for mid, ev, lv, jv in zip(modelids, e[1:], latency_row[1:], j[1:], strict=True):
        settings.append(
            {
                "model": mid,
                "setting": labels[e[0]],
                "label": e[0],
                "energy": float(ev),
                "latency": float(lv),
                "energySuccess": float(jv),
            }
        )
# Pass counts appear in Tables 3 and 4. Keep them attached to their setting.
passlabels = {
    "Speculation": "speculation",
    "Flash Attention": "flash-attention",
    "KV q8 + FA": "kv-q8",
    "KV q4 + FA": "kv-q4",
    "8K context + FA": "context-8k",
    "Hesitation suppression": "hesitation",
    "Thinking off": "thinking-off",
    "Thinking off + speculation": "off-spec",
    "Speculation + KV q8 + FA": "spec-kv",
}
for sn in [6, 7]:
    for row in slides[sn]["tables"][0][2:]:
        if row[0] in passlabels:
            for idx, mid in enumerate(modelids):
                for item in settings:
                    if item["model"] == mid and item["setting"] == passlabels[row[0]]:
                        item["passes"] = int(row[1 + 2 * idx])
for item in settings:
    if item["setting"] == "reference":
        item["passes"] = next(m["passes"] for m in models if m["id"] == item["model"])
lfm = list(
    csv.DictReader(
        (root / "results/analysis-lfm-m4-20261121/single-turn-configurations.csv").open()
    )
)
qwen = json.loads(
    (
        root
        / "results/config-study-20261120/m4b/qwen3-8b-S0-single-resumed-qwen-resume-1795199746/single_turn_200/summary.json"
    ).read_text()
)
dists = [
    {
        "model": "lfm",
        "label": "LFM2.5",
        "energy": [float(lfm[0]["energy_" + s + "_j"]) for s in ["mean", "median", "p90"]],
        "latency": [float(lfm[0]["latency_" + s + "_s"]) for s in ["mean", "median", "p90"]],
    },
    {
        "model": "qwen",
        "label": "Qwen3",
        "energy": [qwen["raw_task_energy_j"][s] for s in ["mean", "median", "p90"]],
        "latency": [qwen["latency_s"][s] for s in ["mean", "median", "p90"]],
    },
]
data = {
    "source": {
        "file": "Final.pptx",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "slides": 13,
        "presenterNotes": False,
        "status": "Results transcribed from final presentation; user confirmed results as measurements",
    },
    "models": models,
    "settings": settings,
    "lfmConfigurations": lfm,
    "distributions": dists,
    "kvMemory": [
        {"model": mid, "reference": m0, "q8": m8, "q4": m4}
        for mid, m0, m8, m4 in zip(
            modelids,
            [2.29, 3.52, 4.26, 7.62],
            [1.98, 2.93, 4.14, 6.56],
            [1.82, 2.62, 4.08, 6.00],
            strict=True,
        )
    ],
    "presentations": [
        {
            "id": "evaluation-1",
            "title": "Evaluation I",
            "description": "Problem, baseline and experimental plan",
            "url": None,
        },
        {
            "id": "evaluation-2",
            "title": "Evaluation II",
            "description": "Implementation and configuration study",
            "url": None,
        },
        {
            "id": "final",
            "title": "Final presentation",
            "description": "Findings, trade-offs and practical guidance",
            "url": None,
        },
    ],
}
prior = out / "assets/data/project.json"
if prior.exists():
    previous = json.loads(prior.read_text())
    for entry in data["presentations"]:
        entry["url"] = next(
            (x["url"] for x in previous.get("presentations", []) if x["id"] == entry["id"]), None
        )
        entry["embedUrl"] = next(
            (
                x.get("embedUrl")
                for x in previous.get("presentations", [])
                if x["id"] == entry["id"]
            ),
            None,
        )
(out / "assets/data/project.json").write_text(json.dumps(data, indent=2) + "\n")
(out / "assets/data/final-slide-content.json").write_text(
    json.dumps({"source": data["source"], "slides": slides}, indent=2) + "\n"
)
(out / "assets/data/project-data.js").write_text(
    "window.PROJECT_DATA = " + json.dumps(data, indent=2) + ";\n"
)
with (out / "assets/data/model-comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=models[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(models)
with (out / "assets/data/configuration-comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=["model", "setting", "label", "energy", "latency", "energySuccess", "passes"],
        lineterminator="\n",
    )
    w.writeheader()
    w.writerows(settings)
print(
    "Generated blog data:",
    len(models),
    "models;",
    len(settings),
    "configurations; note-free presentation copied",
)
