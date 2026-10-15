from __future__ import annotations

import copy
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_JSON = os.path.join(REPO, "configs", "models.json")
MANIFEST = os.path.join(REPO, "models", "manifest.json")


def load_models():
    with open(MODELS_JSON) as f:
        cfg = json.load(f)
    manifest = {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as f:
            manifest = json.load(f)
    out = []
    for m in cfg["models"]:
        m = copy.deepcopy(m)
        gen = dict(cfg["defaults"]["gen"])
        gen.update(m.get("gen", {}))
        m["gen"] = gen
        m.setdefault("ctx", cfg["defaults"]["ctx"])
        if m["id"] in manifest:
            m.update({k: manifest[m["id"]][k] for k in ("path", "revision", "file", "bytes", "sha256")})
        out.append(m)
    return out
