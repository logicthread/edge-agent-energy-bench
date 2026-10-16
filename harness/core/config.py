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


def load_extra_models(path, base_models):
    """Extra model entries (e.g. quantization-study recipes) from a JSON list. Each entry names the roster model
    it derives from in "inherit" (family, repo, gen, ctx are copied) and gives at least id, path and quant."""
    by_id = {m["id"]: m for m in base_models}
    out = []
    with open(path) as f:
        for e in json.load(f):
            m = copy.deepcopy(by_id[e["inherit"]])
            for k in ("revision", "sha256", "server_args", "notes"):
                m.pop(k, None)
            m.update({k: v for k, v in e.items() if k != "inherit"})
            m["file"] = os.path.basename(m["path"])
            m["bytes"] = os.path.getsize(m["path"]) if os.path.exists(m["path"]) else None
            out.append(m)
    return out
