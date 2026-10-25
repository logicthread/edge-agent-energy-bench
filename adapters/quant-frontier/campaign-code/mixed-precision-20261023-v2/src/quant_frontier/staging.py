"""Download once, freeze revisions, and prepare relocatable offline artifacts."""

from __future__ import annotations

import tarfile
from pathlib import Path

from .common import canonical_hash, file_hash, read_json, write_json

WEIGHT_PATTERNS = ["*.safetensors", "*.safetensors.index.json"]
MODEL_PATTERNS = WEIGHT_PATTERNS + ["*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"]
TOKENIZER_PREFIXES = (
    "tokenizer",
    "special_tokens",
    "vocab",
    "merges",
    "added_tokens",
    "chat_template",
)


def select_models(registry, selection):
    models = registry["models"]
    if selection == "all":
        return models
    if selection in ("proposal", "qat"):
        return [m for m in models if m["group"] == selection]
    wanted = (
        {"qwen3-4b", "gemma3-1b", "gemma3-1b-qat"}
        if selection == "pilot"
        else set(selection.split(","))
    )
    unknown = wanted - {m["id"] for m in models}
    if unknown:
        raise ValueError(f"Unknown model IDs: {sorted(unknown)}")
    # A QAT tokenizer/reference dependency is staged explicitly and keeps its own identity.
    dependencies = {m.get("tokenizer_repo") for m in models if m["id"] in wanted}
    return [m for m in models if m["id"] in wanted or m["repo"] in dependencies]


def describe_files(root, directory):
    root, directory = Path(root), Path(directory)
    return [
        {"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": file_hash(p)}
        for p in sorted(directory.rglob("*"))
        if p.is_file() and ".cache" not in p.relative_to(directory).parts
    ]


def prepare_data(root, api, lock):
    from datasets import load_dataset

    root = Path(root)
    folder = root / "data"
    folder.mkdir(parents=True, exist_ok=True)
    datasets = {"wikitext": "Salesforce/wikitext", "arc": "allenai/ai2_arc"}
    for key, repo in datasets.items():
        if key not in lock["datasets"]:
            info = api.repo_info(repo, repo_type="dataset")
            lock["datasets"][key] = {"repo": repo, "revision": info.sha}
            write_json(root / "registry.lock.json", lock)
    wt = lock["datasets"]["wikitext"]
    arc = lock["datasets"]["arc"]
    cache = str(root / ".cache/datasets")
    text_data = load_dataset(
        wt["repo"], "wikitext-2-raw-v1", split="test", revision=wt["revision"], cache_dir=cache
    )
    (folder / "wikitext2-test.txt").write_text("\n\n".join(text_data["text"]))
    task_data = load_dataset(
        arc["repo"], "ARC-Easy", split="test", revision=arc["revision"], cache_dir=cache
    )
    items = []
    for item in task_data:
        labels = item["choices"]["label"]
        if item["answerKey"] not in labels:
            raise ValueError(f"Unknown ARC answer label on {item['id']}")
        items.append(
            {
                "id": item["id"],
                "question": item["question"],
                "choices": item["choices"]["text"],
                "target": labels.index(item["answerKey"]),
            }
        )
    items.sort(key=lambda item: canonical_hash({"selection_seed": 0, "id": item["id"]}))
    write_json(folder / "arc-easy-test.json", items)
    files = describe_files(root, folder)
    return {
        "ready": True,
        "datasets": lock["datasets"],
        "files": files,
        "sha256": canonical_hash(files),
        "arc_order": "sha256(seed=0,id)",
        "wikitext_join": "two_newlines_without_stripping",
    }


def stage(registry_path, root, selection="proposal", data_only=False):
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install staging dependencies with scripts/prepare_local.sh") from exc

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "registry.lock.json"
    lock = (
        read_json(lock_path)
        if lock_path.exists()
        else {"schema_version": 1, "models": {}, "datasets": {}}
    )
    manifest_path = root / "manifest.json"
    manifest = (
        read_json(manifest_path)
        if manifest_path.exists()
        else {"schema_version": 1, "models": {}, "data": {"ready": False}}
    )
    registry = read_json(registry_path)
    selected = [] if data_only else select_models(registry, selection)
    api = HfApi()
    failures = []
    for spec in selected:
        model_id = spec["id"]
        folder = root / "models" / model_id
        try:
            if model_id not in lock["models"]:
                info = api.model_info(
                    spec["repo"], revision=spec.get("revision", "main"), files_metadata=True
                )
                lock["models"][model_id] = {"repo": spec["repo"], "revision": info.sha}
                write_json(lock_path, lock)
            entry = lock["models"][model_id]
            if entry["repo"] != spec["repo"]:
                raise ValueError("Registry repository changed; use a new artifact directory")
            print(f"STAGE {model_id}: {entry['repo']}@{entry['revision']}", flush=True)
            snapshot_download(
                repo_id=entry["repo"],
                revision=entry["revision"],
                local_dir=folder,
                allow_patterns=MODEL_PATTERNS,
                max_workers=4,
            )
            files = describe_files(root, folder)
            weights = [f for f in files if f["path"].endswith(".safetensors")]
            if not weights or not (folder / "config.json").is_file():
                raise ValueError("Snapshot lacks model configuration or safetensors weights")
            tokenizer_repo = spec.get("tokenizer_repo", spec["repo"])
            tokenizer_spec = next(m for m in registry["models"] if m["repo"] == tokenizer_repo)
            tokenizer_folder = root / "models" / tokenizer_spec["id"]
            tokenizer_files = [
                f
                for f in describe_files(root, tokenizer_folder)
                if Path(f["path"]).name.startswith(TOKENIZER_PREFIXES)
            ]
            if not tokenizer_files:
                raise ValueError(
                    f"Tokenizer dependency {tokenizer_spec['id']} must be staged first"
                )
            manifest["models"][model_id] = {
                "ready": True,
                "spec": spec,
                "revision": entry["revision"],
                "model_path": str(folder.relative_to(root)),
                "tokenizer_path": str(tokenizer_folder.relative_to(root)),
                "tokenizer_revision": lock["models"][tokenizer_spec["id"]]["revision"],
                "tokenizer_files": tokenizer_files,
                "weight_bytes": sum(f["bytes"] for f in weights),
                "weights_sha256": canonical_hash(
                    [{k: f[k] for k in ("sha256", "bytes")} for f in weights]
                ),
                "tokenizer_sha256": canonical_hash(
                    [{"name": Path(f["path"]).name, "sha256": f["sha256"]} for f in tokenizer_files]
                ),
                "files": files,
            }
            print(
                f"READY {model_id}: {sum(f['bytes'] for f in weights) / 1e9:.2f} GB weights; hashes recorded",
                flush=True,
            )
        except Exception as exc:
            manifest["models"][model_id] = {
                "ready": False,
                "spec": spec,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(model_id)
            print(f"FAILED {model_id}: {type(exc).__name__}: {exc}", flush=True)
        write_json(manifest_path, manifest)
    try:
        manifest["data"] = prepare_data(root, api, lock)
    except Exception as exc:
        manifest["data"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}
        failures.append("data")
    write_json(manifest_path, manifest)
    if failures:
        raise RuntimeError(
            f"Staging incomplete: {', '.join(failures)}. Completed artifacts are retained; rerun to resume."
        )
    return manifest


def status(root):
    root = Path(root)
    if not (root / "manifest.json").exists():
        return {
            "ready": False,
            "reason": "No models or evaluation data have been downloaded",
            "models": {},
            "data_ready": False,
        }
    manifest = read_json(root / "manifest.json")

    def present(entry):
        return entry["ready"] and all(
            (root / item["path"]).is_file()
            and (root / item["path"]).stat().st_size == item["bytes"]
            for item in entry.get("files", []) + entry.get("tokenizer_files", [])
        )

    return {
        "ready": bool(manifest["models"])
        and all(present(m) for m in manifest["models"].values())
        and present(manifest["data"]),
        "models": {
            key: {
                "ready": present(value),
                "weight_bytes": value.get("weight_bytes"),
                "error": value.get("error"),
            }
            for key, value in manifest["models"].items()
        },
        "data_ready": present(manifest["data"]),
    }


def bundle(project, destination):
    project, destination = Path(project).resolve(), Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    allowed = [
        "src",
        "configs",
        "scripts",
        "tests",
        "README.md",
        "AGENTS.md",
        "SERVER_HANDOFF.md",
        "SERVER_SESSION.md",
        "LIVE_SESSION.md",
        "FINAL_REPORT.md",
        "SLOT_RUNBOOK.md",
        "PREPARATION_STATUS.md",
        "VERIFICATION_REPORT.json",
        "proposal-1.pdf",
        "pyproject.toml",
        "ADAPTER_PLAN.md",
        "requirements",
    ]
    with tarfile.open(destination, "w:gz") as archive:
        for name in allowed:
            path = project / name
            if path.exists():
                archive.add(
                    path,
                    arcname=name,
                    filter=lambda info: (
                        None
                        if "__pycache__" in info.name
                        or info.name.endswith(".pyc")
                        or any(part.endswith(".egg-info") for part in Path(info.name).parts)
                        else info
                    ),
                )
    write_json(
        destination.with_suffix(destination.suffix + ".json"),
        {
            "file": destination.name,
            "bytes": destination.stat().st_size,
            "sha256": file_hash(destination),
            "models_included": False,
        },
    )
    return destination
