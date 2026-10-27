"""Verify and reuse local Phase 1 artifacts without downloading model files."""

import json
import sys
from pathlib import Path

import stage_variant as staging


def verify_local(directory, repo, revision):
    directory = Path(directory).resolve()
    with (directory / "STAGED.json").open() as stream:
        record = json.load(stream)
    if (record["repo"], record["revision"]) != (repo, revision):
        raise ValueError(f"{directory}: provenance does not match {repo}@{revision}")
    if not record.get("files"):
        raise ValueError(f"{directory}: empty file manifest")
    for name, expected in record["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"{directory}: file escapes artifact directory: {name}")
        if path.stat().st_size != expected["size"]:
            raise ValueError(f"{path}: size mismatch")
        if staging.sha256(path) != expected["sha256"]:
            raise ValueError(f"{path}: sha256 mismatch")
    return record


def stage_local(config):
    destination = Path(staging.DEST) / config["id"]
    source = destination if destination.exists() else Path(staging.ROOT) / "models" / config["id"]
    record = verify_local(source, config["repo"], config["revision"])
    if record["id"] != config["id"] or config["file"] not in record["files"]:
        raise ValueError(f"{source}: record does not identify {config['id']} and its file")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source.resolve(), target_is_directory=True)
    staging.log(f"verified local {config['id']} -> {destination.resolve()}")


def main(ids):
    with open(staging.MATRIX) as stream:
        configs = {config["id"]: config for config in json.load(stream)["configs"]}
    for config_id in ids:
        stage_local(configs[config_id])


if __name__ == "__main__":
    main(sys.argv[1:])
