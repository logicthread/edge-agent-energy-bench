#!/usr/bin/env python3
"""Build a Phase 1 GGUF that no publisher ships (D-087): download the pinned HF checkpoint, convert it with the
pinned llama.cpp b11146 converter to BF16 GGUF, quantize with the pinned llama-quantize, then write
models/phase1/<id>/STAGED.json with every hash and command.

Supports the original BF16-derived Nemotron Q8_0 and the separate D-090
FP8-derived Q8_0. A build recipe with local_source verifies that directory and
never downloads a checkpoint or deletes the operator's local source files.
Needs: third_party/llama-server.path (scripts/setup_mac.sh), the llama.cpp b11146 source tree and .venv-convert
(both made by scripts/setup_phase1_m4.sh). Peak disk: checkpoint (~8 GB) + BF16 GGUF (~8 GB) + output; the two
intermediates are deleted afterwards unless --keep.

usage: python3 scripts/build_converted_variant.py <config_id> [--keep]
"""

import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import stage_variant as SV  # noqa: E402
from phase1_local_artifacts import verify_local  # noqa: E402

LLAMA_TAG, LLAMA_COMMIT = "b11146", "7fe450e19305b828c199d602c23a8337aaa1f03b"
SRC = os.path.join(ROOT, "third_party", f"llama.cpp-{LLAMA_TAG}-src")
PY = os.path.join(ROOT, ".venv-convert", "bin", "python")
OUTTYPE = {"INT8 (Q8_0)": "Q8_0"}


def run(cmd, log_path):
    SV.log("$ " + " ".join(cmd))
    with open(log_path, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT)


def main(argv):
    cid = argv[0]
    cfg = {c["id"]: c for c in json.load(open(SV.MATRIX))["configs"]}[cid]
    b = cfg.get("build") or sys.exit(f"{cid} has no build recipe")
    qtype = OUTTYPE[cfg["family"]]
    head = subprocess.run(
        ["git", "-C", SRC, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if head != LLAMA_COMMIT:
        sys.exit(
            f"{SRC} is at {head or 'missing'}, expected {LLAMA_COMMIT} ({LLAMA_TAG}); run scripts/setup_phase1_m4.sh"
        )
    quantize = os.path.join(
        os.path.dirname(
            open(os.path.join(ROOT, "third_party", "llama-server.path")).read().strip()
        ),
        "llama-quantize",
    )
    work = os.path.join(
        ROOT, "work", "convert", cid, f"build_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    )
    local_source = b.get("local_source")
    hf_dir = os.path.join(ROOT, local_source) if local_source else os.path.join(work, "hf")
    os.makedirs(work, exist_ok=True)
    log_path = os.path.join(work, "build.log")

    if local_source:
        SV.log(f"1/3 verify local source {hf_dir} (no model download)")
        src_record = verify_local(hf_dir, b["source_repo"], b["source_revision"])
    else:
        SV.log(f"1/3 download {b['source_repo']}@{b['source_revision']}")
        SV.stage(
            {
                "id": cid + "__source",
                "repo": b["source_repo"],
                "revision": b["source_revision"],
                "file": None,
            },
            conns=8,
            dest=hf_dir,
        )
        src_record = json.load(open(os.path.join(hf_dir, "STAGED.json")))

    bf16 = os.path.join(work, "bf16.gguf")
    SV.log("2/3 convert to BF16 GGUF")
    if os.path.exists(bf16):
        os.remove(bf16)
    run(
        [
            PY,
            os.path.join(SRC, "convert_hf_to_gguf.py"),
            hf_dir,
            "--outtype",
            "bf16",
            "--outfile",
            bf16,
        ],
        log_path,
    )

    d = os.path.join(SV.DEST, cid)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, cfg["file"])
    SV.log(f"3/3 llama-quantize {qtype}")
    run([quantize, bf16, out, qtype], log_path)

    rec = {
        "id": cid,
        "repo": cfg["repo"],
        "revision": cfg["revision"],
        "built": True,
        "files": {cfg["file"]: {"sha256": SV.sha256(out), "size": os.path.getsize(out)}},
        "intermediate_bf16_gguf_sha256": SV.sha256(bf16),
        "source_files": src_record["files"],
        "source_provenance": src_record,
        "label": cfg["label"],
        "converter": {
            "llama_cpp_tag": LLAMA_TAG,
            "llama_cpp_commit": head,
            "python_env": subprocess.run(
                ["uv", "pip", "freeze", "--python", PY],
                capture_output=True,
                text=True,
                env={**os.environ, "NO_COLOR": "1"},
            ).stdout.split(),
        },
        "commands": [
            "convert_hf_to_gguf.py <hf> --outtype bf16",
            f"llama-quantize <bf16.gguf> <out> {qtype}",
        ],
        "staged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(d, "STAGED.json"), "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    shutil.copy(log_path, os.path.join(d, "build.log"))
    if "--keep" not in argv:
        if not local_source:
            shutil.rmtree(hf_dir)
        os.remove(bf16)
    SV.log(
        f"BUILT {cid}: {out} ({os.path.getsize(out) / 1e9:.2f} GB) sha256 {rec['files'][cfg['file']]['sha256'][:16]}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
