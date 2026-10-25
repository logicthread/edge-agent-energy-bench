"""Record dependency wheel hashes for transport and installation verification."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quant_frontier.common import file_hash, write_json

folder = Path(sys.argv[1])
entries = [
    {"file": p.name, "bytes": p.stat().st_size, "sha256": file_hash(p)}
    for p in sorted(folder.glob("*.whl"))
]
if not entries:
    raise SystemExit("No wheels downloaded")
write_json(folder / "manifest.json", entries)
print(json.dumps({"wheel_count": len(entries), "bytes": sum(e["bytes"] for e in entries)}))
