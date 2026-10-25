#!/usr/bin/env python3
"""Export the imported observations into a common CSV with explicit protocol scopes."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.result_catalog import write_catalog

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", default="work/unified-catalog")
args = parser.parse_args()
rows = write_catalog(ROOT, args.output)
print(f"Wrote {len(rows)} observations to {args.output}/metrics.csv")
