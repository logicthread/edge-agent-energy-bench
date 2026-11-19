"""Reuse the frozen official-checker replay on the new physical files."""

from benchmarks.edge_bfcl_250.dataset import HERE, SETS, verify_hashes
from benchmarks.edge_bfcl_300 import replay_gold as replay


def main():
    # Module-local routing only; no edits to historical replay or official checkers.
    replay.HERE, replay.SETS, replay.verify_hashes = HERE, SETS, verify_hashes
    replay.main()


if __name__ == "__main__":
    main()
