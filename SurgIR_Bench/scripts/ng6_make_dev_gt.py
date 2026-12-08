#!/usr/bin/env python3
"""Next Generation phase 6: write the separate dev_v2 ground-truth file used by every phase-6 evaluator (run once).

  python scripts/ng6_make_dev_gt.py      # -> benchmark/dev_v2_ground_truth.jsonl (+ .manifest.json), git-ignored

Only dev rows are written; test rows are skipped by sample id. Inference never reads this file.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.evaluation.dev_gt import make_dev_gt  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--out", default="benchmark/dev_v2_ground_truth.jsonl")
    a = ap.parse_args()
    man = make_dev_gt(resolve_path(a.benchmark_root), resolve_path(a.sample_list), resolve_path(a.out))
    print(f"written: {rel_to_bench(resolve_path(a.out))} ({man['n']} rows, sha256 {man['sha256'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
