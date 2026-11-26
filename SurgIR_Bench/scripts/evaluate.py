#!/usr/bin/env python3
"""(Re-)evaluate a finished run directory against the frozen ground truth.

  python scripts/evaluate.py --run-dir results/E1/local/Qwen3.5-9B/<run_id>

Deterministic: raw responses are re-parsed with the frozen parser and scored with the frozen alias
dictionary; the output files of the run directory are rewritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, resolve_path  # noqa: E402
from surgir_bench.evaluation.evaluate import evaluate_run  # noqa: E402


def main() -> int:
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    a = ap.parse_args()
    m = evaluate_run(resolve_path(a.run_dir), resolve_path(a.benchmark_root), resolve_path(a.aliases))
    o = m["overall"]
    print(json.dumps({k: o[k] for k in ("L1_accuracy", "L2_accuracy", "L3_strict_accuracy", "hierarchical_exact_match")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
