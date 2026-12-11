#!/usr/bin/env python3
"""Validate a built registry: schema, unique ids, no merged conditions, missing metrics never 0, oracle / running /
duplicate rules, strict TopCam rules, CSV = JSON, source hashes still equal to the manifest, HTML self-contained.

  python scripts/validate_experiment_registry.py [--out reports/experiment_registry]
Exit code 1 when any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.experiment_registry.validate import run_checks  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "experiment_registry")
    a = ap.parse_args()
    results = run_checks(a.out, REPO)
    bad = [r for r in results if not r["ok"]]
    for r in results:
        print(("PASS " if r["ok"] else "FAIL ") + r["check"] + (f"  -- {r['detail']}" if r.get("detail") else ""))
    print(f"{len(results) - len(bad)}/{len(results)} checks passed")
    sys.exit(1 if bad else 0)
