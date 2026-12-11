#!/usr/bin/env python3
"""Render reports/experiment_registry/index.html from experiment_registry.json, registry_summary.json and
source_manifest.json (no rescan). The page is self-contained: it opens from file:// without any server or CDN."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.experiment_registry import dashboard  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "experiment_registry")
    a = ap.parse_args()
    print(dashboard.write(a.out))
