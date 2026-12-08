#!/usr/bin/env python3
"""Benchmark phase 1: write the frozen type taxonomy (src/surgir_bench/bp1/taxonomy.py) to benchmark/ (local, not in Git).

  python scripts/bp1_freeze_taxonomy.py [--check <sha256>]

Deterministic from the split manifest, candidate_kb_v1, the SurgIR-KB taxonomy and the frozen answer aliases; reads no
sample ground truth and no model output. With --check the written file must have the given sha256 (the value frozen in
configs/benchmark_phase1/protocol.yaml), so the server copy is verified to be identical to the Mac copy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.common import resolve_path  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-manifest", default="benchmark/splits/splits_v2_seed42_manifest.json")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--kb-taxonomy", default="../configs/taxonomy.yaml")
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--out", default=T.DEFAULT_PATH)
    ap.add_argument("--check", help="expected sha256 of the content (created_at excluded)")
    a = ap.parse_args()
    tax = T.build(resolve_path(a.split_manifest), resolve_path(a.candidate_kb), resolve_path(a.kb_taxonomy), resolve_path(a.aliases))
    tax["created_at"] = None                     # deterministic file: the same inputs give the same sha256 on every machine
    sha = T.save(tax, resolve_path(a.out))
    print(json.dumps({"out": a.out, "sha256": sha, **tax["counts"]}, indent=1))
    if a.check and sha != a.check:
        raise SystemExit(f"taxonomy sha256 {sha} != frozen {a.check}: the inputs differ from the frozen ones")
    return 0


if __name__ == "__main__":
    sys.exit(main())
