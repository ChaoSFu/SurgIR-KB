#!/usr/bin/env python3
"""Build the FineG-RAG knowledge database from SurgIR-KB (representative images + multi-perspective descriptions).

  python scripts/build_fineg_kb.py --kb-root .. --out knowledge/fineg_kb_v1

Reads SurgIR-KB data only (type cards, discriminative cards, DINOv2 vision index). Output is git-ignored
(manufacturer images / text: local research use only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.knowledge.fineg_kb import build_fineg_kb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB repository root")
    ap.add_argument("--out", default="knowledge/fineg_kb_v1")
    ap.add_argument("--k", type=int, default=5, help="clusters (representative images) per type; FineG-RAG default 5")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modalities", nargs="*", choices=["photo", "illustration"], help="restrict image modalities (default: both)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-catalogue-examples", action="store_true",
                    help="omit 'Example catalogue names' (they carry SKU sizes) from the descriptions - category-level text as in the paper")
    a = ap.parse_args()
    out = resolve_path(a.out)
    if (out / "fineg_kb_manifest.json").exists() and not a.overwrite:
        print(f"{rel_to_bench(out)} already exists (frozen); use --overwrite to rebuild", file=sys.stderr)
        return 1
    m = build_fineg_kb(resolve_path(a.kb_root), out, k=a.k, seed=a.seed, modalities=a.modalities,
                       catalogue_examples=not a.no_catalogue_examples)
    print(json.dumps({k: m[k] for k in ("fineg_kb_id", "counts", "encoder", "content_hash")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
