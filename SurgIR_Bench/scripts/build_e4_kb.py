#!/usr/bin/env python3
"""Build the E4 (AD-VRAG) evidence package from SurgIR-KB: usable pairwise discriminative attributes, attribute
value vocabularies and verified part reference images (+ their frozen DINOv2 vectors).

  python scripts/build_e4_kb.py --kb-root .. --out knowledge/e4_kb_v1

Reads SurgIR-KB knowledge only (discriminative cards, facts, observability rules, part images, image-text links);
never benchmark images or labels. Output is git-ignored (manufacturer images / text: local research use only) and is
copied to the server with rsync, like knowledge/fineg_kb_v1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.knowledge.e4_kb import build_e4_kb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB repository root")
    ap.add_argument("--out", default="knowledge/e4_kb_v1")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = resolve_path(a.out)
    if (out / "e4_kb_manifest.json").exists() and not a.overwrite:
        print(f"{rel_to_bench(out)} already exists (frozen); use --overwrite to rebuild", file=sys.stderr)
        return 1
    m = build_e4_kb(resolve_path(a.kb_root), out)
    print(json.dumps({k: m[k] for k in ("e4_kb_id", "counts", "encoder", "content_hash")}, indent=1))
    print(f"written: {rel_to_bench(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
