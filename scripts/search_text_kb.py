#!/usr/bin/env python3
"""Search the released Text Knowledge Base.

  python scripts/search_text_kb.py --query "Ring handles, long slender shanks and short curved blades" --top-k 5
  python scripts/search_text_kb.py --query "curved 7 inch" --card-type instrument_variant --type type.metzenbaum_scissors

Filters must come from model predictions / retrieval results at inference time, never from evaluation ground truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_kb.text_kb import pipeline as pl  # noqa: E402
from surgir_kb.text_kb.retrieval import TextRetriever  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--config", default=str(pl.DEFAULT_CONFIG))
    ap.add_argument("--card-type", nargs="+", choices=["family", "instrument_type", "instrument_variant", "product"])
    ap.add_argument("--family")
    ap.add_argument("--type", dest="type_id")
    ap.add_argument("--variant")
    ap.add_argument("--manufacturer")
    ap.add_argument("--backend", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--dedup", choices=["instrument_type", "variant", "none"])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cfg = pl.load_config(Path(a.config))
    P = pl.Paths(cfg)
    if not (P.root / "retrieval_corpus.jsonl").exists():
        print("no released text knowledge base - run scripts/build_text_kb.py (stages prepare..index) first", file=sys.stderr)
        return 1
    if a.backend:
        cfg.setdefault("retrieval", {})["backend"] = a.backend
    if a.dedup:
        cfg.setdefault("retrieval", {})["deduplicate_by"] = a.dedup
    r = TextRetriever.from_release(P.root, P.index, cfg)
    filters = {k: v for k, v in {"card_type": a.card_type, "family_id": a.family, "instrument_type_id": a.type_id, "variant_id": a.variant,
                                 "manufacturer": a.manufacturer}.items() if v}
    hits = r.search(a.query, a.top_k, filters)
    if a.json:
        print(json.dumps(hits, indent=1, ensure_ascii=False))
        return 0
    for i, h in enumerate(hits, 1):
        print(f"{i}. [{h['score']:.3f}] {h['card_type']} {h['card_id']}\n   {h['text'][:400]}\n   products: {len(h['product_ids'])}, "
              f"sources: {[s.get('url') or (str(s.get('pdf_filename')) + ' p.' + str(s.get('page'))) for s in h['source_refs'][:2]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
