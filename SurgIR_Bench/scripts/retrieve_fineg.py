#!/usr/bin/env python3
"""FineG-RAG retrieval for every benchmark question (needs torch + the KB's DINOv2 weights; runs on the Mac).

  python scripts/retrieve_fineg.py --fineg-kb knowledge/fineg_kb_v1 --out retrieval/fineg_kb_v1__mean

Reads questions.jsonl + the dataset images only (never ground truth). Query vectors are cached in the output
folder, so another --fusion reuses them without re-encoding.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, resolve_path  # noqa: E402
from surgir_bench.dataset.questions import load_questions  # noqa: E402
from surgir_bench.retrieval.visual import FUSIONS, load_fineg_kb, run_retrieval  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fusion", choices=FUSIONS, default="mean", help="dual-view similarity fusion (default mean)")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--top-n", type=int, default=20, help="images stored per sample (the prompt uses the first top_m)")
    ap.add_argument("--device", help="cpu | mps | cuda (default: KB vision.yaml)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--query-vectors-from", help="reuse query_vectors.npz of an earlier retrieval (same benchmark + encoder; no torch needed)")
    a = ap.parse_args()
    qs, bm = load_questions(resolve_path(a.benchmark_root))
    kb = load_fineg_kb(resolve_path(a.fineg_kb))
    m = run_retrieval(qs, bm, resolve_path(a.dataset_root), kb, resolve_path(a.kb_root), resolve_path(a.out),
                      fusion=a.fusion, top_n=a.top_n, device=a.device, batch=a.batch_size,
                      query_vectors_from=resolve_path(a.query_vectors_from) if a.query_vectors_from else None)
    print(json.dumps({k: m[k] for k in ("retrieval_id", "fusion", "n_samples", "content_hash")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
