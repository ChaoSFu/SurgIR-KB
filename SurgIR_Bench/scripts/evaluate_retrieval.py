#!/usr/bin/env python3
"""Retrieval-only evaluation of FineG-RAG retrieval results (no VLM): does the retrieved KB type match the
GT class (mapped with the KB's audit-only label rules)? Evaluation side - reads ground truth.

  python scripts/evaluate_retrieval.py --retrieval retrieval/fineg_kb_v1__mean --sample-list benchmark/splits/dev30_seed42.json
  python scripts/evaluate_retrieval.py --retrieval retrieval/fineg_kb_v1__mean            # all samples

Use the dev split to compare retrieval settings; the full benchmark is reported once with fixed settings.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.normalization import load_aliases  # noqa: E402
from surgir_bench.evaluation.retrieval_diagnostics import retrieval_only_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval", required=True)
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--sample-list", help="JSON with sample_ids (default: all samples)")
    a = ap.parse_args()
    root = resolve_path(a.retrieval)
    gt, _ = load_ground_truth(resolve_path(a.benchmark_root))
    ret = {r["sample_id"]: r for r in read_jsonl(root / "retrieval.jsonl")}
    ids = read_json(resolve_path(a.sample_list))["sample_ids"] if a.sample_list else sorted(ret)
    descs = {d["type_id"]: d for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    rep = retrieval_only_report(ret, gt, resolve_path(a.kb_root), descs, load_aliases(resolve_path(a.aliases)), ids)
    rep["retrieval"] = read_json(root / "retrieval_manifest.json")["retrieval_id"]
    rep["subset"] = a.sample_list or "all"
    name = "retrieval_eval_" + (Path(a.sample_list).stem if a.sample_list else "all") + ".json"
    write_json(root / name, rep)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
