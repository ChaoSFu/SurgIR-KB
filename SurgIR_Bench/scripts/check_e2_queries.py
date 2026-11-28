#!/usr/bin/env python3
"""Rebuild the text queries of a finished E2 run from its recorded descriptions with another query builder / mode,
without calling the model, and count where the query would differ.

  python scripts/check_e2_queries.py --run-dir results/E2/local/Qwen3.5-9B/<run_id>
  python scripts/check_e2_queries.py --run-dir <run> --mode description --builder strict_v2 --show 5

Reads only predictions.jsonl (descriptions and queries); no ground truth, no retrieval, no model call. Use it to judge
whether a run made with legacy_v1 stands for strict_v2: samples whose query is unchanged would retrieve the same entries.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, read_jsonl, rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.methods.text_rag import QUERY_BUILDERS, QUERY_MODES, build_query, parse_description  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mode", choices=QUERY_MODES, help="query mode to rebuild with (default: the run's own)")
    ap.add_argument("--builder", choices=QUERY_BUILDERS, default="strict_v2")
    ap.add_argument("--show", type=int, default=3, help="print up to N changed queries")
    a = ap.parse_args()
    d = resolve_path(a.run_dir)
    meta = read_json(d / "experiment_metadata.json")
    if meta.get("method") != "text_rag":
        raise SystemExit(f"{rel_to_bench(d)} is not an E2 (text_rag) run")
    mp = meta.get("method_params") or {}
    run_mode, run_builder = mp.get("query_mode", "description+candidates"), mp.get("query_builder", "legacy_v1")
    mode = a.mode or run_mode
    recs = [r for r in read_jsonl(d / "predictions.jsonl", tolerant=True) if r.get("description")]
    last = {r["sample_id"]: r for r in recs}
    same, changed, src, reasons = 0, [], Counter(), Counter()
    for sid, r in last.items():
        desc = r["description"]
        parsed, clean = parse_description(desc.get("raw_response"))
        qi = build_query(parsed, clean, mode, a.builder)
        src[qi["source"]] += 1
        if not qi["query"].strip():
            reasons[qi["empty_reason"]] += 1
        old = (r.get("retrieval") or {}).get("query") or ""
        if qi["query"] == old:
            same += 1
        else:
            changed.append((sid, old, qi["query"]))
    n = len(last)
    print(f"run {rel_to_bench(d)}: {n} samples with a description; recorded with mode {run_mode}, builder {run_builder}")
    print(f"rebuilt with mode {mode}, builder {a.builder}: unchanged {same}/{n}, changed {len(changed)}/{n}")
    print(f"query sources: {dict(src)}; empty queries: {dict(reasons) or 0}")
    for sid, old, new in changed[:a.show]:
        print(f"- {sid}\n    recorded: {old[:300]!r}\n    rebuilt:  {new[:300]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
