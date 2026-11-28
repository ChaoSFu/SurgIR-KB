#!/usr/bin/env python3
"""E4 candidate pool and trigger statistics on a sample list - for fixing ad_vrag settings on the DEV split.

  python scripts/e4_candidate_stats.py --config configs/e4_mock.yaml --sample-list benchmark/splits/dev30_seed42.json
  python scripts/e4_candidate_stats.py --config ... --sample-list ... --recall        # + evaluation-side pool recall

Inference-side part (no labels): distribution of the fused cosine margin, view disagreement, same-family top-2,
the share of samples with usable pair evidence, and trigger rates for a grid of margin thresholds.
--recall (evaluation side, loads ground_truth.jsonl + the audit-only GT->KB-type mapping): Recall@K of the
candidate pool for each fusion and K, and the share of samples whose GT type is in a checked pair with evidence.
Use only on the development split; the chosen settings go into the config before any full run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.knowledge.e4_kb import load_e4_kb, pair_key  # noqa: E402
from surgir_bench.retrieval.candidates import load_query_vectors, rank_types  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402
from surgir_bench.runner import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.001, 0.002, 0.005, 0.01, 0.02])
    ap.add_argument("--recall", action="store_true", help="evaluation side: needs ground_truth.jsonl and SurgIR-KB audit rules")
    a = ap.parse_args()
    cfg = load_config(resolve_path(a.config), {})
    ac = cfg["ad_vrag"]
    bench = resolve_path(cfg["dataset"]["benchmark_root"])
    bm = read_json(bench / "benchmark_manifest.json")
    fkb = load_fineg_kb(resolve_path(ac["fineg_knowledge_root"]))
    qv, idx, _ = load_query_vectors(resolve_path(ac["query_vectors"]), fkb.manifest, bm["files"]["questions.jsonl"]["sha256"])
    e4 = load_e4_kb(resolve_path(ac["e4_knowledge_root"]))
    sl = read_json(resolve_path(a.sample_list))
    ids = sl["sample_ids"] if isinstance(sl, dict) else list(sl)
    rep_types = [r["type_id"] for r in fkb.reps]
    fam = {t: (d.get("family")) for t, d in fkb.descriptions.items()}
    top_n = int(ac.get("verify_top_n", 3))
    res = {}
    for fusion in ("mean", "rank"):
        rks = {s: rank_types(qv["topCam"][idx[s]], qv["sideView"][idx[s]], fkb.vectors, rep_types, fusion, int(ac.get("rrf_k", 60))) for s in ids}
        margins = np.array([rk["cosine_margin"] for rk in rks.values()])
        vd = [rk["view_top1"]["top"] != rk["view_top1"]["side"] for rk in rks.values()]
        sf = [fam.get(rk["fused"][0]["type_id"]) == fam.get(rk["fused"][1]["type_id"]) for rk in rks.values()]
        ev = []
        for rk in rks.values():
            top = [e["type_id"] for e in rk["fused"][:top_n]]
            ev.append(any((e4.pairs.get(pair_key(top[i], top[j])) or {}).get("attributes") for i in range(len(top)) for j in range(i + 1, len(top))))
        trig = {}
        variants = {"all_conditions": lambda v, s, m, th: v or s or m < th, "no_view_disagreement": lambda v, s, m, th: s or m < th,
                    "margin_only": lambda v, s, m, th: m < th}
        for name, rule in variants.items():
            for th in a.thresholds:
                fired = [rule(v, s, m, th) for v, s, m in zip(vd, sf, margins)]
                trig[f"{name}@{th}"] = {"trigger_rate": round(float(np.mean(fired)), 3),
                                        "verify_rate (triggered and evidence)": round(float(np.mean([f and e for f, e in zip(fired, ev)])), 3)}
        res[fusion] = {"n": len(ids), "cosine_margin_quantiles": {q: round(float(np.quantile(margins, q)), 5) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                       "view_disagreement": round(float(np.mean(vd)), 3), "same_family_top2": round(float(np.mean(sf)), 3),
                       "usable_evidence_in_top_pairs": round(float(np.mean(ev)), 3), "trigger_by_margin_threshold": trig}
        if a.recall:
            from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
            gt = {g["sample_id"]: g for g in read_jsonl(bench / "ground_truth.jsonl") if g["sample_id"] in set(ids)}
            cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(cfg.get("knowledge_base_root", "..")))
            mp = [s for s in ids if cmap.get(gt[s]["class_id"])]
            res[fusion]["recall_at_k (evaluation side)"] = {
                str(k): round(float(np.mean([cmap[gt[s]["class_id"]] in [e["type_id"] for e in rks[s]["fused"][:k]] for s in mp])), 3) if mp else None
                for k in a.k}
            res[fusion]["recall_n_mappable"] = len(mp)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
