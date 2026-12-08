"""Benchmark phase 1, amendment 2: evaluation-side diagnostics of B16 RAR (Adapted), B17 G2D (Adapted) and SurgIR (B11).

Everything here reads the frozen predictions and the GT labels on the evaluation side only (gtl from bp1/unified.py:
evaluation type, KB type, L1). Types are compared as evaluation types (merged types count as one), as in unified_type_v1.
* RAR: CLIP-kNN R@1/3/5/10/20 and MRR (type ranking by first-retrieved reference), direct top-1, candidate coverage
  (GT among the 5 candidates), final L2, in-candidate accuracy, corrections (top-1 wrong -> final right), corruptions
  (top-1 right -> final wrong), parse outcomes, non-permutation rate, VLM calls.
* G2D: CLIP direct accuracy, adaptive-K recall, K statistics (also the official top-10 K), route shares and per-route
  accuracy, corrections / corruptions on Route B, projection stages (exact / fuzzy / trie), invalid raw outputs, VLM calls
  per record, cost, and the high-confidence (Route A) CLIP errors.
* SurgIR: R14 top-1, R14 top-5 coverage, final L2, corrections / corruptions and VLM calls from the TV2A records.
"""
from __future__ import annotations

import statistics
from collections import Counter

import numpy as np

from . import unified as U


def _et(t, tax):
    return tax["eval_type"].get(t, t) if t else None


def _rate(xs) -> float | None:
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def _change(direct: list[bool], final: list[bool], ids: list[str], unit: dict | None = None) -> dict:
    """Corrections (direct wrong -> final right) and corruptions (direct right -> final wrong), records and unique pairs."""
    out = {"corrections": sum(1 for d, f in zip(direct, final) if f and not d), "corruptions": sum(1 for d, f in zip(direct, final) if d and not f)}
    if unit is not None:
        seen, c, k = set(), 0, 0
        for s, d, f in zip(ids, direct, final):
            if unit[s] in seen:
                continue
            seen.add(unit[s])
            c += f and not d
            k += d and not f
        out.update(corrections_unique_pairs=c, corruptions_unique_pairs=k)
    return out


def _latency(rows: list[dict], key=lambda r: (r.get("vlm") or {})) -> dict:
    calls = [key(r) for r in rows if key(r) and key(r).get("vlm_call")]
    lat = [c["latency_ms"] for c in calls if c.get("latency_ms")]
    return {"vlm_latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None, "n_timed_calls": len(lat)}


def rar(rows: dict, pred: dict, gtl: dict, test: list[str], reps: list[str], tax: dict, unit: dict, meta: dict, ks=(1, 3, 5, 10, 20)) -> dict:
    rk = {s: rows[s]["retrieval"]["type_ranking"] for s in test}
    seen = [s for s in test if gtl[s]["kb_type"] in set(tax["dev_seen_types"])]
    knn = {name: U.retrieval_metrics(rk, gtl, ids, tax, ks) for name, ids in (("all", test), ("unique_pairs", reps), ("seen_types", seen))}
    direct = [_et(rows[s]["retrieval"]["top1"], tax) == gtl[s]["type"] for s in test]
    final = [pred[s]["pred_type"] == gtl[s]["type"] for s in test]
    cover = [gtl[s]["type"] in {_et(t, tax) for t in rows[s]["retrieval"]["candidates"]} for s in test]
    parses = [rows[s].get("parse") or {} for s in test]
    ok = [p for p in parses if p.get("status") == "ok"]
    off5 = [rows[s]["retrieval"]["official_instance_top5"] for s in test]
    return {
        "knn": knn, "direct_top1_L2": _rate(direct), "candidate_coverage": _rate(cover), "final_L2": _rate(final),
        "in_candidate_accuracy": _rate(f for f, c in zip(final, cover) if c), "n_gt_in_candidates": sum(cover),
        **_change(direct, final, test, unit),
        "pred_source": dict(Counter(rows[s]["pred_source"] for s in test)),
        "parse": {"ok": len(ok), "format_error": sum(p.get("status") == "format_error" for p in parses),
                  "format_error_reasons": dict(Counter((p.get("reason") or "").split(":")[0] for p in parses if p.get("status") == "format_error")),
                  "complete_permutation": sum(bool(p.get("complete_permutation")) for p in ok),
                  "with_duplicates": sum(p.get("duplicates", 0) > 0 for p in ok), "incomplete": sum(p.get("n_items", 0) < 5 for p in ok),
                  "first_outside_candidates": sum(p["type_ids"][0] not in rows[s]["retrieval"]["candidates"] for s, p in zip(test, parses)
                                                  if p.get("status") == "ok"),
                  "any_outside_candidates": sum(p.get("outside_candidates", 0) > 0 for p in ok),
                  "non_permutation_rate": _rate(not (p.get("status") == "ok" and p.get("complete_permutation")) for p in parses)},
        "inference_errors": sum(rows[s]["pred_source"] == "inference_error" for s in test),
        "official_instance_top5": {"records_with_duplicate_types": sum(len(set(x)) < len(x) for x in off5),
                                   "mean_distinct_types": round(float(np.mean([len(set(x)) for x in off5])), 3)},
        "vlm_calls": sum(rows[s]["vlm_calls"] for s in test), "records_answered_by_vlm": len(test),
        "cache_hits": sum(bool((rows[s].get("vlm") or {}).get("cache", {}).get("hit")) for s in test),
        "retrieval_ms_mean": round(float(np.mean([rows[s]["retrieval"]["retrieval_ms"] for s in test])), 3),
        "clip_query_encode_ms_per_pair": ((meta.get("clip") or {}).get("timing") or {}).get("query_encode_ms_per_pair"),
        **_latency([rows[s] for s in test])}


def g2d(rows: dict, pred: dict, gtl: dict, test: list[str], reps: list[str], tax: dict, unit: dict, meta: dict, ks=(1, 3, 5, 10, 20)) -> dict:
    clip_top1 = [_et(rows[s]["clip"]["top1"], tax) == gtl[s]["type"] for s in test]
    final = [pred[s]["pred_type"] == gtl[s]["type"] for s in test]
    cover = [gtl[s]["type"] in {_et(t, tax) for t, _ in rows[s]["clip"]["candidates"]} for s in test]
    route = [rows[s]["route"] for s in test]
    ka = [rows[s]["clip"]["K"] for s in test]
    kc = [rows[s]["clip"]["K_official_code_top10"] for s in test]
    rk = {s: rows[s]["clip"]["ranking"] for s in test}
    b = [i for i, r in enumerate(route) if r == "B_verifier"]
    a = [i for i, r in enumerate(route) if r == "A_clip"]
    ver = [rows[test[i]].get("verifier") or {} for i in b]
    proj = [v.get("projection") or {} for v in ver]
    vlm = [(v.get("vlm") or {}) for v in ver]
    trie_lat = [((p.get("trie") or {}).get("latency_ms")) for p in proj if p.get("stage") in ("trie", "trie_error")
                and not ((p.get("trie") or {}).get("cache") or {}).get("hit")]
    a_wrong = [i for i in a if not clip_top1[i]]
    a_units = {unit[test[i]] for i in a}
    return {
        "clip_direct_L2": _rate(clip_top1), "clip_ranking": U.retrieval_metrics(rk, gtl, test, tax, ks),
        "candidate_recall_at_K": _rate(cover), "candidate_recall_at_K_route_B": _rate(cover[i] for i in b), "final_L2": _rate(final),
        "K": {"mean": round(float(np.mean(ka)), 3), "median": statistics.median(ka), "distribution": dict(sorted(Counter(ka).items())),
              "official_code_top10_distribution": dict(sorted(Counter(kc).items())), "records_where_official_code_K_differs": sum(x != y for x, y in zip(ka, kc))},
        "entropy": {"mean": round(float(np.mean([rows[s]["clip"]["entropy"] for s in test])), 4),
                    "max_prob_mean": round(float(np.mean([rows[s]["clip"]["top1_prob"] for s in test])), 4)},
        "routes": {"A_clip": len(a), "B_verifier": len(b), "share_A": len(a) / len(test), "share_B": len(b) / len(test),
                   "accuracy_A": _rate(final[i] for i in a), "accuracy_B": _rate(final[i] for i in b),
                   "clip_accuracy_B": _rate(clip_top1[i] for i in b)},
        **_change([clip_top1[i] for i in b], [final[i] for i in b], [test[i] for i in b], unit),
        "projection": {"exact": sum(p.get("stage") == "exact" for p in proj), "fuzzy": sum(p.get("stage") == "fuzzy" for p in proj),
                       "trie": sum(p.get("stage") == "trie" for p in proj), "trie_error": sum(p.get("stage") == "trie_error" for p in proj),
                       "fuzzy_rules": dict(Counter(p.get("fuzzy_rule") for p in proj if p.get("stage") == "fuzzy")),
                       "raw_not_a_candidate": sum(not p.get("raw_in_candidates") for p in proj if p),
                       "inference_errors": sum(v.get("status") != "success" for v in vlm)},
        "high_confidence_clip_errors": {"records": len(a_wrong), "of_route_A": len(a), "rate": len(a_wrong) / len(a) if a else None,
                                        "unique_pairs": len({unit[test[i]] for i in a_wrong}), "route_A_unique_pairs": len(a_units),
                                        "note": "theta_high stays 0.70 (strict protocol); reported, not used to change it"},
        "vlm_calls": sum(rows[s]["vlm_calls"] for s in test), "vlm_calls_per_record": dict(sorted(Counter(rows[s]["vlm_calls"] for s in test).items())),
        "records_needing_vlm": len(b), "clip_ms_mean": round(float(np.mean([rows[s]["clip"]["clip_ms"] for s in test])), 3),
        "clip_query_encode_ms_per_pair": ((meta.get("clip") or {}).get("timing") or {}).get("query_encode_ms_per_pair"),
        "trie_latency_ms_mean": round(float(np.mean([x for x in trie_lat if x])), 1) if any(trie_lat) else None,
        "vlm_seconds_total": round(sum((v.get("latency_ms") or 0) for v in vlm if v.get("vlm_call")) / 1000 + sum(x or 0 for x in trie_lat) / 1000, 1),
        **_latency([rows[test[i]] for i in b], key=lambda r: (r.get("verifier") or {}).get("vlm"))}


def surgir(rows: dict, pred: dict, gtl: dict, test: list[str], tax: dict, unit: dict) -> dict:
    cands = {s: ((rows[s].get("candidates") or {}).get("types") or []) for s in test}
    direct = [bool(cands[s]) and _et(cands[s][0], tax) == gtl[s]["type"] for s in test]
    final = [pred[s]["pred_type"] == gtl[s]["type"] for s in test]
    cover = [gtl[s]["type"] in {_et(t, tax) for t in cands[s]} for s in test]
    calls = [r for r in (rows[s] for s in test) if not (r.get("inference_cache") or {}).get("hit")]
    lat = [r["latency_ms"] for r in calls if r.get("latency_ms")]
    return {"direct_top1_L2": _rate(direct), "candidate_coverage": _rate(cover), "final_L2": _rate(final), **_change(direct, final, test, unit),
            "vlm_calls": len(calls), "vlm_latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
            "note": "direct top-1 / coverage: R14's top 1 / top 5 as shown to the VLM (TV2A records)"}
