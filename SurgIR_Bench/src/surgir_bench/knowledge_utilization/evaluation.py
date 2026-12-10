"""Phase 8 evaluation helpers (evaluation side: the only Phase 8 code that sees GT labels).

Metrics on evaluation types (unified_type_v1): L2 accuracy (= R@1), L2 macro-F1, macro recall, MRR, R@1/3/5/10/20, L1
accuracy / macro-F1 (the taxonomy L1 of the top-1 type), unique-image-pair accuracy. Comparisons: duplicate-group and
class cluster bootstrap of top-1 correctness and of reciprocal ranks, exact McNemar on unique pairs, gained / lost.
Decision rules: protocol section 9 (fixed before any computation).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..bp1 import unified as U
from ..evaluation.paired import cluster_key, paired_bootstrap

KS = (1, 3, 5, 10, 20)


def restrict(ranking: list[str], allowed: set[str] | None) -> list[str]:
    return ranking if allowed is None else [t for t in ranking if t in allowed]


def per_sample(rankings: dict[str, list[str]], ids: list[str], gtl: dict, tax: dict, allowed: set[str] | None = None) -> dict:
    """Per sample: top-1 eval type, L1, correctness, rank of the GT eval type, reciprocal rank."""
    out = {}
    for s in ids:
        rk = restrict(rankings[s], allowed)
        seq = U.as_eval_types(rk, tax)
        want = gtl[s]["type"]
        r = seq.index(want) + 1 if want in seq else None
        p = U.classifier_prediction(rk[0] if rk else None, tax)
        out[s] = {"pred": p["pred_type"], "pred_L1": p["pred_L1"], "correct": p["pred_type"] == want, "l1_correct": p["pred_L1"] == gtl[s]["L1"],
                  "rank": r, "rr": 1.0 / r if r else 0.0, "top5": seq[:5]}
    return out


def summarize(ps: dict, ids: list[str], gtl: dict, gt_rows: dict, unit) -> dict:
    gt2 = [gtl[s]["type"] for s in ids]
    m2 = U.metrics(gt2, [ps[s]["pred"] for s in ids])
    m1 = U.metrics([gtl[s]["L1"] for s in ids], [ps[s]["pred_L1"] for s in ids])
    rec = [v["recall"] for c, v in m2["per_class"].items() if v["support"]]
    reps = U.representatives([gt_rows[s] for s in ids], unit)
    out = {"n": len(ids), "L2_acc": m2["accuracy"], "L2_macro_f1": m2["macro_f1"], "macro_recall": round(float(np.mean(rec)), 6),
           "L1_acc": m1["accuracy"], "L1_macro_f1": m1["macro_f1"], "MRR": round(float(np.mean([ps[s]["rr"] for s in ids])), 6),
           "unique_pairs": len(reps), "unique_pair_L2_acc": round(float(np.mean([ps[r["sample_id"]]["correct"] for r in reps])), 6) if reps else None}
    for k in KS:
        out[f"R@{k}"] = round(float(np.mean([ps[s]["rank"] is not None and ps[s]["rank"] <= k for s in ids])), 6)
    return out


def compare(ref: dict, new: dict, ids: list[str], gt_rows: dict, n_resamples: int = 10000) -> dict:
    """new - ref on L2 correctness and on reciprocal rank (bootstrap over duplicate groups and GT classes)."""
    if not ids:
        return {}
    a = [float(ref[s]["correct"]) for s in ids]
    b = [float(new[s]["correct"]) for s in ids]
    dup = [cluster_key(gt_rows[s], "duplicate_group") for s in ids]
    cls = [cluster_key(gt_rows[s], "class") for s in ids]
    c = U.compare(a, b, dup, cls, dup, n_resamples=n_resamples)
    ra, rb = [ref[s]["rr"] for s in ids], [new[s]["rr"] for s in ids]
    md = paired_bootstrap(ra, rb, dup, n_resamples=n_resamples)
    mc = paired_bootstrap(ra, rb, cls, n_resamples=n_resamples)
    gained = sorted(s for s in ids if new[s]["correct"] and not ref[s]["correct"])
    lost = sorted(s for s in ids if ref[s]["correct"] and not new[s]["correct"])
    return {"n": len(ids), "dL2": round(c["diff"], 6), "dL2_ci_dup": [round(x, 6) for x in c["ci_dup"]], "dL2_ci_class": [round(x, 6) for x in c["ci_class"]],
            "dMRR": round(md["diff"], 6), "dMRR_ci_dup": [round(md["ci_low"], 6), round(md["ci_high"], 6)],
            "dMRR_ci_class": [round(mc["ci_low"], 6), round(mc["ci_high"], 6)],
            "gained": len(gained), "lost": len(lost), "unique_gained": c.get("unique_gained"), "unique_lost": c.get("unique_lost"),
            "p_mcnemar": c.get("p_mcnemar"), "gained_ids": gained, "lost_ids": lost}


def decide(main: dict, d_f1: float | None, subset: dict | None) -> str:
    """Protocol section 9 decision rule on one comparison (main = all samples; subset = affected samples or None)."""
    if not main:
        return "NOT_EVALUATED"
    dm, lo, hi, dl = main["dMRR"], main["dMRR_ci_dup"][0], main["dMRR_ci_dup"][1], main["dL2"]
    l_lo, l_hi = main["dL2_ci_dup"]
    f1_ok = d_f1 is None or d_f1 >= -0.01

    def strict(c):
        return bool(c) and c["dMRR"] > 0 and c["dMRR_ci_dup"][0] > 0 and c["dL2"] >= 0

    if dm > 0:
        if lo > 0 and dl >= 0 and f1_ok and (subset is None or subset.get("dMRR", 1) > 0):
            return "SUPPORTED"
        if dl >= 0:
            return "PARTIALLY_SUPPORTED"
        return "INCONCLUSIVE" if (lo <= 0 <= hi and l_lo <= 0 <= l_hi) else "NOT_SUPPORTED"
    if dl > 0 and lo <= 0 <= hi and l_lo <= 0 <= l_hi:
        return "INCONCLUSIVE"
    if strict(subset):
        return "PARTIALLY_SUPPORTED"
    return "NOT_SUPPORTED"


def oracle(methods: dict[str, dict], names: list[str], ids: list[str], gtl: dict) -> dict:
    """Oracle of several methods: correct if any is; recoverable errors of the first; R@k ceilings of the union."""
    base = methods[names[0]]
    corr = {s: any(methods[n][s]["correct"] for n in names) for s in ids}
    out = {"methods": names, "oracle_L2_acc": round(float(np.mean([corr[s] for s in ids])), 6),
           "baseline_L2_acc": round(float(np.mean([base[s]["correct"] for s in ids])), 6)}
    wrong = [s for s in ids if not base[s]["correct"]]
    out["recoverable_error_rate"] = round(sum(corr[s] for s in wrong) / len(wrong), 6) if wrong else None
    if len(names) == 2:
        a, b = (methods[n] for n in names)
        out["table"] = {"both_correct": sum(a[s]["correct"] and b[s]["correct"] for s in ids), "only_baseline": sum(a[s]["correct"] and not b[s]["correct"] for s in ids),
                        "only_alternative": sum(b[s]["correct"] and not a[s]["correct"] for s in ids),
                        "both_wrong": sum(not a[s]["correct"] and not b[s]["correct"] for s in ids)}
    for k in (5, 10, 20):
        out[f"R@{k}_ceiling"] = round(float(np.mean([any(methods[n][s]["rank"] is not None and methods[n][s]["rank"] <= k for n in names) for s in ids])), 6)
    fam = defaultdict(list)
    for s in ids:
        fam[gtl[s]["L1"]].append(s)
    out["per_family"] = {f: {"n": len(v), **{n: round(float(np.mean([methods[n][s]["correct"] for s in v])), 4) for n in names},
                             "oracle": round(float(np.mean([corr[s] for s in v])), 4)} for f, v in sorted(fam.items())}
    return out
