"""HOSPI phase 3 evaluation side (hospi_phase3_eval_v1): pure functions used by scripts/eval_hospi_g1_benchmark.py.

* Every method is scored with the frozen HOSPI evaluator (hospi_eval_v1 / unified_type_v1): the predicted KB type is
  read as its evaluation type, L1 = the HOSPI evaluator L1 of that type (frozen benchmark L1, else the pre-declared
  extension L1), the same rule on UFG-SIC TopCam and on HOSPI so the cross-domain comparison uses one scorer.
* Protocol B (dev-seen vocabulary): a single-branch ranking restricted to the vocabulary keeps its order (the scores
  are unchanged, so this is the ranking re-computed over the restricted space); R14 restricts both branch rankings
  first, re-ranks them, then applies the frozen RRF (k = 60) over the restricted types.
* Correction / corruption: final vs a fixed direct top-1 on the same images; Net gain = (corrected - corrupted) / N,
  identical to final accuracy - direct accuracy.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..bp1 import unified as U
from ..retrieval import views

VERSION = "hospi_phase3_eval_v1"


# ----------------------------------------------------------------------------------------------- predictions
def with_eval_l1(pred: dict, l1map: dict) -> dict:
    """Replace the L1 of a unified_type_v1 prediction by the HOSPI evaluator L1 of its evaluation type."""
    return {**pred, "pred_L1": l1map.get(pred["pred_type"]) if pred.get("pred_type") else None}


def correct(pred: dict, g: dict, level: str = "L2") -> bool:
    k, w = ("pred_type", "type") if level == "L2" else ("pred_L1", "L1")
    return pred.get(k) is not None and pred[k] == g[w]


# ----------------------------------------------------------------------------------------------- metrics
def macro_recall(gt: list[str], pred: list[str | None]) -> float | None:
    per = defaultdict(list)
    for g, p in zip(gt, pred):
        per[g].append(p == g)
    return round(float(np.mean([np.mean(v) for v in per.values()])), 6) if per else None


def per_class_recall(gt: list[str], pred: list[str | None]) -> dict[str, dict]:
    per = defaultdict(list)
    for g, p in zip(gt, pred):
        per[g].append(p == g)
    return {c: {"n": len(v), "recall": round(float(np.mean(v)), 6)} for c, v in sorted(per.items())}


def population(pred: dict, gtl: dict, ids: list[str], folder: dict | None = None) -> dict:
    """L1 / L2 accuracy and macro-F1, macro recall, per-class recall, mapping outcomes (and folder-macro on HOSPI)."""
    if not ids:
        return {"n": 0}
    gt2, p2 = [gtl[s]["type"] for s in ids], [pred[s].get("pred_type") for s in ids]
    gt1, p1 = [gtl[s]["L1"] for s in ids], [pred[s].get("pred_L1") for s in ids]
    l2, l1 = U.metrics(gt2, p2), U.metrics(gt1, p1)
    out = {"n": len(ids), "L2_acc": l2["accuracy"], "L2_macro_f1": l2["macro_f1"], "L1_acc": l1["accuracy"], "L1_macro_f1": l1["macro_f1"],
           "macro_recall": macro_recall(gt2, p2), "per_class": per_class_recall(gt2, p2),
           "per_family": per_class_recall(gt1, p1),
           "map_status": dict(sorted(_count(pred[s].get("map_status", "mapped") for s in ids).items()))}
    if folder:
        per = defaultdict(list)
        for s in ids:
            per[folder[s]].append(correct(pred[s], gtl[s]))
        out.update(folder_macro_L2_acc=round(float(np.mean([np.mean(v) for v in per.values()])), 6), n_folders=len(per))
    return out


def _count(xs) -> dict:
    c = defaultdict(int)
    for x in xs:
        c[x] += 1
    return c


def seed_summary(per_seed: dict[int, dict], keys=("L1_acc", "L2_acc", "L2_macro_f1", "L1_macro_f1", "macro_recall")) -> dict:
    """Mean and SD (ddof = 1) over the seeds of each metric; every seed reported, none selected."""
    out = {}
    for k in keys:
        v = [m[k] for m in per_seed.values() if m.get(k) is not None]
        out[k] = {"mean": round(float(np.mean(v)), 6) if v else None, "sd": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None,
                  "seeds": {str(s): m.get(k) for s, m in sorted(per_seed.items())}}
    return out


def seed_mean_correct(per_seed_pred: dict[int, dict], gtl: dict, ids: list[str], level: str = "L2") -> list[float]:
    """Per-image correctness averaged over the seeds (one value per image: seeds are never independent samples)."""
    return [float(np.mean([correct(p[s], gtl[s], level) for p in per_seed_pred.values()])) for s in ids]


# ----------------------------------------------------------------------------------------------- rankings
def restrict(ranking: list[str], vocab: set[str]) -> list[str]:
    return [t for t in ranking if t in vocab]


def r14_restricted(i2i: dict[str, list[str]], i2t: dict[str, list[str]], vocab: list[str], ids: list[str], k: int = views.RRF_K) -> dict[str, list[str]]:
    """Protocol B for R14: both branch rankings restricted to the vocabulary and re-ranked, then the frozen RRF."""
    types = sorted(vocab)
    vs = set(types)
    rows_a = [{"sample_id": s, "ranking": restrict(i2i[s], vs)} for s in ids]
    rows_b = [{"sample_id": s, "ranking": restrict(i2t[s], vs)} for s in ids]
    return {r["sample_id"]: r["ranking"] for r in views.r14_rows(rows_a, rows_b, types, k)}


def rank_of(ranking: list[str], g: dict, tax: dict, level: str = "eval_type") -> int | None:
    seq = U.as_eval_types(ranking, tax) if level == "eval_type" else ranking
    want = g["type"] if level == "eval_type" else g["kb_type"]
    return seq.index(want) + 1 if want in seq else None


def retrieval_block(rankings: dict[str, list[str]], gtl: dict, ids: list[str], tax: dict, ks=(1, 3, 5, 10, 20)) -> dict:
    """R@k / MRR at the evaluation-type and KB-type levels; k beyond the stored ranking length is not reported."""
    out = {"n": len(ids)}
    depth = min(len(rankings[s]) for s in ids) if ids else 0
    for level in ("eval_type", "kb_type"):
        ranks = [rank_of(rankings[s], gtl[s], tax, level) for s in ids]
        out[level] = {f"R@{k}": round(float(np.mean([r is not None and r <= k for r in ranks])), 6) for k in ks if k <= depth}
        out[level]["MRR" if depth >= 94 else f"MRR@{depth}"] = round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 6)
    out["stored_depth"] = depth
    return out


# ----------------------------------------------------------------------------------------------- correction / corruption
def correction(direct: list[bool], final: list[bool]) -> dict:
    n = len(direct)
    ret = sum(a and b for a, b in zip(direct, final))
    cor = sum(a and not b for a, b in zip(direct, final))
    fix = sum((not a) and b for a, b in zip(direct, final))
    unr = sum((not a) and (not b) for a, b in zip(direct, final))
    nd, nw = ret + cor, fix + unr
    out = {"n": n, "retained": ret, "corrupted": cor, "corrected": fix, "unresolved": unr,
           "direct_acc": round((ret + cor) / n, 6) if n else None, "final_acc": round((ret + fix) / n, 6) if n else None,
           "correction_rate": round(fix / nw, 6) if nw else None, "corruption_rate": round(cor / nd, 6) if nd else None,
           "net_gain": round((fix - cor) / n, 6) if n else None}
    if n:
        out["net_gain_check"] = abs((fix - cor) / n - ((ret + fix) / n - (ret + cor) / n)) < 1e-12
    return out


def candidate_split(final: list[bool], covered: list[bool]) -> dict:
    """Coverage of the candidates actually given to the model, accuracy inside / outside them (with denominators)."""
    n = len(final)
    ins = [f for f, c in zip(final, covered) if c]
    out = [f for f, c in zip(final, covered) if not c]
    return {"n": n, "coverage": round(sum(covered) / n, 6) if n else None, "n_in": len(ins), "n_out": len(out),
            "in_candidate_acc": round(sum(ins) / len(ins), 6) if ins else None, "correct_in": sum(ins),
            "out_of_candidate_acc": round(sum(out) / len(out), 6) if out else None, "correct_out": sum(out)}


def rank_bucket(r: int | None) -> str:
    return "GT rank 1" if r == 1 else ("GT rank 2-5" if r is not None and r <= 5 else "GT outside top 5")


# ----------------------------------------------------------------------------------------------- statistics
def paired(ref: list[float], other: list[float], folders: list[str], classes: list[str], n_resamples: int, seed: int) -> dict:
    """other - ref: folder and class cluster bootstrap CIs, folder-level sign-flip p (hospi_eval.compare); gained / lost
    counts only for binary inputs (seed means are fractions)."""
    from ..evaluation import hospi_eval as E
    c = E.compare([float(x) for x in ref], [float(x) for x in other], folders, classes, n_resamples, seed)
    if not all(x in (0.0, 1.0) for x in list(map(float, ref)) + list(map(float, other))):
        c.update(gained=None, lost=None)
    return c


def independent_diff(a: list[float], a_clusters: list[str], b: list[float], b_clusters: list[str], n_resamples: int = 10000,
                     seed: int = 0) -> dict:
    """mean(b) - mean(a) for two independent samples (UFG-SIC vs HOSPI): each resampled by its own clusters."""
    rng = np.random.default_rng(seed)

    def prep(x, cl):
        groups = defaultdict(list)
        for v, c in zip(x, cl):
            groups[c].append(float(v))
        keys = sorted(groups)
        return np.array([sum(groups[k]) for k in keys]), np.array([len(groups[k]) for k in keys])
    sa, na = prep(a, a_clusters)
    sb, nb = prep(b, b_clusters)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        ia = rng.integers(0, len(sa), len(sa))
        ib = rng.integers(0, len(sb), len(sb))
        diffs[i] = sb[ib].sum() / nb[ib].sum() - sa[ia].sum() / na[ia].sum()
    d = float(np.mean(b) - np.mean(a))
    return {"diff": round(d, 6), "ci": [round(float(np.percentile(diffs, 2.5)), 6), round(float(np.percentile(diffs, 97.5)), 6)],
            "n_a": len(a), "n_b": len(b), "clusters_a": len(sa), "clusters_b": len(sb), "n_resamples": n_resamples, "seed": seed}


def retention(src: float | None, tgt: float | None) -> float | None:
    return None if not src else round(tgt / src, 6)
