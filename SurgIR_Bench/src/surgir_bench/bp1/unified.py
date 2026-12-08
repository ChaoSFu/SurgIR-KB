"""Benchmark phase 1: unified L1 / L2 type evaluation (unified_type_v1, evaluation side only).

Every method is scored on the same evaluation-type ids (bp1_taxonomy_v1: the KB types, with types the frozen name
normaliser cannot tell apart scored as one):
* classifiers (supervised, CLIP, SigLIP2) output a type id, scored as its evaluation type;
* generative answers are re-parsed with the frozen parser and their L2 text is normalised with the frozen L2
  normaliser (normalization.l2_canonical, frozen answer aliases, the model's own family head) and looked up in the
  frozen name index. No ground truth is read for the mapping, nothing is added per model, nothing is fuzzy-matched.
  Outcomes: mapped, unknown (L2 Unknown / missing), unmapped (no type), ambiguous (several types), invalid (no parse).
  Everything that is not mapped counts as wrong.
* L1 (hierarchical, the main protocol for every method): the taxonomy L1 of the predicted type; a prediction without a
  type id has no L1 and counts as wrong. The model's own L1 answer (normalised with the frozen L1 rules) is reported
  separately as the raw independent L1.
* Macro-F1: over the labels with test support (types, or L1 families); predictions of other labels (other types,
  Unknown, Unmapped) count as misses of the true label and are not a class of their own.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..evaluation.normalization import is_unknown, l1_family, l2_canonical
from ..evaluation.paired import mcnemar_exact, paired_bootstrap
from ..methods.parsing import parse_response
from .taxonomy import AMBIGUOUS

VERSION = "unified_type_v1"
NO_TYPE = "__none__"


def generative_prediction(rec: dict | None, tax: dict, al) -> dict:
    out = {"map_status": "invalid", "pred_type": None, "pred_L1": None, "raw_L1": None, "l2_text": None, "l2_form": None}
    if not rec or rec.get("raw_response") is None or rec.get("status") not in ("success", "parse_error"):
        return out
    parsed = parse_response(rec["raw_response"])
    if parsed["status"] not in ("ok", "partial"):
        return out
    p = parsed["prediction"] or {}
    fam = l1_family(p.get("L1"), al)
    out.update(raw_L1=fam, l2_text=p.get("L2"))
    if p.get("L2") is None or is_unknown(p.get("L2")):
        out["map_status"] = "unknown"
        return out
    form = l2_canonical(p.get("L2"), al, fam)
    out["l2_form"] = form
    t = tax["name_index"].get(form) if form else None
    if t is None:
        out["map_status"] = "unmapped"
    elif t == AMBIGUOUS:
        out["map_status"] = "ambiguous"
    else:
        out.update(map_status="mapped", pred_type=t, pred_L1=tax["type_l1"].get(t))
    return out


def classifier_prediction(type_id: str | None, tax: dict) -> dict:
    if type_id not in tax["eval_type"]:
        return {"map_status": "invalid", "pred_type": None, "pred_L1": None, "raw_L1": None, "type_id": type_id}
    e = tax["eval_type"][type_id]
    return {"map_status": "mapped", "pred_type": e, "pred_L1": tax["type_l1"][e], "raw_L1": None, "type_id": type_id}


def gt_labels(row: dict, tax: dict) -> dict:
    c = tax["classes"].get(row["class_id"])
    if c is None:
        raise SystemExit(f"{row['sample_id']}: class {row['class_id']} has no type in the frozen taxonomy")
    if tax["type_l1"].get(c["type_id"]) != row["L1"]:
        raise SystemExit(f"{row['sample_id']}: GT L1 {row['L1']} differs from the taxonomy L1 of {c['type_id']}")
    return {"type": tax["eval_type"][c["type_id"]], "kb_type": c["type_id"], "L1": row["L1"]}


def metrics(gt: list[str], pred: list[str | None], labels: list[str] | None = None) -> dict:
    """Accuracy, macro-F1 over the labels with support, per-class precision / recall / F1."""
    if len(gt) != len(pred) or not gt:
        raise ValueError("metrics needs equally long, non-empty lists")
    labels = sorted(set(gt)) if labels is None else list(labels)
    tp, npred, sup = Counter(), Counter(), Counter(gt)
    for g, p in zip(gt, pred):
        npred[p] += 1
        if g == p:
            tp[g] += 1
    per = {}
    for c in labels:
        prec = tp[c] / npred[c] if npred[c] else 0.0
        rec = tp[c] / sup[c] if sup[c] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6), "support": sup[c], "predicted": npred[c]}
    supported = [c for c in labels if sup[c]]
    return {"n": len(gt), "accuracy": round(sum(g == p for g, p in zip(gt, pred)) / len(gt), 6),
            "macro_f1": round(float(np.mean([per[c]["f1"] for c in supported])), 6) if supported else None,
            "n_labels": len(supported), "per_class": per,
            "predicted_outside_labels": sum(n for p, n in npred.items() if p not in set(labels))}


def confusion(gt: list[str], pred: list[str | None], labels: list[str]) -> dict:
    """Rows: GT label; columns: the labels plus one column for every other prediction (other type, no type)."""
    col = {c: i for i, c in enumerate(labels)}
    m = np.zeros((len(labels), len(labels) + 1), dtype=int)
    for g, p in zip(gt, pred):
        m[col[g], col.get(p, len(labels))] += 1
    return {"labels": labels, "columns": labels + ["other / none"], "matrix": m.tolist()}


def representatives(rows: list[dict], unit) -> list[dict]:
    """One record per unique image pair (the smallest sample id of the unit)."""
    by = {}
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        by.setdefault(unit(r), r)
    return list(by.values())


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = run
    return out


def compare(ref: list[float], other: list[float], clusters: list[str], class_clusters: list[str], units: list[str],
            n_resamples: int = 10000, seed: int = 0) -> dict:
    """other - ref on per-record correctness (fractions allowed: seed means): duplicate-group and class cluster
    bootstrap, and the exact McNemar test on one record per unique pair (binary inputs only)."""
    dup = paired_bootstrap(ref, other, clusters, n_resamples=n_resamples, seed=seed)
    cls = paired_bootstrap(ref, other, class_clusters, n_resamples=n_resamples, seed=seed)
    out = {"diff": dup["diff"], "ci_dup": [dup["ci_low"], dup["ci_high"]], "ci_class": [cls["ci_low"], cls["ci_high"]],
           "n_records": dup["n_samples"], "n_units": dup["n_clusters"]}
    if all(x in (0, 1, 0.0, 1.0, True, False) for x in list(ref) + list(other)):
        seen, gain, loss = set(), 0, 0
        for a, b, u in zip(ref, other, units):
            if u in seen:
                continue
            seen.add(u)
            gain += bool(b) and not bool(a)
            loss += bool(a) and not bool(b)
        out.update(unique_gained=gain, unique_lost=loss, p_mcnemar=mcnemar_exact(loss, gain))
    return out


def group_rate(values: list[float], keys: list[str]) -> dict[str, dict]:
    acc = defaultdict(list)
    for v, k in zip(values, keys):
        acc[k].append(float(v))
    return {k: {"n": len(v), "rate": round(float(np.mean(v)), 6)} for k, v in sorted(acc.items())}


def as_eval_types(ranking: list[str], tax: dict) -> list[str]:
    """A type ranking read over evaluation types: merged types take the position of their best member."""
    seen, out = set(), []
    for t in ranking:
        e = tax["eval_type"].get(t, t)
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


def retrieval_metrics(rankings: dict[str, list[str]], gtl: dict, ids: list[str], tax: dict, ks=(1, 3, 5, 10, 20)) -> dict:
    """R@k and MRR of the GT at the evaluation-type level (a ranking is read as its sequence of evaluation types, so R@1
    equals the top-1 type accuracy) and at the KB-type level (the historical definition)."""
    out = {"n": len(ids)}
    for level in ("eval_type", "kb_type"):
        ranks = []
        for s in ids:
            want = gtl[s]["type"] if level == "eval_type" else gtl[s]["kb_type"]
            seq = as_eval_types(rankings[s], tax) if level == "eval_type" else rankings[s]
            ranks.append(seq.index(want) + 1 if want in seq else None)
        out[level] = {**{f"R@{k}": round(float(np.mean([r is not None and r <= k for r in ranks])), 6) for k in ks},
                      "MRR": round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 6)} if ids else {}
    return out


def retrieval_outcome_split(rankings: dict[str, list[str]], vlm: list[float], ret: list[float], gtl: dict, ids: list[str], tax: dict,
                            k: int = 5) -> dict:
    """Records grouped by the frozen ranking (top 1 correct / GT in the top k only / GT outside the top k): the direct
    top-1 accuracy and the accuracy with the VLM in each group (descriptive)."""
    groups = {"top-1 correct": [], f"GT in top {k}, top 1 wrong": [], f"GT outside top {k}": []}
    for i, s in enumerate(ids):
        seq = as_eval_types(rankings[s], tax)
        g = gtl[s]["type"]
        key = "top-1 correct" if seq[0] == g else (f"GT in top {k}, top 1 wrong" if g in seq[:k] else f"GT outside top {k}")
        groups[key].append(i)
    return {name: {"n": len(ix), "retrieval_correct": float(np.mean([ret[i] for i in ix])) if ix else None,
                   "vlm_correct": float(np.mean([vlm[i] for i in ix])) if ix else None} for name, ix in groups.items()}
