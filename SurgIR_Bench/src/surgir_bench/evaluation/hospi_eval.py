"""HOSPI external validation, phase 2: evaluation side (hospi_eval_v1). Reads ground truth; never used for inference.

* L2: the top-1 KB type scored as its bp1 evaluation type (unified_type_v1 rule); GT = the frozen canonical KB type.
* L1: the HOSPI evaluator L1 of the predicted type (frozen benchmark L1, else the pre-declared extension L1).
* R@k / MRR at two levels: evaluation types (a ranking is read as its sequence of evaluation types, duplicates removed
  before counting, so R@1 = L2 accuracy) and KB types (the raw 94-type ranking).
* Units: all valid images; unique images (one per sha256, the smallest sample id); capture folders (folder-macro).
* Paired inference: capture-folder cluster bootstrap and class (canonical L2) cluster bootstrap of the difference, and a
  two-sided sign-flip permutation test on the per-folder accuracy differences (folders are the independent unit, since
  physical instruments are not identified).
"""
from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np

from ..bp1 import unified as U

VERSION = "hospi_eval_v1"
KS = (1, 3, 5, 10, 20)


def gt_label(row: dict, tax: dict, l1map: dict) -> dict:
    t = row["canonical_type_id"]
    if t not in tax["eval_type"]:
        raise SystemExit(f"{row['sample_id']}: GT {t} is not a KB retrieval type")
    e = tax["eval_type"][t]
    if l1map.get(e) != row["canonical_l1"]:
        raise SystemExit(f"{row['sample_id']}: GT L1 {row['canonical_l1']} differs from the evaluator L1 {l1map.get(e)} of {t}")
    return {"type": e, "kb_type": t, "L1": row["canonical_l1"]}


def prediction(ranking: list[str], tax: dict, l1map: dict) -> dict:
    t = ranking[0] if ranking else None
    e = tax["eval_type"].get(t)
    return {"type_id": t, "pred_type": e, "pred_L1": l1map.get(e) if e else None}


def rank_of(ranking: list[str], g: dict, tax: dict, level: str) -> int | None:
    seq = U.as_eval_types(ranking, tax) if level == "eval_type" else ranking
    want = g["type"] if level == "eval_type" else g["kb_type"]
    return seq.index(want) + 1 if want in seq else None


def unique_ids(rows: list[dict]) -> list[str]:
    by = {}
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        by.setdefault(r["image_sha256"], r["sample_id"])
    return sorted(by.values())


def population(ids: list[str], rk: dict, gtl: dict, tax: dict, l1map: dict, folder: dict) -> dict:
    """All metrics of one method on one set of sample ids."""
    if not ids:
        return {"n": 0}
    pred = {s: prediction(rk[s], tax, l1map) for s in ids}
    l2 = U.metrics([gtl[s]["type"] for s in ids], [pred[s]["pred_type"] for s in ids])
    l1 = U.metrics([gtl[s]["L1"] for s in ids], [pred[s]["pred_L1"] for s in ids])
    out = {"n": len(ids), "L2_acc": l2["accuracy"], "L2_macro_f1": l2["macro_f1"], "L1_acc": l1["accuracy"], "L1_macro_f1": l1["macro_f1"],
           "n_L2": l2["n_labels"], "n_L1": l1["n_labels"]}
    for level in ("eval_type", "kb_type"):
        ranks = [rank_of(rk[s], gtl[s], tax, level) for s in ids]
        out[level] = {**{f"R@{k}": round(float(np.mean([r is not None and r <= k for r in ranks])), 6) for k in KS},
                      "MRR": round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 6)}
    corr = defaultdict(list)
    for s in ids:
        corr[folder[s]].append(pred[s]["pred_type"] == gtl[s]["type"])
    out["folder_macro_L2_acc"] = round(float(np.mean([np.mean(v) for v in corr.values()])), 6)
    out["n_folders"] = len(corr)
    return out


def sign_flip(diffs: list[float], n_perm: int = 100000, seed: int = 0, exact_max: int = 20) -> dict:
    """Two-sided paired sign-flip test of mean(diffs) = 0 (exact for <= exact_max units, else Monte Carlo)."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n == 0:
        return {"p": 1.0, "n_units": 0, "method": "none"}
    obs = abs(d.mean())
    if n <= exact_max:
        stats = np.array([abs((d * np.array(s)).mean()) for s in product((1.0, -1.0), repeat=n)])
        return {"p": float(np.mean(stats >= obs - 1e-12)), "n_units": n, "method": "exact", "mean_diff": float(d.mean())}
    rng = np.random.default_rng(seed)
    hits = 0
    for s in range(0, n_perm, 10000):
        k = min(10000, n_perm - s)
        signs = rng.choice((1.0, -1.0), size=(k, n))
        hits += int((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum())
    return {"p": (hits + 1) / (n_perm + 1), "n_units": n, "method": f"monte_carlo_{n_perm}", "seed": seed, "mean_diff": float(d.mean())}


def compare(ref: list[bool], other: list[bool], folders: list[str], classes: list[str], n_resamples: int, seed: int) -> dict:
    """other - ref: folder and class cluster bootstrap, folder-level sign-flip test."""
    from .paired import paired_bootstrap
    fb = paired_bootstrap(ref, other, folders, n_resamples=n_resamples, seed=seed)
    cb = paired_bootstrap(ref, other, classes, n_resamples=n_resamples, seed=seed)
    per = defaultdict(list)
    for a, b, f in zip(ref, other, folders):
        per[f].append(float(b) - float(a))
    sf = sign_flip([float(np.mean(v)) for _, v in sorted(per.items())], seed=seed)
    return {"diff": fb["diff"], "ci_folder": [fb["ci_low"], fb["ci_high"]], "ci_class": [cb["ci_low"], cb["ci_high"]],
            "n_images": fb["n_samples"], "n_folders": fb["n_clusters"], "n_classes": cb["n_clusters"],
            "folder_macro_diff": sf.get("mean_diff"), "p_sign_flip": sf["p"], "sign_flip": sf["method"],
            "gained": int(sum(bool(b) and not bool(a) for a, b in zip(ref, other))), "lost": int(sum(bool(a) and not bool(b) for a, b in zip(ref, other)))}
