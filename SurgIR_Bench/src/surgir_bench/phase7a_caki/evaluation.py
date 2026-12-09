"""Phase 7A evaluation side: the only module that reads the dev ground truth (benchmark/dev_v2_ground_truth.jsonl).

Scoring uses the unified L1 / L2 evaluation of Benchmark phase 1 (bp1_taxonomy_v1): a ranking's top-1 KB type is mapped to
its evaluation type (L2) and taxonomy L1; R@K / MRR are read over evaluation types (and KB types, the historical level).
Clusters: the duplicate group (byte-identical image pairs; one unit per unique pair) and, as a sensitivity, the class.
AUROC / AUPRC with duplicate-group cluster bootstrap (resampling unit weights). Nothing here feeds back into inference
except the one-bit go / no-go decision of the protocol's gate.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..bp1 import taxonomy as bp1tax
from ..bp1 import unified as U
from ..evaluation.dev_gt import load_dev_gt
from . import evidence as ev


class GT:
    def __init__(self, cfg: dict, ids: list[str], resolve):
        rows, self.manifest = load_dev_gt(resolve(cfg["data"]["dev_ground_truth"]), ids)
        if self.manifest["sha256"] != cfg["data"]["dev_ground_truth_sha256"]:
            raise SystemExit("dev ground truth differs from the frozen one")
        self.tax = bp1tax.load(resolve(cfg["data"]["taxonomy"]), cfg["data"]["taxonomy_sha256"])
        self.ids = ids
        self.rows = rows
        self.lab = {s: U.gt_labels(rows[s], self.tax) for s in ids}
        self.unit = [bp1tax.unit_of(rows[s]) for s in ids]
        self.cls = [rows[s]["class_id"] for s in ids]
        self.L1 = [self.lab[s]["L1"] for s in ids]
        self.L2 = [self.lab[s]["type"] for s in ids]

    def eval_type(self, kb_type: str) -> str:
        return self.tax["eval_type"].get(kb_type, kb_type)

    def predict(self, ranking: list[str]) -> dict:
        return U.classifier_prediction(ranking[0] if ranking else None, self.tax)

    def correct(self, rankings: dict[str, list[str]]) -> list[int]:
        return [int(self.predict(rankings[s])["pred_type"] == self.lab[s]["type"]) for s in self.ids]

    def metrics(self, rankings: dict[str, list[str]]) -> dict:
        pred = [self.predict(rankings[s]) for s in self.ids]
        l2 = U.metrics(self.L2, [p["pred_type"] for p in pred])
        l1 = U.metrics(self.L1, [p["pred_L1"] for p in pred])
        ret = U.retrieval_metrics(rankings, self.lab, self.ids, self.tax)
        reps = {u: i for i, u in reversed(list(enumerate(self.unit)))}
        uidx = sorted(reps.values())
        c = [int(p["pred_type"] == g) for p, g in zip(pred, self.L2)]
        fam = defaultdict(list)
        for x, g in zip(c, self.L1):
            fam[g].append(x)
        return {"n": len(self.ids), "L1_acc": l1["accuracy"], "L1_macro_f1": l1["macro_f1"], "L2_acc": l2["accuracy"], "L2_macro_f1": l2["macro_f1"],
                "unique_pairs": len(uidx), "L2_acc_unique": round(float(np.mean([c[i] for i in uidx])), 6),
                "retrieval": ret, "per_family_L2_acc": {k: {"n": len(v), "acc": round(float(np.mean(v)), 6)} for k, v in sorted(fam.items())},
                "correct": c}


# ---------------------------------------------------------------------------------------------------- statistics
def unit_weights(units: list[str], n: int, seed: int) -> np.ndarray:
    """[n, n_records] bootstrap multiplicities: whole units (duplicate groups) resampled with replacement."""
    idx = {}
    uid = np.array([idx.setdefault(u, len(idx)) for u in units])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(idx), size=(n, len(idx)))
    W = np.stack([np.bincount(d, minlength=len(idx)) for d in draws])
    return W[:, uid].astype(float)


def _kmat(s: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    K = (s[pos][:, None] > s[neg][None, :]).astype(float) + 0.5 * (s[pos][:, None] == s[neg][None, :])
    return K, pos, neg


def auroc(s, y, w=None) -> float:
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    w = np.ones(len(s)) if w is None else np.asarray(w, float)[ok]
    K, pos, neg = _kmat(s, y)
    den = w[pos].sum() * w[neg].sum()
    return float(w[pos] @ K @ w[neg] / den) if den > 0 else float("nan")


def boot_auroc(s, y, W: np.ndarray) -> np.ndarray:
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s)
    K, pos, neg = _kmat(s[ok], y[ok])
    Wp, Wn = W[:, ok][:, pos], W[:, ok][:, neg]
    num = np.einsum("bi,ij,bj->b", Wp, K, Wn)
    den = Wp.sum(1) * Wn.sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def auprc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, int)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0:
        return float("nan")
    ap, tp, fp, prev = 0.0, 0, 0, 0.0
    for v in np.unique(s)[::-1]:
        m = s == v
        tp += int(y[m].sum())
        fp += int((1 - y[m]).sum())
        rec = tp / y.sum()
        ap += (rec - prev) * tp / (tp + fp)
        prev = rec
    return float(ap)


def ci(x: np.ndarray) -> list[float]:
    x = x[np.isfinite(x)]
    return [round(float(np.quantile(x, 0.025)), 6), round(float(np.quantile(x, 0.975)), 6)] if x.size else [None, None]


def boot_mean(v: np.ndarray, W: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    den = W.sum(1)
    return np.where(den > 0, (W * v[None, :]).sum(1) / np.where(den > 0, den, 1), np.nan)


def bins(s, y, edges) -> list[dict]:
    s, y = np.asarray(s, float), np.asarray(y, int)
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = np.isfinite(s) & (s >= lo) & ((s < hi) if i < len(edges) - 2 else (s <= hi))
        out.append({"bin": [lo, hi], "n": int(m.sum()), "accuracy": round(float(y[m].mean()), 6) if m.any() else None})
    return out


def transitions(ref: list[int], other: list[int]) -> dict:
    t = Counter((a, b) for a, b in zip(ref, other))
    return {"correct_to_correct": t[(1, 1)], "correct_to_incorrect": t[(1, 0)], "incorrect_to_correct": t[(0, 1)],
            "incorrect_to_incorrect": t[(0, 0)], "net_correction": t[(0, 1)] - t[(1, 0)]}


# ---------------------------------------------------------------------------------------------------- top-1 signals
SIGNALS = ("max_sim", "margin", "confidence", "rotation", "source_agreement", "random_removal", "intervention_R", "coverage_aware")


def top1_diagnostics(gt: GT, sig: list[dict], extra: dict[str, dict[str, list[float]]], boot: dict, edges: list[float]) -> dict:
    """AUROC / AUPRC / availability / bins of every top-1 signal for I2I and I2T; extra: modality -> name -> values."""
    W = unit_weights(gt.unit, boot["n_resamples"], boot["seed"])
    out = {}
    for m in ("i2i", "i2t"):
        y = np.array([int(gt.eval_type(r[m]["top1"]) == gt.lab[s]["type"]) for r, s in zip(sig, gt.ids)])
        res = {"n": len(y), "top1_accuracy": round(float(y.mean()), 6), "signals": {}}
        vals = {k: np.array([np.nan if r[m].get(k) is None else r[m][k] for r in sig], float) for k in SIGNALS}
        vals.update({k: np.array(v, float) for k, v in (extra.get(m) or {}).items()})
        boots = {}
        for k, s in vals.items():
            if not np.isfinite(s).any():
                res["signals"][k] = {"available": 0}
                continue
            b = boot_auroc(s, y, W)
            boots[k] = b
            ok = np.isfinite(s)
            res["signals"][k] = {"available": int(ok.sum()), "availability": round(float(ok.mean()), 6), "auroc": round(auroc(s, y), 6),
                                 "auroc_ci": ci(b), "auprc": round(auprc(s, y), 6), "base_rate_available": round(float(y[ok].mean()), 6),
                                 "mean_correct": round(float(np.nanmean(s[y == 1])), 6) if (ok & (y == 1)).any() else None,
                                 "mean_incorrect": round(float(np.nanmean(s[y == 0])), 6) if (ok & (y == 0)).any() else None,
                                 "bins": bins(s, y, edges) if k in ("coverage_aware", "intervention_R", "source_agreement", "random_removal", "rotation") else None}
        res["_boots"] = boots
        res["_y"] = y
        out[m] = res
    return out


def auroc_diff(diag_m: dict, a: str, b: str) -> dict:
    ba, bb = diag_m["_boots"][a], diag_m["_boots"][b]
    return {"a": a, "b": b, "diff": round(diag_m["signals"][a]["auroc"] - diag_m["signals"][b]["auroc"], 6), "ci": ci(ba - bb)}


# ---------------------------------------------------------------------------------------------------- pairs and routing
def pairwise_correctness(gt: GT, E: dict, row_of: dict, r14: dict[str, list[str]], types: list[str], k: int, rel: dict, boot: dict) -> dict:
    """GT-containing candidate pairs (GT, c') inside the R14 top k (c' not the GT evaluation type)."""
    tix = {t: j for j, t in enumerate(types)}
    W = unit_weights(gt.unit, boot["n_resamples"], boot["seed"])
    out = {}
    recs = []
    for qi, s in enumerate(gt.ids):
        g = gt.lab[s]["kb_type"]
        top = r14[s][:k]
        if g not in top:
            continue
        for c in top:
            if c == g or gt.eval_type(c) == gt.lab[s]["type"]:
                continue
            a, b = tix[g], tix[c]
            i = row_of[(qi, min(a, b), max(a, b))]
            recs.append((qi, i, a < b))
    for mi, m in enumerate(("i2i", "i2t")):
        R = rel[m]
        d0 = np.array([E["d0"][i, mi] * (1 if gt_first else -1) for _, i, gt_first in recs])
        tie = np.abs(d0) < 1e-4
        y = (d0 > 0).astype(int)
        keep = ~tie
        reff = np.array([R["R_eff"][i] for _, i, _ in recs])
        Rv = np.array([R["R"][i] for _, i, _ in recs])
        qidx = np.array([q for q, _, _ in recs])
        Wp = W[:, qidx][:, keep]
        b = boot_auroc(reff[keep], y[keep], Wp)
        avail = np.isfinite(Rv) & keep
        wrong, right = avail & (y == 0), avail & (y == 1)
        out[m] = {"pairs": int(len(recs)), "records": int(len(set(qidx.tolist()))), "baseline_ties": int(tie.sum()),
                  "direction_correct": round(float(y[keep].mean()), 6) if keep.any() else None,
                  "auroc_R_eff": round(auroc(reff[keep], y[keep]), 6), "auroc_R_eff_ci": ci(b),
                  "auroc_R_available": round(auroc(np.where(avail, Rv, np.nan)[keep], y[keep]), 6),
                  "R_available_share": round(float(avail[keep].mean()), 6),
                  "stable_but_wrong_share": round(float((Rv[wrong] == 1).mean()), 6) if wrong.any() else None,
                  "stable_but_wrong_n": int((Rv[wrong] == 1).sum()), "wrong_with_R": int(wrong.sum()),
                  "unstable_but_correct_share": round(float((Rv[right] < 0.5).mean()), 6) if right.any() else None,
                  "unstable_but_correct_n": int((Rv[right] < 0.5).sum()), "correct_with_R": int(right.sum())}
    d1 = np.array([E["d0"][i, 0] * (1 if f else -1) for _, i, f in recs])
    d2 = np.array([E["d0"][i, 1] * (1 if f else -1) for _, i, f in recs])
    conflict = (np.sign(d1) != np.sign(d2)) & (np.abs(d1) >= 1e-4) & (np.abs(d2) >= 1e-4)
    r1 = np.array([rel["i2i"]["R_eff"][i] for _, i, _ in recs])
    r2 = np.full(len(recs), 0.5)                       # main CAKI is one-sided: I2T stays neutral
    route_i2i = r1 > r2
    routed = conflict & (r1 != r2)
    ok = np.where(route_i2i, d1 > 0, d2 > 0)
    out["pair_modality_conflicts"] = {"n": int(conflict.sum()), "routed": int(routed.sum()),
                                      "routing_accuracy": round(float(ok[routed].mean()), 6) if routed.any() else None,
                                      "i2i_right_share": round(float((d1[conflict] > 0).mean()), 6) if conflict.any() else None}
    return out


def conflict_routing(gt: GT, E: dict, row_of: dict, base: dict, types: list[str], rel_i2i: dict, rel_i2t: dict | None,
                     margins_pct: dict, boot: dict) -> dict:
    """Records whose I2I top-1 A and I2T top-1 B are different evaluation types with GT in {A, B} (section 8.4)."""
    tix = {t: j for j, t in enumerate(types)}
    W = unit_weights(gt.unit, boot["n_resamples"], boot["seed"])
    recs = []
    for qi, s in enumerate(gt.ids):
        A, B = base["i2i"][s][0], base["i2t"][s][0]
        if gt.eval_type(A) == gt.eval_type(B):
            continue
        g = gt.lab[s]["type"]
        if g not in (gt.eval_type(A), gt.eval_type(B)):
            continue
        a, b = tix[A], tix[B]
        i = row_of[(qi, min(a, b), max(a, b))]
        r1 = float(rel_i2i["R_eff"][i])
        r2 = float(rel_i2t["R_eff"][i]) if rel_i2t is not None else 0.5
        r14_pick = A if base["r14"][s].index(A) < base["r14"][s].index(B) else B
        mpick = A if margins_pct["i2i"][qi] >= margins_pct["i2t"][qi] else B
        pick = A if r1 > r2 else (B if r1 < r2 else None)
        recs.append({"qi": qi, "sample_id": s, "gt_is_A": gt.eval_type(A) == g, "pick_correct": None if pick is None else gt.eval_type(pick) == g,
                     "r14_correct": gt.eval_type(r14_pick) == g, "margin_correct": gt.eval_type(mpick) == g,
                     "available": bool(rel_i2i["available"][i]), "r_eff_i2i": r1, "r_eff_i2t": r2})
    if not recs:
        return {"eligible": 0}
    qidx = np.array([r["qi"] for r in recs])
    routed = np.array([r["pick_correct"] is not None for r in recs])
    pc = np.array([bool(r["pick_correct"]) for r in recs])
    r14c = np.array([r["r14_correct"] for r in recs])
    mc = np.array([r["margin_correct"] for r in recs])
    av = np.array([r["available"] for r in recs])
    Wr = W[:, qidx]

    def acc(mask, v):
        return (round(float(v[mask].mean()), 6) if mask.any() else None), ci(boot_mean(v[mask].astype(float), Wr[:, mask])) if mask.any() else [None, None]

    ra, rci = acc(routed, pc)
    overall = np.where(routed, pc, r14c)
    return {"eligible": len(recs), "eligible_unique": len({gt.unit[q] for q in qidx}), "routed": int(routed.sum()),
            "fallback_rate": round(float(1 - routed.mean()), 6), "routing_accuracy": ra, "routing_accuracy_ci": rci,
            "r14_accuracy_on_routed": acc(routed, r14c)[0], "margin_accuracy_on_routed": acc(routed, mc)[0],
            "overall_with_fallback": acc(np.ones(len(recs), bool), overall)[0], "r14_accuracy_all": acc(np.ones(len(recs), bool), r14c)[0],
            "margin_accuracy_all": acc(np.ones(len(recs), bool), mc)[0], "gt_is_i2i_share": round(float(np.mean([r["gt_is_A"] for r in recs])), 6),
            "matched_coverage": {"n": int((routed & av).sum()), "routing_accuracy": acc(routed & av, pc)[0], "r14_accuracy": acc(routed & av, r14c)[0],
                                 "margin_accuracy": acc(routed & av, mc)[0]},
            "records": recs}


def gate(diag: dict, routing: dict, sig: list[dict], gcfg: dict) -> dict:
    cov = float(np.mean([r["i2i"]["intervention_R_available_pairs"] > 0 for r in sig]))
    d = diag["i2i"]
    ordinary = max(("max_sim", "margin", "confidence"), key=lambda k: d["signals"][k]["auroc"])
    v_ord = auroc_diff(d, "coverage_aware", ordinary)
    v_rnd = auroc_diff(d, "coverage_aware", "random_removal")
    a = cov >= float(gcfg["coverage_min_share"])
    b = (v_ord["ci"][0] or -1) > 0 and (v_rnd["ci"][0] or -1) > 0
    ra = routing.get("routing_accuracy")
    c = ra is not None and (routing["routing_accuracy_ci"][0] or 0) > 0.5 and ra > (routing.get("r14_accuracy_on_routed") or 1)
    return {"decision": "GO" if a and (b or c) else "NO-GO",
            "a_coverage": {"share": round(cov, 6), "threshold": gcfg["coverage_min_share"], "pass": bool(a)},
            "b_signal": {"best_ordinary": ordinary, "vs_ordinary": v_ord, "vs_random": v_rnd, "pass": bool(b)},
            "c_routing": {"routing_accuracy": ra, "ci": routing.get("routing_accuracy_ci"), "r14_on_routed": routing.get("r14_accuracy_on_routed"),
                          "pass": bool(c)}}


def compare_primary(gt: GT, ref: list[int], other: list[int], boot: dict) -> dict:
    return U.compare([float(x) for x in ref], [float(x) for x in other], gt.unit, gt.cls, gt.unit, boot["n_resamples"], boot["seed"])


def state_summary(E: dict, rows: list[int]) -> dict:
    c = E["counts"][rows]
    return {f: {s: int(c[:, ev.FAM[f], k].sum()) for k, s in enumerate(ev.STATES)} for f in ev.FAM}
