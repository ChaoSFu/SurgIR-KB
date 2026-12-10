"""Phase 10A evaluation helpers (evaluation side only: these see GT-derived labels).

transitions   both correct / both wrong / corrected / corrupted / net, correction and corruption rates (record level and
              one representative record per unique image pair)
pairwise      GT-vs-distractor discrimination inside the R14 top 10: per record the share of other-eval-type
              candidates whose score is below the best GT candidate's score (ties 0.5), for a global and a local score;
              and the four-cell table against the R14 top-1 distractor when the R14 top-1 is wrong
evidence      the protocol section 9 evidence levels; decide_* the section 10 / 11 rules
"""
from __future__ import annotations

import numpy as np

from ..bp1 import unified as U


def transitions(ref: dict, new: dict, ids: list[str], unit_of=None, rows: dict | None = None) -> dict:
    def count(idx):
        bc = sum(ref[s]["correct"] and new[s]["correct"] for s in idx)
        bw = sum(not ref[s]["correct"] and not new[s]["correct"] for s in idx)
        co = sum(new[s]["correct"] and not ref[s]["correct"] for s in idx)
        cu = sum(ref[s]["correct"] and not new[s]["correct"] for s in idx)
        rw, rc = bw + co, bc + cu
        return {"n": len(idx), "both_correct": bc, "both_wrong": bw, "corrected": co, "corrupted": cu, "net": co - cu,
                "correction_rate": round(co / rw, 6) if rw else None, "corruption_rate": round(cu / rc, 6) if rc else None}
    out = count(ids)
    if unit_of is not None and rows is not None:
        reps = [r["sample_id"] for r in U.representatives([rows[s] for s in ids], unit_of)]
        out["unique"] = count(reps)
    return out


def conditional_correction(ref: dict, new: dict, ids: list[str], in_topk: set[str]) -> dict:
    wrong = [s for s in ids if not ref[s]["correct"] and s in in_topk]
    co = sum(new[s]["correct"] for s in wrong)
    return {"original_wrong_gt_in_top10": len(wrong), "corrected": co, "rate": round(co / len(wrong), 6) if wrong else None}


def pairwise(cands: dict[str, list[str]], scores: dict[str, np.ndarray], types: list[str], ids: list[str], gtl: dict, tax: dict,
             k: int = 10) -> dict:
    """cands: R14 ranking per sample; scores: name -> [records, types] record scores. Returns per-name per-sample
    win rates (GT in top k only) and the top-1 four-cell inputs."""
    col = {t: j for j, t in enumerate(types)}
    ev = tax["eval_type"]
    per = {n: {} for n in scores}
    top1 = {n: {} for n in scores}
    for i, s in enumerate(ids):
        head = cands[s][:k]
        g = gtl[s]["type"]
        gts = [t for t in head if ev.get(t, t) == g]
        dis = [t for t in head if ev.get(t, t) != g]
        if not gts or not dis:
            continue
        for n, S in scores.items():
            sg = max(S[i, col[t]] for t in gts)
            w = [1.0 if sg > S[i, col[t]] else (0.5 if sg == S[i, col[t]] else 0.0) for t in dis]
            per[n][s] = float(np.mean(w))
            if ev.get(head[0], head[0]) != g:
                top1[n][s] = bool(sg > S[i, col[head[0]]])
    return {"win": per, "top1_ok": top1}


def four_cell(a: dict[str, bool], b: dict[str, bool]) -> dict:
    keys = sorted(set(a) & set(b))
    return {"n": len(keys), "both_correct": sum(a[s] and b[s] for s in keys), "both_wrong": sum(not a[s] and not b[s] for s in keys),
            "global_wrong_local_correct": sum(b[s] and not a[s] for s in keys), "global_correct_local_wrong": sum(a[s] and not b[s] for s in keys)}


def evidence(c: dict, holm_p: float | None = None, primary: bool = True) -> str:
    """Protocol section 9. c: knowledge_utilization.evaluation.compare output (+ unique_gained / unique_lost)."""
    if not c:
        return "NOT_EVALUATED"
    dl, (lo, hi) = c["dL2"], c["dL2_ci_dup"]
    net_u = (c.get("unique_gained") or 0) - (c.get("unique_lost") or 0)
    if primary:
        sig = holm_p is not None and holm_p < 0.05 and (lo > 0 or hi < 0)
        if sig:
            return "statistically_supported" if dl > 0 else "clearly_negative"
    else:
        if (lo > 0 or c["dMRR_ci_dup"][0] > 0) and dl >= 0:
            return "statistically_supported"
        if hi < 0 and c["dMRR_ci_dup"][1] < 0:
            return "clearly_negative"
    if dl > 0 and c["dMRR"] > 0 and net_u > 0:
        return "consistent_positive_signal"
    if dl <= -0.03:
        return "clearly_negative"
    return "no_substantive_improvement"


def decide(level: str, d_f1: float, d_mrr: float, dl2: float) -> str:
    """RQ rule of protocol section 10 for a single comparison."""
    if level == "NOT_EVALUATED":
        return "NOT_EVALUATED"
    if level == "statistically_supported":
        return "SUPPORTED" if (d_f1 >= -0.01 and d_mrr >= -0.01) else "PARTIALLY_SUPPORTED"
    if level == "consistent_positive_signal":
        return "PARTIALLY_SUPPORTED"
    if (dl2 > 0 and d_mrr < 0) or (dl2 < 0 and d_mrr > 0):
        return "INCONCLUSIVE"
    return "NOT_SUPPORTED"
