"""Phase 11A.2 / 11B metrics (Mac side; the only place that reads the answer key). Item-level correctness:
choice methods = correct in BOTH orders (UNKNOWN = wrong); B08 = final choice correct (order-invariant by construction)."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from .rules import check_observation

REASON_GROUP = {"resolution_insufficient": "detail_insufficient_in_original", "ambiguous_appearance": "detail_insufficient_in_original",
                "viewpoint_unsuitable": "viewpoint_unsuitable", "partial_view": "viewpoint_unsuitable",
                "state_not_applicable": "state_not_applicable", "occluded": "occlusion_or_truncation",
                "region_out_of_frame": "occlusion_or_truncation", "other": "other"}


def binom_ci(k: int, n: int, alpha: float = 0.05) -> list:
    """Exact Clopper-Pearson interval (scipy)."""
    if n == 0:
        return [None, None]
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(ps: dict) -> dict:
    order = sorted(ps, key=lambda k: ps[k])
    out, prev = {}, 0.0
    m = len(order)
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * ps[k])
        prev = max(prev, adj)
        out[k] = round(prev, 6)
    return out


def macro_f1(pairs: list[tuple[str, str]]) -> float | None:
    """pairs: (gt label, predicted label); UNKNOWN counts as a wrong prediction for every class."""
    labels = sorted({g for g, _ in pairs})
    if not labels:
        return None
    f = []
    for lab in labels:
        tp = sum(1 for g, p in pairs if g == lab and p == lab)
        fp = sum(1 for g, p in pairs if g != lab and p == lab)
        fn = sum(1 for g, p in pairs if g == lab and p != lab)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return round(sum(f) / len(f), 4)


def cluster_bootstrap(correct: dict, cluster: dict, n: int, seed: int) -> list:
    """95% percentile interval of accuracy, resampling independent folders."""
    groups = defaultdict(list)
    for i, v in correct.items():
        groups[cluster[i]].append(v)
    keys = sorted(groups)
    if not keys:
        return [None, None]
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in groups[k]]
        vals.append(sum(s) / len(s))
    vals.sort()
    return [round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)]


# ---------------------------------------------------------------------------------------------------------------------------
def choice_method(rows: list[dict], key: dict, baseline: dict) -> dict:
    """rows of one choice method (both orders). key: {item: answer}; baseline: {item: F-T02 top candidate}."""
    by = defaultdict(dict)
    for r in rows:
        by[r["item"]][r["order"]] = r["choice"]
    per = {}
    for i, o in by.items():
        g = key[i]
        ab, ba = o.get("AB", "UNKNOWN"), o.get("BA", "UNKNOWN")
        fb = {k: (v if v != "UNKNOWN" else baseline[i]) for k, v in o.items()}
        per[i] = {"AB": ab, "BA": ba, "both_correct": ab == g and ba == g, "consistent": ab == ba and ab != "UNKNOWN",
                  "answered": [v != "UNKNOWN" for v in (ab, ba)], "correct_AB": ab == g, "correct_BA": ba == g,
                  "both_correct_fallback": fb.get("AB") == g and fb.get("BA") == g}
    n = len(per)
    ans = [x for p in per.values() for x in p["answered"]]
    corr_ans = [p[f"correct_{o}"] for p in per.values() for o, a in zip(("AB", "BA"), p["answered"]) if a]
    pairs = [(key[i], per[i][o]) for i in per for o in ("AB", "BA")]
    return {"n_items": n, "both_orders_correct": _rate([p["both_correct"] for p in per.values()]),
            "accuracy_AB": _rate([p["correct_AB"] for p in per.values()]), "accuracy_BA": _rate([p["correct_BA"] for p in per.values()]),
            "order_consistency": _rate([p["consistent"] for p in per.values()]), "coverage": _rate(ans),
            "unknown_rate": _rate([not a for a in ans]), "accuracy_answered": _rate(corr_ans),
            "both_orders_correct_with_fallback": _rate([p["both_correct_fallback"] for p in per.values()]),
            "macro_f1": macro_f1(pairs), "_per_item": per}


def _rate(xs: list) -> dict:
    k, n = sum(bool(x) for x in xs), len(xs)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": binom_ci(k, n)}


def kave_method(rows: list[dict], key: dict, baseline: dict) -> dict:
    per = {}
    for r in rows:
        g = key[r["item"]]
        per[r["item"]] = {"choice": r["choice"], "correct": r["choice"] == g, "source": r["decision_source"],
                          "abstain_choice": r["abstain_choice"], "acquired": r["acquired"], "n_calls": r["n_observation_calls"],
                          "latency_ms": sum((c.get("latency_ms") or 0) for c in r["calls"]),
                          "baseline_correct": baseline[r["item"]] == g, "why": r["verification"]["why"]}
    ev = [p for p in per.values() if p["source"] == "evidence"]
    n = len(per)
    return {"n_items": n, "accuracy": _rate([p["correct"] for p in per.values()]),
            "evidence_decision_rate": _rate([p["source"] == "evidence" for p in per.values()]),
            "fallback_rate": _rate([p["source"] == "fallback" for p in per.values()]),
            "evidence_decision_accuracy": _rate([p["correct"] for p in ev]),
            "abstain_accuracy_unknown_wrong": _rate([p["abstain_choice"] == key[i] for i, p in per.items()]),
            "crop_call_rate": _rate(["crop" in p["acquired"] for p in per.values()]),
            "side_call_rate": _rate(["side" in p["acquired"] for p in per.values()]),
            "observation_calls_per_item": round(sum(p["n_calls"] for p in per.values()) / max(1, n), 3),
            "latency_s_per_item": round(sum(p["latency_ms"] for p in per.values()) / 1000 / max(1, n), 2),
            "vs_baseline": {"corrected": sum(p["correct"] and not p["baseline_correct"] for p in per.values()),
                            "broken": sum(p["baseline_correct"] and not p["correct"] for p in per.values())},
            "why": dict(Counter(p["why"] for p in per.values())),
            "macro_f1": macro_f1([(key[i], p["choice"]) for i, p in per.items()]), "_per_item": per}


def observe_method(rows: list[dict], key: dict, baseline: dict, attrs: dict, human: dict | None, condition: str) -> dict:
    """AO rows. human: {item: {"states": {...}, "obs": {attribute_id: {...}}}} for the same condition (optional)."""
    cov, agree, over, reasons = defaultdict(list), defaultdict(list), defaultdict(list), Counter()
    per = {}
    for r in rows:
        i = r["item"]
        per[i] = {"mapped": r["mapped_choice"], "mapped_correct": r["mapped_choice"] == key[i],
                  "mapped_fallback_correct": r["mapped_choice_fallback"] == key[i], "attrs": {}}
        for sid, e in r["evidence"].items():
            aid = next(a for a in attrs if a.endswith("." + sid) and a.startswith(r["pair"]))
            cov[aid].append(e["definitive"])
            if not e["definitive"]:
                reasons[f"model:{REASON_GROUP.get(e['reason'], e['reason'])}"] += 1
            per[i]["attrs"][aid] = {"value": e["value"] if e["definitive"] else "unknown", "reason": e["reason"]}
            h = ((human or {}).get(i) or {}).get("obs", {}).get(aid)
            if h is not None:
                hst = (human[i].get("states") or {})
                hdef = not check_observation(attrs[aid], h, hst) and h.get("value") not in (None, "unknown")
                if hdef:
                    agree[aid].append(e["definitive"] and e["value"] == h["value"])
                    if not e["definitive"]:
                        reasons[f"model_unknown_when_human_definitive:{REASON_GROUP.get(e['reason'], e['reason'])}"] += 1
                else:
                    over[aid].append(e["definitive"])
    return {"condition": condition, "n_items": len(per),
            "attribute_coverage": {a: _rate(v) for a, v in cov.items()},
            "agreement_with_human_where_human_definitive": {a: _rate(v) for a, v in agree.items()},
            "model_definitive_where_human_unknown": {a: _rate(v) for a, v in over.items()},
            "unknown_reason_groups": dict(reasons),
            "mapped_accuracy_unknown_wrong": _rate([p["mapped_correct"] for p in per.values()]),
            "mapped_accuracy_with_fallback": _rate([p["mapped_fallback_correct"] for p in per.values()]),
            "mapped_coverage": _rate([p["mapped"] != "UNKNOWN" for p in per.values()]), "_per_item": per}


def compare(a: dict, b: dict) -> dict:
    """Paired item-level comparison of item correctness dicts {item: bool}: b = a right / b wrong count."""
    items = sorted(set(a) & set(b))
    bb = sum(a[i] and not b[i] for i in items)
    cc = sum(b[i] and not a[i] for i in items)
    return {"n": len(items), "first_only_correct": bb, "second_only_correct": cc, "net_pp": round(100 * (bb - cc) / max(1, len(items)), 1),
            "p_mcnemar_exact": round(mcnemar_exact(bb, cc), 6)}


def human_definitive(attrs: dict, rec: dict, decision_ids: list[str]) -> bool:
    st = rec.get("states") or {}
    for aid in decision_ids:
        o = (rec.get("obs") or {}).get(aid)
        if o and not check_observation(attrs[aid], o, st) and o.get("value") not in (None, "unknown"):
            return True
    return False
