"""Evidence-based reranking of the frozen R14 Top-K (inference side; never reads ground truth).

Per candidate and observed attribute: +1 if the observed value is compatible with the candidate's usable KB values,
-1 if it is compatible with none of them and the candidate's knowledge may refute (documented broadly enough),
0 otherwise (attribute not observed, candidate knowledge unknown / SKU-specific / conflicting, or a narrow variant).
Missing knowledge is never penalised. evidence = sum / (number of selected attributes), the same denominator for every
candidate; final = rank_score + weight * evidence with rank_score = (K - r) / (K - 1); ties keep the R14 order.
Without an observed attribute the R14 order is returned unchanged.
With `rerank.require_split` (adr_v2) an observed attribute scores only if it splits the candidates that have usable
knowledge (at least one compatible and at least one incompatible); otherwise it is 0 for every candidate, so a trait that
all documented candidates share (ring handles, a ratchet) cannot lift documented types over undocumented ones.
"""
from __future__ import annotations

from .index import compatible


def judge(entry: dict | None, observed: str, attr: str, cp: dict) -> tuple[int, str]:
    if not entry or not entry.get("can_support"):
        return 0, "knowledge_unknown" if not entry or entry["attribute_scope"] in ("unknown",) else f"scope_{entry['attribute_scope']}"
    if any(compatible(attr, observed, v, cp) for v in entry["attribute_values"]):
        return 1, "support"
    if entry.get("can_refute"):
        return -1, "refute"
    return 0, "incompatible_but_not_refutable"


def rerank(cands: list[str], plan: dict, observations: list[dict], index: dict[str, dict], cfg: dict) -> dict:
    from .index import compat_pairs
    rc = cfg["rerank"]
    cp = compat_pairs(cfg)
    k = len(cands)
    m = max(1, len(plan["selected"]))
    obs = [o for o in observations if o.get("status") == "observed"]
    split = {}
    for o in obs:
        js = [judge(index.get(f"{t}|{o['attribute']}"), o["observed_value"], o["attribute"], cp) for t in cands]
        known = [index.get(f"{t}|{o['attribute']}") for t in cands]
        comp = any(e and e.get("can_support") and j[0] > 0 for e, j in zip(known, js))
        incomp = any(e and e.get("can_support") and j[0] <= 0 for e, j in zip(known, js))
        split[o["attribute"]] = comp and incomp
    need_split = bool(rc.get("require_split", False))
    per = []
    for r, t in enumerate(cands, 1):
        rank_score = (k - r) / (k - 1) if k > 1 else 1.0
        items, total = [], 0
        for o in obs:
            s, why = judge(index.get(f"{t}|{o['attribute']}"), o["observed_value"], o["attribute"], cp)
            if need_split and not split[o["attribute"]] and s != 0:
                s, why = 0, f"{why}_but_observation_does_not_split_candidates"
            s = {1: rc["support"], -1: rc["refute"], 0: 0}[s]
            total += s
            items.append({"attribute": o["attribute"], "score": s, "reason": why})
        ev = total / m
        per.append({"type_id": t, "r14_rank": r, "rank_score": round(rank_score, 6), "evidence": round(ev, 6),
                    "final": round(rank_score + float(rc["evidence_weight"]) * ev, 6), "items": items,
                    "n_support": sum(i["score"] > 0 for i in items), "n_refute": sum(i["score"] < 0 for i in items)})
    if not obs:
        order = list(cands)
    else:
        order = [p["type_id"] for p in sorted(per, key=lambda p: (-p["final"], p["r14_rank"]))]
    return {"ranking": order, "changed": order != list(cands), "n_observed": len(obs), "denominator": m, "candidates": per,
            **({"splitting_attributes": sorted(a for a, x in split.items() if x)} if need_split else {})}
