"""Deterministic evidence aggregation and re-ranking of Phase 13 (CCEM); every rule is frozen in configs/phase13.yaml.

relation used   C02 / C03: the model's relation, kept only if its own observations support it (match: q = r, both definite,
                comparable; different: q != r, both definite, comparable), else unknown ("inconsistent").
                C01: computed from q and the knowledge card (match: q documented; different: q definite and the type-level
                knowledge lists only other values; variant-only knowledge never gives "different").
consistency     one query, one mode: an attribute whose definitive q values over the K candidate calls have a modal share < 0.8
                (>= 2 definitive) is unreliable for every candidate; with a modal share >= 0.8 the outlying calls are voided.
evidence        v(c, a) = +1 match, -1 different, none otherwise (unknown / not_applicable are never negative).
pairwise        d(i, j) = sum over attributes with evidence for both of w(a, i, j) * (v_i - v_j) / 2; Copeland = wins - losses.
                S01: w = 1. S02: w from the two candidates' type-level knowledge (disjoint 2, overlapping 0.5, otherwise 1).
R01             order by Copeland, ties keep the first-stage order; no evidence -> first-stage order.
R02             selective: the best-Copeland challenger replaces the first-stage top 1 only if d(c*, c1) >= margin and its
                Copeland score is higher; otherwise the first-stage order is kept (fallback reason recorded).
"""
from __future__ import annotations

from collections import Counter

from ..v2k import describe as D


def definitive(v) -> bool:
    return D.definitive(v) and v != "invalid"


def relation_used(mode: str, comp: dict, card: dict) -> tuple[str, str | None]:
    key = f"{comp['part']}.{comp['attribute']}"
    q = comp["query_observation"]
    if mode == "C01":
        doc = card["expected"].get(key) or {}
        if not definitive(q) or not doc:
            return "unknown", None
        if doc.get(q):
            return "match", None
        tl = card["expected_type_level"].get(key) or []
        if tl and q not in tl:
            return "different", None
        return "unknown", "variant_only_knowledge"
    r, m, c = comp["reference_observation"], comp["relation_model"], comp["comparability"]
    if m == "match":
        return ("match", None) if (definitive(q) and definitive(r) and q == r and c == "comparable") else ("unknown", "inconsistent")
    if m == "different":
        return ("different", None) if (definitive(q) and definitive(r) and q != r and c == "comparable") else ("unknown", "inconsistent")
    return m, None


def consistency(qvals: dict[str, dict[str, str]], min_def: int, share: float) -> dict:
    """qvals: {candidate: {attribute: q}} -> {attribute: {"status", "modal", "share", "n_def"}}."""
    keys = sorted({k for d in qvals.values() for k in d})
    out = {}
    for k in keys:
        vals = [d[k] for d in qvals.values() if definitive(d.get(k))]
        if len(vals) < min_def:
            out[k] = {"status": "insufficient", "modal": vals[0] if vals else None, "share": 1.0 if vals else None, "n_def": len(vals)}
            continue
        mv, n = Counter(vals).most_common(1)[0]
        s = n / len(vals)
        out[k] = {"status": "reliable" if s >= share else "unreliable", "modal": mv, "share": round(s, 4), "n_def": len(vals)}
    return out


def evidence(mode: str, cands: list[str], parsed: dict[str, dict], cards: dict[str, dict], cfg: dict) -> dict:
    """-> {"v": {c: {attr: +1 / -1}}, "relations": {c: {attr: (rel, flag)}}, "consistency": {...}} for one query and mode."""
    qvals = {c: {f"{x['part']}.{x['attribute']}": x["query_observation"] for x in parsed[c].get("comparisons", [])} for c in cands if parsed.get(c)}
    cons = consistency(qvals, int(cfg["consistency"]["min_definitive"]), float(cfg["consistency"]["modal_share"]))
    v, rels = {}, {}
    for c in cands:
        v[c], rels[c] = {}, {}
        for x in (parsed.get(c) or {}).get("comparisons", []):
            k = f"{x['part']}.{x['attribute']}"
            rel, flag = relation_used(mode, x, cards[c])
            st = cons.get(k, {})
            if rel in ("match", "different"):
                if st.get("status") == "unreliable":
                    rel, flag = "unknown", "query_conflict"
                elif st.get("status") == "reliable" and definitive(x["query_observation"]) and x["query_observation"] != st["modal"]:
                    rel, flag = "unknown", "query_outlier"
            rels[c][k] = (rel, flag)
            if rel == "match":
                v[c][k] = 1
            elif rel == "different":
                v[c][k] = -1
    return {"v": v, "relations": rels, "consistency": cons}


def pair_weight(scoring: str, key: str, ci: str, cj: str, cards: dict, w: dict) -> float:
    if scoring == "S01":
        return 1.0
    a, b = cards[ci]["expected_type_level"].get(key), cards[cj]["expected_type_level"].get(key)
    if a and b:
        return float(w["documented_disjoint"]) if not set(a) & set(b) else float(w["documented_overlapping"])
    return float(w["otherwise"])


def pairwise(cands: list[str], v: dict, scoring: str, cards: dict, w: dict) -> dict:
    d = {}
    for i in cands:
        for j in cands:
            if i == j:
                continue
            shared = set(v.get(i, {})) & set(v.get(j, {}))
            d[(i, j)] = sum(pair_weight(scoring, k, i, j, cards, w) * (v[i][k] - v[j][k]) / 2 for k in shared)
    return d


def copeland(cands: list[str], d: dict) -> dict:
    return {i: sum((d[(i, j)] > 0) - (d[(i, j)] < 0) for j in cands if j != i) for i in cands}


def rerank(cands: list[str], v: dict, scoring: str, cards: dict, cfg: dict) -> dict:
    """R01 and R02 orders of one query and mode, with the fallback reasons."""
    d = pairwise(cands, v, scoring, cards, cfg["s02_pair_weights"])
    cop = copeland(cands, d)
    any_ev = any(v.get(c) for c in cands)
    discriminative = any(abs(x) > 0 for x in d.values())
    pos = {c: i for i, c in enumerate(cands)}
    r01 = sorted(cands, key=lambda c: (-cop[c], pos[c])) if discriminative else list(cands)
    c1 = cands[0]
    cs = min(cands, key=lambda c: (-cop[c], pos[c]))
    margin = float(cfg["selective"]["margin"])
    if not any_ev:
        why = "no_comparable_attributes"
    elif not discriminative:
        why = "only_common_attributes"
    elif cs == c1:
        why = "top1_already_best"
    elif d[(cs, c1)] < margin or cop[cs] <= cop[c1]:
        why = "below_margin"
    else:
        why = None
    r02 = [cs] + [c for c in cands if c != cs] if why is None else list(cands)
    return {"R01": r01, "R02": r02, "fallback": why, "challenger": cs, "d_challenger_top1": round(d.get((cs, c1), 0.0), 4),
            "copeland": cop, "evidence_attributes": {c: len(v.get(c, {})) for c in cands}, "discriminative": discriminative}
