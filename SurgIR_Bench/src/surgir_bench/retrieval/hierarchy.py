"""Family-level priors over the frozen R14 top 20 (Next Generation phase 3A). Ranking side: no ground truth.

Every variant reorders only the first TOP_K types of a frozen ranking; ranks TOP_K+1.. are left as they are, so the
top-20 set and R@20 never change and no candidate is removed.

* aux_ranking: the top-K types ordered by their family's position in a family order, ties (same family) kept in their
  original order. The family order is the H1 prior (each family placed by its best-ranked type in the top K) or the
  H2 prior (families sorted by an image-to-family-text score).
* rrf_rerank: equal-weight reciprocal-rank fusion (k = RRF_K) of the original top-K ranks and the auxiliary ranks;
  ties broken by the original rank.
* family_texts: one fixed sentence per family from the frozen SurgIR-KB taxonomy family name (the same family phrase
  and template wording as the R13 type texts); nothing is written by hand per family.
* oracle_family_first: EVALUATION ONLY - the GT family's types first. Never used for inference.
"""
from __future__ import annotations

import re

HIER_VERSION = "hierarchy_v1"
TOP_K = 20
RRF_K = 60
FAMILY_TEMPLATE = "a photo of a surgical instrument from the {family} family."


def family_phrase(name: str | None) -> str:
    """Same rule as the R13 type texts (type_text._family): drop parenthesised qualifiers."""
    return re.sub(r"\s*\(.*?\)", "", name or "").strip() or "surgical instrument"


def family_texts(families: dict[str, str]) -> dict[str, str]:
    """{family_id: taxonomy family name} -> {family_id: text}."""
    return {f: FAMILY_TEMPLATE.format(family=family_phrase(n)) for f, n in sorted(families.items())}


def h1_family_order(top: list[str], family_of: dict[str, str]) -> list[str]:
    """Families by the rank of their best-ranked type in `top`."""
    order = []
    for t in top:
        f = family_of[t]
        if f not in order:
            order.append(f)
    return order


def score_family_order(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda f: (-scores[f], f))


def aux_ranking(top: list[str], family_of: dict[str, str], family_order: list[str]) -> list[str]:
    pos = {f: i for i, f in enumerate(family_order)}
    orig = {t: i for i, t in enumerate(top)}
    return sorted(top, key=lambda t: (pos.get(family_of[t], len(pos)), orig[t]))


def rrf_rerank(ranking: list[str], aux: list[str], k: int = TOP_K, rrf_k: int = RRF_K) -> list[str]:
    top = ranking[:k]
    if sorted(aux) != sorted(top):
        raise ValueError("the auxiliary ranking must hold exactly the top-k types")
    r0 = {t: i + 1 for i, t in enumerate(top)}
    r1 = {t: i + 1 for i, t in enumerate(aux)}
    fused = sorted(top, key=lambda t: (-(1.0 / (rrf_k + r0[t]) + 1.0 / (rrf_k + r1[t])), r0[t]))
    return fused + ranking[k:]


def aux_ranking_slots(top: list[str], family_of: dict[str, str], family_order: list[str], covered: set[str]) -> list[str]:
    """Like aux_ranking, but types of families without a prior (not in `covered`) keep their own slots: only the
    covered types are reordered, among the slots they occupy (missing evidence is never negative evidence)."""
    slots = [i for i, t in enumerate(top) if family_of[t] in covered]
    pos = {f: i for i, f in enumerate(family_order)}
    orig = {t: i for i, t in enumerate(top)}
    movers = sorted((top[i] for i in slots), key=lambda t: (pos.get(family_of[t], len(pos)), orig[t]))
    out = list(top)
    for i, t in zip(slots, movers):
        out[i] = t
    return out


def fuse_family_orders(order_a: list[str], order_b: list[str], rrf_k: int = RRF_K) -> list[str]:
    """Equal-weight RRF of two family rankings over the families of `order_a`; a family absent from `order_b` takes its
    `order_a` rank there (neutral: no penalty, no bonus). Ties by the `order_a` rank."""
    ra = {f: i + 1 for i, f in enumerate(order_a)}
    rb = {f: i + 1 for i, f in enumerate(order_b)}
    score = {f: 1.0 / (rrf_k + ra[f]) + 1.0 / (rrf_k + rb.get(f, ra[f])) for f in order_a}
    return sorted(order_a, key=lambda f: (-score[f], ra[f]))


def family_prototypes(vectors_by_type: dict[str, list], family_of: dict[str, str]) -> tuple[dict, dict]:
    """Type prototype = normalised mean of the type's normalised image vectors; family prototype = normalised mean of
    its type prototypes, every type weighted equally (never by its image count)."""
    import numpy as np

    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        return x / max(float(np.linalg.norm(x)), 1e-12)

    types = {t: unit(np.mean([unit(v) for v in vs], axis=0)) for t, vs in sorted(vectors_by_type.items()) if vs}
    fam: dict[str, list] = {}
    for t, p in types.items():
        fam.setdefault(family_of[t], []).append(p)
    return types, {f: unit(np.mean(ps, axis=0)) for f, ps in sorted(fam.items())}


def oracle_family_first(ranking: list[str], family_of: dict[str, str], gt_family: str, k: int = TOP_K) -> list[str]:
    """EVALUATION ONLY: the top-k types of the GT family first (original order), then the rest; ranks k+1.. unchanged."""
    top = ranking[:k]
    return [t for t in top if family_of[t] == gt_family] + [t for t in top if family_of[t] != gt_family] + ranking[k:]
