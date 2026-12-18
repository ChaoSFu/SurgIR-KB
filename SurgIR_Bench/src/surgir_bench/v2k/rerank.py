"""Second-stage re-ranking inside the frozen top K (Phase 12 V2K). Positions after K never move, so R@K cannot change.

R01  semantic order (score descending; ties and missing scores keep the first-stage order)
R02  RRF inside the top K: 1 / (k + first-stage rank) + 1 / (k + semantic rank)   (k = 60, the project's frozen RRF rule)
R03  selective: R02 with the S03-based semantic order only if the best S03 candidate has evidence >= tau and leads the
     second by >= margin (both frozen in the config); otherwise the first-stage order is kept
A method without a semantic signal for a record keeps the first-stage order.
"""
from __future__ import annotations


def semantic_order(cands: list[str], scores: list[float | None], tie: list[float] | None = None) -> list[str]:
    pos = {c: i for i, c in enumerate(cands)}
    key = lambda i: (-(scores[i] if scores[i] is not None else float("-inf")), -((tie or [0] * len(cands))[i] or 0.0), i)  # noqa: E731
    return [cands[i] for i in sorted(range(len(cands)), key=key)] if any(s is not None for s in scores) else list(cands)


def rrf(first: list[str], sem: list[str], k: int = 60) -> list[str]:
    fp = {c: i + 1 for i, c in enumerate(first)}
    sp = {c: i + 1 for i, c in enumerate(sem)}
    return sorted(first, key=lambda c: (-(1.0 / (k + fp[c]) + 1.0 / (k + sp[c])), fp[c]))


def selective(first: list[str], s03_scores: list[float], sem: list[str], tau: float, margin: float, k: int = 60) -> tuple[list[str], dict]:
    srt = sorted(s03_scores, reverse=True)
    best, second = (srt[0] if srt else 0.0), (srt[1] if len(srt) > 1 else 0.0)
    ok = best >= tau and best - second >= margin
    return (rrf(first, sem, k) if ok else list(first)), {"applied": ok, "best": round(best, 4), "second": round(second, 4)}


def full(order_k: list[str], full_ranking: list[str], k: int) -> list[str]:
    """Re-ranked top k + the untouched tail of the first-stage ranking."""
    head = set(order_k)
    return list(order_k) + [t for t in full_ranking if t not in head][: max(0, len(full_ranking) - k)]
