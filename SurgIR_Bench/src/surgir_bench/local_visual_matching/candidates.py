"""Candidate-controlled re-ranking and the fixed global-local fusion (no GT, no tuning).

rerank_topk  the first k types of a frozen ranking are re-ordered by the local score (ties: the original order); the
             types after position k keep their original order, so R@k of the candidate set cannot change.
rrf_topk     inside the first k: S(c) = 1 / (60 + rank_global(c)) + 1 / (60 + rank_local(c)), rank_global the
             position in the frozen ranking (1..k), rank_local the rank of c by local score among the same k
             candidates (ties: original order); sorted by S, ties by the original order; positions > k unchanged.
"""
from __future__ import annotations

RRF_K = 60
TOP_K = 10


def _local_rank(head: list[str], score: dict[str, float]) -> dict[str, int]:
    pos = {t: i for i, t in enumerate(head)}
    return {t: r for r, t in enumerate(sorted(head, key=lambda t: (-score[t], pos[t])), 1)}


def rerank_topk(ranking: list[str], score: dict[str, float], k: int = TOP_K) -> list[str]:
    head = ranking[:k]
    lr = _local_rank(head, score)
    return sorted(head, key=lambda t: lr[t]) + list(ranking[k:])


def rrf_topk(ranking: list[str], score: dict[str, float], k: int = TOP_K, c: int = RRF_K) -> list[str]:
    head = ranking[:k]
    lr = _local_rank(head, score)
    pos = {t: i for i, t in enumerate(head)}
    s = {t: 1.0 / (c + pos[t] + 1) + 1.0 / (c + lr[t]) for t in head}
    return sorted(head, key=lambda t: (-s[t], pos[t])) + list(ranking[k:])
