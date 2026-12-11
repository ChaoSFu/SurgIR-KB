"""Phase 10B.2 multi-branch fusion inside the frozen F-T02 Top-10 (docs/phase10b2_protocol.md section 4). Version EFUSION_VERSION.

r_B = position in the frozen ranking (1..k); r_X = rank of a candidate by branch X's type score among the same k candidates
(ties: the original order, as candidates._local_rank). S(c) = sum_i w_i / (c0 + r_i(c)); sorted by S, ties by the original
order; the types after position k keep their order (candidate set, tail, R@10 / R@20 unchanged).
F04: the ROI group rank r_GL ranks the candidates by 1/(c0 + r_G) + 1/(c0 + r_L) (ties: original order); S = 1/(c0 + r_B) + 1/(c0 + r_GL).
"""
from __future__ import annotations

from .candidates import _local_rank

EFUSION_VERSION = "efusion_v1"


def base_rank(head: list[str]) -> dict[str, int]:
    return {t: i + 1 for i, t in enumerate(head)}


def branch_rank(head: list[str], score: dict[str, float]) -> dict[str, int]:
    return _local_rank(head, score)


def weighted_rrf(ranking: list[str], components: list[tuple[float, dict[str, int]]], k: int = 10, c0: int = 60) -> list[str]:
    head = ranking[:k]
    pos = {t: i for i, t in enumerate(head)}
    s = {t: sum(w / (c0 + r[t]) for w, r in components) for t in head}
    return sorted(head, key=lambda t: (-s[t], pos[t])) + list(ranking[k:])


def fuse(ranking: list[str], branches: dict[str, dict[str, float]], spec: list[tuple[str, float]], k: int = 10, c0: int = 60) -> list[str]:
    """spec: [("B", w), ("G", w), ("L", w), ...]; branches: name -> type score dict."""
    head = ranking[:k]
    ranks = {"B": base_rank(head), **{n: branch_rank(head, sc) for n, sc in branches.items()}}
    return weighted_rrf(ranking, [(w, ranks[n]) for n, w in spec], k, c0)


def roi_group_rank(head: list[str], G: dict[str, float], L: dict[str, float], c0: int = 60) -> dict[str, int]:
    rg, rl = branch_rank(head, G), branch_rank(head, L)
    pos = {t: i for i, t in enumerate(head)}
    s = {t: 1.0 / (c0 + rg[t]) + 1.0 / (c0 + rl[t]) for t in head}
    return {t: r for r, t in enumerate(sorted(head, key=lambda t: (-s[t], pos[t])), 1)}


def hierarchical(ranking: list[str], G: dict[str, float], L: dict[str, float], k: int = 10, c0: int = 60) -> list[str]:
    head = ranking[:k]
    return weighted_rrf(ranking, [(1.0, base_rank(head)), (1.0, roi_group_rank(head, G, L, c0))], k, c0)
