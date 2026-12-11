"""Phase 10B.2 conservative consensus rules (docs/phase10b2_protocol.md section 8). Version CONS_VERSION.

b = frozen F-T02 Top-1; g, l = ROI Global / ROI Local Top-1 among the same k candidates (ties: original order).
  E03  g == l != b  -> g moved to rank 1 (all other types keep the F-T02 order); else the F-T02 ranking
  E04  a = Top-1 of the hierarchical fusion F04; a != b and G(a) > G(b) and L(a) > L(b) -> a moved to rank 1; else F-T02
  E05  E04, and when family(a) != family(b) also family(g) == family(l) == family(a)
No margin, threshold or confidence is used. Every rule returns (ranking, intervened).
"""
from __future__ import annotations

from .evidence_fusion import branch_rank, hierarchical

CONS_VERSION = "cons_v1"


def move_to_top(ranking: list[str], t: str) -> list[str]:
    return [t] + [x for x in ranking if x != t]


def top1(head: list[str], score: dict[str, float]) -> str:
    r = branch_rank(head, score)
    return min(head, key=lambda t: r[t])


def e03(ranking: list[str], G: dict[str, float], L: dict[str, float], k: int = 10) -> tuple[list[str], bool]:
    head = ranking[:k]
    b, g, l_ = head[0], top1(head, G), top1(head, L)
    if g == l_ and g != b:
        return move_to_top(ranking, g), True
    return list(ranking), False


def e04(ranking: list[str], G: dict[str, float], L: dict[str, float], k: int = 10, c0: int = 60) -> tuple[list[str], bool]:
    b = ranking[0]
    a = hierarchical(ranking, G, L, k, c0)[0]
    if a != b and G[a] > G[b] and L[a] > L[b]:
        return move_to_top(ranking, a), True
    return list(ranking), False


def e05(ranking: list[str], G: dict[str, float], L: dict[str, float], family: dict[str, str | None], k: int = 10,
        c0: int = 60) -> tuple[list[str], bool]:
    head = ranking[:k]
    b = head[0]
    a = hierarchical(ranking, G, L, k, c0)[0]
    if not (a != b and G[a] > G[b] and L[a] > L[b]):
        return list(ranking), False
    if family.get(a) != family.get(b):
        g, l_ = top1(head, G), top1(head, L)
        if not (family.get(g) == family.get(l_) == family.get(a)):
            return list(ranking), False
    return move_to_top(ranking, a), True
