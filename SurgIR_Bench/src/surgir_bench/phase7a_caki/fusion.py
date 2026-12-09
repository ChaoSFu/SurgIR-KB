"""Pairwise reliability fusion (PRF) and query-level weighted RRF, re-ordering a fixed candidate set only.

b_m(c) = 1 / (k + rank_m(c)) from each modality's full-KB ranking (k and the missing rank as in R14).
Pairwise: d_m(c,c') = b_m(c) - b_m(c'); q_m = 0.5 + R_eff_m(c,c'); w_m = q_m / sum_j q_j (symmetric in c, c');
E(c,c') = sum_m w_m d_m (antisymmetric); S(c) = sum_{c' != c} E(c,c') / (|C| - 1).
Query-level: S(c) = sum_m w_m(x) b_m(c). Candidates are sorted by S (rounded to 12 decimals so that floating-point noise
cannot split an exact tie), ties keep their frozen R14 order; everything outside the candidate set keeps its R14 place.
With equal weights everywhere the pairwise score is an increasing function of the RRF score, so R14 is recovered.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

ROUND = 12


def b_matrix(rank_i2i: np.ndarray, rank_i2t: np.ndarray, k: int) -> np.ndarray:
    return np.stack([1.0 / (k + rank_i2i), 1.0 / (k + rank_i2t)])


def weights(r_i2i: float, r_i2t: float) -> tuple[float, float]:
    q1, q2 = 0.5 + r_i2i, 0.5 + r_i2t
    return q1 / (q1 + q2), q2 / (q1 + q2)


def _sorted(cands: list[int], S: dict[int, float]) -> list[int]:
    pos = {c: i for i, c in enumerate(cands)}
    return sorted(cands, key=lambda c: (-round(S[c], ROUND), pos[c]))


def pairwise(cands: list[int], b: np.ndarray, rel: Callable[[int, int], tuple[float, float]]) -> tuple[list[int], dict, dict]:
    """cands: candidate type indices in R14 order. rel(c, c') -> (R_eff I2I, R_eff I2T), symmetric.
    -> (new order, S per candidate, {(c, c'): (w_i2i, w_i2t, E)} for c before c' in R14 order)."""
    n = len(cands)
    S = {c: 0.0 for c in cands}
    detail = {}
    for i in range(n):
        for j in range(i + 1, n):
            c, c2 = cands[i], cands[j]
            w1, w2 = weights(*rel(c, c2))
            e = w1 * (b[0, c] - b[0, c2]) + w2 * (b[1, c] - b[1, c2])
            S[c] += e
            S[c2] -= e
            detail[(c, c2)] = (w1, w2, e)
    if n > 1:
        S = {c: v / (n - 1) for c, v in S.items()}
    return _sorted(cands, S), S, detail


def query_level(cands: list[int], b: np.ndarray, w: tuple[float, float]) -> tuple[list[int], dict]:
    S = {c: w[0] * b[0, c] + w[1] * b[1, c] for c in cands}
    return _sorted(cands, S), S


def merge(new_top: list[int], full: list[int]) -> list[int]:
    k = len(new_top)
    if set(new_top) != set(full[:k]):
        raise ValueError("the re-ordered candidates are not the frozen candidate set")
    return list(new_top) + list(full[k:])


def cycles(cands: list[int], detail: dict) -> dict:
    """Pairwise preference structure among the candidates: 3-cycles and whether the S order agrees with every E."""
    pref = {}
    for (c, c2), (_, _, e) in detail.items():
        if e > 0:
            pref[(c, c2)] = True
        elif e < 0:
            pref[(c2, c)] = True
    beats = lambda x, y: (x, y) in pref  # noqa: E731
    n3 = 0
    for i, x in enumerate(cands):
        for j, y in enumerate(cands[i + 1:], i + 1):
            for z in cands[j + 1:]:
                if (beats(x, y) and beats(y, z) and beats(z, x)) or (beats(y, x) and beats(z, y) and beats(x, z)):
                    n3 += 1
    return {"three_cycles": n3, "transitive": n3 == 0}
