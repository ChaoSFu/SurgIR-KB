"""Class-level scoring of a (virtual) knowledge subset with the frozen aggregation rules, and ranking helpers.

I2I (R12b): per view the best reference of the type (top view: best of the reference's rotations), then the mean of the
two views. I2T (R13): one embedding per type = the normalised mean of its text embeddings; mean of the two views'
cosines. A type without knowledge in the subset has no score (-inf) and is left out of the ranking. Rankings: score
descending, ties by type id (retrieval/diag.py). R14: reciprocal-rank fusion with k = 60; a type missing from a ranking
gets rank n_types + 1 (scripts/retrieval_stage3.py rrf).
"""
from __future__ import annotations

import numpy as np

from ..retrieval import diag
from ..retrieval.encoders import l2n


def subset_i2i(S_top: np.ndarray, S_side: np.ndarray, idx) -> np.ndarray:
    """[n_q] score of one type from the references `idx` (column indices); -inf if empty."""
    idx = np.asarray(sorted(idx), dtype=int)
    if idx.size == 0:
        return np.full(S_top.shape[0], -np.inf)
    return (S_top[:, idx].max(axis=1).astype(np.float64) + S_side[:, idx].max(axis=1).astype(np.float64)) / 2.0


def subset_i2t(Q_top: np.ndarray, Q_side: np.ndarray, E: np.ndarray, rows) -> np.ndarray:
    """[n_q] score of one type from its text rows `rows`; -inf if empty (same float32 arithmetic as R13)."""
    rows = np.asarray(sorted(rows), dtype=int)
    if rows.size == 0:
        return np.full(Q_top.shape[0], -np.inf)
    e = l2n(E[rows].mean(axis=0))
    return ((Q_top @ e + Q_side @ e) / 2.0).astype(np.float64)


def i2i_type_scores(S_top: np.ndarray, S_side: np.ndarray, ref_type_idx: np.ndarray, n_types: int,
                    present: np.ndarray | None = None) -> np.ndarray:
    """[n_q, n_types]; `present` (bool per reference) restricts the gallery."""
    present = np.ones(len(ref_type_idx), bool) if present is None else present
    out = np.full((S_top.shape[0], n_types), -np.inf)
    for j in range(n_types):
        idx = np.nonzero((ref_type_idx == j) & present)[0]
        if idx.size:
            out[:, j] = subset_i2i(S_top, S_side, idx)
    return out


def i2t_type_scores(Q_top: np.ndarray, Q_side: np.ndarray, E: np.ndarray, text_type_idx: np.ndarray, n_types: int) -> np.ndarray:
    T = np.zeros((n_types, E.shape[1]), dtype=np.float32)
    ok = np.zeros(n_types, bool)
    for j in range(n_types):
        rows = np.nonzero(text_type_idx == j)[0]
        if rows.size:
            T[j] = l2n(E[rows].mean(axis=0))
            ok[j] = True
    S_top = np.where(ok[None, :], Q_top @ T.T, -np.inf)
    S_side = np.where(ok[None, :], Q_side @ T.T, -np.inf)
    return ((S_top + S_side) / 2.0).astype(np.float64)


def order(scores: np.ndarray, types: list[str]) -> list[str]:
    return diag.order(scores, types)


def rrf_scores(rank_a: list[str], rank_b: list[str], types: list[str], k: int) -> np.ndarray:
    pa = {t: i + 1 for i, t in enumerate(rank_a)}
    pb = {t: i + 1 for i, t in enumerate(rank_b)}
    big = len(types) + 1
    return np.array([1.0 / (k + pa.get(t, big)) + 1.0 / (k + pb.get(t, big)) for t in types])


def rank_vector(ranking: list[str], types: list[str]) -> np.ndarray:
    """1-based rank of every type (n_types + 1 when the type is missing from the ranking)."""
    pos = {t: j for j, t in enumerate(types)}
    out = np.full(len(types), len(types) + 1, dtype=np.int64)
    for r, t in enumerate(ranking, 1):
        out[pos[t]] = r
    return out


def zscores(scores: np.ndarray) -> np.ndarray:
    """Per-query z-scores over the finite entries (others nan)."""
    x = np.where(np.isfinite(scores), scores, np.nan)
    mu, sd = np.nanmean(x), np.nanstd(x)
    return (x - mu) / (sd if sd > 0 else 1.0)
