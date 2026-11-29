"""Retrieval diagnostics (stage 1), ranking side: full KB-type rankings from frozen DINOv2 similarities.
Never reads ground truth; scripts/retrieval_diag.py writes the rankings, evaluation/retrieval_diag_eval.py scores them.

Fusions of the two query views over a reference gallery (S_view = query x reference cosine):
  ref_mean   per reference image mean of the two views, then the max per type (R0 = the E3 / E4 ranking)
  type_mean  per view the max per type first, then the mean of the two type scores (view-decoupled)
  type_rrf   per view a type ranking, then reciprocal-rank fusion (view-decoupled, scale-free)
Global + part (R3): top view against whole-instrument references, side view against official part close-ups where the
type has them; types without part references keep their side-view global score. Channel scores are z-normalised per
query before they are averaged, because part and global similarities live on different scales.
Ties are broken by type id everywhere, as in retrieval/candidates.py.
"""
from __future__ import annotations

import numpy as np

FUSIONS = ("ref_mean", "type_mean", "type_rrf")


def type_max(S: np.ndarray, ref_types: list[str], types: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    """S: [queries, references] -> (types, [queries, types]) with the best reference score per type (-inf if none)."""
    types = list(types) if types is not None else sorted(set(ref_types))
    col = {t: j for j, t in enumerate(types)}
    out = np.full((S.shape[0], len(types)), -np.inf, dtype=np.float64)
    ref_col = np.array([col.get(t, -1) for t in ref_types])
    for j in range(len(types)):
        cols = np.nonzero(ref_col == j)[0]
        if len(cols):
            out[:, j] = S[:, cols].max(axis=1)
    return types, out


def order(scores: np.ndarray, types: list[str]) -> list[str]:
    """One query's scores -> type ids, best first, ties by type id; -inf / nan types are left out."""
    ok = np.isfinite(scores)
    t = np.array(types)[ok]
    s = scores[ok]
    return [str(x) for x in t[np.lexsort((t, -s))]]


def ranks(scores: np.ndarray, types: list[str]) -> np.ndarray:
    """[queries, types] -> 1-based rank of every type per query (same tie-break as `order`)."""
    out = np.zeros(scores.shape, dtype=np.int64)
    pos = {t: j for j, t in enumerate(types)}
    for i in range(scores.shape[0]):
        for r, t in enumerate(order(scores[i], types), 1):
            out[i, pos[t]] = r
    return out


def zrows(X: np.ndarray) -> np.ndarray:
    """Per-query z-score over the finite entries (others stay nan)."""
    X = np.where(np.isfinite(X), X, np.nan)
    mu = np.nanmean(X, axis=1, keepdims=True)
    sd = np.nanstd(X, axis=1, keepdims=True)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


def fuse_views(S_top: np.ndarray, S_side: np.ndarray, ref_types: list[str], fusion: str, rrf_k: int = 60,
               types: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    if fusion == "ref_mean":
        return type_max((S_top + S_side) / 2.0, ref_types, types)
    types, T_top = type_max(S_top, ref_types, types)
    _, T_side = type_max(S_side, ref_types, types)
    if fusion == "type_mean":
        return types, (T_top + T_side) / 2.0
    if fusion == "type_rrf":
        return types, 1.0 / (rrf_k + ranks(T_top, types)) + 1.0 / (rrf_k + ranks(T_side, types))
    raise ValueError(f"fusion must be one of {FUSIONS}")


def part_hybrid(T_top: np.ndarray, T_side_global: np.ndarray, T_side_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All [queries, types] on the same type axis; T_side_part is -inf where a type has no part reference.
    -> (fused score, side channel actually used) - z(top) and z(side), side = part where available, else global."""
    covered = np.isfinite(T_side_part).any(axis=0)
    z_top, z_sg, z_sp = zrows(T_top), zrows(T_side_global), zrows(np.where(covered[None, :], T_side_part, np.nan))
    side = np.where(covered[None, :], z_sp, z_sg)
    return (z_top + side) / 2.0, side


def rankings(scores: np.ndarray, types: list[str], sample_ids: list[str], digits: int = 6) -> list[dict]:
    out = []
    pos = {t: j for j, t in enumerate(types)}
    for i, sid in enumerate(sample_ids):
        o = order(scores[i], types)
        out.append({"sample_id": sid, "ranking": o, "scores": [round(float(scores[i, pos[t]]), digits) for t in o]})
    return out
