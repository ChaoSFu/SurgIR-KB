"""Phase 10B.2 knowledge-base-only reference statistics (docs/phase10b2_protocol.md sections 2, 5, 6). Version REFSTAT_VERSION.

Everything here is built from the frozen KB references, their type assignment and their metadata - never from query labels.

  independent groups  references of one type sharing any product id (connected components); a reference's rotations are
                      always one identity
  reference matrix    M[r', r] = max_a s(r' at 0 degrees, r at angle a)  (r' used as an upright pseudo-query, TopCam protocol);
                      S_ref = max(M, M^T); self, same-group pairs excluded downstream
  background prior    b_d(r) = max_{r' in R_d} S_ref(r', r) for every other type d; B(r) = mean of the `top` largest b_d(r)
  hubness             top-1 / top-k reference occurrence statistics (entropy, Gini, concentration)
"""
from __future__ import annotations

from collections import Counter

import numpy as np

REFSTAT_VERSION = "refstat_v1"


def product_groups(reps: list[dict]) -> np.ndarray:
    """Group id (the smallest member index) per reference: same type and a shared product id, transitively."""
    n = len(reps)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    owner: dict[tuple[str, str], int] = {}
    for i, r in enumerate(reps):
        for p in r.get("product_ids") or []:
            key = (r["type_id"], p)
            if key in owner:
                a, b = find(owner[key]), find(i)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[key] = i
    return np.array([find(i) for i in range(n)])


def rotation_max_matrix(M_rot: np.ndarray, n_ang: int) -> np.ndarray:
    """[n_pseudo, n_ref * n_ang] (angle-minor) -> [n_pseudo, n_ref], max over the target's rotations."""
    return M_rot.reshape(M_rot.shape[0], -1, n_ang).max(axis=2)


def symmetrize(M: np.ndarray) -> np.ndarray:
    return np.maximum(M, M.T)


def background_prior(S_ref: np.ndarray, ref_types: list[str], groups: np.ndarray, top: int = 5,
                     exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """-> (B [n], b [n, n_types] with -inf for the own type / empty types, types). exclude: references removed from every
    background (leave-one-group-out). A reference never contributes to its own background (other types only)."""
    types = sorted(set(ref_types))
    tix = np.array([types.index(t) for t in ref_types])
    n = len(ref_types)
    S = S_ref.astype(np.float64).copy()
    np.fill_diagonal(S, -np.inf)
    same_group = groups[:, None] == groups[None, :]
    S[same_group] = -np.inf
    if exclude is not None and exclude.any():
        S[exclude, :] = -np.inf                                     # an excluded reference is never a background reference r'
    b = np.full((n, len(types)), -np.inf)
    for j in range(len(types)):
        cols = tix == j
        if cols.any():
            b[:, j] = S[cols, :].max(axis=0)                        # rows r' of type j, columns r
    b[np.arange(n), tix] = -np.inf
    srt = -np.sort(-b, axis=1)
    k = min(top, len(types) - 1)
    top_vals = srt[:, :k]
    B = np.where(np.isfinite(top_vals), top_vals, np.nan)
    return np.nanmean(B, axis=1), b, types


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def hubness_stats(S_img_ref: np.ndarray, n_refs: int, k: int = 10) -> dict:
    """S_img_ref [unique query images, references] (rotations already merged) -> concentration statistics (GT-free)."""
    top1 = S_img_ref.argmax(axis=1)
    c1 = Counter(top1.tolist())
    v = np.array(sorted(c1.values(), reverse=True))
    p = v / v.sum()
    topk = np.argsort(-S_img_ref, axis=1, kind="stable")[:, :k]
    Nk = np.bincount(topk.reshape(-1), minlength=n_refs)
    return {"queries": int(len(top1)), "distinct_top1": int(len(c1)), "max_top1_count": int(v[0]), "top1_share_max": round(float(p[0]), 4),
            "top5_concentration": round(float(v[:5].sum() / v.sum()), 4), "top10_concentration": round(float(v[:10].sum() / v.sum()), 4),
            "top1_entropy_bits": round(float(-(p * np.log2(p)).sum()), 4), f"N{k}_gini": round(gini(Nk), 4), f"N{k}_max": int(Nk.max()),
            f"N{k}_zero_refs": int((Nk == 0).sum()), "top1_ids": top1.tolist(), f"N{k}": Nk.tolist()}
