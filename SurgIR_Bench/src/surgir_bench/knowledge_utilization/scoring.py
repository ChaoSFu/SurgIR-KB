"""Score aggregation of Phase 8 (no GT). Views: per view a type score, then (top + side) / 2 as R13.

Text: E = {text: L2 embedding}; per view S = Q @ E^T, aggregated per type by the arm rule (arms.py docstring).
Image diagnostics (protocol 8C): per original reference the best of its 4 rotations on topCam (angle 0 only on
sideView), then per type: max (= R12b), top-3 mean, mean, and max over photographs only / illustrations only (a type
without a reference of that form gets -inf and is reported as not covered).
"""
from __future__ import annotations

import numpy as np

from ..retrieval import stage2
from ..retrieval.encoders import l2n

AGGS = ("mean_embedding", "single", "sim_mean", "sim_max", "sim_top3", "name_preserving")


def text_scores(Qs: list[np.ndarray], E: dict[str, np.ndarray], types: list[str], arm: dict) -> np.ndarray:
    """Qs: per view [n, d] (L2); arm: {"agg", "texts": {type: [texts]}, ["name", "attr"]} -> [n, types]."""
    agg = arm.get("agg", "mean_embedding")
    if agg not in AGGS:
        raise ValueError(agg)
    per_view = []
    if agg in ("mean_embedding", "single"):
        V = np.stack([l2n(np.mean([E[s.lower()] for s in arm["texts"][t]], axis=0)) for t in types])
        per_view = [q @ V.T for q in Qs]
    elif agg == "name_preserving":
        for q in Qs:
            cols = []
            for t in types:
                sn = np.mean(q @ np.stack([E[s.lower()] for s in arm["name"][t]]).T, axis=1)
                at = arm["attr"][t]
                sa = np.mean(q @ np.stack([E[s.lower()] for s in at]).T, axis=1) if at else sn
                cols.append(0.5 * sn + 0.5 * sa)
            per_view.append(np.stack(cols, axis=1))
    else:
        for q in Qs:
            cols = []
            for t in types:
                S = q @ np.stack([E[s.lower()] for s in arm["texts"][t]]).T
                if agg == "sim_mean":
                    cols.append(S.mean(axis=1))
                elif agg == "sim_max":
                    cols.append(S.max(axis=1))
                else:
                    k = min(3, S.shape[1])
                    cols.append(np.sort(S, axis=1)[:, -k:].mean(axis=1))
            per_view.append(np.stack(cols, axis=1))
    return (per_view[0] + per_view[1]) / 2.0 if len(per_view) == 2 else per_view[0]


def ref_scores(q: np.ndarray, R: np.ndarray, angles: list[int], protocol: str) -> np.ndarray:
    """[n, refs]: the R12b per-reference score of one view (best rotation on rotated_refs, angle 0 on upright_refs)."""
    n_ang = len(angles)
    n_refs = R.shape[0] // n_ang
    if protocol == "rotated_refs":
        S, _ = stage2.rotation_max((q @ R.T).reshape(q.shape[0], n_refs, n_ang))
        return S
    return q @ R.reshape(n_refs, n_ang, -1)[:, angles.index(0)].T


def image_type_scores(S: np.ndarray, ref_types: list[str], types: list[str], rule: str, keep: np.ndarray | None = None) -> np.ndarray:
    """Per-type aggregation over independent references. keep: boolean mask of references allowed (photo / illustration)."""
    out = np.full((S.shape[0], len(types)), -np.inf)
    rt = np.array(ref_types)
    for j, t in enumerate(types):
        idx = np.nonzero((rt == t) & (keep if keep is not None else True))[0]
        if not len(idx):
            continue
        X = S[:, idx]
        if rule == "max":
            out[:, j] = X.max(axis=1)
        elif rule == "mean":
            out[:, j] = X.mean(axis=1)
        elif rule == "top3":
            k = min(3, X.shape[1])
            out[:, j] = np.sort(X, axis=1)[:, -k:].mean(axis=1)
        else:
            raise ValueError(rule)
    return out
