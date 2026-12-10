"""Geometry-aware local matching, single-pair numpy reference (protocol section 8, S02 / S03).

The batched torch implementation used in the runs is matching_v2 (corr "geo" / "geomutual"); this module states the
formula for one pair and is the reference implementation in the tests:
  A_fwd[i, j] = A[i, j] - lambda_geo |u_i - u_j|        A_rev[i, j] = A[i, j] - lambda_geo |u_i - (1 - u_j)|
  score = max(nn(A_fwd), nn(A_rev)) with nn the symmetric nearest-neighbour score, chosen for the whole pair (never
  per patch); inactive (sideView, or an unreliable axis on either side) -> the plain nn(A)
u is a relative position along the foreground's principal axis (spatial_coordinates.axis), not an identified part.
"""
from __future__ import annotations

import numpy as np

from .mutual_matching import mutual_score


def nn_score(Aqr: np.ndarray, Arq: np.ndarray, wq: np.ndarray, tq: np.ndarray, wp: np.ndarray, tp: np.ndarray) -> tuple[float, np.ndarray]:
    row = np.where(tp[None, :], Aqr, -np.inf).max(axis=1)
    col = np.where(tq[:, None], Arq, -np.inf).max(axis=0)
    qr = float((wq * row).sum() / max(wq.sum(), 1e-12))
    rq = float((wp * col).sum() / max(wp.sum(), 1e-12))
    return 0.5 * (qr + rq), row


def geo_score(A: np.ndarray, uq: np.ndarray, up: np.ndarray, lam: float, active: bool, wq: np.ndarray, tq: np.ndarray,
              wp: np.ndarray, tp: np.ndarray, mutual: bool = False) -> dict:
    def one(X):
        if mutual:
            r = mutual_score(X, X, wq, tq, wp, tp)
            return r["score"], r["patch"]
        return nn_score(X, X, wq, tq, wp, tp)

    if not active:
        s, p = one(A)
        return {"score": s, "direction": -1, "patch": p}
    best = None
    for d, u2 in enumerate((up, 1.0 - up)):
        s, p = one(A - lam * np.abs(uq[:, None] - u2[None, :]))
        if best is None or s > best["score"]:
            best = {"score": s, "direction": d, "patch": p}
    return best
