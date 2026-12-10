"""Phase 10A+ instrument long-axis coordinates on the patch grid (protocol section 8, S02). No learning, no labels.

In model-input coordinates, a foreground-weighted PCA of the patch centres (weights f_i) gives lambda1 >= lambda2 and
the major direction e1; anisotropy a = 1 - lambda2 / lambda1. Projections t_i = (c_i - mu) . e1; the extent
[t_min, t_max] is taken over patches with f_i >= tau; u_i = clip((t_i - t_min) / (t_max - t_min), 0, 1) for every
patch. The sign of e1 is arbitrary: matching compares a forward (u_j) and a reverse (1 - u_j) alignment as a whole.
Reliable only if the foreground is reliable, a >= min_anisotropy, some patch has f >= tau and the extent is at least
min_extent_px. u is a relative position along the axis, not an identified instrument part.
"""
from __future__ import annotations

import numpy as np

GEO_VERSION = "geo_v1"


def patch_centres(grid: int, patch: int) -> np.ndarray:
    r, c = np.divmod(np.arange(grid * grid), grid)
    return np.stack([(c + 0.5) * patch, (r + 0.5) * patch], axis=1).astype(np.float64)     # (x, y)


def axis(f: np.ndarray, fg_reliable: bool, grid: int, patch: int, tau: float, min_anisotropy: float, min_extent_px: float) -> dict:
    n = grid * grid
    out = {"reliable": False, "reason": "", "anisotropy": None, "extent_px": None, "u": np.zeros(n), "e1": None, "mu": None}
    if not fg_reliable:
        out["reason"] = "foreground_unreliable"
        return out
    w = np.clip(f.astype(np.float64), 0.0, None)
    if w.sum() <= 0:
        out["reason"] = "no_foreground"
        return out
    c = patch_centres(grid, patch)
    mu = (w[:, None] * c).sum(0) / w.sum()
    d = c - mu
    C = (w[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / w.sum()
    lam, vec = np.linalg.eigh(C)                       # ascending
    l1, l2 = float(lam[1]), float(max(lam[0], 0.0))
    e1 = vec[:, 1]
    a = 1.0 - l2 / l1 if l1 > 0 else 0.0
    t = d @ e1
    core = f >= tau
    out.update(anisotropy=round(a, 6), e1=e1.tolist(), mu=mu.tolist())
    if not core.any():
        out["reason"] = "no_core_patch"
        return out
    t0, t1 = float(t[core].min()), float(t[core].max())
    out["extent_px"] = round(t1 - t0, 3)
    if a < min_anisotropy:
        out["reason"] = "low_anisotropy"
        return out
    if t1 - t0 < min_extent_px:
        out["reason"] = "short_extent"
        return out
    out["u"] = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    out["reliable"] = True
    out["reason"] = "ok"
    return out
