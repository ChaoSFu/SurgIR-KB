"""Phase 10A+ patch weights from the fgp_v2 foreground (protocol section 7.2). No labels, no per-class rule.

Per image (grid patches, row-major): v = valid share (1 without padding), f = foreground share of the patch area.
  hard      the frozen Phase 10A rule (M01 = L05): keep f >= tau among valid patches; if none is kept, all valid patches
  dilated   hard keep grown by one grid step (8-neighbourhood), intersected with the valid patches (M02)
  soft      w = eps * v + (1 - eps) * f (M03 / M04); a pure-padding patch gets 0
  bg        background share of the valid part, 1 - f / v (M04 target-side suppression); 0 on padding
Reliability (conservative, label-free, frozen before scoring): the mask is non-empty, its share of the valid area lies in
[min_pixel_share, max_pixel_share] and sum(f) >= min_patch_mass. An unreliable image uses uniform weights in the
dilated / soft / bg schemes (and no geometry, no foreground weighting in CCLM); the frozen hard rule is left as it was.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

FGW_VERSION = "fgw_v1"
SCHEMES = ("uniform", "hard", "dilated", "soft")


def reliability(f: np.ndarray, v: np.ndarray, mask_any: bool, rel: dict) -> tuple[bool, str]:
    area = float(v.sum())
    share = float(f.sum()) / area if area > 0 else 0.0
    if not mask_any:
        return False, "empty_mask"
    if share < rel["min_pixel_share"]:
        return False, "foreground_too_small"
    if share > rel["max_pixel_share"]:
        return False, "foreground_too_large"
    if float(f.sum()) < rel["min_patch_mass"]:
        return False, "patch_mass_too_small"
    return True, "ok"


def hard_keep(f: np.ndarray, v: np.ndarray, tau: float) -> tuple[np.ndarray, str]:
    valid = v > 0
    keep = (f >= tau) & valid
    if not keep.any():
        return valid.copy(), "fallback_uniform_no_foreground_patch"
    return keep, "ok"


def dilate(keep: np.ndarray, v: np.ndarray, grid: int, steps: int = 1) -> np.ndarray:
    k = keep.reshape(grid, grid)
    d = ndi.binary_dilation(k, structure=np.ones((3, 3), dtype=bool), iterations=steps) if steps else k
    return d.reshape(-1) & (v > 0)


def soft_weights(f: np.ndarray, v: np.ndarray, eps: float) -> np.ndarray:
    return eps * v + (1.0 - eps) * f


def bg_share(f: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float64)
    ok = v > 0
    out[ok] = 1.0 - np.clip(f[ok] / v[ok], 0.0, 1.0)
    return out


def image_weights(f: np.ndarray, v: np.ndarray, mask_any: bool, cfg: dict, grid: int) -> dict:
    """All weight vectors of one image. cfg: the `foreground` block of configs/phase10aplus.yaml."""
    ok, why = reliability(f, v, mask_any, cfg["reliability"])
    keep_h, st_h = hard_keep(f, v, cfg["tau"])
    if ok:
        keep_d = dilate(keep_h, v, grid, int(cfg["dilation"])) if st_h == "ok" else (v > 0)
        w_soft = soft_weights(f, v, cfg["soft_epsilon"])
        bg = bg_share(f, v)
    else:
        keep_d, w_soft, bg = (v > 0), v.astype(np.float64).copy(), np.zeros_like(v, dtype=np.float64)
    return {"fg_reliable": ok, "fg_reason": why, "keep_hard": keep_h, "hard_status": st_h, "keep_dilated": keep_d,
            "w_soft": w_soft, "bg": bg, "mass": float(f.sum()), "share_valid": float(f.sum() / max(v.sum(), 1e-12))}
