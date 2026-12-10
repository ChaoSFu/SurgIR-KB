"""Patch-level foreground selection (no learned model, no labels, no per-class rule). Version FGP_VERSION.

Pixel masks reuse the frozen fg_v1 code (retrieval/foreground.py) and its hole-filled silhouette
(retrieval/domain_repr.silhouette):
  query       fg_v1 query mask of its view (topCam / sideView thresholds), holes filled
  reference   fg_v1 reference mask (distance from the border median), holes filled - the silhouette used for photos and
              line drawings alike, so a drawn outline encloses the instrument body instead of keeping only the strokes
The mask is computed on the image exactly as it is encoded (the rotated reference for a rotated reference).

Patch grid: the processor resizes the whole image to S x S without padding, so patch (i, j) of a g x g grid covers the
source rectangle rows [i H / g, (i + 1) H / g), cols [j W / g, (j + 1) W / g). Its foreground ratio is the
area-weighted mean of the mask over that rectangle (PIL BOX resampling of the float mask to g x g; exact area
weights, no interpolation beyond the rectangle). A patch is kept when ratio >= TAU (0.25, fixed engineering setting,
not tuned on dev accuracy). If no patch is kept (empty mask) the image falls back to all patches (status recorded);
nothing is dropped from any denominator.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ..retrieval import foreground as fg1

FGP_VERSION = "fgp_v1"
TAU = 0.25


def query_mask(im: Image.Image, view: str) -> np.ndarray:
    m = fg1.query_mask(im.convert("RGB"), view)
    return ndi.binary_fill_holes(m) if m.any() else m


def reference_mask(im: Image.Image) -> np.ndarray:
    m = fg1.reference_mask(im.convert("RGB"))
    return ndi.binary_fill_holes(m) if m.any() else m


def patch_ratio(mask: np.ndarray, grid: int) -> np.ndarray:
    """[H, W] bool -> [grid * grid] area share of foreground per patch (row-major, as the tokens)."""
    f = Image.fromarray(mask.astype(np.float32), mode="F").resize((grid, grid), Image.BOX)
    return np.clip(np.asarray(f, dtype=np.float64).reshape(-1), 0.0, 1.0)


def patch_ratio_bruteforce(mask: np.ndarray, grid: int) -> np.ndarray:
    """Reference implementation (tests): exact fractional-area mean over each source rectangle."""
    h, w = mask.shape
    m = mask.astype(np.float64)
    out = np.zeros((grid, grid))

    def weights(n, i):
        a, b = i * n / grid, (i + 1) * n / grid
        idx = np.arange(int(np.floor(a)), int(np.ceil(b)))
        wv = np.minimum(idx + 1, b) - np.maximum(idx, a)
        return idx, wv

    for i in range(grid):
        ri, rw = weights(h, i)
        for j in range(grid):
            ci, cw = weights(w, j)
            out[i, j] = (rw[:, None] * cw[None, :] * m[np.ix_(ri, ci)]).sum() / (rw.sum() * cw.sum())
    return out.reshape(-1)


def keep_patches(ratio: np.ndarray, tau: float = TAU) -> tuple[np.ndarray, str]:
    keep = ratio >= tau
    if not keep.any():
        return np.ones_like(keep, dtype=bool), "fallback_uniform_no_foreground_patch"
    return keep, "ok"


def image_patch_mask(im: Image.Image, kind: str, grid: int, view: str | None = None, tau: float = TAU) -> dict:
    """kind 'query' (with view) or 'reference' -> {"keep": [g*g] bool, "ratio": [g*g], "status", "pixel_share"}."""
    mask = query_mask(im, view) if kind == "query" else reference_mask(im)
    ratio = patch_ratio(mask, grid)
    keep, status = keep_patches(ratio, tau)
    if not mask.any():
        status = "fallback_uniform_empty_mask"
    return {"keep": keep, "ratio": ratio.astype(np.float32), "status": status, "pixel_share": float(mask.mean()),
            "kept": int(keep.sum())}
