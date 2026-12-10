"""Patch-level foreground selection (no learned model, no labels, no per-class rule). Version FGP_VERSION.

Pixel masks reuse the frozen fg_v1 code (retrieval/foreground.py) and its hole-filled silhouette
(retrieval/domain_repr.silhouette):
  query       fg_v1 query mask of its view (topCam / sideView thresholds), holes filled
  reference   photograph: fg_v1 reference mask (distance from the border median), holes filled
              illustration: the same, but without fg_v1's one-iteration binary opening (amendment 1, fixed before any
              accuracy was computed: the label-free thin-structure check showed that the opening removes thin drawn
              outlines - 23 of 246 drawings lost > 20 % of their stroke pixels, 2 without the opening); closing,
              component filtering and hole filling are unchanged, so a drawn outline still encloses the instrument body
The rule depends on the image's own form (KB metadata photo / illustration), never on its type. The mask is computed on
the image exactly as it is encoded (the rotated reference for a rotated reference).

Patch grid: the processor resizes the whole image to S x S without padding, so patch (i, j) of a g x g grid covers the
source rectangle rows [i H / g, (i + 1) H / g), cols [j W / g, (j + 1) W / g). Its foreground ratio is the exact
area-weighted mean of the mask over that rectangle (separable fractional-overlap weights; amendment 1 replaced a PIL
BOX resampling that deviated by up to 0.11 on small images). A patch is kept when ratio >= TAU (0.25, fixed engineering setting,
not tuned on dev accuracy). If no patch is kept (empty mask) the image falls back to all patches (status recorded);
nothing is dropped from any denominator.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ..retrieval import foreground as fg1

FGP_VERSION = "fgp_v2"                 # amendment 1 (fgp_v1: BOX resampling, opening on drawings)
TAU = 0.25


def query_mask(im: Image.Image, view: str) -> np.ndarray:
    m = fg1.query_mask(im.convert("RGB"), view)
    return ndi.binary_fill_holes(m) if m.any() else m


def reference_mask(im: Image.Image, form: str | None = None) -> np.ndarray:
    p = fg1.PARAMS["reference"]
    if form == "illustration":
        p = {**p, "open": 0}
    m = fg1.reference_mask(im.convert("RGB"), p)
    return ndi.binary_fill_holes(m) if m.any() else m


def _weights(n: int, grid: int) -> np.ndarray:
    """[grid, n]: overlap of source pixel k with the cell [i n / grid, (i + 1) n / grid), divided by the cell length."""
    edges = np.arange(grid + 1) * (n / grid)
    lo, hi = edges[:-1, None], edges[1:, None]
    k = np.arange(n)[None, :]
    return np.clip(np.minimum(k + 1, hi) - np.maximum(k, lo), 0.0, None) / (n / grid)


def patch_ratio(mask: np.ndarray, grid: int) -> np.ndarray:
    """[H, W] bool -> [grid * grid] area share of foreground per patch (row-major, as the tokens)."""
    h, w = mask.shape
    r = _weights(h, grid) @ mask.astype(np.float64) @ _weights(w, grid).T
    return np.clip(r, 0.0, 1.0).reshape(-1)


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


def image_patch_mask(im: Image.Image, kind: str, grid: int, view: str | None = None, tau: float = TAU, form: str | None = None) -> dict:
    """kind 'query' (with view) or 'reference' (with its form) -> {"keep": [g*g] bool, "ratio": [g*g], "status", "pixel_share"}."""
    mask = query_mask(im, view) if kind == "query" else reference_mask(im, form)
    ratio = patch_ratio(mask, grid)
    keep, status = keep_patches(ratio, tau)
    if not mask.any():
        status = "fallback_uniform_empty_mask"
    return {"keep": keep, "ratio": ratio.astype(np.float32), "status": status, "pixel_share": float(mask.mean()),
            "kept": int(keep.sum())}
