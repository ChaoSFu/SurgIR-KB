"""Phase 10A+ geometry-preserving preprocessing (docs/phase10aplus_protocol.md section 7.1). Version PREP_VERSION.

Every preprocessing maps a (possibly cropped) source image into the fixed 384 x 384 SigLIP2 input:
  P00  the processor's own resize of the whole image to 384 x 384 (Phase 10A; no crop, no padding)
  P01  aspect-ratio preserving: the processor resizes the image to (h', w') with max(h', w') = 384, the result is
       pasted in the centre of a 384 x 384 canvas filled with the image's border-median colour (normalised like the
       pixels); valid-pixel mask = the pasted rectangle
  P02  safe foreground crop (retrieval/stage2.roi_box, safe_roi_v2: mask box + 0.15 x longer side, holder box merged
       for queries, unreliable boxes -> full image) + the processor's resize to 384 x 384
  P03  the P02 crop + P01
The resize is always the processor's own (it differs from a PIL bilinear resize by up to one 8-bit level; at 384 x 384
it is the identity), so P01 of a square image is exactly P00. Padding is filled in normalised space.

Patch geometry is exact: a 16 x 16 patch's valid share and foreground share are area integrals of the source-pixel
rectangle grid mapped into model coordinates (separable overlap weights). The model still sees the padding: dropping
padding tokens from local matching does not make the transformer or its pooling padding-free.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..retrieval import stage2
from . import foreground_patches as FP

PREP_VERSION = "prep_v1"
PREP_IDS = ("P00", "P01", "P02", "P03")
CROPS = {"P00": False, "P01": False, "P02": True, "P03": True}
PADS = {"P00": False, "P01": True, "P02": False, "P03": True}


def border_median(im: Image.Image) -> np.ndarray:
    """Per-channel median of the 1-pixel border, in [0, 1] (the fg_v1 background estimate)."""
    a = np.asarray(im.convert("RGB")).astype(np.float64) / 255.0
    b = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return np.median(b, axis=0)


def source_mask(im: Image.Image, kind: str, view: str | None = None, form: str | None = None) -> np.ndarray:
    """fgp_v2 pixel mask of the whole image (query: view thresholds; reference: form-dependent opening)."""
    return FP.query_mask(im, view) if kind == "query" else FP.reference_mask(im, form)


def safe_box(im: Image.Image, mask: np.ndarray, kind: str, roi: dict) -> tuple[list[int] | None, str]:
    holder = stage2.holder_mask(im) if (kind == "query" and roi.get("query_holder", True)) else None
    return stage2.roi_box(mask, margin=roi["margin"], min_area=roi["min_area"], max_area=roi["max_area"], holder=holder)


def plan(im: Image.Image, prep: str, mask: np.ndarray, kind: str, roi: dict, size: int = 384) -> dict:
    """Geometry of one image under `prep` (no pixels). mask: the whole-image fgp_v2 mask."""
    if prep not in PREP_IDS:
        raise ValueError(prep)
    W, H = im.size
    box, crop_status = None, "no_crop"
    if CROPS[prep]:
        box, why = safe_box(im, mask, kind, roi)
        crop_status = "ok" if box is not None else f"fallback_full_image:{why}"
    x0, y0, x1, y1 = box if box is not None else (0, 0, W, H)
    ws, hs = x1 - x0, y1 - y0
    if PADS[prep]:
        s = size / max(ws, hs)
        w2, h2 = max(1, int(round(ws * s))), max(1, int(round(hs * s)))
        ox, oy = (size - w2) // 2, (size - h2) // 2
    else:
        w2, h2, ox, oy = size, size, 0, 0
    return {"prep": prep, "src_size": [W, H], "box": [x0, y0, x1, y1], "crop_status": crop_status, "resize": [h2, w2],
            "offset": [oy, ox], "size": size, "pad": PADS[prep] and (w2 != size or h2 != size),
            "affine": {"sx": w2 / ws, "sy": h2 / hs, "ox": ox - x0 * w2 / ws, "oy": oy - y0 * h2 / hs},
            "aspect_distortion": float(max(ws / hs, hs / ws)) if not PADS[prep] else 1.0, "source_aspect": float(ws / hs)}


def overlap_weights(n_src: int, scale: float, offset: float, grid: int, patch: int) -> np.ndarray:
    """[grid, n_src]: length (model pixels) of source pixel k's image [offset + k scale, offset + (k+1) scale) inside
    patch row / column r = [patch r, patch (r + 1)), divided by the patch length."""
    e = offset + np.arange(n_src + 1, dtype=np.float64) * scale
    lo, hi = e[:-1][None, :], e[1:][None, :]
    p0 = (np.arange(grid, dtype=np.float64) * patch)[:, None]
    return np.clip(np.minimum(hi, p0 + patch) - np.maximum(lo, p0), 0.0, None) / patch


def patch_fractions(pl: dict, mask: np.ndarray, grid: int, patch: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (valid share v [g*g], foreground share f [g*g]) of every patch (row-major, as the tokens). mask: whole image."""
    x0, y0, x1, y1 = pl["box"]
    m = mask[y0:y1, x0:x1].astype(np.float64)
    hs, ws = m.shape
    h2, w2 = pl["resize"]
    oy, ox = pl["offset"]
    if [h2, w2] == [grid * patch, grid * patch] and [oy, ox] == [0, 0]:
        # no padding (P00, P02): the Phase 10A function itself, so ratios (and the tau = 0.25 ties) are bit-identical
        return np.ones(grid * grid), FP.patch_ratio(mask[y0:y1, x0:x1], grid)
    Wr = overlap_weights(hs, h2 / hs, oy, grid, patch)
    Wc = overlap_weights(ws, w2 / ws, ox, grid, patch)
    v = np.outer(Wr.sum(1), Wc.sum(1))
    f = Wr @ m @ Wc.T
    return np.clip(v, 0.0, 1.0).reshape(-1), np.clip(f, 0.0, 1.0).reshape(-1)


def valid_pixel_mask(pl: dict) -> np.ndarray:
    s = pl["size"]
    out = np.zeros((s, s), dtype=bool)
    (oy, ox), (h2, w2) = pl["offset"], pl["resize"]
    out[oy:oy + h2, ox:ox + w2] = True
    return out


def to_model(pl: dict, xy: np.ndarray) -> np.ndarray:
    """Source (whole-image) pixel coordinates [N, 2] (x, y) -> model-input coordinates."""
    a = pl["affine"]
    return np.stack([a["sx"] * xy[:, 0] + a["ox"], a["sy"] * xy[:, 1] + a["oy"]], axis=1)


def pixel_values(ip, im: Image.Image, pl: dict):
    """The model input of one image under its plan: [3, size, size] torch tensor (processor normalisation)."""
    import torch
    x0, y0, x1, y1 = pl["box"]
    src = im.convert("RGB")
    if [x0, y0, x1, y1] != [0, 0, src.width, src.height]:
        src = src.crop((x0, y0, x1, y1))
    s = pl["size"]
    h2, w2 = pl["resize"]
    if (h2, w2) == (s, s):
        return ip([src], return_tensors="pt")["pixel_values"][0]
    t = ip([src], return_tensors="pt", size={"height": h2, "width": w2})["pixel_values"][0]
    if tuple(t.shape[1:]) != (h2, w2):
        raise RuntimeError(f"processor returned {tuple(t.shape)} for a {h2} x {w2} resize")
    fill = (border_median(src) - np.asarray(ip.image_mean)) / np.asarray(ip.image_std)
    canvas = torch.tensor(fill, dtype=t.dtype)[:, None, None].repeat(1, s, s)
    oy, ox = pl["offset"]
    canvas[:, oy:oy + h2, ox:ox + w2] = t
    return canvas
