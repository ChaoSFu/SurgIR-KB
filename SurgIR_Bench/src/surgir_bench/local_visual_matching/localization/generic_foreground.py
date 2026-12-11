"""R03 generic foreground ROI (protocol section 5.5), version GFG_VERSION. No learned model, no tray colour, no holder rule,
no view threshold, no class rule. The image's own border is the background prior.

  1. work copy: longer side <= 512 (PIL bilinear), CIE-Lab (sRGB, D65)
  2. background model: pixels of the border band (4 % of the shorter side, >= 2 px); k-means (k = 3, initial centres at the
     10 / 50 / 90th L* percentiles, 10 iterations); clusters holding < 5 % of the band are dropped (instrument parts that
     reach the border must not become background)
  3. colour cue: d = Lab distance (CIE76) to the nearest background centre; fg_c = d > max(12, P90 of d in the band,
                 Otsu threshold of d over the image)                                         [Otsu: amendment A1]
     edge cue:   g = |Sobel(L*)| / 8 after a Gaussian (sigma 1); fg_e = g > max(8, 1.5 x P95 of g in the band)
  4. cleanup: fg = fg_c | fg_e; 3 x 3 majority (median) filter against isolated pixels [amendment A1]; binary closing (radius 1 % of the longer side, >= 1 px; no opening, which would erase
     thin structures); holes filled; connected components (8-neighbourhood) entirely inside the border band dropped;
     components smaller than max(0.05 % of the image, 5 % of the largest kept one) dropped - every other component is
     kept (no largest-component-only rule)
  5. reliability: empty mask -> no_foreground; mask share > 60 % -> foreground_too_large (the border model failed)
  6. box: tight box of the mask -> original pixels (rounded outwards) -> roi_safety.safe_box (0.15 margin, 2 % / 90 %)
The background is never repainted; the crop keeps the original RGB pixels.

Amendment A1 (gfg_v1 -> gfg_v2, label-free, before any recognition accuracy): on dev query images the v1 colour threshold
(median 12 Lab units) lay inside the tray's own colour variation (inner-background median distance 6.8, band P90 about 11):
about 17 % of topCam pixels passed, scattered over the whole frame, so the colour-mask box covered the full image and 60 % of
the ROIs fell back (113 / 188, box_too_large). The Otsu term adapts the threshold to the image's own figure-ground split and the
majority filter removes isolated pixels (structures >= 2 px wide survive; no opening).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from . import roi_safety as RS
from .base import STATUS_OK, make_result
from .siglip2_saliency import otsu

GFG_VERSION = "gfg_v2"
GFG = {"work_max_side": 512, "band_frac": 0.04, "band_min_px": 2, "k": 3, "init_pct": [10, 50, 90], "iters": 10, "min_cluster_share": 0.05,
       "color_abs": 12.0, "color_pct": 90, "color_otsu": True, "speckle_size": 3, "edge_sigma": 1.0, "edge_abs": 8.0, "edge_pct": 95, "edge_mult": 1.5, "close_frac": 0.01,
       "min_comp_abs": 0.0005, "min_comp_rel": 0.05, "max_mask_share": 0.60, **RS.SAFE}


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """[..., 3] in [0, 1] -> CIE-Lab (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    e = 216 / 24389
    f = np.where(xyz > e, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def work_image(im: Image.Image, max_side: int) -> tuple[np.ndarray, float, float]:
    """-> (rgb [h, w, 3] in [0, 1], sx, sy) with x_src = x_work * sx."""
    W, H = im.size
    s = min(1.0, max_side / float(max(W, H)))
    w, h = max(1, int(round(W * s))), max(1, int(round(H * s)))
    src = im.convert("RGB")
    if (w, h) != (W, H):
        src = src.resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(src).astype(np.float64) / 255.0, W / float(w), H / float(h)


def band_mask(h: int, w: int, frac: float, min_px: int) -> np.ndarray:
    b = max(min_px, int(round(frac * min(h, w))))
    m = np.zeros((h, w), dtype=bool)
    m[:b], m[-b:], m[:, :b], m[:, -b:] = True, True, True, True
    return m


def kmeans_border(X: np.ndarray, k: int, init_pct: list[int], iters: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means of band pixels [n, 3] -> (centres [k, 3], counts [k])."""
    L = X[:, 0]
    C = np.stack([X[np.argmin(np.abs(L - np.percentile(L, p)))] for p in init_pct[:k]])
    lab = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(len(C)):
            if (lab == j).any():
                C[j] = X[lab == j].mean(0)
    return C, np.bincount(lab, minlength=len(C))


def foreground_mask(rgb: np.ndarray, p: dict) -> tuple[np.ndarray, dict]:
    h, w = rgb.shape[:2]
    lab = srgb_to_lab(rgb)
    band = band_mask(h, w, p["band_frac"], p["band_min_px"])
    X = lab[band]
    C, cnt = kmeans_border(X, p["k"], p["init_pct"], p["iters"])
    keepc = cnt >= p["min_cluster_share"] * len(X)
    C = C[keepc]
    d = np.sqrt(((lab[..., None, :] - C[None, None]) ** 2).sum(-1)).min(-1)
    t_c = max(p["color_abs"], float(np.percentile(d[band], p["color_pct"])))
    if p.get("color_otsu"):
        t_c = max(t_c, otsu(d.reshape(-1)))
    Ls = ndi.gaussian_filter(lab[..., 0], p["edge_sigma"])
    g = np.hypot(ndi.sobel(Ls, axis=0), ndi.sobel(Ls, axis=1)) / 8.0
    t_e = max(p["edge_abs"], p["edge_mult"] * float(np.percentile(g[band], p["edge_pct"])))
    fg = (d > t_c) | (g > t_e)
    if p.get("speckle_size", 0) > 1:
        fg = ndi.median_filter(fg.astype(np.uint8), size=p["speckle_size"]).astype(bool)
    r = max(1, int(round(p["close_frac"] * max(h, w))))
    st = ndi.generate_binary_structure(2, 1)
    fg = ndi.binary_closing(np.pad(fg, r), structure=st, iterations=r)[r:-r, r:-r]
    fg = ndi.binary_fill_holes(fg)
    labs, n = ndi.label(fg, structure=np.ones((3, 3), dtype=bool))
    info = {"bg_clusters": int(keepc.sum()), "color_thr": round(t_c, 3), "edge_thr": round(t_e, 3), "raw_share": round(float(fg.mean()), 6),
            "components_raw": int(n)}
    if not n:
        return np.zeros_like(fg), {**info, "components_kept": 0}
    sizes = ndi.sum(fg, labs, np.arange(1, n + 1))
    inner = ~band
    touches_inner = ndi.maximum(inner, labs, np.arange(1, n + 1)).astype(bool)        # a component wholly in the band: frame / tray edge
    cand = [j + 1 for j in range(n) if touches_inner[j]]
    if not cand:
        return np.zeros_like(fg), {**info, "components_kept": 0}
    big = max(sizes[j - 1] for j in cand)
    thr = max(p["min_comp_abs"] * h * w, p["min_comp_rel"] * big)
    keep = [j for j in cand if sizes[j - 1] >= thr]
    m = np.isin(labs, keep)
    return m, {**info, "components_kept": len(keep), "mask_share": round(float(m.mean()), 6)}


def localize(image_id: str, im: Image.Image, cfg: dict | None = None) -> dict:
    p = cfg or GFG
    W, H = im.size
    rgb, sx, sy = work_image(im, p["work_max_side"])
    m, info = foreground_mask(rgb, p)
    diag = {**info, "work_size": [rgb.shape[1], rgb.shape[0]]}
    if not m.any():
        return make_result(image_id, "R03", (W, H), None, "fallback_full_image:no_foreground", diagnostics=diag, cfg=p)
    if m.mean() > p["max_mask_share"]:
        return make_result(image_id, "R03", (W, H), None, "fallback_full_image:foreground_too_large", diagnostics=diag, cfg=p)
    core = RS.scale_box(RS.mask_bbox(m), sx, sy, W, H)
    diag["core_box"] = core
    box, why = RS.safe_box(core, W, H, p["margin"], p["min_area"], p["max_area"])
    if box is None:
        return make_result(image_id, "R03", (W, H), None, f"fallback_full_image:{why}", diagnostics=diag, cfg=p)
    return make_result(image_id, "R03", (W, H), box, STATUS_OK, mask=m, diagnostics=diag, cfg=p)
