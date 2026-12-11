"""R04 frozen-SigLIP2 border-contrast saliency ROI (protocol section 5.6), version SAL_VERSION.

One method, fixed before any accuracy: the frozen 24 x 24 patch tokens of the whole image (last_hidden_state, per-token L2,
the image resized to 384 x 384 by the processor - exactly the Phase 10A P00 tokens, so the original-image forward pass
that the global retrieval needs anyway is reused) are compared with the tokens of the outermost grid ring (92 tokens), the
boundary-prior background:

  b_i = mean of the k = 8 largest cosine similarities between token i and the ring tokens (token i itself excluded)
  s_i = 1 - b_i                                       (high: unlike anything on the image border)
  salient_i = s_i > max(Otsu threshold of s, P95 of s over the ring tokens)
  components (8-neighbourhood on the grid) smaller than max(2 tokens, 10 % of the largest) are dropped
  empty -> fallback no_salient_tokens; > 60 % of the grid salient -> fallback no_figure_ground
  grid box -> model pixels (16 px per token) -> original pixels (x_src = x_model x W / 384, rounded outwards)
  -> roi_safety.safe_box (0.15 margin, 2 % / 90 % area)

No prompt, no text, no class name, no attention map (the pooling head's attention is not assumed to be a segmentation).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import roi_safety as RS
from .base import STATUS_OK, make_result

SAL_VERSION = "sal_v1"
SAL = {"grid": 24, "patch": 16, "model_size": 384, "ring": 1, "k": 8, "ring_pct": 95, "otsu_bins": 256, "min_comp_tokens": 2,
       "min_comp_rel": 0.10, "max_salient_share": 0.60, **RS.SAFE}


def ring_index(grid: int, width: int = 1) -> np.ndarray:
    r = np.zeros((grid, grid), dtype=bool)
    r[:width], r[-width:], r[:, :width], r[:, -width:] = True, True, True, True
    return np.flatnonzero(r.reshape(-1))


def otsu(x: np.ndarray, bins: int = 256) -> float:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return hi
    hist, edges = np.histogram(x, bins=bins, range=(lo, hi))
    c = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    return float(edges[int(np.argmax(var[:-1])) + 1])


def saliency(tokens: np.ndarray, p: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """tokens [g*g, d] L2-normalised -> (s [g*g], ring indices)."""
    p = p or SAL
    ring = ring_index(p["grid"], p["ring"])
    S = tokens.astype(np.float64) @ tokens[ring].astype(np.float64).T          # [g*g, |ring|]
    pos = {j: c for c, j in enumerate(ring)}
    for i, c in pos.items():
        S[i, c] = -np.inf                                                       # a ring token is not its own background
    k = min(p["k"], len(ring) - 1)
    top = -np.sort(-S, axis=1)[:, :k]
    return 1.0 - top.mean(axis=1), ring


def salient_mask(tokens: np.ndarray, p: dict | None = None) -> tuple[np.ndarray, dict]:
    p = p or SAL
    g = p["grid"]
    s, ring = saliency(tokens, p)
    thr = max(otsu(s, p["otsu_bins"]), float(np.percentile(s[ring], p["ring_pct"])))
    m = (s > thr).reshape(g, g)
    lab, n = ndi.label(m, structure=np.ones((3, 3), dtype=bool))
    info = {"threshold": round(thr, 6), "s_ring_median": round(float(np.median(s[ring])), 6), "s_max": round(float(s.max()), 6),
            "salient_raw": int(m.sum()), "components_raw": int(n)}
    if n:
        sizes = ndi.sum(m, lab, np.arange(1, n + 1))
        keep = [j + 1 for j in range(n) if sizes[j] >= max(p["min_comp_tokens"], p["min_comp_rel"] * sizes.max())]
        m = np.isin(lab, keep)
        info["components_kept"] = len(keep)
    info["salient_tokens"] = int(m.sum())
    info["salient_share"] = round(float(m.mean()), 6)
    return m, {**info, "saliency": s.astype(np.float32)}


def localize(image_id: str, size: tuple[int, int], tokens: np.ndarray, cfg: dict | None = None) -> dict:
    """size: the original image (W, H) whose 384 x 384 resize produced `tokens`."""
    p = cfg or SAL
    W, H = size
    m, info = salient_mask(tokens, p)
    sal = info.pop("saliency")
    diag = dict(info)
    if not m.any():
        return make_result(image_id, "R04", size, None, "fallback_full_image:no_salient_tokens", diagnostics=diag, cfg=p) | {"saliency": sal}
    if m.mean() > p["max_salient_share"]:
        return make_result(image_id, "R04", size, None, "fallback_full_image:no_figure_ground", diagnostics=diag, cfg=p) | {"saliency": sal}
    r0, c0, r1, c1 = *np.argwhere(m).min(0), *(np.argwhere(m).max(0) + 1)
    P = p["patch"]
    model_box = [int(c0) * P, int(r0) * P, int(c1) * P, int(r1) * P]
    core = RS.scale_box(model_box, W / float(p["model_size"]), H / float(p["model_size"]), W, H)
    diag.update(grid_box=[int(c0), int(r0), int(c1), int(r1)], core_box=core)
    box, why = RS.safe_box(core, W, H, p["margin"], p["min_area"], p["max_area"])
    if box is None:
        return make_result(image_id, "R04", size, None, f"fallback_full_image:{why}", diagnostics=diag, cfg=p) | {"saliency": sal}
    return make_result(image_id, "R04", size, box, STATUS_OK, mask=m, diagnostics=diag, cfg=p) | {"saliency": sal}
