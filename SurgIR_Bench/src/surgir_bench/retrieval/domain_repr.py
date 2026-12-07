"""Domain-reducing whole-instrument representations for Next Generation phase 3B (no learned model, no labels).

Every parameter is fixed here before any run and recorded with REPR_VERSION. No representation stretches the
instrument: images keep their aspect ratio and are padded to a square before the encoder's own resize.

* G1 grayscale: luminance (PIL "L"), replicated to three channels.
* G2 edges: grayscale, resized so the longer side is EDGE["long_side"] px (aspect kept), Gaussian blur, Sobel gradient
  magnitude divided by its EDGE["pct"] percentile and clipped to [0, 1], drawn as dark lines on white (1 - magnitude).
* G3 silhouette and geometry: the existing fg_v1 reference mask (retrieval/foreground.py) with its holes filled is the
  silhouette of the whole instrument (rings and line-drawing interiors filled alike, so photos and drawings give the same
  kind of shape). Descriptors, all invariant to position, scale, rotation and reflection:
    aspect   - width / length in the principal-axis frame (log in the distance);
    profile  - PROFILE_BINS widths along the major axis, each divided by the length; compared in both directions;
    contour  - solidity (area / convex-hull area), fill (area / principal-frame box area), 7 log-scaled Hu moments.
  Distance = mean of the three block distances, each divided by its median over all pairs of the reference pool
  (contour features z-scored over the same pool). The pool statistics use no labels.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .foreground import reference_mask

REPR_VERSION = "domain_repr_v1"
EDGE = {"long_side": 768, "sigma": 1.5, "pct": 99.0}
PROFILE_BINS = 32
MAX_POINTS = 60000


def grayscale(im: Image.Image) -> Image.Image:
    return im.convert("L").convert("RGB")


def edge_map(im: Image.Image, p: dict | None = None) -> Image.Image:
    p = p or EDGE
    g = im.convert("L")
    s = p["long_side"] / max(g.size)
    g = g.resize((max(1, round(g.width * s)), max(1, round(g.height * s))), Image.BICUBIC)
    x = ndi.gaussian_filter(np.asarray(g, dtype=np.float32) / 255.0, p["sigma"])
    mag = np.hypot(ndi.sobel(x, axis=0), ndi.sobel(x, axis=1))
    top = float(np.percentile(mag, p["pct"]))
    mag = np.clip(mag / top, 0, 1) if top > 0 else np.zeros_like(mag)
    return Image.fromarray(((1.0 - mag) * 255).astype(np.uint8)).convert("RGB")


def silhouette(im: Image.Image) -> tuple[np.ndarray, str]:
    m = reference_mask(im.convert("RGB"))
    if not m.any():
        return m, "no_foreground"
    return ndi.binary_fill_holes(m), "ok"


def _hu(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    x, y = xs.astype(np.float64), ys.astype(np.float64)
    m00 = float(len(x))
    xc, yc = x.mean(), y.mean()
    dx, dy = x - xc, y - yc

    def eta(p, q):
        return float(np.sum(dx ** p * dy ** q)) / m00 ** (1 + (p + q) / 2)

    n20, n02, n11, n30, n03, n21, n12 = eta(2, 0), eta(0, 2), eta(1, 1), eta(3, 0), eta(0, 3), eta(2, 1), eta(1, 2)
    h = [n20 + n02,
         (n20 - n02) ** 2 + 4 * n11 ** 2,
         (n30 - 3 * n12) ** 2 + (3 * n21 - n03) ** 2,
         (n30 + n12) ** 2 + (n21 + n03) ** 2,
         (n30 - 3 * n12) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2) + (3 * n21 - n03) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2),
         (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2) + 4 * n11 * (n30 + n12) * (n21 + n03),
         (3 * n21 - n03) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2) - (n30 - 3 * n12) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2)]
    h = np.array(h)
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)


def descriptors(mask: np.ndarray) -> dict:
    """Shape descriptors of a filled silhouette (see the module docstring)."""
    from scipy.spatial import ConvexHull
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    if len(pts) > MAX_POINTS:
        pts = pts[np.linspace(0, len(pts) - 1, MAX_POINTS).astype(int)]
    c = pts - pts.mean(0)
    w, v = np.linalg.eigh(np.cov(c.T))
    major, minor = v[:, int(np.argmax(w))], v[:, int(np.argmin(w))]
    a, b = c @ major, c @ minor
    length, width = float(a.max() - a.min()), float(b.max() - b.min())
    edges = np.linspace(a.min(), a.max() + 1e-9, PROFILE_BINS + 1)
    idx = np.clip(np.digitize(a, edges) - 1, 0, PROFILE_BINS - 1)
    lo = np.full(PROFILE_BINS, np.inf)
    hi = np.full(PROFILE_BINS, -np.inf)
    np.minimum.at(lo, idx, b)
    np.maximum.at(hi, idx, b)
    prof = np.where(np.isfinite(lo), hi - lo, 0.0) / max(length, 1.0)
    area = float(mask.sum())
    bnd = mask & ~ndi.binary_erosion(mask)
    by, bx = np.nonzero(bnd)
    try:
        hull = ConvexHull(np.stack([bx, by], 1).astype(np.float64)).volume
    except Exception:                                   # degenerate (collinear) outline
        hull = area
    return {"aspect": width / max(length, 1.0), "profile": prof, "solidity": area / max(hull, 1.0),
            "fill": area / max(length * width, 1.0), "hu": _hu(mask), "length_px": length}


def contour_vector(d: dict) -> np.ndarray:
    return np.concatenate([[d["solidity"], d["fill"]], d["hu"]])


class ShapeMetric:
    """Block-normalised descriptor distance; statistics from the reference pool only (no labels)."""

    def __init__(self, pool: list[dict]):
        C = np.stack([contour_vector(d) for d in pool])
        self.mu, self.sd = C.mean(0), C.std(0) + 1e-9
        n = len(pool)
        rng = np.random.default_rng(0)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if len(pairs) > 50000:
            pairs = [pairs[k] for k in rng.choice(len(pairs), 50000, replace=False)]
        raw = np.array([self._raw(pool[i], pool[j]) for i, j in pairs]) if pairs else np.ones((1, 3))
        self.scale = np.maximum(np.median(raw, axis=0), 1e-9)

    def _raw(self, p: dict, q: dict) -> np.ndarray:
        da = abs(np.log(max(p["aspect"], 1e-6)) - np.log(max(q["aspect"], 1e-6)))
        dp = min(np.linalg.norm(p["profile"] - q["profile"]), np.linalg.norm(p["profile"] - q["profile"][::-1]))
        dc = np.linalg.norm((contour_vector(p) - self.mu) / self.sd - (contour_vector(q) - self.mu) / self.sd) if hasattr(self, "mu") else 0.0
        return np.array([da, dp, dc])

    def distance(self, p: dict, q: dict) -> float:
        return float(np.mean(self._raw(p, q) / self.scale))
