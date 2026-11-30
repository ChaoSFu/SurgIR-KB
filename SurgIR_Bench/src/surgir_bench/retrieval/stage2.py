"""Retrieval diagnostics, stage 2 (ranking side, never reads ground truth): building blocks for
R5 rotation-aware references, R6 safe ROI crops of the top view, R7 the full 901-image gallery, R8 gallery-based
hubness calibration and R9 semantic candidate rescue from cached E1 zero-shot answers.

* Rotation: lossless right-angle transposes of a reference image (no interpolation, no flip); per original reference
  the best of its orientations is kept, so one reference can never occupy more than one candidate slot.
* Safe ROI: the fg_v1 mask is used only to place a bounding box; the crop keeps every original RGB pixel inside it
  (nothing is painted over). Ring handles rest on the cyan tray holder and reflect it, so fg_v1 misses them; when the
  instrument box overlaps the holder, the box therefore also takes in the holder's bounding box (v2). Unreliable boxes
  fall back to the full image.
* Hubness: h(r) = mean of the k largest per-type similarities between r and the references of OTHER types (per type
  the max first, so types with many references do not count more); corrected = raw - lambda * h(r).
* Semantic rescue: E1's free-text answer is mapped to KB types and families with the SurgIR-KB taxonomy only
  (type names, aliases, match / require / exclude patterns, name rewrites, family fallbacks) - never with the
  benchmark's GT label mapping. Candidate pools keep a fixed size.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image

ROTATIONS = (0, 90, 180, 270)                   # counter-clockwise degrees
_TRANSPOSE = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}
ROT_VERSION = "rot_lossless_v1"
ROI_VERSION = "safe_roi_v2"
ROI = {"margin": 0.15, "min_area": 0.02, "max_area": 0.90}
HOLDER = {"hue": [170, 205], "min_sat": 0.55, "min_val": 0.55, "min_area": 0.01}


# ----------------------------------------------------------------------------- rotation
def rotate(im: Image.Image, angle: int) -> Image.Image:
    """Lossless counter-clockwise rotation by a right angle (pixel permutation only)."""
    if angle == 0:
        return im.copy()
    if angle not in _TRANSPOSE:
        raise ValueError(f"angle must be one of {ROTATIONS}")
    return im.transpose(_TRANSPOSE[angle])


def rotation_max(S_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S_rot: [queries, references, n_angles] -> (best score per reference, index of the best angle)."""
    a = np.argmax(S_rot, axis=2)
    return np.take_along_axis(S_rot, a[..., None], axis=2)[..., 0], a


# ----------------------------------------------------------------------------- safe ROI
def _bbox(m: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def holder_mask(im: Image.Image, p: dict | None = None) -> np.ndarray | None:
    """The cyan tray holder: its largest component plus any piece at least 20% as large (an instrument lying across the
    holder splits it), or None when there is no holder-sized component."""
    from scipy import ndimage as ndi
    p = p or HOLDER
    hsv = np.asarray(im.convert("RGB").convert("HSV")).astype(np.float32) / 255.0
    m = (hsv[..., 0] * 360 >= p["hue"][0]) & (hsv[..., 0] * 360 <= p["hue"][1]) & (hsv[..., 1] >= p["min_sat"]) & (hsv[..., 2] >= p["min_val"])
    lab, n = ndi.label(m)
    if not n:
        return None
    sizes = ndi.sum(m, lab, range(1, n + 1))
    if sizes.max() < p["min_area"] * m.size:
        return None
    keep = [j + 1 for j, z in enumerate(sizes) if z >= 0.2 * sizes.max()]
    return np.isin(lab, keep)


def roi_box(mask: np.ndarray | None, margin: float = ROI["margin"], min_area: float = ROI["min_area"],
            max_area: float = ROI["max_area"], holder: np.ndarray | None = None) -> tuple[list[int] | None, str]:
    """Bounding box of the mask (plus the holder's box when they overlap) expanded by `margin` x its longer side,
    clipped to the image; None + reason if unreliable."""
    if mask is None or not mask.any():
        return None, "no_foreground"
    h, w = mask.shape
    x0, y0, x1, y1 = _bbox(mask)
    if holder is not None and holder.any():
        hx0, hy0, hx1, hy1 = _bbox(holder)
        if x0 < hx1 and hx0 < x1 and y0 < hy1 and hy0 < y1:        # the instrument rests on the holder
            x0, y0, x1, y1 = min(x0, hx0), min(y0, hy0), max(x1, hx1), max(y1, hy1)
    m = int(round(margin * max(x1 - x0, y1 - y0)))
    box = [max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)]
    area = (box[2] - box[0]) * (box[3] - box[1]) / float(w * h)
    if area < min_area:
        return None, "box_too_small"
    if area > max_area:
        return None, "box_too_large"
    return box, "ok"


def safe_roi(im: Image.Image, mask: np.ndarray | None, holder: np.ndarray | None = None, **kw) -> tuple[Image.Image, dict]:
    """Crop of the original RGB image (unchanged pixels) or the full image when the box is unreliable."""
    box, why = roi_box(mask, holder=holder, **kw)
    if box is None:
        return im.convert("RGB").copy(), {"status": "fallback_full_image", "reason": why, "box": None}
    return im.convert("RGB").crop(tuple(box)), {"status": "ok", "reason": "ok", "box": box,
                                               "area": round((box[2] - box[0]) * (box[3] - box[1]) / float(im.width * im.height), 4)}


# ----------------------------------------------------------------------------- hubness
def hubness(G: np.ndarray, ref_types: list[str], k: int = 10) -> np.ndarray:
    """Per reference: mean of the k largest similarities to OTHER types (each type's best reference counted once)."""
    S = G @ G.T
    types = sorted(set(ref_types))
    col = np.array([types.index(t) for t in ref_types])
    T = np.full((len(ref_types), len(types)), -np.inf)
    for j in range(len(types)):
        T[:, j] = S[:, col == j].max(axis=1)
    T[np.arange(len(ref_types)), col] = -np.inf            # its own type (incl. itself) is excluded
    kk = min(k, len(types) - 1)
    top = -np.sort(-T, axis=1)[:, :kk]
    return top.mean(axis=1)


def calibrate(S: np.ndarray, h: np.ndarray, lam: float) -> np.ndarray:
    return S - lam * h[None, :]


# ----------------------------------------------------------------------------- KB naming (taxonomy only)
class KBNamer:
    """Maps free-text instrument names to gallery types / KB families with the SurgIR-KB taxonomy alone."""

    def __init__(self, taxonomy: dict, descriptions: dict[str, dict], gallery_types: set[str]):
        self.rewrites = [(re.compile(a, re.I), b) for a, b in taxonomy.get("name_rewrites") or []]
        self.fallback = [(re.compile(p, re.I), f) for p, f in taxonomy.get("family_fallback") or []]
        self.types = []
        self.names: dict[str, str] = {}
        for x in taxonomy["types"]:
            t = "type:" + x["id"]
            if t not in gallery_types:
                continue
            rx = {k: re.compile(x[k], re.I) for k in ("match", "require", "exclude") if x.get(k)}
            self.types.append((t, rx))
            d = descriptions.get(t) or {}
            for n in [x.get("name"), *(x.get("aliases") or []), d.get("canonical_name"), *(d.get("aliases") or [])]:
                if n:
                    self.names.setdefault(self.norm(n), t)
        self.family = {t: (descriptions.get(t) or {}).get("family") for t in gallery_types}

    def norm(self, text: str) -> str:
        s = str(text or "").replace("_", " ").replace("&", " and ").lower()
        for rx, rep in self.rewrites:
            s = rx.sub(rep, s)
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9/\- ]", " ", s)).strip()

    def type_of(self, text: str | None) -> tuple[str | None, str]:
        s = self.norm(text)
        if not s or s == "unknown":
            return None, "empty"
        if s in self.names:
            return self.names[s], "name"
        hits = [t for t, rx in self.types if "match" in rx and rx["match"].search(s)
                and ("require" not in rx or rx["require"].search(s)) and not ("exclude" in rx and rx["exclude"].search(s))]
        if len(hits) == 1:
            return hits[0], "rule"
        return None, "ambiguous" if hits else "no_match"

    def family_of(self, l2: str | None, l1: str | None) -> tuple[str | None, str]:
        t, _ = self.type_of(l2)
        if t:
            return self.family.get(t), "from_type"
        for text, src in ((l2, "l2_fallback"), (l1, "l1_fallback")):
            s = self.norm(text)
            for rx, fam in self.fallback:
                if s and rx.search(s):
                    return fam, src
        return None, "none"


# ----------------------------------------------------------------------------- fixed-size candidate pools
def rescue_type(visual: list[str], e1_type: str | None, n: int = 5) -> list[dict]:
    """R9a: 4 visual candidates + E1's type; the visual top-n unchanged when E1's type is already in it or unmapped."""
    if not e1_type or e1_type in visual[:n]:
        return [{"type_id": t, "source": "visual"} for t in visual[:n]]
    return [{"type_id": t, "source": "visual"} for t in visual[:n - 1]] + [{"type_id": e1_type, "source": "e1_type"}]


def rescue_family_type(visual: list[str], e1_type: str | None, e1_family: str | None, family_of: dict[str, str],
                       n: int = 5, n_visual: int = 3) -> list[dict]:
    """R9b: 3 unconstrained visual + the best-ranked unselected visual candidate of E1's family + E1's type;
    duplicates removed and empty slots filled in visual order. No family is ever filtered out."""
    pool: list[dict] = []
    seen: set[str] = set()

    def add(t, src):
        if t and t not in seen and len(pool) < n:
            pool.append({"type_id": t, "source": src})
            seen.add(t)

    for t in visual[:n_visual]:
        add(t, "visual")
    if e1_family:
        add(next((t for t in visual if family_of.get(t) == e1_family and t not in seen), None), "e1_family")
    add(e1_type, "e1_type")
    for t in visual:
        add(t, "visual_fill")
    return pool
