"""Training-free part ROIs for Next Generation phase 2 (structure-aware matching). No learned model, no labels.

Every threshold is fixed here, before any matching result, and recorded with ROI_VERSION. A part that cannot be
located gets a status other than "ok"; callers treat it as missing evidence, never as negative evidence.

* Catalogue images (KB global views, white or studio-grey background): the handle of a ring-handled instrument is
  located by its two finger rings. The fg_v1 reference mask is hole-filled; every enclosed background region that is
  large and compact enough is a ring candidate. Exactly two candidates give the handle box (their union, padded by
  half the mean ring side); no, one or more than two candidates give no box (status no_ring / one_ring / many_rings).
  The KB has no official handle close-ups, so this is the only handle source on the KB side.
* Query top views (UFG-SIC trays): ring handles rest on the cyan holder. The instrument mask (fg_v1, top view) and the
  holder (safe_roi_v2 holder mask) give the layout: the instrument side of the holder is the side with more instrument
  pixels. The working-end box covers the instrument pixels on that side whose horizontal distance from the holder
  band is at least `far_frac` of the largest one. The handle box is the holder band widened by `handle_widen` holder
  widths towards the instrument side and by `handle_back` holder widths away from it; it is only given when the
  instrument stays on one side of the holder (status crosses_holder otherwise: thumb forceps lie across it).
* Query side views are working-end close-ups by acquisition design; they are used whole, never cropped here.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .foreground import query_mask, reference_mask
from .stage2 import holder_mask

ROI_VERSION = "part_roi_v1"
RING = {"min_hole_img": 0.004, "min_hole_fg": 0.02, "max_aspect": 3.0, "min_fill": 0.45, "pad": 0.5}
TOP = {"far_frac": 0.75, "pad": 0.25, "min_side": 96, "cross_ratio": 0.25, "handle_widen": 1.5, "handle_back": 0.5}


def _clip(box, w: int, h: int) -> list[int]:
    x0, y0, x1, y1 = box
    return [int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1))]


def _pad(box, pad: float, min_side: int, w: int, h: int) -> list[int]:
    """Pad by `pad` x the longer side on every side, then widen to at least `min_side` around the centre."""
    x0, y0, x1, y1 = box
    m = pad * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = max((x1 - x0) / 2, min_side / 2), max((y1 - y0) / 2, min_side / 2)
    return _clip((cx - hx, cy - hy, cx + hx, cy + hy), w, h)


def ring_candidates(mask: np.ndarray, p: dict | None = None) -> list[list[int]]:
    """Boxes [x0, y0, x1, y1] of enclosed background regions that look like finger rings."""
    p = p or RING
    filled = ndi.binary_fill_holes(mask)
    holes = filled & ~mask
    lab, n = ndi.label(holes)
    if not n:
        return []
    H, W = mask.shape
    fg_area = max(int(filled.sum()), 1)
    out = []
    for j, sl in enumerate(ndi.find_objects(lab), 1):
        a = int((lab[sl] == j).sum())
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if a < p["min_hole_img"] * H * W or a < p["min_hole_fg"] * fg_area:
            continue
        if max(h, w) / max(min(h, w), 1) > p["max_aspect"] or a / float(h * w) < p["min_fill"]:
            continue
        out.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop])
    return out


def ring_pair(im: Image.Image, p: dict | None = None) -> dict:
    """Handle box of a catalogue image from exactly two finger rings."""
    p = p or RING
    mask = reference_mask(im)
    if not mask.any():
        return {"status": "no_foreground", "box": None, "rings": []}
    rings = ring_candidates(mask, p)
    if len(rings) != 2:
        return {"status": {0: "no_ring", 1: "one_ring"}.get(len(rings), "many_rings"), "box": None, "rings": rings}
    x0 = min(r[0] for r in rings); y0 = min(r[1] for r in rings); x1 = max(r[2] for r in rings); y1 = max(r[3] for r in rings)
    side = np.mean([max(r[2] - r[0], r[3] - r[1]) for r in rings])
    m = p["pad"] * side
    return {"status": "ok", "box": _clip((x0 - m, y0 - m, x1 + m, y1 + m), im.width, im.height), "rings": rings}


def query_top_rois(im: Image.Image, p: dict | None = None) -> dict:
    """Working-end and handle boxes of a query top view from the instrument mask and the cyan holder."""
    p = p or TOP
    im = im.convert("RGB")
    W, H = im.size
    mask = query_mask(im, "topCam")
    holder = holder_mask(im)
    none = lambda s: {"status": s, "box": None}  # noqa: E731
    if holder is None:
        return {"working_end": none("no_holder"), "handle": none("no_holder"), "layout": None}
    if not mask.any():
        return {"working_end": none("no_foreground"), "handle": none("no_foreground"), "layout": None}
    hys, hxs = np.nonzero(holder)
    hx0, hx1, hy0, hy1 = int(hxs.min()), int(hxs.max()) + 1, int(hys.min()), int(hys.max()) + 1
    hw = hx1 - hx0
    ys, xs = np.nonzero(mask)
    right, left = xs >= hx1, xs < hx0
    n_r, n_l = int(right.sum()), int(left.sum())
    if not n_r and not n_l:
        return {"working_end": none("on_holder_only"), "handle": none("on_holder_only"), "layout": None}
    side = "right" if n_r >= n_l else "left"
    sel = right if side == "right" else left
    dist = (xs - hx1) if side == "right" else (hx0 - xs)
    d = np.where(sel, dist, -1)
    far = sel & (d >= p["far_frac"] * d.max())
    fx, fy = xs[far], ys[far]
    we = {"status": "ok", "box": _pad((int(fx.min()), int(fy.min()), int(fx.max()) + 1, int(fy.max()) + 1), p["pad"], p["min_side"], W, H)}
    crosses = min(n_r, n_l) >= p["cross_ratio"] * max(n_r, n_l)
    if crosses:
        handle = none("crosses_holder")
    else:
        wx0 = hx0 - (p["handle_back"] if side == "right" else p["handle_widen"]) * hw
        wx1 = hx1 + (p["handle_widen"] if side == "right" else p["handle_back"]) * hw
        handle = {"status": "ok", "box": _clip((wx0, hy0, wx1, hy1), W, H)}
    layout = {"side": side, "n_right": n_r, "n_left": n_l, "holder_box": [hx0, hy0, hx1, hy1]}
    return {"working_end": we, "handle": handle, "layout": layout}


def crop(im: Image.Image, box) -> Image.Image:
    return im.convert("RGB").crop(tuple(int(v) for v in box))
