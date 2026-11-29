"""Training-free instrument foreground extraction for retrieval diagnostics (no learned model, no labels).

Query photos (UFG-SIC trays): the tray is blue, the 3D-printed holder cyan, tray shadows dark; the instrument is bare
steel or gold. A pixel is foreground when its blue excess relative to its brightness is low and it is not dark:

    ratio = (B - (R + G) / 2) / max(mean(R, G, B), 0.05)        foreground: ratio < tau_view and mean >= dark_min

Measured on a few dev images (label-free): tray 0.25-0.6, holder ~0.9, bare metal and gold <= 0. Top views (whole
instrument, blue reflections on the rings) use a looser cut than side views (working-end close-ups on a paler tray).
Catalogue references (white or studio-grey backgrounds): foreground = max channel distance from the border median.

Cleanup: opening + closing, then connected components; components entirely inside the image's border band are
dropped (tray edges), small ones are dropped. The crop is the bounding box of what is kept plus a margin; outside the
dilated mask the image is painted white like a catalogue background (`whiten`). An empty mask returns the image
unchanged with status `no_foreground`. Every threshold is fixed here and recorded with FG_VERSION.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

FG_VERSION = "fg_v1"
PARAMS = {
    "query": {"tau": {"topCam": 0.30, "sideView": 0.12}, "dark_min": 0.22, "open": 2, "close": 3,
              "keep_frac": {"topCam": 0.05, "sideView": 0.25}, "min_area": 500, "border_band": 0.03, "pad": 0.05, "dilate": 6},
    "reference": {"dist_min": 0.10, "open": 1, "close": 2, "keep_frac": 0.02, "min_area": 50, "border_band": 0.0,
                  "pad": 0.03, "dilate": 3},
}


def _rgb(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB")).astype(np.float32) / 255.0


def _clean(fg: np.ndarray, n_open: int, n_close: int, keep_frac: float, min_area: int, band: float) -> np.ndarray:
    if n_open:
        fg = ndi.binary_opening(fg, iterations=n_open)
    if n_close:
        fg = ndi.binary_closing(fg, iterations=n_close)
    lab, n = ndi.label(fg)
    if not n:
        return np.zeros_like(fg, dtype=bool)
    idx = np.arange(1, n + 1)
    sizes = ndi.sum(fg, lab, idx)
    h, w = fg.shape
    bh, bw = int(round(band * h)), int(round(band * w))
    keep = []
    for (sl, size, j) in zip(ndi.find_objects(lab), sizes, idx):
        if size < max(keep_frac * sizes.max(), min_area):
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if band and (y1 <= bh or y0 >= h - bh or x1 <= bw or x0 >= w - bw):
            continue                                   # lies entirely in the border band: tray edge, not instrument
        keep.append(j)
    return np.isin(lab, keep)


def query_mask(im: Image.Image, view: str, p: dict | None = None) -> np.ndarray:
    p = p or PARAMS["query"]
    rgb = _rgb(im)
    inten = rgb.mean(-1)
    ratio = (rgb[..., 2] - rgb[..., :2].mean(-1)) / np.maximum(inten, 0.05)
    fg = (ratio < p["tau"][view]) & (inten >= p["dark_min"])
    return _clean(fg, p["open"], p["close"], p["keep_frac"][view], p["min_area"], p["border_band"])


def reference_mask(im: Image.Image, p: dict | None = None) -> np.ndarray:
    p = p or PARAMS["reference"]
    rgb = _rgb(im)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    fg = np.abs(rgb - bg).max(-1) > p["dist_min"]
    return _clean(fg, p["open"], p["close"], p["keep_frac"], p["min_area"], p["border_band"])


def crop_to_mask(im: Image.Image, mask: np.ndarray, pad: float, dilate: int, whiten: bool = True) -> tuple[Image.Image, dict]:
    if not mask.any():
        return im, {"status": "no_foreground", "box": None, "fg_share": 0.0}
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    m = int(round(pad * max(x1 - x0, y1 - y0)))
    box = [max(0, x0 - m), max(0, y0 - m), min(im.width, x1 + m), min(im.height, y1 + m)]
    src = im.convert("RGB")
    if whiten:
        md = ndi.binary_dilation(mask, iterations=dilate) if dilate else mask
        src = Image.fromarray(np.where(md[..., None], np.asarray(src), 255).astype(np.uint8))
    return src.crop(tuple(box)), {"status": "ok", "box": box, "fg_share": round(float(mask.mean()), 4)}


def foreground(im: Image.Image, kind: str, view: str | None = None, whiten: bool = True) -> tuple[Image.Image, dict]:
    """kind: 'query' (view topCam | sideView) or 'reference'. -> (cropped image, info)."""
    if kind == "query":
        p = PARAMS["query"]
        return crop_to_mask(im, query_mask(im, view, p), p["pad"], p["dilate"], whiten)
    if kind == "reference":
        p = PARAMS["reference"]
        return crop_to_mask(im, reference_mask(im, p), p["pad"], p["dilate"], whiten)
    raise ValueError("kind must be 'query' or 'reference'")
