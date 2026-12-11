"""ROI safety shared by R03-R05 (protocol section 5.8): the frozen P02 rule of retrieval/stage2.roi_box without its
holder merge - core box + round(0.15 x longer side) on every side, clipped to the image; a box under 2 % or over 90 % of
the image falls back to the full image. Also exact box transforms (rescaling, lossless right-angle rotation)."""
from __future__ import annotations

import math

import numpy as np

SAFE = {"margin": 0.15, "min_area": 0.02, "max_area": 0.90}


def mask_bbox(mask: np.ndarray) -> list[int] | None:
    """Tight end-exclusive box of a boolean mask, None when empty."""
    if mask is None or not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def safe_box(core: list[int] | None, W: int, H: int, margin: float = SAFE["margin"], min_area: float = SAFE["min_area"],
             max_area: float = SAFE["max_area"]) -> tuple[list[int] | None, str]:
    """Same arithmetic as stage2.roi_box (tests): margin m = round(margin x longer side of the core box)."""
    if core is None:
        return None, "no_foreground"
    x0, y0, x1, y1 = core
    m = int(round(margin * max(x1 - x0, y1 - y0)))
    box = [max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)]
    area = (box[2] - box[0]) * (box[3] - box[1]) / float(W * H)
    if area < min_area:
        return None, "box_too_small"
    if area > max_area:
        return None, "box_too_large"
    return box, "ok"


def scale_box(box: list[int], sx: float, sy: float, W: int, H: int) -> list[int]:
    """A box on a rescaled grid (x_src = x * sx) back to the source, rounded outwards and clipped."""
    x0, y0, x1, y1 = box
    return [max(0, int(math.floor(x0 * sx + 1e-9))), max(0, int(math.floor(y0 * sy + 1e-9))),
            min(W, int(math.ceil(x1 * sx - 1e-9))), min(H, int(math.ceil(y1 * sy - 1e-9)))]


def rotate_box(box: list[int], W: int, H: int, angle: int) -> list[int]:
    """Box of an upright W x H image after PIL's lossless counter-clockwise rotation (stage2.rotate) by `angle`."""
    x0, y0, x1, y1 = box
    if angle == 0:
        return [x0, y0, x1, y1]
    if angle == 90:                               # (x, y) -> (y, W - 1 - x)
        return [y0, W - x1, y1, W - x0]
    if angle == 180:                              # (x, y) -> (W - 1 - x, H - 1 - y)
        return [W - x1, H - y1, W - x0, H - y0]
    if angle == 270:                              # (x, y) -> (H - 1 - y, x)
        return [H - y1, x0, H - y0, x1]
    raise ValueError(angle)


def rotated_size(W: int, H: int, angle: int) -> tuple[int, int]:
    return (H, W) if angle in (90, 270) else (W, H)
