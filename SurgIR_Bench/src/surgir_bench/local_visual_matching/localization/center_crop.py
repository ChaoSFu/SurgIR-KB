"""R01 fixed centre crop and the area-matched centre crop (diagnostic, protocol section 5.3).

R01: the central round(0.8 W) x round(0.8 H) rectangle, offset floor((W - w) / 2), floor((H - h) / 2); no fallback.
AMC-Rxx: for an automatic ROI of size w x h, the w x h rectangle at the image centre (same area ratio and aspect ratio by
construction; it can never leave the image because w <= W and h <= H); a full-image ROI gives the full image.
"""
from __future__ import annotations

from .base import STATUS_FIXED, make_result

CENTER = {"frac": 0.8}


def center_box(W: int, H: int, frac: float = CENTER["frac"]) -> list[int]:
    w, h = max(1, int(round(frac * W))), max(1, int(round(frac * H)))
    x0, y0 = (W - w) // 2, (H - h) // 2
    return [x0, y0, x0 + w, y0 + h]


def area_matched_box(W: int, H: int, roi: list[int]) -> list[int]:
    w, h = roi[2] - roi[0], roi[3] - roi[1]
    if not (0 < w <= W and 0 < h <= H):
        raise ValueError(f"ROI {roi} does not fit a {W} x {H} image")
    x0, y0 = (W - w) // 2, (H - h) // 2
    return [x0, y0, x0 + w, y0 + h]


def localize_center(image_id: str, size: tuple[int, int], cfg: dict | None = None) -> dict:
    cfg = cfg or CENTER
    W, H = size
    return make_result(image_id, "R01", size, center_box(W, H, cfg["frac"]), STATUS_FIXED, cfg=cfg)


def localize_area_matched(image_id: str, size: tuple[int, int], roi_result: dict) -> dict:
    W, H = size
    if roi_result["fallback"]:
        r = make_result(image_id, f"AMC-{roi_result['method']}", size, None, "fallback_full_image:source_roi_fallback",
                        cfg={"of": roi_result["method"]})
        return r
    b = area_matched_box(W, H, roi_result["bbox_xyxy"])
    return make_result(image_id, f"AMC-{roi_result['method']}", size, b, STATUS_FIXED, cfg={"of": roi_result["method"]},
                       diagnostics={"source_box": roi_result["bbox_xyxy"]})
