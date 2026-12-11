"""Label-free localization diagnostics (protocol section 6). Nothing here is ground truth: the "truncation proxy" compares
an ROI with another image-derived mask, and occupancy needs the method's own mask (NOT_AVAILABLE otherwise)."""
from __future__ import annotations

import math

import numpy as np

NA = "NOT_AVAILABLE"


def iou(a: list[int], b: list[int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def mask_outside_share(mask: np.ndarray, box: list[int]) -> float | None:
    """Share of a full-resolution mask's pixels outside `box` (None for an empty mask)."""
    if mask is None or not mask.any():
        return None
    x0, y0, x1, y1 = box
    inside = mask[y0:y1, x0:x1].sum()
    return float(1.0 - inside / mask.sum())


def occupancy(mask: np.ndarray | None, box: list[int], size: tuple[int, int]):
    """Share of the ROI covered by the method's own mask; the mask may be on a coarser grid (scaled box)."""
    if mask is None:
        return NA
    W, H = size
    h, w = mask.shape
    sx, sy = w / float(W), h / float(H)
    x0, y0 = int(math.floor(box[0] * sx)), int(math.floor(box[1] * sy))
    x1, y1 = max(x0 + 1, int(math.ceil(box[2] * sx))), max(y0 + 1, int(math.ceil(box[3] * sy)))
    return round(float(mask[y0:y1, x0:x1].mean()), 6)


def summary(results: list[dict]) -> dict:
    """Per method: successful crop / fallback rates, ROI area and size quantiles, box validity, crop centre and scale."""
    if not results:
        return {}
    area = np.array([r["roi_area_ratio"] for r in results])
    fb = [r for r in results if r["fallback"]]
    reasons: dict[str, int] = {}
    for r in fb:
        reasons[r["status"]] = reasons.get(r["status"], 0) + 1
    cx = np.array([((r["bbox_xyxy"][0] + r["bbox_xyxy"][2]) / 2) / r["size"][0] for r in results])
    cy = np.array([((r["bbox_xyxy"][1] + r["bbox_xyxy"][3]) / 2) / r["size"][1] for r in results])
    scale = np.sqrt(area)
    occ = [r.get("occupancy") for r in results if isinstance(r.get("occupancy"), float)]
    q = lambda x: [round(float(v), 4) for v in np.percentile(x, [10, 25, 50, 75, 90])]  # noqa: E731
    return {"n": len(results), "successful_crop": sum(not r["fallback"] and r["roi_area_ratio"] < 1.0 for r in results),
            "fallback": len(fb), "fallback_rate": round(len(fb) / len(results), 4), "fallback_reasons": reasons,
            "roi_area_q10_25_50_75_90": q(area), "roi_area_median_cropped": round(float(np.median(area[area < 1.0])), 4) if (area < 1.0).any() else None,
            "roi_w_median": int(np.median([r["roi_w"] for r in results])), "roi_h_median": int(np.median([r["roi_h"] for r in results])),
            "crop_center_x_median": round(float(np.median(cx)), 4), "crop_center_y_median": round(float(np.median(cy)), 4),
            "crop_scale_median": round(float(np.median(scale)), 4), "invalid_or_empty_roi": sum(r["roi_w"] <= 0 or r["roi_h"] <= 0 for r in results),
            "occupancy_median": round(float(np.median(occ)), 4) if occ else NA,
            "boundary_touching_roi": sum(r["bbox_xyxy"][0] == 0 or r["bbox_xyxy"][1] == 0 or r["bbox_xyxy"][2] == r["size"][0]
                                         or r["bbox_xyxy"][3] == r["size"][1] for r in results if not r["fallback"])}
