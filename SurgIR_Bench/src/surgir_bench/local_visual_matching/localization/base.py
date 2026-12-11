"""The common localization record (protocol section 5.1 / 11.1). Boxes are [x0, y0, x1, y1] in original-image pixels,
end-exclusive, always inside the image. A method without a pixel mask stores mask None - nothing is invented."""
from __future__ import annotations

import numpy as np

from ...common import stable_hash

STATUS_OK = "ok"
STATUS_FIXED = "fixed_crop"
STATUS_FULL = "no_crop"


def config_hash(cfg: dict) -> str:
    return stable_hash(cfg)[:16]


def valid_box(box, W: int, H: int) -> bool:
    if box is None or len(box) != 4:
        return False
    x0, y0, x1, y1 = (int(v) for v in box)
    return 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H


def area_ratio(box, W: int, H: int) -> float:
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0) / float(W * H)


def make_result(image_id: str, method: str, size: tuple[int, int], box: list[int] | None, status: str, mask: np.ndarray | None = None,
                diagnostics: dict | None = None, model_fingerprint: dict | None = None, cfg: dict | None = None) -> dict:
    """box None -> the full image with fallback True (status says why)."""
    W, H = size
    fallback = box is None
    b = [0, 0, W, H] if fallback else [int(v) for v in box]
    if not valid_box(b, W, H):
        raise ValueError(f"{method} {image_id}: invalid box {b} for a {W} x {H} image")
    return {"image_id": image_id, "method": method, "size": [W, H], "bbox_xyxy": b, "mask": mask, "status": status, "fallback": fallback,
            "roi_area_ratio": round(area_ratio(b, W, H), 6), "roi_w": b[2] - b[0], "roi_h": b[3] - b[1],
            "quality_diagnostics": diagnostics or {}, "model_fingerprint": model_fingerprint, "config_hash": config_hash(cfg or {})}
