"""Stage 2: axial part proposals (PCA of a foreground mask), square affine crops from the original pixels, semantic roles.

PCA gives a geometric direction only. END_A is the end with the smaller projection on the (sign-fixed) major axis. A crop
is a square in the rotated frame, side = interval length incl. margins, centred on the axis; pixels are sampled directly
from the original-resolution image (rotation only, no intermediate rescaling); outside the image = the image's border
median colour. The frozen processor then resizes the crop to 384 x 384.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

REGIONS = ("END_A", "CENTER", "END_B")


def border_median(im: Image.Image, frac: float = 0.04) -> tuple[int, int, int]:
    a = np.asarray(im.convert("RGB"))
    h, w = a.shape[:2]
    b = max(1, int(round(frac * min(h, w))))
    band = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    return tuple(int(x) for x in np.median(band, axis=0))


def mask_points(mask: np.ndarray, sx: float, sy: float) -> np.ndarray:
    r, c = np.nonzero(mask)
    return np.stack([(c + 0.5) * sx, (r + 0.5) * sy], axis=1)


def fix_sign(u: np.ndarray) -> np.ndarray:
    if u[0] < -1e-12 or (abs(u[0]) <= 1e-12 and u[1] < 0):
        return -u
    return u


def pca_axis(mask: np.ndarray | None, sx: float, sy: float, min_pixels: int, max_ratio: float) -> dict:
    """-> {status, c, u, v, t_min, t_max, eig_ratio} in original pixel coordinates (t measured from the centroid along u)."""
    if mask is None or int(mask.sum()) < min_pixels:
        return {"status": "LOCALIZATION_FAILED", "reason": "empty_or_small_mask", "n_pixels": int(0 if mask is None else mask.sum())}
    P = mask_points(mask, sx, sy)
    c = P.mean(0)
    C = np.cov((P - c).T)
    w, V = np.linalg.eigh(C)
    u = fix_sign(V[:, 1] / np.linalg.norm(V[:, 1]))
    v = np.array([-u[1], u[0]])
    ratio = float(w[0] / w[1]) if w[1] > 0 else 1.0
    t = (P - c) @ u
    out = {"status": "OK", "c": c.tolist(), "u": u.tolist(), "v": v.tolist(), "t_min": float(t.min()), "t_max": float(t.max()),
           "eig_ratio": round(ratio, 6), "n_pixels": int(len(P)), "angle_deg": round(float(np.degrees(np.arctan2(u[1], u[0]))), 3)}
    if ratio > max_ratio:
        out.update(status="AXIS_UNSTABLE", reason=f"eig_ratio {ratio:.3f} > {max_ratio}")
    return out


def grid_axis(mask: np.ndarray | None, sx: float, sy: float, min_pixels: int) -> dict:
    """M01: the image-axis-aligned bounding box of the same mask; the axis is its longer side (no PCA)."""
    if mask is None or int(mask.sum()) < min_pixels:
        return {"status": "LOCALIZATION_FAILED", "reason": "empty_or_small_mask"}
    P = mask_points(mask, sx, sy)
    x0, y0 = P.min(0)
    x1, y1 = P.max(0)
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    u = np.array([1.0, 0.0]) if (x1 - x0) >= (y1 - y0) else np.array([0.0, 1.0])
    half = ((x1 - x0) if u[0] else (y1 - y0)) / 2
    return {"status": "OK", "c": c.tolist(), "u": u.tolist(), "v": [-u[1], u[0]], "t_min": float(-half), "t_max": float(half)}


def region_squares(ax: dict, intervals: dict[str, list[float]], margin: float) -> dict[str, dict]:
    """-> region -> {center [x, y], side, t0, t1} (square, centred on the axis line through the centroid)."""
    L = ax["t_max"] - ax["t_min"]
    c, u = np.array(ax["c"]), np.array(ax["u"])
    out = {}
    for r, (a, b) in intervals.items():
        t0 = ax["t_min"] + a * L - margin * L
        t1 = ax["t_min"] + b * L + margin * L
        side = max(1.0, t1 - t0)
        ctr = c + ((t0 + t1) / 2) * u
        out[r] = {"center": ctr.tolist(), "side": float(side), "t0": float(t0), "t1": float(t1)}
    return out


def affine_crop(im: Image.Image, center, u, side: float, fill) -> Image.Image:
    """Square crop in the rotated frame (x along u, y along v = rot90(u); a proper rotation, never a mirror)."""
    s = max(1, int(round(side)))
    ux, uy = float(u[0]), float(u[1])
    vx, vy = -uy, ux
    cx, cy = float(center[0]), float(center[1])
    h = s / 2.0
    data = (ux, vx, cx - h * (ux + vx), uy, vy, cy - h * (uy + vy))
    return im.convert("RGB").transform((s, s), Image.Transform.AFFINE, data, resample=Image.Resampling.BICUBIC, fillcolor=tuple(fill))


def role_d(e_a: np.ndarray, e_b: np.ndarray, t_we: np.ndarray, t_h: np.ndarray) -> float:
    return float(e_a @ t_we + e_b @ t_h - e_b @ t_we - e_a @ t_h)


def roles(e_a: np.ndarray, e_b: np.ndarray, templates: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Two independently worded template sets must agree; -> {status, working_end: END_A | END_B | None, d: {set: value}}."""
    d = {k: role_d(e_a, e_b, we, h) for k, (we, h) in templates.items()}
    signs = {np.sign(x) for x in d.values()}
    if len(signs) == 1 and 0.0 not in signs:
        return {"status": "OK", "working_end": "END_A" if signs.pop() > 0 else "END_B", "d": {k: round(v, 6) for k, v in d.items()}}
    return {"status": "PART_ROLE_AMBIGUOUS", "working_end": None, "d": {k: round(v, 6) for k, v in d.items()}}


def semantic_map(role: dict) -> dict[str, str]:
    """semantic part -> geometric region (CENTRAL_REGION is always CENTER; ends only with a role)."""
    m = {"CENTRAL_REGION": "CENTER"}
    if role.get("status") == "OK":
        we = role["working_end"]
        m["WORKING_END"] = we
        m["HANDLE"] = "END_B" if we == "END_A" else "END_A"
    return m


def rotated_point(p, size) -> list[float]:
    """A point of the original image in the 180-degree rotated image (and back)."""
    W, H = size
    return [W - p[0], H - p[1]]
