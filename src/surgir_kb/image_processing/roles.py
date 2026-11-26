"""Transparent, training-free image-role heuristics.

Roles: global_photo | global_illustration | part_photo | part_illustration | technical_drawing |
       dimension_diagram | packaging | unrelated | unknown

The heuristics only use pixel statistics and source-provided hints. Every result is stored with
role_method + role_confidence and review status `auto_heuristic_unreviewed`; the reported
accuracy on a visually spot-checked sample is documented in reports/.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

ROLE_VERSION = "heuristic:v3"


def image_features(im: Image.Image) -> dict:
    rgba = im.convert("RGBA")
    rgba.thumbnail((384, 384))
    a = np.asarray(rgba).astype(np.float32)
    alpha = a[..., 3]
    rgb = a[..., :3]
    # composite transparent areas on white
    rgb = rgb * (alpha[..., None] / 255.0) + 255.0 * (1 - alpha[..., None] / 255.0)
    gray = rgb.mean(axis=2)
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    # background-aware foreground: background = median of the image border (white or studio grey)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg = float(np.median(border))
    white = np.abs(gray - bg) <= 18 if bg < 230 else gray > 238
    fg = ~white
    n = gray.size
    fg_n = int(fg.sum())
    feats = {"thumb_w": int(gray.shape[1]), "thumb_h": int(gray.shape[0]), "background_level": round(bg, 1),
             "white_frac": round(float(white.sum()) / n, 4),
             "transparent_frac": round(float((alpha < 10).sum()) / n, 4)}
    # saturated blue overlay (e.g. 'THIS ITEM HAS BEEN DISCONTINUED' banners)
    r_, g_, b_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    blue = (b_ > r_ + 40) & (b_ > g_ + 10) & (sat > 0.3)
    feats["blue_overlay_frac"] = round(float(blue.sum()) / n, 4)
    feats["dark_bg_frac"] = round(float((gray < 40).sum()) / n, 4)
    if fg_n == 0:
        feats.update(fg_frac=0.0)
        return feats
    g = gray[fg]
    feats["fg_frac"] = round(fg_n / n, 4)
    feats["sat_mean_fg"] = round(float(sat[fg].mean()), 4)
    feats["gray_levels_fg"] = int(len(np.unique((g // 8).astype(int))))
    feats["midtone_frac_fg"] = round(float(((g > 70) & (g < 200)).sum()) / fg_n, 4)
    feats["dark_frac_fg"] = round(float((g <= 70).sum()) / fg_n, 4)
    # gradient smoothness: share of small non-zero neighbour differences among foreground (photos >> line art)
    dx = np.abs(np.diff(gray, axis=1))[fg[:, 1:]]
    feats["smooth_grad_frac"] = round(float(((dx > 0.5) & (dx < 12)).sum()) / max(len(dx), 1), 4)
    # border contact (object cut by the frame -> close-up / part view)
    H, W = gray.shape
    sides = {"top": fg[0, :], "bottom": fg[H - 1, :], "left": fg[:, 0], "right": fg[:, W - 1]}
    feats["border_contact"] = {k: round(float(v.mean()), 4) for k, v in sides.items()}
    feats["sides_touched"] = int(sum(1 for v in sides.values() if v.mean() > 0.02))
    ys, xs = np.where(fg)
    feats["fg_bbox_rel"] = [round(xs.min() / W, 3), round(ys.min() / H, 3), round((xs.max() + 1) / W, 3), round((ys.max() + 1) / H, 3)]
    return feats


def classify_role(im: Image.Image, link: dict) -> tuple[str, float, str, dict]:
    """Calibrated on a visual sample (reports/image_role_spot_check.md):
    * KLS Martin file suffix '_h_<scale>' = whole-instrument catalog rendering,
      '_n_<scale>' = working-end line drawing (part view)          -> source hint wins
    * photo vs illustration: share of smooth foreground gradients (photos >= 0.45)
    * part vs global: object cut by the frame through a thick section (border contact >= 0.25)
      Known weak spot (measured): thin outline drawings of cut working ends touch the frame only
      with their outline -> predicted global. Reviewed labels override heuristics.
    * non-evidence: discontinued banners (saturated blue overlay), dark placeholder icons
    """
    f = image_features(im)
    hint = (link or {}).get("hint") or ""
    if f.get("blue_overlay_frac", 0) > 0.08:
        f["non_evidence"] = "discontinued_banner_or_overlay"
        return "unrelated", 0.8, f"{ROLE_VERSION}:blue_overlay", f
    if f.get("fg_frac", 0) < 0.002:
        return "unknown", 0.3, f"{ROLE_VERSION}:blank", f
    if f.get("dark_bg_frac", 0) > 0.5 and min(im.size) <= 256:
        f["non_evidence"] = "placeholder_icon"
        return "unrelated", 0.8, f"{ROLE_VERSION}:dark_placeholder", f
    sg = f["smooth_grad_frac"]
    kind = "photo" if sg >= 0.45 else "illustration"
    conf = 0.55 + min(abs(sg - 0.45), 0.25)
    # v3: tightly cropped whole-instrument photos touch the frame tangentially (<0.25 of a side);
    # a working-end close-up is cut by the frame through a thick section (>=0.25 of a side)
    is_part = max(f["border_contact"].values()) >= 0.25
    reason = "pixels"
    if hint.startswith("_n_"):
        return "part_illustration", 0.85, f"{ROLE_VERSION}:kls_suffix_n(working-end drawing)", f
    if hint.startswith("_h_"):
        return "global_illustration", 0.85, f"{ROLE_VERSION}:kls_suffix_h(catalog rendering)", f
    role = f"{'part' if is_part else 'global'}_{kind}"
    return role, round(min(conf, 0.8), 2), f"{ROLE_VERSION}:{reason}", f
