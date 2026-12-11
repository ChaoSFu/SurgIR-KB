"""Phase 10B.4: generic VLM grounding (Qwen locates, SigLIP2 compares). Prompt, response parsing, coordinate conversion,
box validity, IoU and cache keys. No class name, GT or attribute value ever enters a prompt.

Primary coordinate convention (frozen, docs/phase10b4_protocol.md section 1.2): bbox_2d = [x1, y1, x2, y2] relative to the
image on a 0-1000 scale (Qwen3-VL grounding format): x = x_rel / 1000 * W. Alternative (smoke-test diagnostic only):
absolute pixels of the processor-resized image (Qwen2.5-VL format): x = x_abs * W / w_resized.

Amendment 1 (protocol section 9, after the original smoke test failed): every image is letterboxed to a square (centred,
white padding) and resized to 1000 x 1000 before the call, so the two conventions coincide numerically; boxes are read on the
1000 x 1000 frame (relative_1000) and mapped back to original pixels by removing the scale and the padding.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

REGIONS = ("instrument", "fixture", "working_end", "handle", "joint")
VISIBILITY = ("visible", "partially_visible", "not_visible", "not_applicable")
SCALE = 1000.0
TOLERANCE = 0.05                      # coordinates more than 5 % outside the valid range -> COORDINATE_FAILURE
MIN_SIDE_PX = 2.0

GENERIC_PROMPT = (
    "This image shows one surgical instrument. It may lie on a tray or rest on a holder or stand that is not part of the instrument.\n"
    "Locate the following regions and give each as a bounding box [x1, y1, x2, y2] with coordinates relative to the image on a "
    "0-1000 scale:\n"
    '- "instrument": the whole instrument, from one end to the other.\n'
    '- "fixture": a holder, stand, clip or tray part that supports the instrument and is not part of it; null if there is none.\n'
    '- "working_end": the functional end of the instrument that grasps, cuts, holds or retracts (for example jaws, blades, '
    "tips or a curved end).\n"
    '- "handle": the end of the instrument that is held by the hand (for example finger rings, a grip or a handle).\n'
    '- "joint": the hinge, box lock, pivot or screw that connects two parts of the instrument; null if it has none.\n'
    'For every region give "visibility" as one of "visible", "partially_visible", "not_visible", "not_applicable", and a short '
    '"reason" when the region is missing or uncertain. Do not name the instrument.\n'
    "Answer with JSON only:\n"
    '{"instrument": {"bbox_2d": [x1, y1, x2, y2], "visibility": "...", "reason": ""}, "fixture": {...}, "working_end": {...}, '
    '"handle": {...}, "joint": {...}}'
)
SMOKE_PROMPT = ("Locate the red rectangle in the image. Answer with JSON only: {\"bbox_2d\": [x1, y1, x2, y2]} with coordinates "
                "relative to the image on a 0-1000 scale.")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(image_sha256: str, prompt: str, fingerprint: dict, generation: dict) -> str:
    blob = json.dumps({"image": image_sha256, "prompt": sha(prompt), "model": fingerprint, "generation": generation}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def extract_json(text: str | None):
    """First JSON object in the response (```json fences allowed); None if there is none."""
    if not text:
        return None
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    start = t.find("{")
    while start >= 0:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if instr:
                esc = (ch == "\\" and not esc)
                if ch == '"' and not esc:
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    return None


def to_original(box, W: int, H: int, convention: str = "relative_1000", resized: tuple[int, int] | None = None):
    """-> (xyxy in original pixels, clipped) or (None, reason)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None, "not_four_numbers"
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None, "not_numeric"
    if not all(np.isfinite([x1, y1, x2, y2])):
        return None, "not_finite"
    if convention == "relative_1000":
        sx, sy, lim_x, lim_y = W / SCALE, H / SCALE, SCALE, SCALE
    elif convention == "absolute_resized":
        if not resized:
            return None, "no_resized_size"
        sx, sy, lim_x, lim_y = W / float(resized[0]), H / float(resized[1]), float(resized[0]), float(resized[1])
    else:
        raise ValueError(convention)
    tx, ty = TOLERANCE * lim_x, TOLERANCE * lim_y
    if min(x1, x2) < -tx or max(x1, x2) > lim_x + tx or min(y1, y2) < -ty or max(y1, y2) > lim_y + ty:
        return None, "out_of_range"
    if x2 <= x1 or y2 <= y1:
        return None, "degenerate_or_inverted"
    X1, X2 = max(0.0, x1 * sx), min(float(W), x2 * sx)
    Y1, Y2 = max(0.0, y1 * sy), min(float(H), y2 * sy)
    if X2 - X1 < MIN_SIDE_PX or Y2 - Y1 < MIN_SIDE_PX:
        return None, "too_small"
    return [round(X1, 2), round(Y1, 2), round(X2, 2), round(Y2, 2)], None


NORM_SIDE = 1000
PAD_FILL = (255, 255, 255)
NORM_ID = "A1:letterbox-centre-white-lanczos-1000"


def normalize_1000(pil):
    """Amendment 1: -> (1000 x 1000 RGB image, transform). Centred white letterbox to a square of side max(W, H), then a
    LANCZOS resize to 1000 x 1000. A 1000 x 1000 input is returned unchanged (identity)."""
    from PIL import Image
    W, H = pil.size
    S = max(W, H)
    px, py = (S - W) // 2, (S - H) // 2
    tf = {"W": W, "H": H, "S": S, "pad_x": px, "pad_y": py, "identity": (W, H) == (NORM_SIDE, NORM_SIDE), "norm": NORM_ID}
    if tf["identity"]:
        return pil, tf
    sq = Image.new("RGB", (S, S), PAD_FILL)
    sq.paste(pil.convert("RGB"), (px, py))
    if S != NORM_SIDE:
        sq = sq.resize((NORM_SIDE, NORM_SIDE), resample=Image.Resampling.LANCZOS)
    return sq, tf


def from_normalized(box, tf: dict):
    """Box on the 1000 x 1000 frame -> (xyxy in original pixels, clipped) or (None, "outside_image")."""
    k = tf["S"] / float(NORM_SIDE)
    X1, Y1 = max(0.0, box[0] * k - tf["pad_x"]), max(0.0, box[1] * k - tf["pad_y"])
    X2, Y2 = min(float(tf["W"]), box[2] * k - tf["pad_x"]), min(float(tf["H"]), box[3] * k - tf["pad_y"])
    if X2 - X1 < MIN_SIDE_PX or Y2 - Y1 < MIN_SIDE_PX:
        return None, "outside_image"
    return [round(X1, 2), round(Y1, 2), round(X2, 2), round(Y2, 2)], None


def to_original_tf(box, tf: dict, convention: str = "relative_1000", resized=None):
    """Amendment 1: read the box on the 1000 x 1000 frame with the usual validity rules, then undo the normalisation."""
    b, why = to_original(box, NORM_SIDE, NORM_SIDE, convention, resized)
    return (None, why) if b is None else from_normalized(b, tf)


def _convert(raw, W, H, convention, resized, tf):
    return to_original_tf(raw, tf, convention, resized) if tf else to_original(raw, W, H, convention, resized)


def parse_grounding(text: str | None, W: int, H: int, convention: str = "relative_1000", resized=None, tf: dict | None = None) -> dict:
    """-> {"status": OK | PARSE_FAILURE, "regions": {region: {bbox, status, visibility, reason, raw}}, "coordinate_failures": n}."""
    obj = extract_json(text)
    if not isinstance(obj, dict):
        return {"status": "PARSE_FAILURE", "regions": {}, "coordinate_failures": 0}
    out, nfail = {}, 0
    for r in REGIONS:
        v = obj.get(r)
        if v is None:
            out[r] = {"bbox": None, "status": "MISSING", "visibility": None, "reason": "null"}
            continue
        if isinstance(v, list):                                  # tolerate a bare box
            v = {"bbox_2d": v}
        if not isinstance(v, dict):
            out[r] = {"bbox": None, "status": "MISSING", "visibility": None, "reason": f"unexpected {type(v).__name__}"}
            continue
        vis = v.get("visibility")
        vis = vis if vis in VISIBILITY else None
        raw = v.get("bbox_2d", v.get("bbox"))
        if raw is None:
            out[r] = {"bbox": None, "status": "MISSING", "visibility": vis, "reason": str(v.get("reason") or "no box")}
            continue
        box, why = _convert(raw, W, H, convention, resized, tf)
        if box is None:
            nfail += 1
        out[r] = {"bbox": box, "status": "OK" if box else "COORDINATE_FAILURE", "visibility": vis,
                  "reason": str(v.get("reason") or "") if box else why, "raw": raw}
    return {"status": "OK", "regions": out, "coordinate_failures": nfail}


def response_shape(text: str | None) -> str:
    """GT-free format diagnostic: "object" (the requested JSON object), "list_wrapped_object" (that object inside a JSON list;
    the parser reads it), "labelled_box_list" (Qwen's native [{"bbox_2d": ..., "label": ...}] grounding format; the frozen
    parser reads no region from it), "list_other" or "none"."""
    if not text:
        return "none"
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)(?:```|$)", t, re.S)
    if m:
        t = m.group(1).strip()
    if t[:1] == "{":
        return "object"
    if t[:1] != "[":
        return "none"
    obj = extract_json(t)
    if isinstance(obj, dict) and any(k in obj for k in REGIONS):
        return "list_wrapped_object"
    if isinstance(obj, dict) and ("label" in obj or "bbox_2d" in obj):
        return "labelled_box_list"
    return "list_other"


def parse_smoke(text: str | None, W: int, H: int, convention: str, resized=None, tf: dict | None = None):
    obj = extract_json(text)
    if not isinstance(obj, dict):
        return None, "PARSE_FAILURE"
    box, why = _convert(obj.get("bbox_2d", obj.get("bbox")), W, H, convention, resized, tf)
    return box, (why or "OK")


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def inter_over(a, b) -> float:
    """|a ∩ b| / |a| (0 if a is missing)."""
    if a is None or b is None or area(a) <= 0:
        return 0.0
    return inter(a, b) / area(a)


def smoke_images():
    """8 deterministic synthetic images: light background, one red rectangle at a known position (no instrument, no label)."""
    from PIL import Image, ImageDraw
    specs = [((1000, 1000), (120, 300, 480, 420)), ((1000, 1000), (600, 80, 760, 900)), ((714, 200), (50, 40, 300, 160)),
             ((300, 900), (60, 500, 240, 860)), ((1600, 600), (900, 150, 1500, 450)), ((640, 480), (10, 10, 200, 120)),
             ((800, 1200), (300, 300, 700, 500)), ((1000, 400), (420, 60, 580, 340))]
    out = []
    for (W, H), box in specs:
        im = Image.new("RGB", (W, H), (228, 228, 222))
        ImageDraw.Draw(im).rectangle(box, fill=(210, 30, 30))
        out.append((im, [float(v) for v in box]))
    return out
