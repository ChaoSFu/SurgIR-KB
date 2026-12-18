"""Visual inputs of Phase 11A.2 / 11B: TopCam original, TopCam working-end crop (cut from the ORIGINAL pixels, aspect kept,
then resized for sending), SideView original. Images are anonymised pixel copies (no file name or metadata reaches a model).
Input ids: the file sha256 for unchanged originals, the sha256 of the sent pixels for crops."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..models.base import PreparedImage, prepare_image

VIEWS = ("top", "crop", "side")


def pixel_sha256(img) -> str:
    h = hashlib.sha256()
    h.update(f"{img.mode}|{img.size[0]}x{img.size[1]}|".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def grounding_box(row: dict) -> tuple[list[float] | None, str]:
    """Working-end box of a cached 10B.4-style grounding row (parser P2), in original pixel coordinates."""
    reg = ((row.get("parsed_p2") or {}).get("regions") or {}).get("working_end") or {}
    if reg.get("status") != "OK" or reg.get("visibility") == "not_visible" or not reg.get("bbox"):
        return None, f"no usable working-end box ({reg.get('status')}, {reg.get('visibility')})"
    n = row.get("normalization") or {}
    S, px, py = float(n.get("S", 1000)), float(n.get("pad_x", 0)), float(n.get("pad_y", 0))
    W, H = row.get("size") or [n.get("W", 1000), n.get("H", 1000)]
    x0, y0, x1, y1 = [float(v) for v in reg["bbox"]]
    k = S / 1000.0                                                       # relative 0-1000 on the letterboxed square (amendment A1)
    box = [x0 * k - px, y0 * k - py, x1 * k - px, y1 * k - py]
    box = [max(0.0, min(float(W), box[0])), max(0.0, min(float(H), box[1])), max(0.0, min(float(W), box[2])), max(0.0, min(float(H), box[3]))]
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None, "degenerate working-end box"
    return box, "ok"


def crop_box(box: list[float], W: int, H: int, margin: float) -> list[int]:
    w, h = box[2] - box[0], box[3] - box[1]
    return [max(0, int(box[0] - margin * w)), max(0, int(box[1] - margin * h)), min(W, int(round(box[2] + margin * w))),
            min(H, int(round(box[3] + margin * h)))]


def touches_border(box: list[float], W: int, H: int, px: int) -> bool:
    return box[0] <= px or box[1] <= px or box[2] >= W - px or box[3] >= H - px


def load_clean(path: Path):
    """Original pixels, RGB, without metadata (models.base.prepare_image, never resized)."""
    return prepare_image(Path(path)).image


def make_crop(img, cbox: list[int], sent_long_side: int):
    """(native crop, sent image). The sent image keeps the aspect ratio; LANCZOS to `sent_long_side` on the long side."""
    from PIL import Image
    native = img.crop(tuple(cbox))
    w, h = native.size
    s = sent_long_side / max(w, h)
    sent = native.resize((max(1, round(w * s)), max(1, round(h * s))), resample=Image.Resampling.LANCZOS) if abs(s - 1) > 1e-9 else native.copy()
    clean = Image.new("RGB", sent.size)
    clean.paste(sent)
    clean.info = {}
    return native, clean


def prepared(img) -> PreparedImage:
    return PreparedImage(image=img, original_size=img.size, sent_size=img.size)


class InputStore:
    """Loads and caches the sent images of the manifest items. dataset_root holds the UFG-SIC tray folders."""

    def __init__(self, manifest: dict, dataset_root: Path, crop_cfg: dict):
        self.items = {it["id"]: it for it in manifest["items"]}
        self.root = Path(dataset_root)
        self.cfg = crop_cfg
        self._mem: dict = {}

    def available(self, item_id: str) -> dict:
        it = self.items[item_id]
        crop = it.get("crop") or {}
        return {"top": True, "crop": bool(crop.get("box")), "side": bool((it.get("side") or {}).get("ok"))}

    def get(self, item_id: str, view: str) -> tuple[PreparedImage, str, dict]:
        key = (item_id, view)
        if key in self._mem:
            return self._mem[key]
        it = self.items[item_id]
        if view in ("top", "side"):
            rec = it[view]
            p = self.root / rec["path"]
            from ..common import sha256_file
            if sha256_file(p) != rec["sha256"]:
                raise SystemExit(f"{item_id} {view}: image sha256 differs from the manifest")
            img = load_clean(p)
            out = (prepared(img), rec["sha256"], {"view": view, "size": list(img.size)})
        elif view == "crop":
            c = it.get("crop") or {}
            if not c.get("box"):
                raise SystemExit(f"{item_id}: no crop box")
            top, _, _ = self.get(item_id, "top")
            native, sent = make_crop(top.image, c["box"], int(self.cfg["sent_long_side"]))
            nsha = pixel_sha256(native)
            if c.get("native_pixel_sha256") and nsha != c["native_pixel_sha256"]:
                raise SystemExit(f"{item_id}: native crop pixels differ from the manifest")
            out = (prepared(sent), pixel_sha256(sent), {"view": "crop", "source": c.get("source"), "box": c["box"],
                                                         "native_size": list(native.size), "sent_size": list(sent.size)})
        else:
            raise ValueError(view)
        self._mem[key] = out
        return out
