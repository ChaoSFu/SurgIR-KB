"""Shared helpers of the Phase 10B.9 audit scripts (docs/phase10b9_protocol.md). Read-only on the KB and on all earlier outputs."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file  # noqa: E402

CONFIG = "configs/phase10b9.yaml"
FINEG = "knowledge/fineg_kb_v1"
INPUT = 384          # SigLIP2 (google/siglip2-base-patch16-384) fixed input side
PATCH = 16           # SigLIP2 patch size -> 24 x 24 tokens
ROT = (0, 90, 180, 270)


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def checked(spec: dict, key: str = "path", sha: str = "sha256") -> Path:
    """Resolve an input and verify its sha256 prefix (frozen in configs/phase10b9.yaml)."""
    p = resolve_path(spec[key])
    if not p.exists():
        raise SystemExit(f"missing input {spec[key]}")
    if not sha256_file(p).startswith(spec[sha]):
        raise SystemExit(f"input changed: {spec[key]} (expected sha256 {spec[sha]}...)")
    return p


def args_ns():
    """Arguments expected by run_phase10b7.Ctx (default local layout)."""
    return type("A", (), {"benchmark_root": "benchmark", "dataset_root": "FGVC12_CVPR2025_Datasets", "kb_root": ".."})()


def taxonomy() -> dict:
    from surgir_bench.bp1 import taxonomy as bp1tax
    return bp1tax.load(resolve_path("benchmark/phase1_taxonomy_v1.json"))


# ---------------------------------------------------------------------------------------------------- references
def references(c: dict | None = None) -> list[dict]:
    """The 373 FineG KB v1 references (F000-F372, representatives order) joined with KB v1 image / product provenance."""
    c = c or cfg()
    I = c["inputs"]
    reps = read_jsonl(checked(I["representatives"]))
    imgs = {x["image_id"]: x for x in read_jsonl(checked(I["images_manifest"]))}
    prods = {x["product_id"]: x for x in read_jsonl(checked(I["product_cards"]))}
    man = read_json(checked(I["reference_grounding_manifest"]))["images"]
    if len(man) != len(reps) or any(m["rel_path"] != r["file"] or m["sha256"] != r["sha256"] for m, r in zip(man, reps)):
        raise SystemExit("10B.6 reference grounding manifest does not follow the representatives order")
    out = []
    for i, (r, m) in enumerate(zip(reps, man)):
        im = imgs.get(r["image_id"], {})
        ps = []
        for pid in r.get("product_ids") or []:
            p = prods.get(pid, {})
            tm = p.get("type_mapping") or {}
            ps.append({"product_id": pid, "manufacturer": p.get("manufacturer"), "sku": p.get("sku"), "original_name": p.get("original_name"),
                       "canonical_type_id": p.get("canonical_type_id"), "mapping_method": tm.get("method"), "matched_on": tm.get("matched_on"),
                       "matched_pattern": tm.get("matched_pattern"), "mapping_confidence": tm.get("confidence"), "mapping_status": tm.get("status"),
                       "eponym_field_agrees": tm.get("eponym_field_agrees"), "product_url": p.get("product_url")})
        out.append({"rid": m["id"], "index": i, "image_id": r["image_id"], "type_id": r["type_id"], "file": r["file"], "sha256": r["sha256"],
                    "modality": r.get("modality"), "source_type": r.get("source_type"), "n_type_images": r.get("n_type_images"),
                    "size": list(m["size"]), "source_url": im.get("source_url"), "source_urls": im.get("source_urls") or [],
                    "source_page": im.get("source_page"), "source_bbox_xyxy": im.get("source_bbox_xyxy"), "kb_image_role": im.get("image_role"),
                    "kb_role_method": im.get("role_method"), "kb_role_confidence": im.get("role_confidence"),
                    "kb_role_review_status": im.get("role_review_status"), "quality_flags": im.get("quality_flags") or [],
                    "kb_near_duplicate_of": im.get("near_duplicate_of") or [], "rendition_note": im.get("rendition_note"),
                    "products": ps})
    return out


def ref_path(r: dict) -> Path:
    return resolve_path(FINEG) / r["file"]


# ---------------------------------------------------------------------------------------------------- image hashing
def dhash(im, bits: int = 64) -> int:
    """Difference hash on the grayscale image resized to (n + 1) x n, n = sqrt(bits)."""
    from PIL import Image
    n = int(round(math.sqrt(bits)))
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    d = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if x else "0" for x in d), 2)


def dhash_rotations(im, bits: int = 64) -> list[int]:
    """dHash of the 0 / 90 / 180 / 270 degree counter-clockwise lossless rotations (as the R12b reference rotations)."""
    from PIL import Image
    ops = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]
    return [dhash(im if o is None else im.transpose(o), bits) for o in ops]


def pixel_corr(ia, ib, size: int = 128) -> float:
    """Grayscale pixel correlation of two images resized to size x size, best of the 4 rotations of ia (revision R1)."""
    from PIL import Image
    ops = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]
    b = np.asarray(ib.convert("L").resize((size, size), Image.BILINEAR), dtype=float).ravel()
    best = -1.0
    for o in ops:
        x = ia.convert("L") if o is None else ia.convert("L").transpose(o)
        x = np.asarray(x.resize((size, size), Image.BILINEAR), dtype=float).ravel()
        if x.std() > 0 and b.std() > 0:
            best = max(best, float(np.corrcoef(x, b)[0, 1]))
    return best


def aspect_change(sa, sb) -> float:
    """Ratio of the two images' long / short side ratios (>= 1; rotation-invariant)."""
    xa, xb = max(sa) / min(sa), max(sb) / min(sb)
    return max(xa, xb) / min(xa, xb)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def min_rot_hamming(ha: list[int], hb: list[int]) -> int:
    """Smallest Hamming distance between image a (any rotation) and image b at 0 degrees."""
    return min(hamming(x, hb[0]) for x in ha)


# ---------------------------------------------------------------------------------------------------- geometry
def box_wh(b) -> tuple[float, float]:
    return max(0.0, float(b[2]) - float(b[0])), max(0.0, float(b[3]) - float(b[1]))


def stretch(w: float, h: float, side: int = INPUT) -> dict:
    """A plain resize of a w x h image (or crop) to side x side (SigLIP2 image processor: no aspect preservation)."""
    sx, sy = side / w, side / h
    return {"sx": sx, "sy": sy, "anisotropy": max(sx, sy) / min(sx, sy)}


def map_box(b, region, out_wh: tuple[float, float], keep_aspect: bool = False):
    """Box b (original pixels) inside the region [x1, y1, x2, y2] -> coordinates in an out_wh input.

    keep_aspect=False: plain resize of the region to out_wh. keep_aspect=True: scale by min(out / region), centre-pad."""
    rw, rh = box_wh(region)
    ow, oh = out_wh
    x1, y1 = max(b[0], region[0]), max(b[1], region[1])
    x2, y2 = min(b[2], region[2]), min(b[3], region[3])
    if x2 <= x1 or y2 <= y1:
        return None
    if keep_aspect:
        s = min(ow / rw, oh / rh)
        px, py = (ow - s * rw) / 2, (oh - s * rh) / 2
        return [px + (x1 - region[0]) * s, py + (y1 - region[1]) * s, px + (x2 - region[0]) * s, py + (y2 - region[1]) * s]
    sx, sy = ow / rw, oh / rh
    return [(x1 - region[0]) * sx, (y1 - region[1]) * sy, (x2 - region[0]) * sx, (y2 - region[1]) * sy]


def tokens(b, side: int = INPUT, patch: int = PATCH) -> dict:
    """Patch tokens of a side x side input touched by / fully inside box b (input pixels)."""
    if b is None:
        return {"touched": 0, "full": 0, "w": 0.0, "h": 0.0}
    g = side // patch
    x1, y1, x2, y2 = (max(0.0, min(float(v), side)) for v in b)
    touched = full = 0
    for i in range(g):
        for j in range(g):
            cx1, cy1, cx2, cy2 = j * patch, i * patch, (j + 1) * patch, (i + 1) * patch
            if min(x2, cx2) > max(x1, cx1) and min(y2, cy2) > max(y1, cy1):
                touched += 1
                if x1 <= cx1 and y1 <= cy1 and x2 >= cx2 and y2 >= cy2:
                    full += 1
    return {"touched": touched, "full": full, "w": round(x2 - x1, 2), "h": round(y2 - y1, 2)}


def summary(xs) -> dict:
    a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4), "p10": round(float(np.percentile(a, 10)), 4),
            "p90": round(float(np.percentile(a, 90)), 4), "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}


def opaque_link(src: Path, dst: Path) -> Path:
    """A symlink with an opaque name, so that a page never reveals the class folder of a query image through its path."""
    import os
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(Path(src).resolve(), dst)
    return dst


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
