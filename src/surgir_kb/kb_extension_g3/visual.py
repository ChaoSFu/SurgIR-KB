"""KB-E2: visual knowledge of the G3 types - reference records, review, de-duplication, representative selection.

* Only images that the official product page itself references are used (KB v1 image pipeline on the G3 storage).
* Every image gets the reference record of task section 11 (type, product, source, scope, sha256, size, licence...).
* object_scope / type match come from the image review file (data/kb_extension_g3/review/image_review.jsonl): the
  assistant's visual check, recorded as such (not an expert review). Without a review an image is never eligible.
* Main reference pool = reviewed whole_instrument images of one G3 type whose product identity is confirmed, quality
  ok, licence allowed and no confirmed leakage. Parts / sets / damaged / uncertain images are kept in their own lists.
* De-duplication: SHA-256 (content-addressed store: a shared file is one record), pHash near-duplicate groups (KB v1
  QC, Hamming <= 4), product-instance groups (same manufacturer + same base name without sizes).
* Representatives: the KB v1 FineG rule (SurgIR_Bench knowledge.fineg_kb.select_representatives): k-means++ (K=5,
  seed 42) on frozen DINOv2 vectors (configs/vision.yaml), photos and illustrations, nearest image per cluster.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common.core import PROJECT_ROOT, read_jsonl, write_jsonl
from ..normalization.names import normalize_name
from . import BENCH, DATA_DIR

REVIEW = DATA_DIR / "review" / "image_review.jsonl"
IMAGE_TYPE = {"global_photo": "photograph", "part_photo": "photograph", "global_illustration": "technical_illustration",
              "part_illustration": "technical_illustration", "technical_drawing": "diagram", "dimension_diagram": "diagram"}
SCOPES = ("whole_instrument", "working_end", "handle", "shaft", "component", "instrument_set", "multi_object", "damaged_instrument", "uncertain")


def base_name(name: str) -> str:
    """Product-instance group key: normalized name without numbers, units, sides and fractions."""
    n = normalize_name(name)
    n = re.sub(r"\d+([.,]\d+)?\s*(mm|cm|in|deg|°|\")?|\bx\b|\b(left|right|lt|rt|straight|curved|small|large|medium)\b|[/'\"]", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def reference_records(cfg, norm: list[dict], reg: dict) -> list[dict]:
    imgs = read_jsonl(cfg.path("manifests") / "images.jsonl")
    by_pid = {n["product_id"]: n for n in norm}
    reviews = {r["image_id"]: r for r in read_jsonl(REVIEW)}
    out = []
    for im in imgs:
        # the KB v1 image store writes paths relative to data_root.parent (data/ for the G3 storage): make them project-relative
        lp = im["local_path"] if im["local_path"].startswith("data/") else f"data/{im['local_path']}"
        prods = [by_pid[p] for p in im.get("product_ids") or [] if p in by_pid]
        types = sorted({p["g3_type_id"] for p in prods})
        rv = reviews.get(im["image_id"], {})
        p0 = prods[0] if prods else {}
        src = reg["sources"].get(p0.get("source_id"), {}) if p0 else {}
        scope = rv.get("object_scope") or ("whole_instrument?" if im["image_role"].startswith("global") else "uncertain")
        out.append({
            "reference_id": f"g3ref:{im['sha256'][:20]}", "image_id": im["image_id"], "canonical_type_id": types[0] if len(types) == 1 else None,
            "type_ids": types, "manufacturer": p0.get("manufacturer"), "product_name": p0.get("original_name"),
            "product_id": p0.get("product_id"), "product_ids": [p["product_id"] for p in prods], "source_id": p0.get("source_id"),
            "source_url": p0.get("product_url"), "image_url": im.get("source_url"), "pdf_page": im.get("source_page"),
            "original_caption": None, "image_type": rv.get("image_type") or IMAGE_TYPE.get(im["image_role"], "unknown"), "heuristic_role": im["image_role"],
            "view_type": rv.get("view_type"), "object_scope": scope, "image_sha256": im["sha256"], "perceptual_hash": im.get("perceptual_hash"),
            "near_duplicate_of": im.get("near_duplicate_of") or [], "width": im.get("width"), "height": im.get("height"),
            "local_path": lp, "extraction_method": im.get("source_type"), "preprocessing_history": ["original bytes (no edit)"],
            "license_status": src.get("local_research_use_status"), "quality_status": im.get("quality_status"),
            "type_match": rv.get("type_match"), "review_status": rv.get("review_status", "not_reviewed"), "review_note": rv.get("note"),
            "identity_review": any(p["type_mapping"]["status"] == "identity_review" for p in prods),
            "product_instance_group": f"{p0.get('manufacturer')}|{base_name(p0.get('original_name') or '')}" if p0 else None,
        })
    return out


def eligible(r: dict, leak_confirmed: set[str]) -> tuple[bool, str]:
    if r["canonical_type_id"] is None:
        return False, "image linked to no or several G3 types"
    if r["review_status"] == "not_reviewed":
        return False, "not reviewed"
    if r["object_scope"] != "whole_instrument":
        return False, f"object scope {r['object_scope']}"
    if r["type_match"] != "yes":
        return False, f"type match {r['type_match']}"
    if r["identity_review"] and r.get("identity_confirmed") is not True:
        return False, "product identity needs the reviewer"
    if r["quality_status"] not in ("ok", "low_resolution"):
        return False, f"quality {r['quality_status']}"
    if r["license_status"] != "allowed_local_research":
        return False, f"licence {r['license_status']}"
    if r["image_sha256"] in leak_confirmed:
        return False, "confirmed leakage"
    return True, "eligible"


def representatives(rows: list[dict], vecs: np.ndarray, k: int = 5, seed: int = 42) -> list[dict]:
    """The KB v1 FineG selection rule on G3 rows (rows aligned with vecs; type_ids = [g3 type])."""
    src = str(BENCH / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from surgir_bench.knowledge.fineg_kb import select_representatives  # noqa: E402
    frows = [{"image_id": r["image_id"], "type_ids": [r["canonical_type_id"]], "modality": "photo" if r["image_type"] == "photograph" else "illustration",
              "near_duplicate_of": r["near_duplicate_of"], "sha256": r["image_sha256"], "local_path": r["local_path"],
              "product_ids": r["product_ids"], "source_type": r["extraction_method"]} for r in rows]
    return select_representatives(frows, vecs, k, seed, ["photo", "illustration"])


def dinov2_vectors(paths: list[str]) -> tuple[np.ndarray, dict]:
    """Frozen KB v1 DINOv2 encoder (configs/vision.yaml), pad-to-square, 448 px, CLS + mean patch."""
    from PIL import Image

    from ..vision.embed import Encoder, combine, vision_config
    vcfg = vision_config()
    enc = Encoder(vcfg)
    ims = []
    for p in paths:
        im = Image.open(PROJECT_ROOT / p)
        im.load()
        ims.append(im)
    cls, patch = enc.encode(ims)
    return combine(cls, patch), {k: vcfg[k] for k in ("model_id", "revision", "image_size", "preprocess_version", "feature")} | {"device": enc.device}


def contact_sheets(records: list[dict], out_dir: Path, per_sheet: int = 20, thumb: int = 220) -> list[Path]:
    """Review sheets (local only): numbered thumbnails with type, product and heuristic role."""
    from PIL import Image, ImageDraw
    out_dir.mkdir(parents=True, exist_ok=True)
    by_type = defaultdict(list)
    for r in records:
        by_type[r["canonical_type_id"] or "multi_or_none"].append(r)
    paths = []
    for tid, rs in sorted(by_type.items()):
        for s in range(0, len(rs), per_sheet):
            chunk = rs[s:s + per_sheet]
            cols = 5
            rows_n = (len(chunk) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * thumb, rows_n * (thumb + 46)), "white")
            d = ImageDraw.Draw(sheet)
            for i, r in enumerate(chunk):
                try:
                    im = Image.open(PROJECT_ROOT / r["local_path"]).convert("RGB")
                    im.thumbnail((thumb - 6, thumb - 6))
                except Exception:  # noqa: BLE001
                    continue
                x, y = (i % cols) * thumb, (i // cols) * (thumb + 46)
                sheet.paste(im, (x + 3, y + 3))
                d.rectangle([x, y, x + thumb - 1, y + thumb + 45], outline=(180, 180, 180))
                d.text((x + 4, y + thumb + 2), f"#{s + i} {r['image_id'][4:14]} {r['heuristic_role']}", fill=(200, 0, 0))
                d.text((x + 4, y + thumb + 16), (r["product_name"] or "")[:34], fill=(0, 0, 0))
                d.text((x + 4, y + thumb + 30), (r["product_name"] or "")[34:68], fill=(0, 0, 0))
            p = out_dir / f"{tid.replace(':', '_')}_{s // per_sheet:02d}.png"
            sheet.save(p)
            paths.append(p)
    return paths
