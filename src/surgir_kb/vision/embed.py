"""Frozen DINOv2 embeddings for the global (whole instrument) and part reference images (stage `vision`).

* Model: configs/vision.yaml (default facebook/dinov2-base, pinned revision, Apache-2.0). No training.
* Preprocessing: RGBA composited on white, padded to a square with the border-median background colour
  (white or studio grey) - never centre-cropped, so thin instruments keep both ends - then resized.
* Feature: concat(L2(CLS), L2(mean patch token)), L2-normalised -> cosine similarity == inner product.
* Incremental: vectors are cached per (image sha256, model revision, preprocessing, size); a change of
  any of these invalidates the cache.
Outputs (data/processed/vision/): {global,part}_vectors.npy, {global,part}_rows.jsonl, meta.json
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from ..common.core import PROJECT_ROOT, Config, config_file, load_yaml, read_jsonl, utc_now, write_json, write_jsonl

log = logging.getLogger("surgir_kb.vision")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def vision_config() -> dict:
    return load_yaml(config_file("vision.yaml"))


def out_dir(vcfg: dict) -> Path:
    p = PROJECT_ROOT / vcfg["out_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- preprocessing
def pad_to_square(im: Image.Image) -> Image.Image:
    rgba = im.convert("RGBA")
    bg_white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(bg_white, rgba).convert("RGB")
    a = np.asarray(rgb)
    border = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])
    fill = tuple(int(x) for x in np.median(border, axis=0))
    w, h = rgb.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(rgb, ((s - w) // 2, (s - h) // 2))
    return canvas


def to_tensor_array(im: Image.Image, size: int) -> np.ndarray:
    sq = pad_to_square(im).resize((size, size), Image.BICUBIC)
    x = (np.asarray(sq, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------- model
class Encoder:
    def __init__(self, vcfg: dict):
        import torch
        from transformers import AutoModel
        self.torch = torch
        src = vcfg.get("local_path") or vcfg["model_id"]
        kw = {} if vcfg.get("local_path") else {"revision": vcfg.get("revision")}
        self.model = AutoModel.from_pretrained(src, **kw).eval()
        dev = vcfg.get("device", "auto")
        if dev == "auto":
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = dev
        self.model.to(dev)
        self.size = int(vcfg["image_size"])
        self.bs = int(vcfg["batch_size"])
        log.info("DINOv2 encoder %s on %s", src, dev)

    def encode(self, images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        cls_out, patch_out = [], []
        for i in range(0, len(images), self.bs):
            batch = np.stack([to_tensor_array(im, self.size) for im in images[i:i + self.bs]])
            with self.torch.no_grad():
                out = self.model(pixel_values=self.torch.from_numpy(batch).to(self.device))
            hs = out.last_hidden_state.float().cpu().numpy()       # [B, 1 + n_patches, D], post-layernorm
            cls_out.append(hs[:, 0])
            patch_out.append(hs[:, 1:].mean(axis=1))
        return np.concatenate(cls_out), np.concatenate(patch_out)


def combine(cls: np.ndarray, patch: np.ndarray) -> np.ndarray:
    return l2n(np.concatenate([l2n(cls), l2n(patch)], axis=1)).astype("float32")


# ----------------------------------------------------------------------------- view sets
def global_views(cfg: Config, vcfg: dict) -> list[dict]:
    norm = {n["product_id"]: n for n in read_jsonl(cfg.path("processed") / "normalized_products.jsonl")}
    rows = []
    for im in read_jsonl(cfg.path("manifests") / "images.jsonl"):
        if im["image_role"] not in vcfg["global_roles"] or im.get("quality_status") not in vcfg["quality_ok"]:
            continue
        types = sorted({norm[p]["canonical_type_id"] for p in im.get("product_ids") or [] if p in norm and norm[p]["canonical_type_id"]})
        rows.append({"view_id": im["image_id"], "image_id": im["image_id"], "sha256": im["sha256"], "local_path": im["local_path"],
                     "bbox_xyxy": None, "image_role": im["image_role"], "source_type": im["source_type"],
                     "product_ids": im.get("product_ids") or [], "type_ids": types,
                     "modality": "photo" if im["image_role"].endswith("photo") else "illustration",
                     "near_duplicate_of": im.get("near_duplicate_of") or []})
    return rows


def part_views(cfg: Config, vcfg: dict) -> list[dict]:
    imgs = {i["image_id"]: i for i in read_jsonl(cfg.path("manifests") / "images.jsonl")}
    norm = {n["product_id"]: n for n in read_jsonl(cfg.path("processed") / "normalized_products.jsonl")}
    views: dict[str, dict] = {}
    for pc in read_jsonl(cfg.path("processed") / "parts.jsonl"):
        im = imgs.get(pc["parent_image_id"])
        if not im or im.get("quality_status") not in vcfg["quality_ok"]:
            continue
        bbox = pc.get("bbox_xyxy")
        vid = im["image_id"] + (":" + ",".join(str(round(v)) for v in bbox) if bbox else "")
        v = views.setdefault(vid, {"view_id": vid, "image_id": im["image_id"], "sha256": im["sha256"], "local_path": im["local_path"],
                                   "bbox_xyxy": bbox, "image_role": im["image_role"], "source_type": im["source_type"],
                                   "product_ids": [], "type_ids": [], "part_ids": [], "part_names": [],
                                   "modality": "photo" if im["image_role"].endswith("photo") else "illustration",
                                   "near_duplicate_of": im.get("near_duplicate_of") or []})
        v["part_ids"].append(pc["part_id"])
        if pc["part_name"] not in v["part_names"]:
            v["part_names"].append(pc["part_name"])
        if pc["product_id"] not in v["product_ids"]:
            v["product_ids"].append(pc["product_id"])
        t = norm.get(pc["product_id"], {}).get("canonical_type_id")
        if t and t not in v["type_ids"]:
            v["type_ids"].append(t)
    return list(views.values())


def _load_view_image(v: dict) -> Image.Image:
    im = Image.open(PROJECT_ROOT / v["local_path"])
    im.load()
    if v.get("bbox_xyxy"):
        im = im.crop(tuple(int(round(x)) for x in v["bbox_xyxy"]))   # pure crop of the official image
    return im


def run_embed(cfg: Config) -> dict:
    vcfg = vision_config()
    od = out_dir(vcfg)
    key = {"model_id": vcfg["model_id"], "revision": vcfg.get("revision"), "local_path": vcfg.get("local_path"),
           "image_size": vcfg["image_size"], "preprocess_version": vcfg["preprocess_version"], "feature": vcfg["feature"]}
    cache_file = od / "vector_cache.npz"
    cache_meta = od / "vector_cache.meta.json"
    cache: dict[str, np.ndarray] = {}
    if cache_file.exists() and cache_meta.exists() and json.loads(cache_meta.read_text()) == key:
        z = np.load(cache_file, allow_pickle=False)
        cache = {k: z[k] for k in z.files}
    enc = None
    stats = {}
    for name, views in (("global", global_views(cfg, vcfg)), ("part", part_views(cfg, vcfg))):
        todo = [v for v in views if _ck(v) not in cache]
        if todo:
            enc = enc or Encoder(vcfg)
            for i in range(0, len(todo), 64):
                chunk = todo[i:i + 64]
                cls, patch = enc.encode([_load_view_image(v) for v in chunk])
                for v, c, p in zip(chunk, cls, patch):
                    cache[_ck(v)] = np.concatenate([c, p]).astype("float32")
                log.info("%s: embedded %d/%d new views", name, min(i + 64, len(todo)), len(todo))
        D = next(iter(cache.values())).shape[0] // 2 if cache else 768
        vecs = np.stack([cache[_ck(v)] for v in views]) if views else np.zeros((0, 2 * D), "float32")
        vecs = combine(vecs[:, :D], vecs[:, D:]) if len(views) else vecs
        np.save(od / f"{name}_vectors.npy", vecs)
        write_jsonl(od / f"{name}_rows.jsonl", views)
        stats[name] = {"views": len(views), "newly_embedded": len(todo), "dim": int(vecs.shape[1]) if len(views) else 0}
    np.savez(cache_file, **cache)
    cache_meta.write_text(json.dumps(key, indent=1))
    meta = {**key, "license": "apache-2.0 (facebook/dinov2-base model card)", "created_at": utc_now(), "sets": stats,
            "note": "frozen pre-trained encoder; no training or fine-tuning; vectors derived from official reference images only"}
    try:
        import torch
        import transformers
        meta.update(torch=torch.__version__, transformers=transformers.__version__, device=getattr(enc, "device", None))
    except Exception:  # noqa: BLE001
        pass
    write_json(od / "meta.json", meta)
    return stats


def _ck(v: dict) -> str:
    return v["sha256"] + ("|" + ",".join(str(round(x)) for x in v["bbox_xyxy"]) if v.get("bbox_xyxy") else "")


def encode_query(path: str | Path) -> np.ndarray:
    """Embed one arbitrary query image with the same pipeline (utility for retrieval experiments)."""
    vcfg = vision_config()
    enc = Encoder(vcfg)
    cls, patch = enc.encode([Image.open(path)])
    return combine(cls, patch)
