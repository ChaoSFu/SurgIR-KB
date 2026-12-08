"""Benchmark phase 1, amendment 2: the shared CLIP ViT-B/16 features of B16 (RAR) and B17 (G2D) - and, amendment 3, the
shared SigLIP2 features of B16S / B17S (the same arrays from R14's SigLIP2 encoder, plus its logit_bias).

One encoder for both methods and for B05: bp1/zeroshot.CLIPEncoder (transformers CLIPModel, openai/clip-vit-base-patch16,
the model's own CLIPImageProcessor: resize shortest side 224 bicubic, centre crop 224, CLIP mean / std; projected pooled
embeddings, L2-normalised). B05 did not store its features, so they are computed once per split here and cached:
  * the query views (topCam, sideView) of the split's records,
  * the 373 FineG representative images of SurgIR-KB v1 (the R12b / R14 reference set; RAR's external memory),
  * the 94 canonical names in the G2D template ("a photo of a {classname}.") and in the B05 template (for the check
    that these image features reproduce B05's own test predictions),
  * logit_scale.exp() of the checkpoint (G2D's logits).
The cache key covers the encoder identity (Hub id, resolved snapshot commit, weights sha256), the sample ids, the
questions file, the reference list and the templates, so B16 and B17 read byte-identical embeddings.
Inference side only: reads questions.jsonl (image paths) and the FineG KB, never ground truth.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..common import read_json, sha256_file, sha256_text, utc_now, write_json

CACHE_VERSION = "bp1_clip_features_v1"
B05_TEMPLATE = "a photo of a surgical instrument called {name}."


def snapshot_identity(model_id: str, revision: str | None, model_path: str | None = None) -> dict:
    """The local snapshot actually loaded: its commit (Hub cache folder name) and the sha256 of its weight files."""
    out = {"model_id": model_id, "requested_revision": revision, "snapshot_commit": None, "weights_files": None, "weights_sha256": None}
    try:
        if model_path:
            p = Path(model_path)
        else:
            from huggingface_hub import snapshot_download
            try:
                p = Path(snapshot_download(model_id, revision=revision, local_files_only=True))
            except Exception:  # noqa: BLE001 - e.g. a cached snapshot without its README: locate it through a file the model loads
                from huggingface_hub import try_to_load_from_cache
                f = try_to_load_from_cache(model_id, "config.json", revision=revision)
                if not isinstance(f, str):
                    raise
                p = Path(f).parent
                out["located_by"] = "config.json in the local cache (snapshot incomplete for snapshot_download)"
        if p.parent.name == "snapshots":
            out["snapshot_commit"] = p.name
        files = sorted(p.glob("*.safetensors")) or sorted(p.glob("*.bin"))
        h = hashlib.sha256()
        for f in files:
            with open(f, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
        out.update(weights_files=[f.name for f in files], weights_sha256=h.hexdigest() if files else None)
    except Exception as e:  # noqa: BLE001 - recorded, the run still states what it could not resolve
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def reference_images(fineg_root: Path, reps: list[dict]) -> list:
    """The FineG representatives as RGB images (official RAR: CLIP preprocess of Image.open(path), i.e. convert('RGB')),
    each file checked against its recorded sha256."""
    from PIL import Image
    ims = []
    for r in reps:
        p = Path(fineg_root) / r["file"]
        if sha256_file(p) != r["sha256"]:
            raise SystemExit(f"reference image {r['image_id']} does not match its recorded sha256")
        with Image.open(p) as im:
            im.load()
            ims.append(im.convert("RGB"))
    return ims


def cache_key(identity: dict, ids: list[str], questions_sha: str, ref_ids: list[str], names: list[str]) -> str:
    spec = {"v": CACHE_VERSION, "encoder": {k: identity.get(k) for k in ("model_id", "snapshot_commit", "weights_sha256", "dtype")},
            "ids": sha256_text("\n".join(ids)), "questions": questions_sha, "refs": sha256_text("\n".join(ref_ids)),
            "names": sha256_text("\n".join(names)), "templates": ["a photo of a {classname}.", B05_TEMPLATE]}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def compute(encoder, queries: list[dict], dataset_root: Path, ref_images: list, names: list[str], g2d_template: str) -> tuple[dict, dict]:
    """-> arrays {q_top, q_side, refs, text_g2d, text_b05, logit_scale}, timing."""
    from .zeroshot import load_view_images
    t0 = time.perf_counter()
    encoder.load()
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    tops, sides = [], []
    for q in queries:
        top, side = load_view_images(q, dataset_root)
        tops.append(top)
        sides.append(side)
    t_read = time.perf_counter() - t1
    t2 = time.perf_counter()
    q_top, q_side = encoder.encode_images(tops), encoder.encode_images(sides)
    t_query = time.perf_counter() - t2
    t3 = time.perf_counter()
    refs = encoder.encode_images(ref_images)
    t_refs = time.perf_counter() - t3
    t4 = time.perf_counter()
    text_g2d = encoder.encode_texts([g2d_template.format(classname=n) for n in names])
    text_b05 = encoder.encode_texts([B05_TEMPLATE.format(name=n) for n in names])
    t_text = time.perf_counter() - t4
    scale = float(encoder.model.logit_scale.exp().item())
    arrays = {"q_top": q_top, "q_side": q_side, "refs": refs, "text_g2d": text_g2d, "text_b05": text_b05, "logit_scale": np.array(scale)}
    if getattr(encoder.model, "logit_bias", None) is not None:           # SigLIP2 (amendment 3): recorded; it cancels in the softmax
        arrays["logit_bias"] = np.array(float(encoder.model.logit_bias.item()))
    n = max(1, len(queries))
    timing = {"model_load_seconds": round(t_load, 2), "image_read_seconds": round(t_read, 2), "query_encode_seconds": round(t_query, 3),
              "query_encode_ms_per_pair": round(1000 * t_query / n, 3), "reference_encode_seconds": round(t_refs, 3),
              "text_encode_seconds": round(t_text, 3), "batch_size": encoder.cfg.get("batch_size")}
    return arrays, timing


def get(cache_dir: Path, key: str, build) -> tuple[dict, dict]:
    """Load the cached features for `key`, or build(), store and return them (with their metadata)."""
    npz, meta_p = Path(cache_dir) / f"clip_{key[:16]}.npz", Path(cache_dir) / f"clip_{key[:16]}.json"
    if npz.exists() and meta_p.exists():
        meta = read_json(meta_p)
        if meta.get("key") == key and sha256_file(npz) == meta.get("npz_sha256"):
            with np.load(npz) as z:
                return {k: z[k] for k in z.files}, {**meta, "cache_hit": True}
    arrays, meta = build()
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, **arrays)
    meta = {**meta, "key": key, "version": CACHE_VERSION, "created_at": utc_now(), "npz_sha256": sha256_file(npz),
            "shapes": {k: list(np.shape(v)) for k, v in arrays.items()}}
    write_json(meta_p, meta)
    return arrays, {**meta, "cache_hit": False}
