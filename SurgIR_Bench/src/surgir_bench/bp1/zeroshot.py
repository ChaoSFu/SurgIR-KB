"""Benchmark phase 1: discriminative VLM zero-shot classification (B05 CLIP, B06 SigLIP2).

Vocabulary: the 94 canonical type names of the frozen taxonomy only (no aliases, families, morphology, reference images
or target-domain examples), one fixed template: "a photo of a surgical instrument called {name}."
For each pair: both views and every class text are encoded and L2-normalised; the cosine similarities of the two views
are averaged with equal weights; the highest-scoring type is the prediction (L1 from the taxonomy). The same rule
restricted to the dev_v2-seen types gives the common-class-space sensitivity prediction. No training, no prompt search.

* CLIP: transformers CLIPModel / CLIPProcessor (default: the official OpenAI ViT-B/16 weights), the model's own image
  processor and tokenizer (padding, truncation at the model limit).
* SigLIP2: the SigLIP2 encoder of the retrieval stack (retrieval/encoders.py: R14's model, pinned revision, its image
  processor, lowercased text padded to 64 tokens).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

TEMPLATE = "a photo of a surgical instrument called {name}."


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class CLIPEncoder:
    kind = "clip"

    def __init__(self, cfg: dict):
        self.cfg = {"model_id": "openai/clip-vit-base-patch16", "model_revision": None, "model_path": None, "device": "auto",
                    "dtype": "float32", "cache_dir": None, "local_files_only": False, "batch_size": 16, **(cfg or {})}
        self.model = None

    def load(self):
        if self.model is not None:
            return self
        import torch
        from transformers import CLIPModel, CLIPProcessor

        from ..retrieval.encoders import _device
        c = self.cfg
        src = c["model_path"] or c["model_id"]
        kw = {"local_files_only": bool(c["local_files_only"])}
        if not c["model_path"]:
            kw.update(revision=c["model_revision"], cache_dir=c["cache_dir"])
        self.model = CLIPModel.from_pretrained(src, dtype=getattr(torch, c["dtype"]), **kw).eval()
        self.processor = CLIPProcessor.from_pretrained(src, **kw)
        self.torch, self.dev = torch, _device(torch, c["device"])
        self.model.to(self.dev)
        return self

    @staticmethod
    def _pooled(out):
        return getattr(out, "pooler_output", out)

    def encode_images(self, images: list) -> np.ndarray:
        self.load()
        feats = []
        for i in range(0, len(images), int(self.cfg["batch_size"])):
            px = self.processor.image_processor([im.convert("RGB") for im in images[i:i + int(self.cfg["batch_size"])]], return_tensors="pt")
            with self.torch.no_grad():
                f = self._pooled(self.model.get_image_features(pixel_values=px["pixel_values"].to(self.dev)))
            feats.append(l2n(f.float().cpu().numpy()))
        return np.concatenate(feats)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.load()
        tok = self.processor.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with self.torch.no_grad():
            f = self._pooled(self.model.get_text_features(**{k: v.to(self.dev) for k, v in tok.items()}))
        return l2n(f.float().cpu().numpy())

    def identity(self) -> dict:
        c = self.cfg
        out = {"encoder": "clip", "model_id": c["model_id"], "model_revision": c["model_revision"], "model_path": c["model_path"],
               "dtype": c["dtype"], "feature": "projected pooled embedding (get_image_features / get_text_features)"}
        if self.model is not None:
            ip = self.processor.image_processor
            out.update(resolved_revision=getattr(self.model.config, "_commit_hash", None), model_class=type(self.model).__name__,
                       preprocess=f"{type(ip).__name__}: resize {ip.size}, center crop {getattr(ip, 'crop_size', None)}, "
                                  f"mean {list(ip.image_mean)}, std {list(ip.image_std)}")
        return out


def make_encoder(kind: str, cfg: dict):
    if kind == "clip":
        return CLIPEncoder(cfg)
    if kind == "siglip2":
        from ..retrieval.encoders import SigLIP2Encoder
        return SigLIP2Encoder(cfg)
    raise ValueError("encoder must be clip or siglip2")


def classify(encoder, pairs: list[dict], vocab: list[dict], seen: list[str], topk: int = 5) -> tuple[list[dict], dict]:
    """pairs: {sample_id, images: [top PIL, side PIL]}; vocab: [{type_id, canonical_name}]. Returns predictions and timing."""
    texts = [TEMPLATE.format(name=v["canonical_name"]) for v in vocab]
    ids = [v["type_id"] for v in vocab]
    t0 = time.perf_counter()
    T = encoder.encode_texts(texts)
    t_text = time.perf_counter() - t0
    seen_idx = np.array([i for i, t in enumerate(ids) if t in set(seen)])
    out, t_img = [], 0.0
    for p in pairs:
        t1 = time.perf_counter()
        F = encoder.encode_images(p["images"])                      # [top, side]
        s = (F @ T.T).mean(axis=0)                                  # equal-weight average of the two views' cosines
        t_img += time.perf_counter() - t1
        order = np.argsort(-s, kind="stable")
        so = seen_idx[np.argsort(-s[seen_idx], kind="stable")]
        out.append({"sample_id": p["sample_id"], "pred_type": ids[order[0]], "pred_type_seen": ids[so[0]],
                    "topk": [[ids[i], round(float(s[i]), 6)] for i in order[:topk]]})
    return out, {"text_encoding_seconds": round(t_text, 3), "image_seconds": round(t_img, 3),
                 "latency_ms_per_pair": round(1000 * t_img / max(1, len(pairs)), 3), "templates": len(texts)}


def load_view_images(q: dict, dataset_root: Path) -> list:
    from PIL import Image
    ims = []
    for view in ("topCam", "sideView"):
        rel = next(im["path"] for im in q["images"] if im["view"] == view)
        with Image.open(Path(dataset_root) / rel) as im:
            im.load()
            ims.append(im.convert("RGB"))
    return ims
