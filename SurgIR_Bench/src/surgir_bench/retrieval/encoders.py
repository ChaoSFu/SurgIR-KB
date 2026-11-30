"""Frozen pre-trained encoders for retrieval diagnostics stage 3 (no training, local weights only by default).

* DINOv3Encoder: HF DINOv3 ViT (e.g. facebook/dinov3-vitb16-pretrain-lvd1689m). Same preprocessing as the KB DINOv2
  encoder (pad to a square with the border-median colour, resize to `image_size`, ImageNet mean / std). The model
  output is [CLS, register tokens, patch tokens]; the register tokens are excluded from the patch mean.
  feature_type: cls | cls+meanpatch (concat of L2(CLS) and L2(mean patch), L2-normalised, as for DINOv2).
* SigLIP2Encoder: HF SigLIP2 (e.g. google/siglip2-base-patch16-384) with its own image processor and the pooled,
  projected image / text embeddings (no DINO-style CLS + patch mean); texts are padded to the model's fixed length.
Every encoder reports identity(): model id, revision, input size, preprocessing, feature, dimension.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def l2n(x: np.ndarray) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def pad_to_square(im: Image.Image) -> Image.Image:
    """Same rule as surgir_kb.vision.embed.pad_to_square: composite on white, pad with the border-median colour."""
    rgba = im.convert("RGBA")
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
    a = np.asarray(rgb)
    border = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])
    fill = tuple(int(x) for x in np.median(border, axis=0))
    s = max(rgb.size)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(rgb, ((s - rgb.width) // 2, (s - rgb.height) // 2))
    return canvas


def _device(torch, dev: str) -> str:
    if dev != "auto":
        return dev
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def weights_sha256(model_dir) -> str | None:
    """SHA-256 of the safetensors weight file(s) of a local snapshot (sorted by name), or None if there are none."""
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


class DINOv3Encoder:
    kind = "dinov3"

    def __init__(self, cfg: dict):
        self.cfg = {"model_id": "facebook/dinov3-vitb16-pretrain-lvd1689m", "model_revision": None, "model_path": None, "device": "auto",
                    "dtype": "float32", "image_size": 448, "feature_type": "cls+meanpatch", "cache_dir": None, "local_files_only": True,
                    "batch_size": 16, **(cfg or {})}
        if self.cfg["image_size"] % 16:
            raise ValueError("DINOv3 ViT-B/16 needs an image_size that is a multiple of 16")
        if self.cfg["feature_type"] not in ("cls", "cls+meanpatch"):
            raise ValueError("feature_type must be cls or cls+meanpatch")
        self.model = None
        self.weights_sha256 = None

    @classmethod
    def from_model(cls, model, cfg: dict | None = None):       # offline tests: an already built (e.g. random tiny) model
        e = cls(cfg or {})
        import torch
        e.model, e.torch, e.dev = model.eval(), torch, "cpu"
        return e

    def load(self):
        if self.model is not None:
            return self
        import torch
        from transformers import AutoModel
        c = self.cfg
        src = c["model_path"] or c["model_id"]
        kw = {"local_files_only": bool(c["local_files_only"]), "dtype": getattr(torch, c["dtype"])}
        if not c["model_path"]:
            kw.update(revision=c["model_revision"], cache_dir=c["cache_dir"])
        try:
            self.model = AutoModel.from_pretrained(src, **kw).eval()
        except OSError as e:
            raise FileNotFoundError(f"DINOv3 weights not available locally ({src}); no automatic download: {e}") from e
        if c["model_path"]:                                       # a local snapshot has no Hub revision: record the weights instead
            self.weights_sha256 = weights_sha256(c["model_path"])
        self.torch, self.dev = torch, _device(torch, c["device"])
        self.model.to(self.dev)
        return self

    def preprocess(self, im: Image.Image) -> np.ndarray:
        s = int(self.cfg["image_size"])
        x = np.asarray(pad_to_square(im).resize((s, s), Image.BICUBIC), dtype=np.float32) / 255.0
        return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

    def tokens(self, batch: np.ndarray):
        with self.torch.no_grad():
            out = self.model(pixel_values=self.torch.from_numpy(batch).to(self.dev, dtype=next(self.model.parameters()).dtype))
        hs = out.last_hidden_state.float().cpu().numpy()
        r = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        return hs[:, 0], hs[:, 1 + r:]                           # CLS, image patches (register tokens dropped)

    def encode_images(self, images: list) -> np.ndarray:
        self.load()
        feats = []
        bs = int(self.cfg["batch_size"])
        for i in range(0, len(images), bs):
            cls_, patch = self.tokens(np.stack([self.preprocess(im) for im in images[i:i + bs]]))
            if self.cfg["feature_type"] == "cls":
                feats.append(l2n(cls_))
            else:
                feats.append(l2n(np.concatenate([l2n(cls_), l2n(patch.mean(axis=1))], axis=1)))
        return np.concatenate(feats)

    def identity(self) -> dict:
        c = self.cfg
        m = self.model.config if self.model is not None else None
        return {"encoder": "dinov3", "model_id": c["model_id"], "model_revision": c["model_revision"], "model_path": c["model_path"],
                "image_size": c["image_size"], "preprocess": "pad_square_bgmedian + bicubic resize + ImageNet mean/std",
                "feature_type": c["feature_type"], "dtype": c["dtype"],
                "num_register_tokens": int(getattr(m, "num_register_tokens", 0) or 0) if m else None,
                "hidden_size": getattr(m, "hidden_size", None) if m else None, "weights_sha256": self.weights_sha256}


class SigLIP2Encoder:
    kind = "siglip2"

    def __init__(self, cfg: dict):
        self.cfg = {"model_id": "google/siglip2-base-patch16-384", "model_revision": None, "model_path": None, "device": "auto",
                    "dtype": "float32", "cache_dir": None, "local_files_only": True, "batch_size": 16, "text_max_length": 64, **(cfg or {})}
        self.model = None
        self.truncated = 0

    def load(self):
        if self.model is not None:
            return self
        import torch
        from transformers import AutoModel, AutoProcessor
        c = self.cfg
        src = c["model_path"] or c["model_id"]
        kw = {"local_files_only": bool(c["local_files_only"])}
        if not c["model_path"]:
            kw.update(revision=c["model_revision"], cache_dir=c["cache_dir"])
        try:
            self.model = AutoModel.from_pretrained(src, dtype=getattr(torch, c["dtype"]), **kw).eval()
            self.processor = AutoProcessor.from_pretrained(src, **kw)
        except OSError as e:
            raise FileNotFoundError(f"SigLIP2 weights not available locally ({src}); no automatic download: {e}") from e
        self.torch, self.dev = torch, _device(torch, c["device"])
        self.model.to(self.dev)
        return self

    def view(self, im: Image.Image) -> Image.Image:
        """What the image processor feeds the model (for display): a plain resize to its fixed size, no padding."""
        self.load()
        s = self.processor.image_processor.size
        return im.convert("RGB").resize((s["width"], s["height"]), Image.BILINEAR)

    @staticmethod
    def _pooled(out):
        return getattr(out, "pooler_output", out)

    def encode_images(self, images: list) -> np.ndarray:
        self.load()
        feats = []
        bs = int(self.cfg["batch_size"])
        for i in range(0, len(images), bs):
            px = self.processor.image_processor([im.convert("RGB") for im in images[i:i + bs]], return_tensors="pt")
            with self.torch.no_grad():
                f = self._pooled(self.model.get_image_features(pixel_values=px["pixel_values"].to(self.dev)))
            feats.append(l2n(f.float().cpu().numpy()))
        return np.concatenate(feats)

    TEXT_PREPROCESS = "lowercase"          # SigLIP / SigLIP2 were trained on lowercased text (model documentation)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.load()
        n = int(self.cfg["text_max_length"])
        feats = []
        for i in range(0, len(texts), 64):
            chunk = [t.lower() for t in texts[i:i + 64]]
            full = self.processor.tokenizer(chunk, padding=False, truncation=False)["input_ids"]
            self.truncated += sum(len(x) > n for x in full)
            tok = self.processor.tokenizer(chunk, padding="max_length", max_length=n, truncation=True, return_tensors="pt")
            with self.torch.no_grad():
                f = self._pooled(self.model.get_text_features(**{k: v.to(self.dev) for k, v in tok.items()}))
            feats.append(l2n(f.float().cpu().numpy()))
        return np.concatenate(feats)

    def identity(self) -> dict:
        c = self.cfg
        out = {"encoder": "siglip2", "model_id": c["model_id"], "model_revision": c["model_revision"], "model_path": c["model_path"],
               "dtype": c["dtype"], "text_max_length": c["text_max_length"], "text_preprocess": self.TEXT_PREPROCESS, "feature": "pooled projected embedding (get_image_features / get_text_features)"}
        if self.model is not None:
            ip = self.processor.image_processor
            out.update(image_size=[ip.size["height"], ip.size["width"]], preprocess=f"{type(ip).__name__}: resize (no padding), mean {list(ip.image_mean)}, std {list(ip.image_std)}",
                       model_class=type(self.model).__name__, dim=int(self.model.config.vision_config.hidden_size), texts_truncated=self.truncated)
        return out


def make_encoder(name: str, cfg: dict):
    if name == "dinov3":
        return DINOv3Encoder(cfg)
    if name == "siglip2":
        return SigLIP2Encoder(cfg)
    raise ValueError("encoder must be dinov3 or siglip2")
