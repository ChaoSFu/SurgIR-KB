"""Spatial patch tokens of the frozen SigLIP2 image tower (no training, no new parameters).

google/siglip2-base-patch16-384 (fixed-resolution SigLIP2, transformers SiglipModel): the image processor resizes
every image to 384 x 384 (bilinear, no aspect preservation, no padding, no crop), so every one of the 24 x 24 patch
tokens covers image content and there is no padding or special token. The vision tower returns
  last_hidden_state  [N, grid * grid, 768]  after post_layernorm (output of the 12th and last encoder layer),
  pooler_output      [N, 768]               the multi-head attention pooling head (MAP) over all patch tokens = the
                                            frozen global image embedding (get_image_features; SigLIP has no
                                            separate visual projection).
Patch features (pre-registered, not searched): last_hidden_state, each token L2-normalised; the pooling head is not
applied to single tokens. Tokens are row-major: token k covers model-input pixels rows [p * (k // g), p * (k // g + 1)),
cols [p * (k % g), p * (k % g + 1)) with p the patch size and g the grid.

High resolution: the same checkpoint with the processor resized to S x S and interpolate_pos_encoding=True (bicubic
interpolation of the 24 x 24 position-embedding grid; transformers' SiglipVisionEmbeddings). The MAP pooling head
attends over any number of tokens and no attention mask is needed (no padding), so global pooling at S is defined. The
checkpoint was not trained at S: features at S are an out-of-distribution use of a supported interface.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

FEATURE_LAYER = "last_hidden_state"
FEATURE_NOTE = "post_layernorm output of the last (12th) encoder layer; per-token L2 normalisation; no pooling head"
TOKEN_DTYPE = "float32"


def l2n_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def weights_file(model_id: str, revision: str | None, cache_dir: str | None = None) -> Path | None:
    from huggingface_hub import try_to_load_from_cache
    p = try_to_load_from_cache(model_id, "model.safetensors", revision=revision, cache_dir=cache_dir)
    return Path(p) if isinstance(p, (str, os.PathLike)) else None


def sha256_path(p: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class PatchEncoder:
    """Wraps a loaded surgir_bench SigLIP2Encoder; one forward pass gives the pooled embedding and the patch tokens."""

    def __init__(self, enc, image_size: int | None = None, batch_size: int = 8):
        self.enc = enc.load()
        ip = enc.processor.image_processor
        self.native = int(ip.size["height"])
        self.size = int(image_size or self.native)
        self.patch = int(enc.model.config.vision_config.patch_size)
        if self.size % self.patch:
            raise ValueError(f"image size {self.size} is not a multiple of the patch size {self.patch}")
        self.grid = self.size // self.patch
        self.batch_size = int(batch_size)

    @property
    def interpolate(self) -> bool:
        return self.size != self.native

    def pixel_values(self, images: list):
        ip = self.enc.processor.image_processor
        kw = {"size": {"height": self.size, "width": self.size}} if self.interpolate else {}
        return ip([im.convert("RGB") for im in images], return_tensors="pt", **kw)["pixel_values"]

    def encode(self, images: list) -> dict:
        """-> {"pooled": [N, d] L2, "tokens": [N, grid * grid, d] float32, per-token L2}."""
        torch = self.enc.torch
        pooled, tokens = [], []
        for i in range(0, len(images), self.batch_size):
            px = self.pixel_values(images[i:i + self.batch_size]).to(self.enc.dev)
            with torch.no_grad():
                out = self.enc.model.vision_model(pixel_values=px, interpolate_pos_encoding=self.interpolate)
            h = out.last_hidden_state
            if h.shape[1] != self.grid * self.grid:
                raise RuntimeError(f"{h.shape[1]} tokens, expected {self.grid}x{self.grid} (special or padding tokens?)")
            pooled.append(l2n_rows(out.pooler_output.float().cpu().numpy()))
            tokens.append(l2n_rows(h.float().cpu().numpy()).astype(np.float32))
        return {"pooled": np.concatenate(pooled), "tokens": np.concatenate(tokens)}

    def identity(self) -> dict:
        ip = self.enc.processor.image_processor
        c = self.enc.cfg
        return {"model_id": c["model_id"], "model_revision": c["model_revision"], "model_class": type(self.enc.model).__name__,
                "processor": type(ip).__name__, "resize": f"plain resize to {self.size}x{self.size}, resample {int(ip.resample)} (bilinear), "
                f"no aspect preservation, no padding, no crop", "rescale": float(ip.rescale_factor), "mean": list(ip.image_mean),
                "std": list(ip.image_std), "native_size": self.native, "image_size": self.size, "patch_size": self.patch, "grid": self.grid,
                "tokens": self.grid * self.grid, "interpolate_pos_encoding": self.interpolate, "feature_layer": FEATURE_LAYER,
                "feature_note": FEATURE_NOTE, "token_dtype": TOKEN_DTYPE, "dim": int(self.enc.model.config.vision_config.hidden_size)}
