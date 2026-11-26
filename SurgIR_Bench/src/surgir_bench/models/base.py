"""Unified VLM client interface + leakage-safe image preparation.

A request is a list of *parts* (str text segments and PreparedImage images) in display order.
E1 sends [top view, side view, prompt]; retrieval-augmented methods (E3 FineG-RAG) interleave query
images, reference images and text. No file names, paths, folder names, sample ids or answers ever
reach a client - images are anonymised pixel copies.
"""
from __future__ import annotations

import io
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Union


@dataclass
class PreparedImage:
    """Pixels only. `image` is a fresh PIL image with no filename / metadata; `png_bytes` is a clean
    re-encoding (no text / EXIF chunks) for API upload."""
    image: Any
    original_size: tuple[int, int]
    sent_size: tuple[int, int]
    png_bytes: bytes | None = None

    def describe(self) -> dict:
        return {"original_size": list(self.original_size), "sent_size": list(self.sent_size)}


@dataclass
class VLMResult:
    raw_response: str | None
    status: str = "success"                 # success | inference_error
    error: str | None = None
    error_type: str | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None
    model_version: str | None = None
    attempts: int = 1
    model_input_resolution: list | None = None    # resolution actually seen by the model (when knowable)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def prepare_image(path: Path, max_side: int | None = None, max_pixels: int | None = None, encode_png: bool = False) -> PreparedImage:
    """Load locally, copy pixel data into a new image (drops filename, PNG text chunks, EXIF, ICC), and
    optionally downscale (never upscale). Default: original resolution (UFG-SIC images are 1000x1000)."""
    from PIL import Image
    with Image.open(path) as src:
        src.load()
        if src.mode in ("RGBA", "LA", "PA") or (src.mode == "P" and "transparency" in src.info):
            rgba = src.convert("RGBA")                     # transparent catalogue images -> white background
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.split()[-1])
        else:
            rgb = src.convert("RGB")
    clean = Image.new("RGB", rgb.size)
    clean.paste(rgb)
    w, h = clean.size
    scale = 1.0
    if max_side:
        scale = min(scale, max_side / max(w, h))
    if max_pixels:
        scale = min(scale, (max_pixels / (w * h)) ** 0.5)
    if scale < 1.0:
        clean = clean.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample=Image.Resampling.LANCZOS)
    clean.info = {}
    png = None
    if encode_png:
        buf = io.BytesIO()
        clean.save(buf, format="PNG", optimize=False)        # no pnginfo -> no text chunks
        png = buf.getvalue()
    return PreparedImage(image=clean, original_size=(w, h), sent_size=clean.size, png_bytes=png)


Part = Union[str, PreparedImage]


def split_parts(parts: list) -> tuple[list[PreparedImage], str]:
    """(images in order, all text segments joined) - for logging / mock inspection."""
    return [p for p in parts if isinstance(p, PreparedImage)], "\n".join(p for p in parts if isinstance(p, str))


class BaseVLMClient:
    """predict(images, prompt) / predict_parts(parts) -> VLMResult.
    Implementations must not retry because of answer content."""

    backend = "base"

    def __init__(self, model_cfg: dict, gen_cfg: dict):
        self.model_cfg = dict(model_cfg)
        self.gen_cfg = dict(gen_cfg)

    @property
    def name(self) -> str:
        return str(self.model_cfg.get("name"))

    def needs_png_bytes(self) -> bool:
        return False

    def load(self) -> None:
        """Load weights / open sessions once, before the first sample."""

    def predict(self, images: list[PreparedImage], prompt: str) -> VLMResult:
        """E1 layout: all images first (fixed order), then the prompt text."""
        return self.predict_parts([*images, prompt])

    def predict_batch(self, batch: list[tuple[list[PreparedImage], str]]) -> list[VLMResult]:
        return self.predict_parts_batch([[*ims, p] for ims, p in batch])

    def predict_parts(self, parts: list[Part]) -> VLMResult:
        raise NotImplementedError

    def predict_parts_batch(self, batch: list[list[Part]]) -> list[VLMResult]:
        return [self.predict_parts(p) for p in batch]

    def describe(self) -> dict:
        """Model identity / version information for experiment metadata (no secrets)."""
        return {"backend": self.backend, "name": self.name}

    def fingerprint(self) -> dict:
        """Everything that changes model outputs; resume refuses to mix runs whose fingerprints differ."""
        return {"backend": self.backend, "name": self.name}


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0
