"""E4 part encoder: the frozen SurgIR-KB DINOv2 encoder applied to query crops, so crops and the KB part
reference vectors (data/processed/vision/part_vectors.npy) live in the same space.

* weights are loaded with local_files_only=True (never downloaded): set ad_vrag.part_encoder.model_path to a local
  copy, or have the pinned revision in the Hugging Face cache;
* preprocessing and feature combination are imported from SurgIR-KB (surgir_kb.vision.embed), not re-implemented;
* self-check at load: re-encodes a few KB part images and requires cosine >= min_selfcheck_cosine with the stored
  vectors, so a different encoder / preprocessing can never be used silently;
* `mock` backend (offline tests with the mock VLM only): a deterministic 4x4 colour thumbnail vector.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


class MockPartEncoder:
    backend = "mock"

    def __init__(self, *_, **__):
        pass

    def load(self):
        return self

    @staticmethod
    def encode(images: list) -> np.ndarray:
        out = []
        for im in images:
            v = np.asarray(im.convert("RGB").resize((4, 4)), dtype=np.float32).reshape(-1) + 1.0
            out.append(v / np.linalg.norm(v))
        return np.asarray(out, dtype=np.float32)

    def identity(self) -> dict:
        return {"backend": "mock", "note": "4x4 colour thumbnail - offline tests only, not a visual encoder"}


class KBPartEncoder:
    backend = "kb_dinov2"

    def __init__(self, kb_root: Path, expected: dict, model_path: str | None = None, device: str = "auto"):
        self.kb_root, self.expected, self.model_path, self.device = Path(kb_root), dict(expected), model_path, device
        self.model = None

    def load(self):
        if self.model is not None:
            return self
        src = str(self.kb_root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        import torch
        from surgir_kb.vision.embed import combine, to_tensor_array, vision_config
        from transformers import AutoModel
        vcfg = vision_config()
        for k in ("model_id", "revision", "image_size", "preprocess_version", "feature"):
            if self.expected.get(k) is not None and vcfg.get(k) != self.expected[k]:
                raise RuntimeError(f"part encoder mismatch for {k}: SurgIR-KB vision.yaml {vcfg.get(k)!r} != E4 package {self.expected[k]!r}")
        source = self.model_path or self.expected["model_id"]
        kw = {"local_files_only": True}
        if not self.model_path:
            kw["revision"] = self.expected.get("revision")
        try:
            self.model = AutoModel.from_pretrained(source, **kw).eval()
        except OSError as e:
            raise SystemExit(f"DINOv2 weights not available locally ({source}); copy them to the server and set "
                             f"ad_vrag.part_encoder.model_path (no automatic download): {e}") from e
        dev = self.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(dev)
        self._torch, self._dev, self._combine, self._prep = torch, dev, combine, to_tensor_array
        self._size = int(self.expected.get("image_size") or vcfg["image_size"])
        return self

    def encode(self, images: list) -> np.ndarray:
        self.load()
        batch = np.stack([self._prep(im, self._size) for im in images])
        with self._torch.no_grad():
            hs = self.model(pixel_values=self._torch.from_numpy(batch).to(self._dev)).last_hidden_state.float().cpu().numpy()
        return self._combine(hs[:, 0], hs[:, 1:].mean(axis=1))

    def identity(self) -> dict:
        return {"backend": self.backend, **{k: self.expected.get(k) for k in ("model_id", "revision", "image_size", "preprocess_version", "feature")},
                "model_path": self.model_path}


def make_part_encoder(cfg: dict, kb_root: Path, expected: dict, vlm_backend: str):
    b = (cfg or {}).get("backend", "kb_dinov2")
    if b == "mock":
        if vlm_backend != "mock":
            raise SystemExit("ad_vrag.part_encoder.backend=mock is only allowed with the mock VLM backend (offline tests)")
        return MockPartEncoder()
    if b != "kb_dinov2":
        raise ValueError("ad_vrag.part_encoder.backend must be kb_dinov2 or mock")
    return KBPartEncoder(kb_root, expected, (cfg or {}).get("model_path"), (cfg or {}).get("device", "auto"))


def selfcheck(encoder, e4kb, n: int = 3, min_cosine: float = 0.995) -> dict:
    """Re-encode the first n part reference images and compare with the stored KB vectors."""
    from PIL import Image
    refs = e4kb.part_refs[:n]
    if not refs:
        return {"checked": 0, "min_cosine": None}
    ims = []
    for r in refs:
        with Image.open(e4kb.root / r["file"]) as im:
            im.load()
            ims.append(im.copy())
    v = encoder.encode(ims)
    cos = [float(a @ b) for a, b in zip(v, e4kb.part_vectors[:n])]
    res = {"checked": len(cos), "min_cosine": round(min(cos), 6), "required": min_cosine}
    if min(cos) < min_cosine:
        raise RuntimeError(f"part encoder self-check failed: cosine {min(cos):.4f} < {min_cosine} with the stored KB part vectors "
                           f"(different encoder weights or preprocessing)")
    return res
