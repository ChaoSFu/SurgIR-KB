"""Offline mock backend (tests, pipeline smoke tests on machines without GPU / API access).

The mock never sees labels. It returns configured responses:
  mode: constant     -> always `responses[0]`
  mode: hash_cycle   -> responses[ sha256(pixels of image 1) mod len(responses) ]  (deterministic, order-free)
  fail_first_calls: N -> the first N calls raise a simulated transient service error (to test retries/resume)
  prompt_rules: [{contains: "...", responses: [...]}] -> the first rule whose text occurs in the prompt answers
                     instead (constant / hash_cycle over its own responses); for multi-call methods (E2, E4)
It also records exactly what it received so tests can assert that no label / path reached the model.
Mock outputs are NOT experimental results and are labelled backend=mock everywhere.
"""
from __future__ import annotations

import hashlib
import threading

from .base import BaseVLMClient, PreparedImage, VLMResult, split_parts

DEFAULT_RESPONSE = '{"L1": "Unknown", "L2": "Unknown", "L3": "Unknown"}'


class MockVLMClient(BaseVLMClient):
    backend = "mock"

    def __init__(self, model_cfg: dict, gen_cfg: dict):
        super().__init__(model_cfg, gen_cfg)
        self.responses = list(model_cfg.get("responses") or [DEFAULT_RESPONSE])
        self.mode = model_cfg.get("mode", "constant")
        self.fail_first = int(model_cfg.get("fail_first_calls", 0))
        self.rules = [dict(r) for r in model_cfg.get("prompt_rules") or []]
        self.calls = 0
        self.received: list[dict] = []
        self._lock = threading.Lock()

    def predict_parts(self, parts: list) -> VLMResult:
        images, prompt = split_parts(parts)
        with self._lock:
            self.calls += 1
            n = self.calls
            self.received.append({"prompt": prompt, "n_images": len(images),
                                  "layout": ["image" if isinstance(p, PreparedImage) else "text" for p in parts],
                                  "texts": [p for p in parts if isinstance(p, str)],
                                  "image_attrs": [{"size": im.image.size, "info": dict(im.image.info),
                                                   "filename": getattr(im.image, "filename", ""),
                                                   "png_bytes": im.png_bytes} for im in images]})
        if n <= self.fail_first:
            return VLMResult(raw_response=None, status="inference_error", error="simulated transient service error",
                             error_type="ServiceUnavailable", latency_ms=0.0)
        pool = next((list(r.get("responses") or [r.get("response")]) for r in self.rules if str(r.get("contains")) in prompt), self.responses)
        if self.mode == "hash_cycle":
            h = int(hashlib.sha256(images[0].image.tobytes()).hexdigest(), 16)
            text = pool[h % len(pool)]
        else:
            text = pool[0]
        return VLMResult(raw_response=text, latency_ms=1.0, input_tokens=None, output_tokens=None, model_version="mock",
                         model_input_resolution=[list(im.sent_size) for im in images])

    def describe(self) -> dict:
        return {"backend": self.backend, "name": self.name, "mode": self.mode, "n_responses": len(self.responses),
                "note": "mock backend - outputs are configured strings, not model predictions"}

    def fingerprint(self) -> dict:
        return {"backend": self.backend, "name": self.name, "mode": self.mode,
                "responses_sha256": hashlib.sha256("\n".join(self.responses).encode()).hexdigest(),
                **({"prompt_rules_sha256": hashlib.sha256(repr(self.rules).encode()).hexdigest()} if self.rules else {})}
