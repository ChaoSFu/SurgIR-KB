"""API backend for closed multimodal models.

Implemented provider: `openai_compatible` (POST {base_url}/chat/completions with base64 data-URL images),
which covers OpenAI and the many services / local servers exposing the same schema. Other native
APIs can be added as a subclass overriding `_payload` / `_parse` (see PROVIDERS).

* the API key is read from the environment variable named by `api_key_env`; it is never logged,
  stored in configs/results, or printed;
* images: fixed order (top view, side view), sent once each as clean PNG re-encodings;
* no tools, no web search, no system knowledge, no few-shot examples - the prompt text only;
* retries ONLY for transport / service errors (timeouts, connection errors, HTTP 408/409/429/5xx);
  a successful response is never re-requested, whatever its content.
"""
from __future__ import annotations

import base64
import os
import random
import threading
import time

from .base import BaseVLMClient, PreparedImage, VLMResult, split_parts

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class APIConfigError(RuntimeError):
    pass


class APIVLMClient(BaseVLMClient):
    backend = "api"

    def __init__(self, model_cfg: dict, gen_cfg: dict):
        super().__init__(model_cfg, gen_cfg)
        self.provider = model_cfg.get("provider", "openai_compatible")
        self.base_url = str(model_cfg.get("base_url") or "").rstrip("/")
        self.api_key_env = model_cfg.get("api_key_env") or "VLM_API_KEY"
        self._session = None                       # set by load(); worker threads get their own session
        self._local = threading.local()

    def needs_png_bytes(self) -> bool:
        return True

    def _key(self) -> str:
        k = os.environ.get(self.api_key_env)
        if not k:
            raise APIConfigError(f"environment variable {self.api_key_env} is not set (API key is read from the environment only)")
        return k

    def load(self) -> None:
        import requests
        if self.provider not in PROVIDERS:
            raise APIConfigError(f"provider '{self.provider}' not implemented (available: {sorted(PROVIDERS)})")
        if not self.base_url or self.base_url.startswith("YOUR_"):
            raise APIConfigError("model.base_url is a placeholder - set it in configs/*.server.yaml")
        if not self.name or self.name.startswith("YOUR_"):
            raise APIConfigError("model.name is a placeholder - set the provider's model id")
        self._key()
        self._session = requests.Session()

    # ------------------------------------------------------------------ request
    def _payload(self, images: list[PreparedImage], prompt: str) -> dict:
        return self._payload_parts([*images, prompt])

    def _payload_parts(self, parts: list) -> dict:
        detail = self.model_cfg.get("image_detail")          # e.g. "high" (OpenAI); omitted when null
        content = []
        for p in parts:
            if isinstance(p, PreparedImage):
                part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(p.png_bytes).decode("ascii")}}
                if detail:
                    part["image_url"]["detail"] = detail
                content.append(part)
            else:
                content.append({"type": "text", "text": p})
        g = self.gen_cfg
        body = {"model": self.name, "messages": [{"role": "user", "content": content}]}
        if g.get("temperature") is not None:
            body["temperature"] = g["temperature"]
        if g.get("top_p") is not None:
            body["top_p"] = g["top_p"]
        if g.get("seed") is not None and self.model_cfg.get("send_seed", False):
            body["seed"] = g["seed"]
        body[self.model_cfg.get("max_tokens_param", "max_tokens")] = int(g.get("max_output_tokens", 512))
        reasoning = self.model_cfg.get("reasoning")
        if reasoning:                                         # provider-specific, passed through verbatim
            body.update(reasoning if isinstance(reasoning, dict) else {"reasoning_effort": reasoning})
        body.update(self.model_cfg.get("extra_body") or {})
        return body

    def request_preview(self, images: list, prompt: str | None = None) -> dict:
        """The request body with image data elided (`images` may also be a full parts list)."""
        b = self._payload_parts(list(images) if prompt is None else [*images, prompt])
        for part in b["messages"][0]["content"]:
            if part["type"] == "image_url":
                part["image_url"]["url"] = "data:image/png;base64,<elided>"
        return b

    def _cost(self, usage: dict) -> float | None:
        if usage.get("cost") is not None:                    # some gateways report cost directly
            try:
                return float(usage["cost"])
            except (TypeError, ValueError):
                return None
        price = self.model_cfg.get("pricing") or {}
        pin, pout = price.get("input_per_1m_tokens"), price.get("output_per_1m_tokens")
        if pin is None or pout is None or usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
            return None
        return usage["prompt_tokens"] / 1e6 * float(pin) + usage["completion_tokens"] / 1e6 * float(pout)

    def _thread_session(self):
        import requests
        if threading.current_thread() is threading.main_thread():
            return self._session
        if getattr(self._local, "session", None) is None:
            self._local.session = requests.Session()
        return self._local.session

    def predict_parts(self, parts: list) -> VLMResult:
        import requests
        if self._session is None:
            self.load()
        session = self._thread_session()
        images, _ = split_parts(parts)
        body = self._payload_parts(parts)
        url = f"{self.base_url}/chat/completions"
        timeout = float(self.gen_cfg.get("timeout", 120))
        max_retries = int(self.gen_cfg.get("max_retries", 3))
        last_err, last_type = None, None
        t_total = time.perf_counter()
        for attempt in range(1, max_retries + 2):
            t0 = time.perf_counter()
            try:
                r = session.post(url, json=body, timeout=timeout,
                                       headers={"Authorization": f"Bearer {self._key()}", "Content-Type": "application/json"})
            except (requests.Timeout, requests.ConnectionError) as e:
                last_err, last_type = f"{type(e).__name__}: {str(e)[:300]}", type(e).__name__
            else:
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        return VLMResult(raw_response=None, status="inference_error", error="non-JSON HTTP 200 body",
                                         error_type="BadResponse", attempts=attempt)
                    return self._parse(data, (time.perf_counter() - t0) * 1000.0, attempt, images)
                last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                last_type = f"HTTP{r.status_code}"
                if r.status_code not in RETRYABLE_STATUS:
                    break                                     # auth / bad request: retrying cannot help
            if attempt <= max_retries:
                time.sleep(min(60.0, 2 ** attempt + random.random()))
        return VLMResult(raw_response=None, status="inference_error", error=last_err, error_type=last_type,
                         latency_ms=(time.perf_counter() - t_total) * 1000.0, attempts=attempt)

    def _parse(self, data: dict, latency_ms: float, attempts: int, images: list[PreparedImage]) -> VLMResult:
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        text = msg.get("content")
        if isinstance(text, list):                            # some servers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        rc = msg.get("reasoning_content") or msg.get("reasoning")        # separate reasoning channel (not part of the answer)
        return VLMResult(
            raw_response=text, status="success" if text is not None else "inference_error",
            error=None if text is not None else "response without message content", error_type=None if text is not None else "EmptyContent",
            latency_ms=latency_ms, input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"), cost_usd=self._cost(usage), model_version=data.get("model"),
            attempts=attempts, model_input_resolution=[list(im.sent_size) for im in images],
            extra={"finish_reason": choices[0].get("finish_reason") if choices else None,
                   "system_fingerprint": data.get("system_fingerprint"), "response_id": data.get("id"),
                   "reasoning_content_present": bool(rc), "reasoning_chars": len(rc) if isinstance(rc, str) else None})

    # ------------------------------------------------------------------ provenance
    def describe(self) -> dict:
        mc = self.model_cfg
        return {"backend": self.backend, "provider": self.provider, "name": self.name, "base_url": self.base_url,
                "api_key_env": self.api_key_env, "api_key_set": bool(os.environ.get(self.api_key_env)),
                "image_detail": mc.get("image_detail"), "reasoning": mc.get("reasoning"), "extra_body": mc.get("extra_body"),
                "max_tokens_param": mc.get("max_tokens_param", "max_tokens"), "pricing": mc.get("pricing"),
                **({"send_seed": True} if mc.get("send_seed") else {})}

    def fingerprint(self) -> dict:
        mc = self.model_cfg
        return {"backend": self.backend, "provider": self.provider, "name": self.name, "base_url": self.base_url,
                "image_detail": mc.get("image_detail"), "reasoning": mc.get("reasoning"), "extra_body": mc.get("extra_body"),
                **({"send_seed": True} if mc.get("send_seed") else {})}     # only when on: earlier fingerprints unchanged


PROVIDERS = {"openai_compatible": APIVLMClient}
