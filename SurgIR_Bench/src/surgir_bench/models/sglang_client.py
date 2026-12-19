"""SGLang backend: the same Qwen3.5-9B checkpoint served by a local SGLang server (OpenAI-compatible /v1/chat/completions).

Why a dedicated client instead of api_client.openai_compatible:
  * SGLang fills every sampling key a request leaves out from the checkpoint's generation_config.json, so leaving
    temperature out (as the API client does for greedy runs) would silently sample. Greedy decoding is therefore
    always sent explicitly: temperature 0, top_p 1, top_k 1. Sampling (do_sample true) is refused;
  * the output limit is generation.max_new_tokens (the local backend's key), sent as max_tokens;
  * thinking is set through chat_template_kwargs.enable_thinking, the chat-template variable the local backend sets;
  * images are sent as lossless PNG of exactly the pixels the local backend hands to the processor;
  * the fingerprint holds the checkpoint hashes, the explicit request sampling and every reported server argument
    that can change greedy outputs, so a resume refuses to mix servers and HF / SGLang answers never share a cache entry.
The server is expected on 127.0.0.1 and is not exposed, so no API key is sent. Retries happen only for transport and
service errors; a successful response is never requested again, whatever its content.
"""
from __future__ import annotations

import base64
import io
import random
import threading
import time
from pathlib import Path

from .base import BaseVLMClient, PreparedImage, VLMResult, split_parts
from .local_qwen import inspect_checkpoint

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
REQUEST_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": 1}     # explicit greedy decoding
IMAGE_ENCODING = "png_lossless_v1"
# server arguments that can change greedy outputs (reported by /server_info); missing keys are left out of the fingerprint
OUTPUT_ARGS = ("attention_backend", "prefill_attention_backend", "decode_attention_backend", "mm_attention_backend", "sampling_backend",
               "enable_deterministic_inference", "disable_radix_cache", "dtype", "kv_cache_dtype", "quantization", "chunked_prefill_size",
               "disable_cuda_graph", "enable_torch_compile", "tp_size", "dp_size", "pp_size", "speculative_algorithm", "reasoning_parser",
               "chat_template", "mamba_ssm_dtype", "revision", "load_format")
SECRET_WORDS = ("key", "token", "secret", "password")


class SGLangError(RuntimeError):
    pass


def png_bytes(p: PreparedImage) -> bytes:
    """Lossless PNG of the prepared pixels (deterministic; memoised on the image object)."""
    if p.png_bytes is None:
        buf = io.BytesIO()
        p.image.convert("RGB").save(buf, format="PNG", optimize=False)
        p.png_bytes = buf.getvalue()
    return p.png_bytes


def redact(d: dict) -> dict:
    return {k: ("<redacted>" if any(w in k.lower() for w in SECRET_WORDS) and v not in (None, "", False) else v) for k, v in d.items()}


def server_output_args(info: dict) -> dict:
    return {k: info[k] for k in OUTPUT_ARGS if k in info}


class SGLangClient(BaseVLMClient):
    backend = "sglang"

    def __init__(self, model_cfg: dict, gen_cfg: dict):
        super().__init__(model_cfg, gen_cfg)
        self.base_url = str(model_cfg.get("base_url") or "http://127.0.0.1:30000").rstrip("/")
        self.ckpt: dict = {}
        self.server: dict = {}
        self.model_info: dict = {}
        self._session = None
        self._local = threading.local()
        self._lock = threading.Lock()

    def needs_png_bytes(self) -> bool:
        return True

    # ------------------------------------------------------------------ connection
    def _get(self, *paths: str) -> dict:
        import requests
        last = None
        for p in paths:
            try:
                r = requests.get(self.base_url + p, timeout=30)
            except (requests.Timeout, requests.ConnectionError) as e:
                raise SGLangError(f"SGLang server not reachable at {self.base_url} ({type(e).__name__}); start it first (see the runbook)") from e
            if r.status_code == 200:
                try:
                    return r.json() if r.content else {}
                except ValueError:
                    return {}
            last = f"{p}: HTTP {r.status_code}"
        raise SGLangError(f"SGLang server at {self.base_url} did not answer {' / '.join(paths)} ({last})")

    def probe(self) -> None:
        """Health, server arguments and served model; checks the server serves the configured checkpoint."""
        with self._lock:
            if self.server:
                return
            if bool(self.gen_cfg.get("do_sample", False)):
                raise SGLangError("the SGLang client supports greedy decoding only (generation.do_sample must be false)")
            if self.model_cfg.get("processor_min_pixels") or self.model_cfg.get("processor_max_pixels"):
                raise SGLangError("processor_min_pixels / processor_max_pixels are not passed to the SGLang server - leave them null")
            self._get("/health")
            info = self._get("/server_info", "/get_server_info")
            info = {k: v for k, v in info.items() if k != "internal_states"}
            self.model_info = self._get("/model_info", "/get_model_info")
            want = str(self.model_cfg.get("model_path") or "")
            if not want or want.startswith("/path/to"):
                raise SGLangError("model.model_path is a placeholder - set it in the server config (the folder the SGLang server loads)")
            served = str(info.get("model_path") or self.model_info.get("model_path") or "")
            if not served or Path(served).resolve() != Path(want).resolve():
                raise SGLangError(f"the SGLang server serves '{served}', but model.model_path is '{want}' - start the server with that folder")
            self.ckpt = inspect_checkpoint(Path(want))
            self.server = redact(info)

    def load(self) -> None:
        import requests
        self.probe()
        if self._session is None:
            self._session = requests.Session()

    def _thread_session(self):
        import requests
        if getattr(self._local, "session", None) is None:
            self._local.session = requests.Session()
        return self._local.session

    # ------------------------------------------------------------------ request
    def payload(self, parts: list) -> dict:
        content = []
        for p in parts:
            if isinstance(p, PreparedImage):
                content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png_bytes(p)).decode("ascii")}})
            else:
                content.append({"type": "text", "text": p})
        model = str(self.server.get("served_model_name") or self.server.get("model_path") or self.model_cfg.get("model_path"))
        return {"model": model, "messages": [{"role": "user", "content": content}], **REQUEST_SAMPLING, "n": 1, "stream": False,
                "max_tokens": int(self.gen_cfg.get("max_new_tokens", 512)), "skip_special_tokens": True,
                "chat_template_kwargs": {"enable_thinking": bool(self.model_cfg.get("enable_thinking", False))}}

    def predict_parts(self, parts: list) -> VLMResult:
        import requests
        if self._session is None:
            self.load()
        session = self._thread_session()
        images, _ = split_parts(parts)
        body = self.payload(parts)
        timeout = float(self.model_cfg.get("timeout_s", 900))
        max_retries = int(self.model_cfg.get("max_retries", 3))
        last_err, last_type = None, None
        t_total = time.perf_counter()
        for attempt in range(1, max_retries + 2):
            t0 = time.perf_counter()
            try:
                r = session.post(self.base_url + "/v1/chat/completions", json=body, timeout=timeout)
            except (requests.Timeout, requests.ConnectionError) as e:
                last_err, last_type = f"{type(e).__name__}: {str(e)[:300]}", type(e).__name__
            else:
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        return VLMResult(raw_response=None, status="inference_error", error="non-JSON HTTP 200 body", error_type="BadResponse", attempts=attempt)
                    return self._parse(data, (time.perf_counter() - t0) * 1000.0, attempt, images)
                last_err, last_type = f"HTTP {r.status_code}: {r.text[:300]}", f"HTTP{r.status_code}"
                if r.status_code not in RETRYABLE_STATUS:
                    break
            if attempt <= max_retries:
                time.sleep(min(60.0, 2 ** attempt + random.random()))
        return VLMResult(raw_response=None, status="inference_error", error=last_err, error_type=last_type,
                         latency_ms=(time.perf_counter() - t_total) * 1000.0, attempts=attempt)

    def _parse(self, data: dict, latency_ms: float, attempts: int, images: list[PreparedImage]) -> VLMResult:
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        text = msg.get("content")
        if isinstance(text, list):
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        usage = data.get("usage") or {}
        rc = msg.get("reasoning_content")
        fin = choices[0].get("finish_reason") if choices else None
        return VLMResult(
            raw_response=text, status="success" if text is not None else "inference_error",
            error=None if text is not None else "response without message content", error_type=None if text is not None else "EmptyContent",
            latency_ms=latency_ms, input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
            model_version=self.ckpt.get("hf_snapshot_commit") or (self.ckpt.get("config_sha256") or "")[:12], attempts=attempts,
            model_input_resolution=None,                      # not reported by the server; parity compares input_tokens instead
            extra={"finish_reason": fin.get("type") if isinstance(fin, dict) else fin,
                   "sent_sizes": [list(im.sent_size) for im in images], "response_id": data.get("id"),
                   "contains_think_tag": isinstance(text, str) and ("<think>" in text or "</think>" in text),
                   "reasoning_content_present": bool(rc)})

    # ------------------------------------------------------------------ provenance
    def describe(self) -> dict:
        self.probe()
        return {"backend": self.backend, "name": self.name, "base_url": self.base_url, "model_path": str(self.model_cfg.get("model_path")),
                "checkpoint": self.ckpt, "request_sampling": REQUEST_SAMPLING, "image_encoding": IMAGE_ENCODING,
                "enable_thinking": bool(self.model_cfg.get("enable_thinking", False)), "server_info": self.server, "model_info": self.model_info}

    def fingerprint(self) -> dict:
        self.probe()
        return {"backend": self.backend, "name": self.name,
                "checkpoint": {k: self.ckpt.get(k) for k in ("config_sha256", "weights_index_sha256", "hf_snapshot_commit")},
                "enable_thinking": bool(self.model_cfg.get("enable_thinking", False)),
                "request_sampling": REQUEST_SAMPLING, "image_encoding": IMAGE_ENCODING,
                "sglang_version": self.server.get("version"), "server_args": server_output_args(self.server)}
