"""Configurable LLM client for text-knowledge extraction (independent of the SurgIR-KB Anthropic client).

* providers: `openai_compatible` (POST {base_url}/chat/completions; json_schema / json_object / plain response
  formats, adapted per provider in the config) and `mock` (offline tests; never allowed into a release).
  New providers: subclass _Provider and register it in PROVIDERS.
* base URL, model name and key-variable name come from the config; the key only from that environment variable
  (never stored, logged or cached). No automatic model switching.
* retries only for transport errors and HTTP 408/409/425/429/5xx; client-side rate limit; timeouts.
* SQLite cache keyed by (source hash, provider, model, prompt hash, schema hash, generation parameters);
  token / cost ledger (cost = null when no pricing is configured or the provider reports none).
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..common.core import sha256_text, utc_now

RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class LLMConfigError(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str | None
    status: str = "success"                 # success | api_error
    error: str | None = None
    usage: dict = field(default_factory=dict)
    model_version: str | None = None
    latency_ms: float | None = None
    attempts: int = 1
    finish_reason: str | None = None


def strict_json_schema(schema: dict) -> dict:
    """Structured-output friendly schema: every object closed and fully required; drop keywords many providers reject."""
    s = json.loads(json.dumps(schema))

    def fix(node):
        if isinstance(node, dict):
            for k in ("default", "title", "minLength", "maxLength"):
                node.pop(k, None)
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}).keys())
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
    fix(s)
    return s


class _Provider:
    name = "base"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def check(self) -> None:
        pass

    def call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatibleProvider(_Provider):
    name = "openai_compatible"

    def check(self) -> None:
        c = self.cfg
        for k in ("base_url", "model_name"):
            if not c.get(k) or str(c[k]).startswith("YOUR_"):
                raise LLMConfigError(f"llm.{k} is not configured (copy configs/text_kb.example.yaml to configs/text_kb.local.yaml)")
        if not os.environ.get(c.get("api_key_env") or "TEXT_KB_API_KEY"):
            raise LLMConfigError(f"environment variable {c.get('api_key_env')} is not set (the API key is read from the environment only)")
        import requests  # noqa: F401

    def _body(self, system: str, user: str, schema: dict | None) -> dict:
        c = self.cfg
        body = {"model": c["model_name"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if c.get("temperature") is not None:
            body["temperature"] = c["temperature"]
        body[c.get("max_tokens_param") or "max_tokens"] = int(c.get("max_output_tokens", 4096))
        rf = c.get("response_format", "json_schema")
        if rf == "json_schema" and schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "text_knowledge_extraction", "strict": True, "schema": schema}}
        elif rf == "json_object":
            body["response_format"] = {"type": "json_object"}
        body.update(c.get("extra_body") or {})
        return body

    def call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        import requests
        c = self.cfg
        url = str(c["base_url"]).rstrip("/") + "/chat/completions"
        body = self._body(system, user, schema)
        last, attempt, t_all = None, 0, time.perf_counter()
        for attempt in range(1, int(c.get("max_retries", 3)) + 2):
            t0 = time.perf_counter()
            try:
                r = requests.post(url, json=body, timeout=float(c.get("timeout", 120)),
                                  headers={"Authorization": f"Bearer {os.environ.get(c.get('api_key_env') or 'TEXT_KB_API_KEY', '')}"})
            except (requests.Timeout, requests.ConnectionError) as e:
                last = f"{type(e).__name__}: {str(e)[:200]}"
            else:
                if r.status_code == 200:
                    try:
                        d = r.json()
                    except ValueError:
                        return LLMResponse(None, "api_error", "non-JSON HTTP 200 body", attempts=attempt)
                    ch = (d.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    text = msg.get("content")
                    if isinstance(text, list):
                        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
                    u = d.get("usage") or {}
                    usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                             "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "reported_cost": u.get("cost")}
                    return LLMResponse(text, "success" if text is not None else "api_error", None if text is not None else "empty content",
                                       usage, d.get("model"), (time.perf_counter() - t0) * 1000, attempt, ch.get("finish_reason"))
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in RETRYABLE:
                    break
            if attempt <= int(c.get("max_retries", 3)):
                time.sleep(min(60.0, 2 ** attempt + random.random()))
        return LLMResponse(None, "api_error", last, attempts=attempt, latency_ms=(time.perf_counter() - t_all) * 1000)


class MockProvider(_Provider):
    """Offline tests only: `responder(system, user) -> str` supplied by the caller."""
    name = "mock"

    def __init__(self, cfg: dict, responder=None):
        super().__init__(cfg)
        self.responder = responder or (lambda s, u: '{"facts": [], "aliases": [], "unknown_attributes": []}')
        self.calls = 0

    def call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        self.calls += 1
        return LLMResponse(self.responder(system, user), usage={"input_tokens": len(system + user) // 4, "output_tokens": 50},
                           model_version="mock", latency_ms=0.1)


PROVIDERS = {"openai_compatible": OpenAICompatibleProvider, "mock": MockProvider}


class ResponseCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, created_at TEXT, model TEXT, response TEXT)")

    def get(self, key: str) -> dict | None:
        with self._lock, sqlite3.connect(self.path) as db:
            row = db.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, model: str, response: dict) -> None:
        with self._lock, sqlite3.connect(self.path) as db:
            db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?)", (key, utc_now(), model, json.dumps(response)))


class RateLimiter:
    def __init__(self, per_minute: float | None):
        self.interval = 60.0 / per_minute if per_minute else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.interval
        time.sleep(max(0.0, t - now))


class TextKBLLMClient:
    def __init__(self, llm_cfg: dict, cache_path: Path, ledger_path: Path, cache_enabled: bool = True, responder=None):
        self.cfg = dict(llm_cfg)
        prov = self.cfg.get("provider", "openai_compatible")
        if prov not in PROVIDERS:
            raise LLMConfigError(f"llm.provider '{prov}' not implemented (available: {sorted(PROVIDERS)})")
        self.provider = PROVIDERS[prov](self.cfg, responder) if prov == "mock" else PROVIDERS[prov](self.cfg)
        self.cache = ResponseCache(cache_path) if cache_enabled else None
        self.ledger_path = ledger_path
        self.limiter = RateLimiter(self.cfg.get("requests_per_minute"))
        self._ledger_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return str(self.cfg.get("model_name") or "mock")

    def check(self) -> None:
        self.provider.check()

    def params(self) -> dict:
        """Parameters that change the output - part of the cache key."""
        c = self.cfg
        return {k: c.get(k) for k in ("provider", "model_name", "temperature", "max_output_tokens", "max_tokens_param", "response_format", "extra_body")}

    def cache_key(self, source_hash: str, prompt_sha: str, schema_sha: str, product_id: str | None = None) -> str:
        """product_id is part of the key: the prompt carries product-specific field ids, so two products with identical
        text must never share a cached response (bug fixed 2026-11-27)."""
        base = {"source": source_hash, "prompt": prompt_sha, "schema": schema_sha, **self.params()}
        if product_id is not None:
            base["product_id"] = product_id
        return sha256_text(json.dumps(base, sort_keys=True))

    def cost(self, usage: dict) -> float | None:
        if usage.get("reported_cost") is not None:
            return float(usage["reported_cost"])
        p = self.cfg.get("pricing") or {}
        if p.get("input_per_1m_tokens") is None or p.get("output_per_1m_tokens") is None:
            return None
        if usage.get("input_tokens") is None or usage.get("output_tokens") is None:
            return None
        return usage["input_tokens"] / 1e6 * float(p["input_per_1m_tokens"]) + usage["output_tokens"] / 1e6 * float(p["output_per_1m_tokens"])

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        p = self.cfg.get("pricing") or {}
        if p.get("input_per_1m_tokens") is None or p.get("output_per_1m_tokens") is None:
            return None
        return input_tokens / 1e6 * float(p["input_per_1m_tokens"]) + output_tokens / 1e6 * float(p["output_per_1m_tokens"])

    def complete(self, key: str, system: str, user: str, schema: dict | None) -> tuple[LLMResponse, bool]:
        """-> (response, from_cache). Only successful responses are cached."""
        if self.cache:
            hit = self.cache.get(key)
            if hit:
                return LLMResponse(**hit), True
        self.limiter.wait()
        res = self.provider.call(system, user, schema)
        if self.cache and res.status == "success":
            self.cache.put(key, self.model_name, res.__dict__)
        with self._ledger_lock:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": utc_now(), "key": key, "provider": self.provider.name, "model": self.model_name,
                                    "model_version": res.model_version, "status": res.status, "usage": res.usage,
                                    "cost_usd": self.cost(res.usage), "latency_ms": res.latency_ms, "attempts": res.attempts}) + "\n")
        return res, False
