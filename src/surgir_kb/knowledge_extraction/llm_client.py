"""Provider-configurable frozen LLM/VLM client with caching, schema validation, retries, budget
guard and token/cost ledger.

Provider registry: only "anthropic" is implemented (official `anthropic` Python SDK, optional
dependency `pip install -e .[llm]`). Other providers can be added by implementing `_Provider.call`.

Nothing is sent unless `execute=True`; in dry-run mode the exact request payload is written to
the cache directory together with a rough token/cost estimate.
"""
from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from ..common.core import PROJECT_ROOT, config_file, load_yaml, sha256_text, utc_now

log = logging.getLogger("surgir_kb.llm")


class BudgetExceeded(Exception):
    pass


@dataclass
class LLMResult:
    parsed: BaseModel | None
    raw_text: str | None
    from_cache: bool
    dry_run: bool
    usage: dict
    cost_usd: float
    model: str
    request_hash: str
    error: str | None = None


def load_llm_config() -> dict:
    return load_yaml(config_file("llm.yaml"))


def load_prompt(prompt_id: str, version: str) -> tuple[str, str]:
    p = PROJECT_ROOT / "prompts" / f"{prompt_id}_{version}.md"
    text = p.read_text(encoding="utf-8")
    body = text.split("---", 2)[2].strip() if text.startswith("---") else text
    return body, sha256_text(text)[:12]


def estimate_tokens(text: str, images: list[tuple[int, int]] | None = None) -> int:
    """Rough estimate: ~3.5 characters per token; images ~ w*h/750 after resizing to <=1568 px."""
    n = int(len(text) / 3.5) + 1
    for w, h in images or []:
        s = min(1.0, 1568 / max(w, h))
        n += int((w * s) * (h * s) / 750)
    return n


class _AnthropicProvider:
    def __init__(self, cfg: dict):
        import anthropic  # optional dependency
        self.anthropic = anthropic
        key = os.environ.get(cfg.get("api_key_env", "ANTHROPIC_API_KEY"))
        base_url = os.environ.get(cfg.get("base_url_env", "")) or cfg.get("default_base_url")
        kwargs = {"base_url": base_url, "timeout": float(cfg.get("timeout_s", 300)), "max_retries": int(cfg.get("max_retries", 3))}
        if key:
            kwargs["api_key"] = key
        self.client = anthropic.Anthropic(**kwargs)
        self.cfg = cfg

    def call(self, system: str, content: list[dict], schema: dict) -> tuple[str, dict, str]:
        req = dict(model=self.cfg["model"], max_tokens=int(self.cfg["max_tokens"]), system=system,
                   messages=[{"role": "user", "content": content}],
                   output_config={"effort": self.cfg.get("effort", "medium"),
                                  "format": {"type": "json_schema", "schema": schema}})
        fb = self.cfg.get("refusal_fallbacks")
        if fb:
            resp = self.client.beta.messages.create(betas=[self.cfg["fallback_beta"]], fallbacks=fb, **req)
        else:
            resp = self.client.messages.create(**req)
        if resp.stop_reason == "refusal":
            cat = getattr(getattr(resp, "stop_details", None), "category", None)
            raise RuntimeError(f"model refusal (category={cat})")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("output truncated at max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return text, usage, resp.model


PROVIDERS = {"anthropic": _AnthropicProvider}


def _strict_schema(model: type[BaseModel]) -> dict:
    """JSON schema with additionalProperties: false on every object (structured outputs)."""
    s = model.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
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


class LLMClient:
    def __init__(self, cfg_root, execute: bool = False):
        self.cfg = load_llm_config()
        self.execute = execute
        self.cache_dir = PROJECT_ROOT / self.cfg["cache_dir"]
        self.ledger = PROJECT_ROOT / self.cfg["ledger"]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.spent = 0.0
        self.n_requests = 0
        self._provider = None

    @property
    def provider(self):
        if self._provider is None:
            cls = PROVIDERS.get(self.cfg["provider"])
            if cls is None:
                raise SystemExit(f"LLM provider '{self.cfg['provider']}' not implemented (available: {list(PROVIDERS)})")
            self._provider = cls(self.cfg)
        return self._provider

    def price(self, model: str) -> dict:
        return self.cfg["pricing_usd_per_mtok"].get(model, {"input": 0.0, "output": 0.0})

    def cost(self, model: str, usage: dict) -> float:
        p = self.price(model)
        return usage.get("input_tokens", 0) / 1e6 * p["input"] + usage.get("output_tokens", 0) / 1e6 * p["output"]

    def _log(self, row: dict) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def run(self, task: str, prompt_id: str, prompt_version: str, system: str, user_text: str,
            out_model: type[BaseModel], images: list[Path] | None = None, image_sizes: list[tuple[int, int]] | None = None) -> LLMResult:
        schema = _strict_schema(out_model)
        content: list[dict] = []
        img_hashes = []
        for p in images or []:
            data = Path(p).read_bytes()
            mt = "image/png" if str(p).lower().endswith(".png") else "image/jpeg"
            content.append({"type": "image", "source": {"type": "base64", "media_type": mt,
                                                       "data": base64.standard_b64encode(data).decode("ascii")}})
            img_hashes.append(sha256_text(base64.b16encode(data[:4096]).decode() + str(len(data))))
        content.append({"type": "text", "text": user_text})
        key_material = json.dumps({"provider": self.cfg["provider"], "model": self.cfg["model"], "effort": self.cfg.get("effort"),
                                   "prompt": f"{prompt_id}@{prompt_version}", "system": system, "text": user_text,
                                   "images": img_hashes, "schema": schema}, sort_keys=True)
        h = sha256_text(key_material)
        cache_file = self.cache_dir / f"{h}.json"
        est_in = estimate_tokens(system + user_text + json.dumps(schema), image_sizes)
        est = {"input_tokens": est_in, "output_tokens": 600}
        est_cost = self.cost(self.cfg["model"], est)
        if cache_file.exists():
            c = json.loads(cache_file.read_text(encoding="utf-8"))
            if c.get("response_text") is not None:
                try:
                    parsed = out_model.model_validate_json(c["response_text"])
                    return LLMResult(parsed, c["response_text"], True, False, c["usage"], 0.0, c["model"], h)
                except ValidationError as e:
                    return LLMResult(None, c["response_text"], True, False, c["usage"], 0.0, c["model"], h, f"schema: {e}")
        if not self.execute:
            cache_file.write_text(json.dumps({"request_hash": h, "task": task, "prompt": f"{prompt_id}@{prompt_version}",
                                              "model": self.cfg["model"], "status": "dry_run_not_sent", "estimated_usage": est,
                                              "estimated_cost_usd": round(est_cost, 5), "system": system, "user_text": user_text,
                                              "n_images": len(images or []), "schema": schema, "created_at": utc_now(),
                                              "response_text": None}, ensure_ascii=False, indent=1), encoding="utf-8")
            self.spent += est_cost
            return LLMResult(None, None, False, True, est, est_cost, self.cfg["model"], h)
        if self.n_requests >= int(self.cfg["max_requests_per_run"]):
            raise BudgetExceeded("max_requests_per_run reached")
        if self.spent + est_cost > float(self.cfg["budget_usd_per_run"]):
            raise BudgetExceeded(f"estimated spend {self.spent + est_cost:.3f} USD exceeds budget {self.cfg['budget_usd_per_run']}")
        self.n_requests += 1
        try:
            text, usage, model_used = self.provider.call(system, content, schema)
        except Exception as e:  # noqa: BLE001 - recorded, never silently retried beyond the SDK policy
            self._log({"at": utc_now(), "task": task, "request_hash": h, "model": self.cfg["model"], "error": f"{type(e).__name__}: {e}"})
            return LLMResult(None, None, False, False, {}, 0.0, self.cfg["model"], h, f"{type(e).__name__}: {e}")
        c = self.cost(model_used, usage)
        self.spent += c
        cache_file.write_text(json.dumps({"request_hash": h, "task": task, "prompt": f"{prompt_id}@{prompt_version}", "model": model_used,
                                          "status": "completed", "usage": usage, "cost_usd": round(c, 6), "response_text": text,
                                          "created_at": utc_now()}, ensure_ascii=False, indent=1), encoding="utf-8")
        self._log({"at": utc_now(), "task": task, "request_hash": h, "model": model_used, "prompt": f"{prompt_id}@{prompt_version}",
                   "usage": usage, "cost_usd": round(c, 6)})
        try:
            return LLMResult(out_model.model_validate_json(text), text, False, False, usage, c, model_used, h)
        except ValidationError as e:
            return LLMResult(None, text, False, False, usage, c, model_used, h, f"schema: {e}")
