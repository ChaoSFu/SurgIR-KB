"""Backend selection. The backend is chosen by config only; there is no automatic fallback from
local to API (or back) when a backend fails - a failure stops the run with a clear error."""
from __future__ import annotations

from .base import BaseVLMClient


def make_client(model_cfg: dict, gen_cfg: dict) -> BaseVLMClient:
    backend = model_cfg.get("backend")
    if backend == "local":
        from .local_qwen import LocalQwenClient
        return LocalQwenClient(model_cfg, gen_cfg)
    if backend == "api":
        from .api_client import PROVIDERS, APIConfigError
        prov = model_cfg.get("provider", "openai_compatible")
        if prov not in PROVIDERS:
            raise APIConfigError(f"provider '{prov}' not implemented (available: {sorted(PROVIDERS)})")
        return PROVIDERS[prov](model_cfg, gen_cfg)
    if backend == "sglang":
        from .sglang_client import SGLangClient
        return SGLangClient(model_cfg, gen_cfg)
    if backend == "mock":
        from .mock_client import MockVLMClient
        return MockVLMClient(model_cfg, gen_cfg)
    raise ValueError(f"unknown model.backend '{backend}' (local | sglang | api | mock)")
