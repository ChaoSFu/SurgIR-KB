"""KB-E1: G3 source registry, accessibility check and the fetch configuration of the extension.

* configs/kb_extension_g3/source_registry.yaml is the registry (permissions are separate questions, never merged).
* Every fetch goes through the KB v1 PoliteFetcher (robots.txt per hop, host allow-list, per-host delay, no bypass of
  401/403/451 or bot challenges) with its storage redirected to data/kb_extension_g3/, so KB v1 files never change.
* A source enters processing only when `processing_allowed()` says so; a pending_permission source is only checked
  for accessibility (robots.txt + one landing page), never downloaded or extracted.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from urllib.parse import urlparse

from ..common.core import Config, load_config, load_yaml, utc_now
from . import CONFIG_DIR, DATA_DIR

REGISTRY = CONFIG_DIR / "source_registry.yaml"
ACQUISITION = CONFIG_DIR / "acquisition.yaml"
PROCESSING_STATUSES = {"allowed", "allowed_local_research"}   # statuses that let a source into extraction


def load_registry(path: Path = REGISTRY) -> dict:
    reg = load_yaml(path)
    for sid, s in (reg.get("sources") or {}).items():
        for k in ("organization", "source_type", "title", "accessibility_status", "local_research_use_status",
                  "automated_extraction_status", "local_model_processing_status", "derived_embedding_status", "redistribution_status"):
            if k not in s:
                raise ValueError(f"source {sid}: missing field {k}")
    return reg


def processing_allowed(src: dict, use: str = "automated_extraction_status") -> bool:
    """A source may be extracted (or embedded / model-processed) only with an explicit allowed status."""
    return src.get("local_research_use_status") in PROCESSING_STATUSES and src.get(use) in PROCESSING_STATUSES


def g3_config() -> Config:
    """configs/default.yaml + configs/kb_extension_g3/acquisition.yaml, with every storage path under data/kb_extension_g3."""
    base = load_config()
    acq = load_yaml(ACQUISITION)
    cfg = Config(copy.deepcopy(dict(base)))
    paths = dict(cfg["paths"])
    for k in ("raw", "processed", "images", "parts", "cards", "manifests"):
        paths[k] = str(DATA_DIR / k)
    paths["data_root"] = str(DATA_DIR)
    cfg["paths"] = paths
    cfg["http"] = dict(cfg["http"], **(acq.get("http") or {}))
    srcs = copy.deepcopy(dict(cfg["sources"]))
    for name, over in (acq.get("sources") or {}).items():
        srcs[name] = dict(srcs.get(name, {}), **over)
    cfg["sources"] = srcs
    for k in ("images",):
        if acq.get(k):
            cfg[k] = dict(cfg.get(k) or {}, **acq[k])
    return cfg


def check_access(reg: dict, out: Path | None = None) -> dict:
    """robots.txt and one landing page per source (no document download). Records the observed status."""
    import requests

    from ..common.fetcher import BotChallenge, PoliteFetcher, PolicyBlocked, PolicyDeferred
    cfg = g3_config()
    hosts = {urlparse(u).hostname for s in reg["sources"].values() for u in (s.get("check_urls") or []) if u}
    cfg["sources"] = dict(cfg["sources"], g3_access_check={"manufacturer": "g3_access_check", "allowed_hosts": sorted(hosts)})
    f = PoliteFetcher(cfg, "g3_access_check")
    res = {}
    for sid, s in reg["sources"].items():
        rows = []
        for u in s.get("check_urls") or []:
            row = {"url": u, "checked_at": utc_now()}
            try:
                f.check_allowed(u)
                row["robots"] = "allowed"
                if u.lower().endswith(".pdf"):
                    # accessibility only: HEAD, nothing stored (documents of pending sources are never downloaded)
                    r = f.session.head(u, timeout=cfg["http"]["timeout_s"], allow_redirects=True)
                    row.update(http=r.status_code, content_type=r.headers.get("Content-Type"), content_length=r.headers.get("Content-Length"),
                               final_url=r.url, method="HEAD")
                else:
                    r = f.fetch(u, kind="html", use_cache=False)
                    row.update(http=r.status, content_type=r.content_type, final_url=r.final_url, sha256=r.sha256, raw_path=r.raw_path,
                               method="GET")
            except BotChallenge as e:
                row.update(robots="allowed", error=f"bot challenge: {e}")
            except PolicyDeferred as e:
                row.update(robots="deferred", error=str(e))
            except PolicyBlocked as e:
                row.update(robots="blocked", error=str(e))
            except requests.RequestException as e:
                row.update(error=f"{type(e).__name__}: {e}")
            rows.append(row)
        res[sid] = rows
    out = out or (DATA_DIR / "sources" / "access_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    return res
