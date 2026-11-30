"""Fixed source registry of KB v2 and a fetcher restricted to it.

The fetcher is the project's PoliteFetcher (allow-list, robots.txt per hop, delays, no bypass of 401/403/451 or bot
challenges, immutable content-addressed snapshots) with two changes: its allow-list holds ONLY the hosts of the six
registered sources (plus image hosts a source is explicitly allowed), and its raw store and fetch log live under
data/kb_v2/, so KB v1's raw store and fetch log are never written.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from ..common.core import PROJECT_ROOT, Config, load_config, load_yaml

REGISTRY_PATH = PROJECT_ROOT / "configs" / "educational_sources_v2.yaml"
PHASE2_PATH = PROJECT_ROOT / "configs" / "educational_sources_v2_phase2.yaml"
SOURCE_IDS = ("S01", "S02", "S03", "S04", "S05", "S06")
PHASE2_IDS = ("S07", "S08", "S09", "S10", "S11", "S13", "S14")
LICENCE_KEYS = ("local_research", "third_party_llm", "public_redistribution")
# KB v1 artefacts whose content must not change while v2 is built (data/kb_v2 is excluded by construction)
KB_V1_GROUPS = ("knowledge_cards", "processed", "text_knowledge", "manifests/images.jsonl")


def load_registry(path: Path = REGISTRY_PATH) -> dict:
    reg = load_yaml(path)
    ids = tuple(reg.get("sources") or {})
    if ids != SOURCE_IDS:
        raise ValueError(f"the v2 registry must hold exactly the six fixed sources {SOURCE_IDS}, found {ids}")
    for sid, s in reg["sources"].items():
        for k in ("source_name", "source_type", "canonical_url", "document_title", "publisher", "kind", "allowed_hosts"):
            if not s.get(k):
                raise ValueError(f"{sid}: missing {k}")
    return reg


def load_full_registry(path: Path = REGISTRY_PATH, phase2: Path = PHASE2_PATH) -> dict:
    """Phase 1 (S01-S06) + the fixed phase-2 candidate set; storage / fetch settings come from phase 1."""
    reg = load_registry(path)
    p2 = load_yaml(phase2)
    ids = tuple(p2.get("sources") or {})
    if ids != PHASE2_IDS:
        raise ValueError(f"the phase-2 registry must hold exactly {PHASE2_IDS}, found {ids}")
    for sid, s in p2["sources"].items():
        for k in ("source_name", "source_type", "canonical_url", "document_title", "publisher", "kind", "allowed_hosts", "domain"):
            if not s.get(k):
                raise ValueError(f"{sid}: missing {k}")
    reg = dict(reg, sources={**reg["sources"], **p2["sources"]}, phase2_version=p2.get("version"))
    return reg


def licence(src: dict, use: str) -> str:
    """allowed | not_allowed | unclear for one use; anything not stated is unclear."""
    if use not in LICENCE_KEYS:
        raise ValueError(use)
    return ((src.get("licence") or {}).get(use) or "unclear")


def permitted(src: dict, use: str) -> bool:
    return licence(src, use) == "allowed"


def storage(reg: dict, key: str) -> Path:
    p = Path(reg["storage"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


def fetch_config(reg: dict) -> Config:
    """configs/default.yaml with the v2 storage and an allow-list of the registered hosts only."""
    base = load_config()
    cfg = Config(copy.deepcopy(dict(base)))
    cfg["paths"] = dict(cfg["paths"], raw=str(storage(reg, "raw")), manifests=str(storage(reg, "manifests")))
    cfg["http"] = dict(cfg["http"], max_requests_per_run=int(reg["fetch"]["max_requests_per_run"]))
    cfg["sources"] = {f"edu_{sid}": {"manufacturer": s["publisher"],
                                     "allowed_hosts": list(s["allowed_hosts"]) + list(s.get("image_hosts") or [])}
                      for sid, s in reg["sources"].items()}
    return cfg


def make_fetcher(reg: dict, sid: str):
    from ..common.fetcher import PoliteFetcher
    return PoliteFetcher(fetch_config(reg), f"edu_{sid}")


def kb_v1_hash(root: Path = PROJECT_ROOT / "data") -> dict:
    """Content hash of the KB v1 artefacts (paths relative to data/, so the hash is machine-independent)."""
    files = []
    for g in KB_V1_GROUPS:
        p = root / g
        files += [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file() and x.name != ".DS_Store")
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(root)).encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return {"n_files": len(files), "sha256": h.hexdigest()}
