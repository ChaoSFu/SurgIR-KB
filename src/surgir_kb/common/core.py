"""Shared helpers: configuration, paths, JSONL I/O, stable IDs, timestamps, logging."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"

log = logging.getLogger("surgir_kb")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# --------------------------------------------------------------------------- config
def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Config(dict):
    """dict with path helpers. Relative paths are resolved against PROJECT_ROOT."""

    def path(self, key: str) -> Path:
        p = Path(self["paths"][key])
        return p if p.is_absolute() else PROJECT_ROOT / p

    def source(self, name: str) -> dict:
        return self["sources"][name]


def load_config(*overrides: str | Path | None) -> Config:
    cfg = load_yaml(DEFAULT_CONFIG)
    for ov in overrides:
        if ov:
            cfg = _deep_merge(cfg, load_yaml(ov) or {})
    return Config(cfg)


def config_file(name: str) -> Path:
    return PROJECT_ROOT / "configs" / name


# --------------------------------------------------------------------------- time / hashing
def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def short_hash(*parts: Any, n: int = 12) -> str:
    h = hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return h[:n]


# --------------------------------------------------------------------------- text
def clean_text(s: str | None) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def slugify(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.lower()).strip("_")
    return s


# --------------------------------------------------------------------------- stable IDs
MANUFACTURER_SLUG = {"Aesculap": "aesculap", "Sklar": "sklar", "KLS Martin": "klsmartin"}


def product_id(manufacturer: str, sku: str) -> str:
    return f"{MANUFACTURER_SLUG.get(manufacturer, slugify(manufacturer))}:{sku.strip().upper()}"


def image_id_from_sha(sha256: str) -> str:
    return f"img:{sha256[:20]}"


def fact_id(pid: str, attribute: str, value: Any, source_ref_id: str, locator: str = "") -> str:
    return f"fact:{pid}:{attribute}:{short_hash(json.dumps(value, sort_keys=True, ensure_ascii=False), source_ref_id, locator, n=10)}"


# --------------------------------------------------------------------------- JSONL I/O
def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict], sort_key: str | None = None) -> int:
    """Atomic, deterministic JSONL write (optionally sorted by key for stable diffs)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if sort_key:
        rows.sort(key=lambda r: str(r.get(sort_key, "")))
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n")
    os.replace(tmp, p)
    return len(rows)


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, p)


def read_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def upsert_jsonl(path: str | Path, new_rows: Iterable[dict], key: str) -> tuple[int, int]:
    """Merge rows into a JSONL file by primary key (idempotent re-runs, no duplicates).

    Returns (n_inserted, n_updated)."""
    existing = {r[key]: r for r in read_jsonl(path)}
    ins = upd = 0
    for r in new_rows:
        k = r[key]
        if k in existing:
            if existing[k] != r:
                upd += 1
        else:
            ins += 1
        existing[k] = r
    write_jsonl(path, existing.values(), sort_key=key)
    return ins, upd
