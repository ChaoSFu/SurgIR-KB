"""Shared helpers of the Phase 11A scripts (docs/phase11a_protocol.md). Read-only on every KB and on all earlier outputs."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path  # noqa: E402

CONFIG = "configs/phase11a.yaml"
DRAFT = "configs/phase11a_contrastive_draft.yaml"


def cfg() -> dict:
    return load_yaml(resolve_path(CONFIG))


def norm(s: str | None) -> str:
    """Normalisation for quote verification: NFKC, lowercase, unified quotes / dashes, hyphenated line breaks joined, whitespace collapsed."""
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("­", "")
    s = re.sub(r"[‘’‚′`]", "'", s)
    s = re.sub(r"[“”„″]", '"', s)
    s = re.sub(r"[‐-―]", "-", s)
    s = re.sub(r"-\s*\n\s*", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in(quote: str, text: str) -> bool:
    q = norm(quote)
    return bool(q) and q in norm(text)


def sha(s: str) -> str:
    return hashlib.sha256((s or "").encode()).hexdigest()


def ev_id(*parts) -> str:
    return "ev:" + hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


def pair_types(c: dict) -> dict:
    """pair_id -> {"a": [KB types], "b": [KB types], "eval_a", "eval_b"} (a merged evaluation type expands to its KB members)."""
    out = {}
    for pid, p in c["pairs"].items():
        def kb(e):
            if e.startswith("merged:"):
                return ["type:" + x for x in e.split(":", 1)[1].split("+")]
            return [e]
        out[pid] = {"a": kb(p["a"]), "b": kb(p["b"]), "eval_a": p["a"], "eval_b": p["b"], "priority": bool(p.get("priority")), "flag": p.get("flag")}
    return out


def all_types(c: dict) -> list[str]:
    return sorted({t for p in pair_types(c).values() for t in p["a"] + p["b"]})


def kb_taxonomy():
    """KB v1 naming rules (surgir_kb.normalization.names), read only."""
    kb_src = resolve_path("..") / "src"
    if str(kb_src) not in sys.path:
        sys.path.insert(0, str(kb_src))
    from surgir_kb.normalization import names as N
    return N.taxonomy()


def type_patterns(types: list[str]) -> dict:
    tax = kb_taxonomy()
    by = {f"type:{t['id']}": t for t in tax["types"]}
    return {t: by[t]["_match"] for t in types if t in by}


def type_names(types: list[str]) -> dict:
    tax = kb_taxonomy()
    by = {f"type:{t['id']}": t for t in tax["types"]}
    return {t: {"name": by[t]["name"], "aliases": by[t].get("aliases", []), "family": by[t].get("family")} for t in types if t in by}


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


__all__ = ["cfg", "norm", "quote_in", "sha", "ev_id", "pair_types", "all_types", "type_patterns", "type_names", "write", "write_jsonl",
           "read_json", "read_jsonl", "resolve_path", "load_yaml", "DRAFT"]
