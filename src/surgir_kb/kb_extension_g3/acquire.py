"""KB-E1 / Step 4: acquisition of the selected official product pages and their images (G3-S01..S03 only).

Selection is deterministic: per (type, source) at most `per_type_source` candidates, distinct normalized names first,
then the shorter name, then the URL. Pages and images are fetched with the KB v1 adapters and image pipeline on the G3
storage (kb_extension_g3.sources.g3_config). Sources whose registry status does not allow automated extraction are
refused before any request.
"""
from __future__ import annotations

import logging
from collections import defaultdict

from ..common.core import read_jsonl, upsert_jsonl, utc_now, write_jsonl
from ..normalization.names import normalize_name
from . import DATA_DIR
from .sources import g3_config, load_registry, processing_allowed

log = logging.getLogger("surgir_kb.g3.acquire")
TARGET_SET = "g3_extension"
SOURCE_ID = {"aesculap": "G3-S01", "kls_martin": "G3-S02", "sklar": "G3-S03"}


def select(cands: list[dict], per_type_source: int = 6, per_type_source_review: int = 3) -> list[dict]:
    groups = defaultdict(list)
    for c in cands:
        if c.get("url"):
            groups[(c["type_id"], c["source"])].append(c)
    out = []
    for (tid, src), cs in sorted(groups.items()):
        cap = per_type_source_review if any(c.get("identity_review") for c in cs) else per_type_source
        seen, first, rest = set(), [], []
        for c in sorted(cs, key=lambda c: (len(c.get("name_hint") or ""), c["url"])):
            n = normalize_name(c.get("name_hint") or "")
            (rest if n in seen else first).append(c)
            seen.add(n)
        out += (first + rest)[:cap]
    return out


def write_selection(cfg, sel: list[dict]) -> dict:
    n = defaultdict(int)
    for src in SOURCE_ID:
        rows = [{"url": c["url"], "name_hint": c.get("name_hint") or "", "sku_hint": c.get("sku_hint"),
                 "discovered_from": c.get("discovered_from") or c["origin"], "target": c["type_id"], "extra": {"origin": c["origin"]},
                 "target_sets": [TARGET_SET], "selected_at": utc_now()} for c in sel if c["source"] == src]
        path = cfg.path("manifests") / f"selected_{src}.jsonl"
        upsert_jsonl(path, rows, key="url")
        n[src] = len(rows)
    return dict(n)


def run(per_type_source: int = 6, fetch: bool = True, images: bool = True) -> dict:
    from ..collectors import get_adapter
    from ..image_processing.pipeline import download, qc
    reg = load_registry()
    cfg = g3_config()
    cands = read_jsonl(DATA_DIR / "sources" / "discovery_candidates.jsonl")
    sel = select(cands, per_type_source)
    out = {"selected": write_selection(cfg, sel), "acquire": {}, "images": None, "qc": None}
    write_jsonl(DATA_DIR / "sources" / "selection.jsonl", sel)
    if not fetch:
        return out
    for src, sid in SOURCE_ID.items():
        if not processing_allowed(reg["sources"][sid]):
            out["acquire"][src] = f"refused: {sid} does not allow automated extraction"
            continue
        out["acquire"][src] = get_adapter(src, cfg).acquire(TARGET_SET)
    if images:
        out["images"] = download(cfg, [s for s, sid in SOURCE_ID.items() if processing_allowed(reg["sources"][sid])])
        out["qc"] = qc(cfg)
    return out
