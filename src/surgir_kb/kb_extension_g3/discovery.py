"""KB-E1 / Step 3: source discovery for the G3 types (which official products and local documents can carry knowledge).

Candidates come from
  * the KB v1 discovery lists of the three KB v1 manufacturers (sitemap / listing snapshots, read only);
  * KB v1 products already parsed (data/processed/normalized_products.jsonl, read only; official names);
  * the KLS Martin bone-instrument shop categories (listing pages fetched with the G3 storage);
  * a page-level text search of the local PDFs registered in KB v3 (configs/kb_v3/sources_v3.yaml) - coverage only.
Every name goes through the G3 type rules (configs/kb_extension_g3/taxonomy_g3.yaml) on the KB v1 name normaliser.
A discovery hit is a candidate, not knowledge: the official page name decides after acquisition.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, utc_now, write_jsonl
from ..normalization.names import normalize_name
from . import CONFIG_DIR, DATA_DIR

TAXONOMY_G3 = CONFIG_DIR / "taxonomy_g3.yaml"
KB_V1_MANIFESTS = PROJECT_ROOT / "data" / "manifests"
KB_V1_PRODUCTS = PROJECT_ROOT / "data" / "processed" / "normalized_products.jsonl"
SOURCE_OF = {"aesculap": "G3-S01", "kls_martin": "G3-S02", "sklar": "G3-S03"}
MANUFACTURER = {"aesculap": "Aesculap", "kls_martin": "KLS Martin", "sklar": "Sklar"}


@lru_cache(maxsize=1)
def g3_rules() -> list[dict]:
    t = load_yaml(TAXONOMY_G3)
    out = []
    for ty in t["types"]:
        r = dict(ty)
        for k in ("match", "require", "exclude"):
            r[f"_{k}"] = re.compile(ty[k], re.I) if ty.get(k) else None
        out.append(r)
    return out


def map_g3(name: str) -> dict | None:
    """Official product name -> {type_id, rule, identity_review, normalized_name} or None (first matching rule wins)."""
    n = normalize_name(name)
    for r in g3_rules():
        if r["_match"].search(n) and (r["_require"] is None or r["_require"].search(n)) and (r["_exclude"] is None or not r["_exclude"].search(n)):
            return {"type_id": r["id"], "rule": r["match"], "identity_review": bool(r.get("identity_review")), "normalized_name": n}
    return None


def near_misses(name: str) -> list[str]:
    """Rules whose match fires but whose require/exclude rejects the name (reported for review, never mapped)."""
    n = normalize_name(name)
    return [r["id"] for r in g3_rules() if r["_match"].search(n) and not (
        (r["_require"] is None or r["_require"].search(n)) and (r["_exclude"] is None or not r["_exclude"].search(n)))]


def kb_v1_discovery() -> list[dict]:
    rows = []
    for src in SOURCE_OF:
        for r in read_jsonl(KB_V1_MANIFESTS / f"discovered_{src}.jsonl"):
            m = map_g3(r.get("name_hint") or "")
            if m:
                rows.append({"source": src, "source_id": SOURCE_OF[src], "url": r["url"], "name_hint": r.get("name_hint"),
                             "sku_hint": r.get("sku_hint"), "discovered_from": r.get("discovered_from"), "origin": "kb_v1_discovery_list",
                             **{k: m[k] for k in ("type_id", "identity_review")}})
    return rows


def kb_v1_products() -> list[dict]:
    rows = []
    for p in read_jsonl(KB_V1_PRODUCTS):
        m = map_g3(p["original_name"])
        if m:
            src = {"Aesculap": "aesculap", "KLS Martin": "kls_martin", "Sklar": "sklar"}[p["manufacturer"]]
            rows.append({"source": src, "source_id": SOURCE_OF[src], "url": p.get("product_url"), "name_hint": p["original_name"],
                         "sku_hint": p["sku"], "product_id": p["product_id"], "origin": "kb_v1_product",
                         "kb_v1_type": p.get("canonical_type_id"), "evidence_sources": p.get("evidence_sources"),
                         **{k: m[k] for k in ("type_id", "identity_review")}})
    return rows


def kls_bone_listing(cfg) -> list[dict]:
    """Crawl the configured KLS Martin categories with the G3 storage (listing tiles: Art. No. + name)."""
    from ..collectors import get_adapter
    ad = get_adapter("kls_martin", cfg)
    cands = ad.discover_all({})
    write_jsonl(cfg.path("manifests") / "discovered_kls_martin.jsonl", [c.to_row() for c in cands], sort_key="url")
    rows = []
    for c in cands:
        m = map_g3(c.name_hint)
        if m:
            rows.append({"source": "kls_martin", "source_id": "G3-S02", "url": c.url, "name_hint": c.name_hint, "sku_hint": c.sku_hint,
                         "discovered_from": c.discovered_from, "origin": "g3_kls_bone_listing", **{k: m[k] for k in ("type_id", "identity_review")}})
    return rows


def local_pdf_hits(defs: list[dict]) -> list[dict]:
    """Line-level G3 rule hits in the local PDFs of KB v3 (coverage evidence only; nothing is extracted here)."""
    import pymupdf
    reg = load_yaml(PROJECT_ROOT / "configs" / "kb_v3" / "sources_v3.yaml")
    local_dir = PROJECT_ROOT / reg["local_dir"]
    out = []
    for tid, d in (reg.get("documents") or {}).items():
        lic = d.get("licence") or {}
        if not d.get("file") or not (local_dir / d["file"]).exists():
            continue
        if lic.get("local_extraction") not in ("allowed", "user_confirmed"):
            continue
        doc = pymupdf.open(local_dir / d["file"])
        for pno in range(doc.page_count):
            for line in doc[pno].get_text("text").splitlines():
                if len(line.strip()) < 4:
                    continue
                m = map_g3(line)
                if m:
                    out.append({"document": f"KB v3 {tid}", "title": d.get("document_title"), "page": pno + 1, "type_id": m["type_id"],
                                "line": line.strip()[:120], "licence_local_extraction": lic.get("local_extraction")})
    return out


def run(cfg=None, crawl_kls: bool = True) -> dict:
    defs = load_yaml(CONFIG_DIR / "g3_type_definitions.yaml")["types"]
    rows = kb_v1_discovery() + kb_v1_products()
    crawl_note = "not run"
    if crawl_kls:
        from .sources import g3_config
        rows += kls_bone_listing(cfg or g3_config())
        crawl_note = "run"
    # one candidate per URL (KB v1 product record wins over a discovery-list hint)
    by_url = {}
    for r in sorted(rows, key=lambda r: {"kb_v1_product": 0, "g3_kls_bone_listing": 1, "kb_v1_discovery_list": 2}[r["origin"]]):
        key = r.get("url") or r.get("product_id")
        by_url.setdefault(key, r)
    cands = sorted(by_url.values(), key=lambda r: (r["type_id"], r["source"], r.get("name_hint") or ""))
    pdf = local_pdf_hits(defs)
    write_jsonl(DATA_DIR / "sources" / "discovery_candidates.jsonl", cands)
    write_jsonl(DATA_DIR / "sources" / "local_pdf_hits.jsonl", pdf)
    return {"candidates": cands, "local_pdf_hits": pdf, "kls_crawl": crawl_note, "at": utc_now()}
