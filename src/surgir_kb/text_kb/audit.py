"""Source audit: what official text the acquired SurgIR-KB data actually contains (no network access)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..common.core import PROJECT_ROOT, read_jsonl, utc_now
from .schema import SourceDocument
from .sources import BOILERPLATE_DESC, load_raw_products


def source_audit(docs: list[SourceDocument], root=PROJECT_ROOT) -> dict:
    raw = load_raw_products(root)
    legacy = read_jsonl(root / "data/processed/facts.jsonl") if (root / "data/processed/facts.jsonl").exists() else []
    lf_by = Counter(f["product_id"] for f in legacy)
    out = {"created_at": utc_now(), "manufacturers": {}, "known_issues": []}
    raw_files = {}
    for m in ("aesculap", "sklar", "kls_martin"):
        d = root / "data/raw" / m
        files = [p for p in d.rglob("*") if p.is_file()] if d.exists() else []
        raw_files[m] = {"files": len(files), "bytes": sum(p.stat().st_size for p in files),
                        "by_kind": dict(Counter(p.parent.parent.name if p.parent.parent != d else p.parent.name for p in files))}
    by_m = defaultdict(list)
    for doc in docs:
        by_m[doc.manufacturer].append(doc)
    for m, ds in sorted(by_m.items()):
        n = len(ds)
        desc = Counter()
        for doc in ds:
            dfs = [f for f in doc.fields if f.label == "description"]
            if not dfs:
                desc["none"] += 1
            elif any(f.knowledge_relevant and f.text.startswith("Surgical Instrument ") for f in dfs):
                desc["placeholder_plus_product_name"] += 1        # 'Surgical Instrument <name> - SKU: x <name, specs>'
            elif any(f.knowledge_relevant for f in dfs):
                desc["prose"] += 1
            elif any(re.match(r"^Product Search Type-", f.text) for f in dfs):
                desc["spec_table_dump"] += 1
            elif any(BOILERPLATE_DESC.match(f.text) for f in dfs):
                desc["placeholder"] += 1
        spec_ok = sum(1 for doc in ds if any(f.knowledge_relevant and f.label not in ("product_name", "description", "category_path") for f in doc.fields))
        srcs = Counter(r["_source_file"] for doc in ds for r in raw.get(doc.product_id, []))
        both = sum(1 for doc in ds if {"kls_martin", "kls_martin_pdf"} <= {r["_source_file"] for r in raw.get(doc.product_id, [])})
        out["manufacturers"][m] = {
            "products": n, "skus": len({doc.sku for doc in ds}), "product_records_by_source": dict(srcs),
            "products_in_web_and_pdf": both,
            "source_fields": sum(len(doc.fields) for doc in ds), "knowledge_relevant_fields": sum(f.knowledge_relevant for doc in ds for f in doc.fields),
            "pdf_fields": sum(f.source_type == "pdf" for doc in ds for f in doc.fields),
            "description": dict(desc), "description_completeness": round(desc["prose"] / n, 4) if n else None,
            "description_completeness_note": "share of products with a prose description (not a spec dump, placeholder or repeated name)",
            "products_with_structured_specs": spec_ok, "structured_spec_completeness": round(spec_ok / n, 4) if n else None,
            "products_with_category": sum(bool(doc.category_path) for doc in ds),
            "products_with_images": sum(bool(doc.image_ids) for doc in ds), "linked_images": sum(len(doc.image_ids) for doc in ds),
            "products_with_instrument_type": sum(bool(doc.canonical_type_id) for doc in ds),
            "type_mapping_status": dict(Counter(doc.type_mapping_status for doc in ds)),
            "products_with_rule_facts": sum(1 for doc in ds if lf_by.get(doc.product_id)),
        }
    out["raw_snapshots"] = raw_files
    out["totals"] = {"products": len(docs), "skus": len({d.sku for d in docs}), "source_fields": sum(len(d.fields) for d in docs),
                     "knowledge_relevant_fields": sum(f.knowledge_relevant for d in docs for f in d.fields), "legacy_rule_facts": len(legacy)}
    abs_paths = sum(1 for recs in raw.values() for r in recs for s in r.get("source_refs", []) if str(s.get("raw_path", "")).startswith("/"))
    out["known_issues"] = [
        f"{abs_paths} source_refs store absolute raw_path values of the acquisition machine; resolved relative to the project (data/raw/...)",
        "KLS Martin web pages have no product description; 'Article text' repeats the product name",
        "Aesculap 'description' is a dump of the specification table (kept, not sent twice to the LLM)",
        "Sklar: part of the descriptions are placeholders ('Surgical Instrument <NAME> - SKU: ...'); the others are short prose",
        "KLS Martin PDF catalogue rows carry section, eponym group, length and notes only (no prose); page numbers are kept",
        "official text rarely states visual appearance or clinical function explicitly - most visual knowledge comes from names and spec tables",
        f"{sum(1 for d in docs if not d.canonical_type_id)} products have no canonical instrument type (taxonomy rules); they get product cards only",
    ]
    return out
