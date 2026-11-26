"""Phase 3: raw products -> facts, canonical type, variant (stage `normalize`).

Inputs : data/processed/products/*.jsonl (adapter output, immutable raw links)
         data/processed/pdf_products.jsonl (optional, PDF-catalog-only evidence)
Outputs: data/processed/facts.jsonl                 all SKU-level facts with provenance
         data/processed/normalized_products.jsonl   type/variant assignment per product
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from functools import lru_cache

from ..common.core import Config, clean_text, config_file, fact_id, load_yaml, read_jsonl, slugify, write_jsonl
from .names import map_to_type, normalize_name
from .specs import PARSERS, Parsed, parse_free_text

log = logging.getLogger("surgir_kb.normalize")

# Attributes defining a specification variant inside a canonical type, by family.
VARIANT_KEYS = {
    "_default": ["curvature", "overall_length"],
    "hemostatic_forceps": ["curvature", "overall_length", "teeth_pattern"],
    "tissue_grasping_forceps": ["curvature", "overall_length", "teeth_pattern"],
    "thumb_forceps": ["curvature", "overall_length", "teeth_pattern", "toothed"],
    "ophthalmic_forceps": ["curvature", "overall_length", "tip_width", "teeth_size", "angle_deg", "tying_platform"],
    "bipolar_forceps": ["curvature", "overall_length", "tip_width"],
    "scissors": ["curvature", "overall_length", "tip_profile"],
    "ophthalmic_scissors": ["curvature", "overall_length", "tip_profile"],
    "needle_holders": ["curvature", "overall_length", "locking_mechanism", "tungsten_carbide_inserts"],
    "retractors_handheld": ["overall_length", "jaw_or_blade_width", "jaw_or_blade_depth", "figure_size", "prong_count", "prong_tip"],
    "retractors_self_retaining": ["overall_length", "prong_pattern", "prong_count", "prong_tip"],
    "scalpel_handles": ["handle_number", "overall_length"],
    "specula": ["overall_length", "jaw_or_blade_width"],
    "cannulas": ["gauge", "angle_deg", "curvature"],
}


@lru_cache(maxsize=1)
def attribute_map() -> dict:
    m = load_yaml(config_file("attribute_map.yaml"))
    m["_labels"] = {k.lower(): v for k, v in m["labels"].items()}
    m["_free"] = {x.lower() for x in m["free_text_labels"]}
    return m


def _num_close(a, b) -> bool:
    return abs(a - b) <= max(1.0, 0.02 * max(abs(a), abs(b)))


COMPATIBLE = [{"ratchet", "locking_catch"}]


def _same_value(a, b) -> bool:
    if any(a in grp and b in grp for grp in COMPATIBLE):
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return _num_close(float(a), float(b))
    return a == b


def extract_facts(prod: dict) -> list[dict]:
    amap = attribute_map()
    pid = prod["product_id"]
    facts: list[dict] = []
    items: list[tuple[Parsed, dict, str]] = []
    texts = list(prod["specs"])
    if prod.get("description"):
        texts.append({"label": "description", "value": prod["description"], "origin": "description",
                      "source_ref_id": prod["source_refs"][0]["source_ref_id"], "group": None})
    for sp in texts:
        lab = clean_text(sp["label"]).lower()
        if lab in amap["_free"]:
            for p in parse_free_text(sp["value"], lab):
                items.append((p, sp, f"rule:free_text:{lab}"))
            continue
        rule = amap["_labels"].get(lab)
        if not rule:
            continue
        for p in PARSERS[rule["parser"]](sp["value"], rule["attribute"]):
            items.append((p, sp, f"rule:label:{rule['parser']}"))
    # dedupe identical (attribute, value, raw_value, source_ref) found via several page locations
    merged: dict[tuple, dict] = {}
    for p, sp, method in items:
        key = (p.attribute, repr(p.value), sp["value"], sp["source_ref_id"])
        if key in merged:
            if sp["origin"] not in merged[key]["locator"]:
                merged[key]["locator"] += f" | {sp['origin']}"
            continue
        f = {
            "fact_id": fact_id(pid, p.attribute, p.value, sp["source_ref_id"], sp["origin"]),
            "product_id": pid, "attribute": p.attribute, "value": p.value, "unit": p.unit,
            "raw_label": sp["label"], "raw_value": sp["value"], "evidence_text": p.evidence or sp["value"],
            "evidence_status": "explicitly_documented", "source_ref_id": sp["source_ref_id"], "source_image_id": None,
            "locator": sp["origin"], "extraction_method": method + (":type_statement" if p.extra.get("scope") == "type" else ""),
            "conversion": p.conversion, "scope": p.extra.get("scope", "sku"),
            "review_status": "auto_extracted_unreviewed", "conflicts_with": [],
        }
        if isinstance(p.value, list) and p.attribute == "curvature":
            f["evidence_status"] = "conflicting"
        merged[key] = f
    facts = list(merged.values())
    # Title / short-text lengths are nominal size designations ('length 16 cm') when a labelled,
    # measured length exists (spec table 'Total length: 16.5 cm'); keep both, flag only gross deviations.
    labelled_len = [f for f in facts if f["attribute"] == "overall_length" and f["extraction_method"].startswith("rule:label")]
    if labelled_len:
        ref = labelled_len[0]["value"]
        for f in facts:
            if f["attribute"] == "overall_length" and f["extraction_method"].startswith("rule:free_text"):
                f["attribute"] = "nominal_length"
                f["fact_id"] = fact_id(pid, "nominal_length", f["value"], f["source_ref_id"], f["locator"])
                if abs(f["value"] - ref) > 0.10 * ref:
                    f["evidence_status"] = "conflicting"
                    for lf in labelled_len:
                        lf["evidence_status"] = "conflicting"
                        lf["conflicts_with"].append(f["fact_id"])
                        f["conflicts_with"].append(lf["fact_id"])
    double_ended = any("double" in str(sp["value"]).lower() and "end" in str(sp["value"]).lower() for sp in prod["specs"]
                       if clean_text(sp["label"]).lower() in ("name", "design", "page_title", "article text"))
    # conflict detection on single-valued attributes
    single = set(amap["single_valued"])
    by_attr = defaultdict(list)
    for f in facts:
        if f["attribute"] in single and f["scope"] == "sku":
            by_attr[f["attribute"]].append(f)
    for attr, fs in by_attr.items():
        if double_ended and attr in ("jaw_or_blade_width", "jaw_or_blade_depth", "tip_width", "prong_count", "curvature"):
            continue   # each working end of a double-ended instrument has its own dimensions
        for i, a in enumerate(fs):
            for b in fs[i + 1:]:
                if not _same_value(a["value"], b["value"]):
                    a["evidence_status"] = b["evidence_status"] = "conflicting"
                    a["conflicts_with"].append(b["fact_id"])
                    b["conflicts_with"].append(a["fact_id"])
    return facts


def resolve(facts: list[dict], attr: str):
    """Consensus value of an attribute for one SKU: None if unknown, 'CONFLICT' if conflicting."""
    vals = [f for f in facts if f["attribute"] == attr and f.get("scope", "sku") == "sku"]
    if not vals:
        return None
    if any(f["evidence_status"] == "conflicting" for f in vals):
        return "CONFLICT"
    v = vals[0]["value"]
    # prefer the labelled spec over free text for numbers (more precise)
    labelled = [f for f in vals if f["extraction_method"].startswith("rule:label")]
    if labelled:
        v = labelled[0]["value"]
    return v


def variant_signature(family: str | None, facts: list[dict]) -> dict:
    keys = VARIANT_KEYS.get(family or "", VARIANT_KEYS["_default"])
    sig = {}
    for k in keys:
        v = resolve(facts, k)
        if k == "overall_length" and isinstance(v, (int, float)):
            v = int(round(v))
        sig[k] = v if v is not None else "unknown"
    return sig


def variant_id_for(type_id: str | None, sig: dict) -> str | None:
    if not type_id:
        return None
    known = {k: v for k, v in sig.items() if v not in ("unknown", None)}
    if not known or any(v == "CONFLICT" for v in sig.values()):
        return None
    parts = []
    for k, v in sig.items():
        if v == "unknown":
            continue
        vv = "mm" if k == "overall_length" else ""
        parts.append(f"{k}={slugify(str(v)) if not isinstance(v, (int, float)) else v}{vv}")
    return f"var:{type_id.replace('type:', '')}:" + ";".join(parts)


def eponym_of(prod: dict) -> str | None:
    for sp in prod["specs"]:
        if clean_text(sp["label"]).lower() in ("author", "surname"):
            return sp["value"]
    return None


def spec_value(prod: dict, *labels: str) -> str | None:
    for sp in prod["specs"]:
        if clean_text(sp["label"]).lower() in labels:
            return sp["value"]
    return None


def load_merged_products(cfg: Config) -> list[dict]:
    """Web products + PDF-catalog products, merged per product_id (web record is the base;
    PDF specs/source refs are appended with their own provenance)."""
    by_id: dict[str, dict] = {}
    for s in ("aesculap", "sklar", "kls_martin"):
        for p in read_jsonl(cfg.path("processed") / "products" / f"{s}.jsonl"):
            p["evidence_sources"] = ["web"]
            by_id[p["product_id"]] = p
    for p in read_jsonl(cfg.path("processed") / "products" / "kls_martin_pdf.jsonl"):
        if p["product_id"] in by_id:
            base = by_id[p["product_id"]]
            base["specs"] += [s for s in p["specs"] if s["label"] != "sku"]
            base["source_refs"] += p["source_refs"]
            base["evidence_sources"].append("pdf_catalog")
        else:
            p["evidence_sources"] = ["pdf_catalog"]
            by_id[p["product_id"]] = p
    return list(by_id.values())


def run_normalize(cfg: Config) -> dict:
    products = load_merged_products(cfg)
    all_facts, normalized = [], []
    for prod in products:
        facts = extract_facts(prod)
        mapping = map_to_type(prod["product_name"], eponym_of(prod) or spec_value(prod, "pdf_group_name"),
                              spec_value(prod, "product search type", "family", "type"),
                              spec_value(prod, "altern. product name"))
        if prod.get("evidence_sources") == ["pdf_catalog"] and mapping["canonical_type_id"]:
            # PDF-only: name = catalog section heading + group eponym (layout-derived). Confidence is
            # capped: medium if the group eponym itself matches the type rule, otherwise low.
            mapping["confidence"] = "medium" if mapping.get("eponym_field_agrees") else "low"
            mapping["method"] += "+pdf_section_heading"
        sig = variant_signature(mapping["family"], facts)
        vid = variant_id_for(mapping["canonical_type_id"], sig)
        normalized.append({
            "product_id": prod["product_id"], "manufacturer": prod["manufacturer"], "sku": prod["sku"],
            "original_name": prod["product_name"], "normalized_name": normalize_name(prod["product_name"]),
            "canonical_type_id": mapping["canonical_type_id"], "family": mapping["family"],
            "specialties": mapping["specialties"], "type_mapping": mapping, "variant_id": vid,
            "variant_signature": sig, "product_url": prod["product_url"],
            "source_ref_ids": [r["source_ref_id"] for r in prod["source_refs"]],
            "evidence_sources": prod.get("evidence_sources", ["web"]),
            "n_facts": len(facts), "n_conflicting_facts": sum(f["evidence_status"] == "conflicting" for f in facts),
        })
        all_facts += facts
    write_jsonl(cfg.path("processed") / "facts.jsonl", all_facts, sort_key="fact_id")
    write_jsonl(cfg.path("processed") / "normalized_products.jsonl", normalized, sort_key="product_id")
    n_typed = sum(1 for n in normalized if n["canonical_type_id"])
    types = {n["canonical_type_id"] for n in normalized if n["canonical_type_id"]}
    res = {"products": len(normalized), "facts": len(all_facts), "typed_products": n_typed,
           "canonical_types": len(types), "with_variant": sum(1 for n in normalized if n["variant_id"]),
           "conflicting_facts": sum(f["evidence_status"] == "conflicting" for f in all_facts)}
    log.info("normalize: %s", res)
    return res
