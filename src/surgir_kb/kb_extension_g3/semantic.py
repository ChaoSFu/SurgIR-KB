"""KB-E3: semantic knowledge of the G3 types from the acquired official product pages (rule-based, no model).

* type identity: the official page name (not the discovery hint) is mapped with the G3 rules; a page whose name maps to
  no G3 type, or to another type than its selection target, is kept with that outcome and never forced;
* facts: the KB v1 spec parsers (normalization.pipeline.extract_facts) on the official specification text, with the
  source id, locator and verbatim evidence; nothing is added from model knowledge;
* scope (Part E 13): every parsed spec is product-level; an attribute value shared by >= 2 products of the type is
  reported as type-typical *observed consistency* (KB v1 common_attributes semantics, never a universal claim); a value
  that differs between products is variant-level; sizes, lengths and sides always stay variant / product level;
* aliases: an alias candidate of g3_type_definitions.yaml is verified only when it occurs in an official product name
  of that type (evidence: product ids);
* supplemental orthopaedic attributes (drive interface, cannulation, scale, coupling, handle) are read from explicit
  words of the official name / specification only, stored apart and not used by the frozen R13 texts.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import load_yaml, read_jsonl, utc_now, write_jsonl
from ..normalization.names import normalize_name
from . import CONFIG_DIR, DATA_DIR
from .discovery import map_g3, near_misses

SOURCE_ID = {"Aesculap": "G3-S01", "KLS Martin": "G3-S02", "Sklar": "G3-S03"}
EVIDENCE_TYPE = {"explicitly_documented": "explicitly_stated", "conflicting": "unsupported"}
# explicit words only; the attribute is stored with the matched words as evidence
SUPPLEMENTAL = {
    "drive_interface": [("hexagonal", r"\bhex(agonal)?\b"), ("cruciform", r"cruciform|cross[- ]?slot|phillips"),
                        ("slotted", r"flat[- ]?(head|slot)|\bslotted\b"), ("star (torx)", r"\btorx\b|\bstar\b")],
    "cannulation": [("cannulated", r"\bcannulated\b")],
    "depth_scale": [("graduated scale", r"graduat|\bscale\b|\bcalibrated\b")],
    "handle_type": [("T-handle", r"\bt[- ]?(bar|handle)\b"), ("quick coupling", r"quick[- ]?(coupling|connect|release)|\bqc\b"),
                    ("silicone coated handle", r"silicone[- ]coated handle")],
    "coupling_type": [("AO coupling", r"\bao[- ]?(coupling|fitting)\b"), ("Hudson coupling", r"\bhudson\b"), ("Jacobs chuck", r"\bjacobs\b")],
    "tip_geometry": [("diamond point", r"diamond[- ]?point"), ("trocar point", r"trocar[- ]?point"), ("ball tip", r"ball[- ]?tip"),
                     ("blunt", r"\bblunt\b"), ("sharp", r"\bsharp\b")],
    "side": [("left", r"\bleft\b|\blt\b"), ("right", r"\bright\b|\brt\b")],
}


def _definitions() -> dict:
    d = load_yaml(CONFIG_DIR / "g3_type_definitions.yaml")
    return {"types": {t["id"]: t for t in d["types"]}, "families": d["families_g3"]}


def load_products(cfg) -> list[dict]:
    rows = []
    for f in sorted((cfg.path("processed") / "products").glob("*.jsonl")):
        rows += read_jsonl(f)
    return rows


def _selection_target(cfg) -> dict[str, str]:
    out = {}
    for f in sorted(cfg.path("manifests").glob("selected_*.jsonl")):
        for r in read_jsonl(f):
            out[r["url"]] = r.get("target")
    return out


def supplemental(prod: dict) -> list[dict]:
    texts = [("name", prod["product_name"])] + [(s["label"], s["value"]) for s in prod.get("specs") or []
                                                 if s["label"] in ("spec_title", "name", "description", "Article text", "design")]
    out, seen = [], set()
    for attr, opts in SUPPLEMENTAL.items():
        for val, pat in opts:
            for lab, t in texts:
                m = re.search(pat, t or "", re.I)
                if m and (attr, val) not in seen:
                    seen.add((attr, val))
                    out.append({"attribute": attr, "value": val, "evidence_text": t[max(0, m.start() - 40): m.end() + 40], "locator": lab,
                                "scope": "product", "evidence_type": "explicitly_stated", "review_status": "auto_extracted_unreviewed"})
    return out


def normalize(cfg) -> dict:
    from ..normalization.pipeline import extract_facts
    defs = _definitions()
    target = _selection_target(cfg)
    norm, facts, supp, outcomes = [], [], [], []
    for p in load_products(cfg):
        m = map_g3(p["product_name"])
        sel = target.get(p["product_url"]) or target.get(p.get("product_url", "").rstrip("/"))
        outcome = {"product_id": p["product_id"], "official_name": p["product_name"], "selection_target": sel,
                   "g3_type_id": m["type_id"] if m else None, "near_misses": near_misses(p["product_name"]) if not m else []}
        if not m:
            outcome["status"] = "official name matches no G3 rule (dropped)"
            outcomes.append(outcome)
            continue
        outcome["status"] = "agrees with selection" if m["type_id"] == sel else f"official name maps to {m['type_id']} (selection {sel})"
        outcomes.append(outcome)
        sid = SOURCE_ID[p["manufacturer"]]
        pf = extract_facts(p)
        for f in pf:
            facts.append({**f, "source_id": sid, "g3_type_id": m["type_id"],
                          "source_locator": f"{p['product_url']} :: {f['locator']}", "supporting_evidence": f["evidence_text"],
                          "evidence_type": EVIDENCE_TYPE.get(f["evidence_status"], "unsupported"),
                          "scope": "type_statement" if f.get("scope") == "type" else "product"})
        sp = supplemental(p)
        for s in sp:
            supp.append({**s, "product_id": p["product_id"], "g3_type_id": m["type_id"], "source_id": sid,
                         "source_locator": f"{p['product_url']} :: {s['locator']}"})
        norm.append({"product_id": p["product_id"], "manufacturer": p["manufacturer"], "sku": p["sku"], "original_name": p["product_name"],
                     "normalized_name": m["normalized_name"], "g3_type_id": m["type_id"], "source_id": sid,
                     "type_mapping": {"method": "rule:taxonomy_g3", "rule": m["rule"], "status": "identity_review" if m["identity_review"] else "rule_matched_unreviewed"},
                     "product_url": p["product_url"], "source_ref_ids": [s["source_ref_id"] for s in p.get("source_refs") or []],
                     "n_facts": len(pf), "n_supplemental": len(sp), "image_urls": [i["url"] for i in p.get("images") or []]})
    return {"products": norm, "facts": facts, "supplemental": supp, "outcomes": outcomes, "defs": defs}


def verified_aliases(norm: list[dict], defs: dict) -> dict[str, list[dict]]:
    out = defaultdict(list)
    by_type = defaultdict(list)
    for n in norm:
        if n.get("type_mapping", {}).get("status") != "identity_review":     # unconfirmed product identity never verifies an alias
            by_type[n["g3_type_id"]].append(n)
    for tid, d in defs["types"].items():
        canon = normalize_name(d["canonical_name"])
        for a in d.get("alias_candidates") or []:
            na = normalize_name(a)
            if not na or na == canon:
                continue
            ev = [n["product_id"] for n in by_type.get(tid, []) if re.search(rf"\b{re.escape(na)}\b", n["normalized_name"])]
            if ev:
                out[tid].append({"alias": a, "evidence_product_ids": sorted(ev)[:10], "n_products": len(ev)})
    return out


def type_cards(norm: list[dict], facts: list[dict], defs: dict, aliases: dict) -> list[dict]:
    """KB v1 instrument_type_cards schema (the fields R13 reads), aggregated over the G3 products of each type."""
    from ..knowledge_extraction.cards import _visual_attrs
    from ..normalization.names import taxonomy
    fam_names = {**{k: v["name"] for k, v in taxonomy()["families"].items()}, **{k: v["name"] for k, v in defs["families"].items()}}
    by_type = defaultdict(list)
    for n in norm:
        by_type[n["g3_type_id"]].append(n)
    fb = defaultdict(list)
    for f in facts:
        fb[f["product_id"]].append(f)
    cards = []
    for tid, d in sorted(defs["types"].items()):
        prods = by_type.get(tid, [])
        vals, have, by_src = defaultdict(lambda: defaultdict(list)), defaultdict(set), defaultdict(lambda: defaultdict(set))
        for p in prods:
            for f in fb[p["product_id"]]:
                if f["evidence_status"] != "explicitly_documented" or isinstance(f["value"], list) or f["scope"] != "product":
                    continue
                if f["attribute"] not in _visual_attrs():
                    continue
                v = round(f["value"], 1) if isinstance(f["value"], float) else f["value"]
                vals[f["attribute"]][v].append(f["fact_id"])
                have[f["attribute"]].add(p["product_id"])
                by_src[f["attribute"]][p["source_id"]].add(p["product_id"])
        common, variable, product_level = [], [], []
        for attr, vmap in sorted(vals.items()):
            n_with = len(have[attr])
            sup = {"n_products": len(prods), "n_with_value": n_with, "sources": sorted(by_src[attr])}
            if len(vmap) == 1 and n_with >= 2:
                v = next(iter(vmap))
                common.append({"attribute": attr, "value": v, "evidence_status": "explicitly_documented", "scope": "type_typical_observed",
                               "fact_ids": sorted({x for xs in vmap.values() for x in xs})[:50], "support": sup,
                               "note": "identical in every G3 product documenting it (observed consistency, not a universal claim)"})
            elif len(vmap) > 1:
                variable.append({"attribute": attr, "scope": "variant_level",
                                 "values": {str(k): len(v) for k, v in sorted(vmap.items(), key=lambda kv: str(kv[0]))}, "support": sup})
            else:
                product_level.append({"attribute": attr, "value": next(iter(vmap)), "scope": "product_level", "support": sup})
        cards.append({
            "schema_version": "kb_v1_type_card+g3", "instrument_type_id": tid, "canonical_name": d["canonical_name"],
            "aliases": [a["alias"] for a in aliases.get(tid, [])], "observed_names": sorted({p["original_name"] for p in prods})[:25],
            "specialties": [], "family": d["kb_family"], "family_name": fam_names.get(d["kb_family"], ""),
            "benchmark_l1": d["benchmark_l1"], "product_ids": [p["product_id"] for p in prods],
            "manufacturers": sorted({p["manufacturer"] for p in prods}), "sources": sorted({p["source_id"] for p in prods}),
            "common_attributes": common, "variable_attributes": variable, "product_level_attributes": product_level,
            "manufacturer_specific_attributes": [], "confusable_types": [],
            "taxonomy_source": "configs/kb_extension_g3/taxonomy_g3.yaml", "review_status": "auto_extracted_unreviewed",
            "kb_v1_taxonomy_type": d.get("kb_v1_taxonomy_type"),
        })
    return cards


def run(cfg) -> dict:
    res = normalize(cfg)
    defs = res["defs"]
    al = verified_aliases(res["products"], defs)
    cards = type_cards(res["products"], res["facts"], defs, al)
    od = DATA_DIR / "semantic"
    write_jsonl(od / "normalized_products_g3.jsonl", res["products"])
    write_jsonl(od / "facts_g3.jsonl", res["facts"])
    write_jsonl(od / "supplemental_attributes_g3.jsonl", res["supplemental"])
    write_jsonl(od / "identity_outcomes.jsonl", res["outcomes"])
    write_jsonl(od / "g3_type_cards.jsonl", cards)
    write_jsonl(od / "name_dictionary_g3.jsonl", [{"instrument_type_id": tid, "canonical_name": defs["types"][tid]["canonical_name"],
                                                   "verified_aliases": [a["alias"] for a in al.get(tid, [])],
                                                   "verified_by": "alias occurs in official product names of the type (G3-S01..S03)",
                                                   "alias_evidence": al.get(tid, [])} for tid in sorted(defs["types"])])
    return {"products": len(res["products"]), "facts": len(res["facts"]), "supplemental": len(res["supplemental"]),
            "outcomes": Counter(o["status"].split(" (")[0] for o in res["outcomes"]), "cards_with_products": sum(1 for c in cards if c["product_ids"]),
            "at": utc_now()}
