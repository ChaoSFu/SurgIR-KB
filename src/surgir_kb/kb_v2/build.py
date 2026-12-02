"""Stages 4-6 - knowledge records, contrasts, observation guidance, conflicts and the KB v2 release (append-only).

KB v1 is read, never written. Its SKU facts (data/processed/facts.jsonl) are mapped to the text-KB attribute space
(configs/text_kb/attributes.yaml legacy_map) and aggregated per type with the same scope rules as before; educational
facts (data/kb_v2/derived/facts.jsonl) are added as separate, source-attributed statements. Nothing overwrites anything:
a (type, attribute) record lists every value with every source; disagreements are kept and flagged.

Scopes (task vocabulary): type_invariant is NEVER assigned automatically (no source here establishes it);
type_typical (v1: consistent across documenting products / education: generic description); variant_specific
(several values across products, or 'available in X or Y'); product_specific (one manufacturer's product, e.g. WPI
catalogue numbers); sku_specific (one SKU); unknown. Evidence status: directly_supported / derived_from_supported_facts /
conflicting / insufficient / pending_review. review_status is never set to human_verified here.

Contrasts: `direct` = a source sentence compares the instruments (kept with its sentence); `derived` = for pairs of KB
types in the same family, attributes whose usable values clearly differ, with the supporting fact ids of both sides.
Unknown values never take part; shared values are listed as non-discriminative. No all-pairs card generation.
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, short_hash

GRAN = {}                     # attribute -> granularity (filled from the lexicon + defaults below)
DEFAULT_GRANULARITY = {       # text-KB attributes the lexicon does not produce but KB v1 has
    "handle_marking": "macro", "shaft_curvature": "meso", "blade_curvature": "meso", "angle": "non_visual", "tip_configuration": "fine",
    "tying_platform": "fine", "teeth_size": "fine", "serration_pitch": "micro", "tungsten_carbide_inserts": "non_visual",
    "jaw_to_shank_ratio": "meso", "jaw_width_class": "meso", "working_end_structure": "meso", "figure_size": "non_visual",
    "handle_number": "non_visual", "gauge": "non_visual", "working_end_width": "non_visual", "working_end_depth": "non_visual",
    "blade_length": "non_visual", "jaw_length": "non_visual", "working_length": "non_visual", "tip_width": "non_visual",
    "diameter": "non_visual", "suture_size_range": "non_visual", "eponym": "non_visual", "alias": "non_visual",
    "manufacturer_category": "non_visual", "manufacturer_type": "non_visual", "manufacturer_line": "non_visual", "specialty": "non_visual",
}
# research-derived compatibility (same as the ADR settings): compatible values never count as a difference
COMPATIBLE = {"working_end_curvature": [{"curved", "curved_sideways"}], "jaw_surface": [{"atraumatic", "serrated"}, {"fine_teeth", "serrated"}],
              "working_end_type": [{"blade_prong", "blade"}, {"blade_prong", "prong"}],
              # KB v1 states both tips ('blunt/blunt'), education states the tip ('blunt'): the same claim at two granularities
              "tip_shape": [{"blunt", "blunt_blunt"}, {"sharp", "sharp_sharp"}, {"sharp", "sharp_blunt"}, {"blunt", "sharp_blunt"},
                            {"blunt", "rounded"}, {"sharp", "pointed"}, {"sharp", "fine"}, {"pointed", "fine"}],
              "pattern_weight": [{"delicate", "extra_delicate"}],
              # a ratchet / locking catch is a kind of lock: 'locking' (generic) never contradicts them
              "locking_mechanism": [{"ratchet", "locking"}, {"locking_catch", "locking"}]}
MULTI_VALUED = {"clinical_function", "alias", "eponym", "specialty", "instrument_family", "instrument_type", "manufacturer_category",
                "manufacturer_type", "manufacturer_line", "material", "handle_type"}
# derived observation guidance: what must be visible, from configs/observability.yaml (text-KB attribute -> its rule key)
OBS_KEY = {"working_end_curvature": "curvature", "jaw_surface": "jaw_surface", "serration_pattern": "serration_pattern",
           "serration_coverage": "serration_extent", "tooth_pattern": "teeth_pattern", "tooth_presence": "toothed", "tip_shape": "tip_profile",
           "prong_count": "prong_count", "prong_tip_shape": "prong_tip", "locking_mechanism": "locking_mechanism", "handle_type": "handle_design",
           "fenestrated": "fenestrated", "jaw_to_shank_ratio": "jaw_to_shank_length_ratio", "working_end_type": "working_end_type"}
PREFERRED_VIEW = {"macro": "a view of the whole instrument", "meso": "a view with the working end in profile or face-on, uncluttered",
                  "fine": "a close view of the tip / jaws", "micro": "a close, well-lit view of the inner jaw or blade surface"}
CONFOUNDERS = {"macro": ["overlapping instruments", "part outside the frame"],
               "meso": ["foreshortening when the bend lies along the viewing axis", "occlusion of the working end"],
               "fine": ["closed jaws hiding the tips", "low resolution of the tip region"],
               "micro": ["specular highlights on polished steel", "closed jaws hiding the gripping faces", "insufficient resolution"]}


def _norm_val(v) -> str:
    return str(v).strip().lower().replace(" ", "_").replace("/", "_")


def compatible(attr: str, a: str, b: str, extra: dict | None = None) -> bool:
    """`extra`: more compatible value groups (KB v3 passes the ones for its extended enums; KB v2 passes none)."""
    return a == b or any({a, b} <= g for g in COMPATIBLE.get(attr, []) + (extra or {}).get(attr, []))


def differ(attr: str, va: set, vb: set, extra: dict | None = None) -> bool:
    return bool(va) and bool(vb) and not any(compatible(attr, x, y, extra) for x in va for y in vb)


# ------------------------------------------------------------------------------------------------ KB v1 in the text-KB space
def v1_records(kb_root=PROJECT_ROOT) -> dict[tuple[str, str], dict]:
    vocab = load_yaml(kb_root / "configs" / "text_kb" / "attributes.yaml")
    lm = vocab["legacy_map"]
    cards = read_jsonl(kb_root / "data" / "knowledge_cards" / "instrument_type_cards.jsonl")
    type_of = {p: c["instrument_type_id"].split(":", 1)[1] for c in cards for p in c.get("product_ids") or []}
    per = defaultdict(lambda: defaultdict(set))         # (type, attr) -> product -> values
    fids = defaultdict(list)
    for f in read_jsonl(kb_root / "data" / "processed" / "facts.jsonl"):
        if f["evidence_status"] != "explicitly_documented" or f["attribute"] not in lm or f["product_id"] not in type_of:
            continue
        m = lm[f["attribute"]]
        if m.get("only_values") and str(f["value"]) not in m["only_values"]:
            continue
        val = (m.get("values") or {}).get(str(f["value"]), f["value"])
        key = (type_of[f["product_id"]], m["attribute"])
        per[key][f["product_id"]].add(_norm_val(val))
        fids[key].append(f["fact_id"])
    out = {}
    for key, prods in per.items():
        vals = set().union(*prods.values())
        mans = {p.split(":", 1)[0] for p in prods}
        if len(vals) > 1 and not all(compatible(key[1], a, b) for a in vals for b in vals):
            scope = "variant_specific"
        elif len(prods) >= 2:
            scope = "type_typical"
        else:
            scope = "sku_specific"
        out[key] = {"values": sorted(vals), "scope": scope, "n_products": len(prods), "manufacturers": sorted(mans),
                    "fact_ids": sorted(set(fids[key]))[:50], "n_fact_ids": len(set(fids[key]))}
    return out


# ------------------------------------------------------------------------------------------------ merge
def build(derived: dict, kb_root=PROJECT_ROOT, lexicon: dict | None = None) -> dict:
    lex_attrs = (lexicon or {}).get("attributes") or {}
    extra = (lexicon or {}).get("compatible")             # KB v3 lexicon: compatible groups for its extended enums
    gran = dict(DEFAULT_GRANULARITY, **{a: m["granularity"] for a, m in lex_attrs.items()})
    tax = load_yaml(kb_root / "configs" / "taxonomy.yaml")
    family_of = {t["id"]: t.get("family") for t in tax["types"]}
    obs = load_yaml(kb_root / "configs" / "observability.yaml").get("rules") or {}
    v1 = v1_records(kb_root)
    recs: dict[tuple[str, str], dict] = {}

    def rec(t, a):
        return recs.setdefault((t, a), {"record_id": f"kbv2:{t}|{a}", "instrument_type_id": t, "family": family_of.get(t), "attribute": a,
                                        "visual_granularity": gran.get(a, "unknown"), "values": [], "sources": set()})
    for (t, a), r in v1.items():
        x = rec(t, a)
        for v in r["values"]:
            x["values"].append({"value": v, "polarity": "absent" if v.startswith("non_") or v.startswith("no_") or v.startswith("without") else "present",
                                "scope": r["scope"], "source_ids": ["KBv1"], "manufacturers": r["manufacturers"], "n_products": r["n_products"],
                                "supporting_fact_ids": r["fact_ids"], "evidence_status": "directly_supported", "origin": "kb_v1", "review_status": "auto_extracted_unreviewed"})
        x["sources"].add("KBv1")
    edu_unplaced = 0
    for f in derived["facts"]:
        if f["entity_level"] != "type" or len(f["instrument_type_ids"]) != 1 or f["mapping_status"] == "ambiguous":
            edu_unplaced += 1
            continue
        t = f["instrument_type_ids"][0]
        x = rec(t, f["attribute"])
        v = _norm_val(f["value"])
        same = next((y for y in x["values"] if y["value"] == v and y["polarity"] == f["polarity"] and y["origin"] == "education"
                     and y["scope"] == f["attribute_scope"]), None)
        if same:
            same["supporting_fact_ids"].append(f["fact_id"])
            same["source_ids"] = sorted(set(same["source_ids"]) | {f["source_id"]})
            same["evidence_status"] = same["evidence_status"] if f["evidence_status"] == "pending_review" else f["evidence_status"]
        else:
            x["values"].append({"value": v, "polarity": f["polarity"], "scope": f["attribute_scope"], "qualifier": f["qualifier"],
                                "source_ids": [f["source_id"]], "supporting_fact_ids": [f["fact_id"]], "evidence_status": f["evidence_status"],
                                "origin": "education", "review_status": "pending"})
        x["sources"].add(f["source_id"])
    # conflicts: incompatible values each asserted as typical (no variant statement explains them) from different sources
    for x in recs.values():
        typical = [y for y in x["values"] if y["scope"] in ("type_typical", "type_invariant") and y["polarity"] == "present"]
        has_variant = any(y["scope"] == "variant_specific" for y in x["values"])
        absent = {y["value"] for y in x["values"] if y["polarity"] == "absent" and y["scope"] != "variant_specific"}
        present = {y["value"] for y in x["values"] if y["polarity"] == "present"}
        clash = [(a, b) for a, b in combinations(typical, 2) if not compatible(x["attribute"], a["value"], b["value"], extra)
                 and set(a["source_ids"]) != set(b["source_ids"])]
        neg = {(p, n) for p in present for n in absent if p.replace("non_", "") == n.replace("non_", "") or n == f"non_{p}"}
        if x["attribute"] in MULTI_VALUED:
            clash, neg = [], set()
        has_variant = has_variant or any(y["scope"] == "variant_specific" for y in x["values"] if y["polarity"] == "absent")
        x["conflict"] = {"status": "conflicting", "pairs": [(a["value"], b["value"]) for a, b in clash] + sorted(neg)} if (clash and not has_variant) or (neg and not has_variant) else None
        x["sources"] = sorted(x["sources"])
        x["usable_values"] = sorted({y["value"] for y in x["values"] if y["polarity"] == "present" and y["scope"] in ("type_typical", "variant_specific")})
        x["review_status"] = "pending"
    # observation guidance
    guidance = list(derived.get("guidance", []))
    for x in recs.values():
        g = x["visual_granularity"]
        if g in ("non_visual", "unknown") or not x["usable_values"]:
            continue
        rules = obs.get(OBS_KEY.get(x["attribute"], x["attribute"]), [])
        guidance.append({"guidance_id": f"dguide:{short_hash(x['record_id'], n=14)}", "guidance_origin": "derived_guidance",
                         "instrument_type_ids": [x["instrument_type_id"]], "attribute": x["attribute"], "visual_granularity": g,
                         "required_region": (lexicon or {}).get("attributes", {}).get(x["attribute"], {}).get("part") or x["attribute"].split("_")[0],
                         "preferred_view": PREFERRED_VIEW.get(g), "required_conditions": [r["requirement"] for r in rules],
                         "insufficient_conditions": CONFOUNDERS.get(g, []),
                         "supporting_fact_ids": sorted({i for y in x["values"] for i in y["supporting_fact_ids"]})[:40],
                         "basis": "configs/observability.yaml rules + attribute granularity (research-derived, not a source statement, not validated on images)",
                         "evidence_status": "derived_from_supported_facts", "review_status": "pending"})
    # contrasts
    # a compared instrument named by another section of the same source takes that section's type mapping
    from .extract import TypeIndex
    label_types = defaultdict(set)
    for e in derived.get("entities", []):
        if len(e["type_ids"]) == 1:
            label_types[(e["source_id"], TypeIndex._key(re.sub(r"\(.*?\)", "", e["label"])))].add(e["type_ids"][0])
    contrasts = []
    for c in derived["contrasts"]:
        labs = [t[6:] for t in c["compared_type_ids"] if t.startswith("label:")]
        via = {t for lab in labs for ts in [label_types.get((c["source_id"], lab), set())] if len(ts) == 1 for t in ts}   # ambiguous labels never resolve
        kb = [t for t in c["compared_type_ids"] if not t.startswith(("label:", "composite"))]
        contrasts.append(dict(c, compared_type_ids=sorted(set(kb) | via - set(c["subject_type_ids"])), compared_labels=labs,
                              compared_mapping="kb_name" if kb else ("source_section_label" if via else "unmapped")))
    by_type = defaultdict(dict)
    for (t, a), x in recs.items():
        if x["visual_granularity"] not in ("non_visual", "unknown") and x["usable_values"]:
            by_type[t][a] = x
    gallery = sorted({r["type_id"].split(":", 1)[1] for r in read_jsonl(kb_root / "SurgIR_Bench" / "knowledge" / "fineg_kb_v1" / "representatives.jsonl")}) \
        if (kb_root / "SurgIR_Bench" / "knowledge" / "fineg_kb_v1" / "representatives.jsonl").exists() else sorted(by_type)
    for ta, tb in combinations(gallery, 2):
        if family_of.get(ta) != family_of.get(tb):
            continue
        dist, shared = [], []
        for a in sorted(set(by_type[ta]) & set(by_type[tb])):
            va, vb = set(by_type[ta][a]["usable_values"]), set(by_type[tb][a]["usable_values"])
            if differ(a, va, vb, extra):
                src = sorted(set(by_type[ta][a]["sources"]) | set(by_type[tb][a]["sources"]))
                dist.append({"attribute": a, "type_a_values": sorted(va), "type_b_values": sorted(vb), "visual_granularity": by_type[ta][a]["visual_granularity"],
                             "contrast_origin": "derived", "sources": src, "uses_education": any(s != "KBv1" for s in src),
                             "supporting_fact_ids": sorted({i for r in (by_type[ta][a], by_type[tb][a]) for y in r["values"] for i in y["supporting_fact_ids"]})[:40],
                             "limitations": ["values aggregated over documenting products / statements; unknown values excluded"]})
            elif va & vb:
                shared.append({"attribute": a, "values": sorted(va & vb)})
        if dist or shared:
            contrasts.append({"contrast_id": f"vcon:{short_hash(ta + '|' + tb, n=14)}", "contrast_origin": "derived", "instrument_type_ids": [ta, tb],
                              "family": family_of.get(ta), "distinguishing_attributes": dist, "shared_attributes": shared,
                              "evidence_status": "derived_from_supported_facts" if dist else "insufficient", "review_status": "pending"})
    return {"records": list(recs.values()), "contrasts": contrasts, "guidance": guidance, "edu_facts_not_placed": edu_unplaced,
            "gallery_types": gallery, "v1": v1}
