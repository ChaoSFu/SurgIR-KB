"""KB v1 / v2 / v3 knowledge-quality metrics on the fixed 94 gallery types and their 313 same-family pairs.

Reads only release directories (knowledge records, claims, contrasts, guidance, images, entities, products) and the
fixed type list; never a benchmark image, GT, per-sample result or failure case.

Evidence tiers (a value counts in a tier and in every looser one):
  kb_v1            KB v1 catalog facts
  human_confirmed  accepted by a reviewer (review log)
  llm_verified     source quote present + LLM verifier 'supported' + directly about the instrument
  source_supported quote directly about the instrument (rules or structured parse), corroborated where required
  pending          everything else (incl. uncorroborated veterinary / commercial statements)
Views: `v1` (KB v1 values only), `supported` (kb_v1 + human_confirmed + llm_verified + source_supported), `all`.
Differences between two types: categorical attributes (enum / count / number), plus text attributes only when both
values are KB v1's normalised catalog codes; free-text values (LLM or rules) never decide a difference. Values that
name the same thing in the KB v1 and KB v3 vocabularies (fusion.COMPATIBLE_V3, e.g. 'hook' / 'prong') never differ.
7 (derived contrast) = same-family pairs with at least one such difference, computed the same way for every version.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from ..common.core import read_jsonl
from ..kb_v2.build import differ
from ..kb_v2.versions import RELATIVE
from .fusion import COMPATIBLE_V3

GRANS = ("macro", "meso", "fine", "micro")
SUPPORTED = ("kb_v1", "human_confirmed", "llm_verified", "source_supported")
SCOPED = ("type_invariant", "type_typical", "variant_specific", "product_specific", "sku_specific")
RELATIVE_V3 = RELATIVE | {"blade_width_class"}


def _tier_of_value(rec: dict, y: dict, facts: dict) -> str:
    if y["origin"] == "kb_v1":
        return "kb_v1"
    fs = [facts[i] for i in y["supporting_fact_ids"] if i in facts]
    if any(f.get("review_status") == "human_verified" for f in fs):
        return "human_confirmed"
    if any(f.get("verifier_verdict") == "supported" and f.get("evidence_status") == "directly_supported" for f in fs):
        return "llm_verified"
    if any(f.get("evidence_status") == "directly_supported" and f.get("corroboration") != "uncorroborated" for f in fs):
        return "source_supported"
    return "pending"


def view(records: list[dict], facts: dict, gallery: set, mode: str, text_attrs: set) -> dict:
    v = defaultdict(dict)
    for r in records:
        if r["instrument_type_id"] not in gallery or r["visual_granularity"] not in GRANS:
            continue
        vals, decide = set(), set()
        is_text = r["attribute"] in text_attrs
        for y in r["values"]:
            if y["polarity"] != "present" or y["scope"] not in ("type_invariant", "type_typical", "variant_specific"):
                continue
            tier = _tier_of_value(r, y, facts)
            if mode == "v1" and tier != "kb_v1":
                continue
            if mode == "supported" and tier not in SUPPORTED:
                continue
            vals.add(y["value"])
            if not is_text or tier == "kb_v1":            # free-text values never decide; KB v1's normalised catalog codes do
                decide.add(y["value"])
        if vals:
            v[r["instrument_type_id"]][r["attribute"]] = (r["visual_granularity"], vals, decide)
    return v


def metrics(rel: Path, gallery: list[str], family_of: dict, mode: str, text_attrs: set) -> dict:
    recs = read_jsonl(rel / "knowledge_records.jsonl")
    facts = {f["fact_id"]: f for f in read_jsonl(rel / "educational_facts.jsonl")}
    g = set(gallery)
    v = view(recs, facts, g, mode, text_attrs)
    pairs = [(a, b) for a, b in combinations(gallery, 2) if family_of.get(a) == family_of.get(b)]
    sep_mm, only_fine, none_, rel_pairs, sep_any, sep_pairs = 0, 0, 0, 0, 0, []
    for a, b in pairs:
        grans, relative = set(), False
        for attr in set(v.get(a, {})) & set(v.get(b, {})):
            ga, _, da = v[a][attr]
            db = v[b][attr][2]
            if da and db and differ(attr, da, db, COMPATIBLE_V3):
                grans.add(ga)
                relative |= attr in RELATIVE_V3
        sep_any += bool(grans)
        if grans:
            sep_pairs.append((a, b))
        sep_mm += bool(grans & {"macro", "meso"})
        only_fine += bool(grans) and grans <= {"fine", "micro"}
        none_ += not grans
        rel_pairs += relative
    con = read_jsonl(rel / "contrastive_cards.jsonl")
    direct = [c for c in con if c["contrast_origin"] == "direct"] if mode != "v1" else []
    dpairs = {tuple(sorted((s, t))) for c in direct for s in c.get("subject_type_ids") or [] for t in c.get("compared_type_ids") or []
              if s in g and t in g and s != t}
    dtypes = {t for c in direct for t in (c.get("subject_type_ids") or []) if t in g}
    gd = read_jsonl(rel / "observation_guidance.jsonl")
    out = {
        "1_types_with_visual_attributes": len(v),
        "2_types_with_macro": sum(1 for t in v if any(x[0] == "macro" for x in v[t].values())),
        "3_types_with_meso": sum(1 for t in v if any(x[0] == "meso" for x in v[t].values())),
        "4_types_with_relative_morphology": sum(1 for t in v if any(a in RELATIVE_V3 for a in v[t])),
        "5_scoped_type_attribute_values": None,
        "6_direct_contrast_types": len(dtypes), "6_direct_contrast_type_pairs": len(dpairs),
        "7_derived_contrast_types": len({t for p in sep_pairs for t in p}), "7_derived_contrast_pairs": len(sep_pairs),
        "8_pairs_separable_macro_or_meso": sep_mm, "8b_pairs_separable_any": sep_any,
        "9_pairs_separable_only_fine_or_micro": only_fine, "10_pairs_without_discriminative_knowledge": none_,
        "pairs_with_relative_morphology_difference": rel_pairs, "same_family_pairs": len(pairs),
        "11_source_supported_observation_requirements": 0 if mode == "v1" else sum(
            1 for x in gd if x["guidance_origin"] == "source_supported" and any(t in g for t in x.get("instrument_type_ids") or [])),
    }
    scoped = 0
    for r in recs:
        if r["instrument_type_id"] in g and r["visual_granularity"] in GRANS:
            for y in r["values"]:
                if y["scope"] in SCOPED and (mode != "v1" or y["origin"] == "kb_v1") and (mode != "supported" or _tier_of_value(r, y, facts) in SUPPORTED):
                    scoped += 1
    out["5_scoped_type_attribute_values"] = scoped
    return out


def release_extras(rel: Path, gallery: list[str]) -> dict:
    g = set(gallery)
    imgs = read_jsonl(rel / "image_manifest.jsonl") if (rel / "image_manifest.jsonl").exists() else []
    new_imgs = [i for i in imgs if i.get("origin") in ("local_document", "web_metadata_only", "commons_open_licence") and not i.get("duplicate_of")]
    reliable = [i for i in new_imgs if i.get("identity") == "single_type" and i["instrument_type_candidates"][0] in g
                and i.get("stored") and "excluded" not in str(i.get("license")) and not i.get("same_image_for_several_types")]
    claims = read_jsonl(rel / "claims.jsonl") if (rel / "claims.jsonl").exists() else []
    unresolved = read_jsonl(rel / "unresolved_mappings.jsonl") if (rel / "unresolved_mappings.jsonl").exists() else []
    conflicts = read_jsonl(rel / "conflicts.jsonl")
    return {"12_new_image_candidates": {"total": len(new_imgs), "by_type": dict(Counter(i.get("image_type") for i in new_imgs)),
                                        "full_instrument": sum(1 for i in new_imgs if str(i.get("image_type")).startswith("full")),
                                        "part_or_closeup": sum(1 for i in new_imgs if i.get("image_type") == "part_closeup"),
                                        "single_gallery_type_licence_ok_stored": len(reliable),
                                        "metadata_only_no_licence_to_store": sum(1 for i in new_imgs if not i.get("stored"))},
            "13_conflicts": len(conflicts),
            "13_conflicts_gallery": sum(1 for c in conflicts if c["instrument_type_id"] in g),
            "14_unresolved_type_mappings": {"entities": sum(1 for u in unresolved if u["kind"] == "entity"),
                                            "product_groups": sum(1 for u in unresolved if u["kind"] == "product_group")},
            "15_claims_by_tier": dict(Counter(c["evidence_tier"] for c in claims)),
            "15_claims_gallery_visual_by_tier": dict(Counter(c["evidence_tier"] for c in claims if c["instrument_type_id"] in g
                                                             and c["visual_granularity"] in GRANS))}


def group_contribution(rel: Path, gallery: list[str], baseline_claims: set) -> dict:
    """Claims (gallery types, visual granularity, present, type-level scope) per source group and per source: total,
    new versus KB v1 + KB v2 rules (baseline), unique to the group, macro / meso share. From stored results only."""
    g = set(gallery)
    claims = read_jsonl(rel / "claims.jsonl") if (rel / "claims.jsonl").exists() else []
    facts = {f["fact_id"]: f for f in read_jsonl(rel / "educational_facts.jsonl")}
    per_g, per_s = defaultdict(Counter), defaultdict(Counter)
    for c in claims:
        if c["instrument_type_id"] not in g or c["visual_granularity"] not in GRANS or c["polarity"] != "present" \
                or c["scope"] not in ("type_invariant", "type_typical", "variant_specific") or c["origin"] == "kb_v1":
            continue
        key = (c["instrument_type_id"], c["attribute"], c["value"])
        new = key not in baseline_claims
        grp = [x for x in c["source_groups"] if x != "kb_v1"]
        srcs = {facts[i]["source_id"] for i in c["supporting_fact_ids"] if i in facts}
        for x in grp:
            per_g[x]["claims"] += 1
            per_g[x]["new_vs_v1_and_v2_rules"] += new
            per_g[x]["unique_to_group"] += len(grp) == 1
            per_g[x][f"new_{c['visual_granularity']}"] += new
            per_g[x][f"tier_{c['evidence_tier']}"] += 1
        for s in srcs:
            per_s[s]["claims"] += 1
            per_s[s]["new_vs_v1_and_v2_rules"] += new
            per_s[s][f"new_{c['visual_granularity']}"] += new
    return {"by_group": {k: dict(v) for k, v in sorted(per_g.items())}, "by_source": {k: dict(v) for k, v in sorted(per_s.items())}}


def baseline_keys(rels: list[Path]) -> set:
    out = set()
    for rel in rels:
        for r in read_jsonl(rel / "knowledge_records.jsonl"):
            for y in r["values"]:
                if y["polarity"] == "present":
                    out.add((r["instrument_type_id"], r["attribute"], y["value"]))
    return out


def compare(releases: dict[str, Path], gallery: list[str], family_of: dict, text_attrs: set, baseline: list[Path]) -> dict:
    first = next(iter(releases.values()))
    res = {"kb_v1": metrics(first, gallery, family_of, "v1", text_attrs)}
    base = baseline_keys(baseline)
    for name, rel in releases.items():
        res[name] = {"supported": metrics(rel, gallery, family_of, "supported", text_attrs), "all": metrics(rel, gallery, family_of, "all", text_attrs),
                     "extras": release_extras(rel, gallery), "contribution": group_contribution(rel, gallery, base)}
        mf = rel / "kb_v3_manifest.json"
        if not mf.exists():
            mf = rel / "kb_v2_manifest.json"
        m = json.loads(mf.read_text())
        res[name]["manifest"] = {k: m.get(k) for k in ("kb_version", "release_name", "components", "extraction_model", "extraction_method")}
    return res
