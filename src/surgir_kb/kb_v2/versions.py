"""Comparison of knowledge-base versions on the fixed 94 gallery types (no benchmark image, GT, failure case or model
result is read). A version = one release directory (knowledge_records, contrastive_cards, observation_guidance,
image_manifest, educational_facts). KB v1 is measured from the same records restricted to their KB v1 values.

reliable value: present, scope type_typical / variant_specific, and supported by KB v1 or by a fact whose evidence
status is directly_supported (pending-review-only values do not count). Relative attributes: overall robustness,
proportions and relative widths (configs/kb_v2/llm_schema.yaml `relative`, plus the rule lexicon's equivalents).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from ..common.core import read_jsonl
from .build import differ

GRANS = ("macro", "meso", "fine", "micro")
RELATIVE = {"pattern_weight", "handle_to_working_end_proportion", "relative_working_end_width", "structural_proportion", "blade_geometry",
            "jaw_geometry", "jaw_width_class", "jaw_to_shank_ratio"}


def values(rec: dict, mode: str, facts: dict) -> set:
    out = set()
    for y in rec["values"]:
        if y["polarity"] != "present" or y["scope"] not in ("type_typical", "variant_specific"):
            continue
        if mode == "v1" and y["origin"] != "kb_v1":
            continue
        if mode == "reliable" and y["origin"] != "kb_v1" and not any((facts.get(i) or {}).get("evidence_status") == "directly_supported"
                                                                     for i in y["supporting_fact_ids"]):
            continue
        out.add(y["value"])
    return out


def view(records: list[dict], gallery: set, mode: str, facts: dict) -> dict:
    v = defaultdict(dict)
    for r in records:
        if r["instrument_type_id"] in gallery and r["visual_granularity"] in GRANS:
            u = values(r, mode, facts)
            if u:
                v[r["instrument_type_id"]][r["attribute"]] = (r["visual_granularity"], u)
    return v


def metrics(rel_dir: Path, gallery: list[str], family_of: dict, mode: str) -> dict:
    recs = read_jsonl(rel_dir / "knowledge_records.jsonl")
    facts = {f["fact_id"]: f for f in read_jsonl(rel_dir / "educational_facts.jsonl")}
    g = set(gallery)
    v = view(recs, g, mode, facts)
    same = [(a, b) for a, b in combinations(gallery, 2) if family_of.get(a) == family_of.get(b)]
    sep, only_fine, rel = 0, 0, 0
    for a, b in same:
        grans, relative = set(), False
        for attr in set(v.get(a, {})) & set(v.get(b, {})):
            if differ(attr, v[a][attr][1], v[b][attr][1]):
                grans.add(v[a][attr][0])
                relative |= attr in RELATIVE
        sep += bool(grans)
        only_fine += bool(grans) and grans <= {"fine", "micro"}
        rel += relative
    con = read_jsonl(rel_dir / "contrastive_cards.jsonl")
    gd = read_jsonl(rel_dir / "observation_guidance.jsonl")
    imgs = read_jsonl(rel_dir / "image_manifest.jsonl") if (rel_dir / "image_manifest.jsonl").exists() else []
    n_types = len(v)
    return {
        "types_with_visual_attributes": n_types,
        "types_with_macro": sum(1 for t in v if any(x[0] == "macro" for x in v[t].values())),
        "types_with_meso": sum(1 for t in v if any(x[0] == "meso" for x in v[t].values())),
        "same_family_pairs": len(same), "same_family_separable": sep, "same_family_separable_share": round(sep / max(1, len(same)), 4),
        "same_family_only_fine_or_micro": only_fine, "same_family_relative_morphology": rel,
        "direct_contrasts": 0 if mode == "v1" else sum(c["contrast_origin"] == "direct" for c in con),
        "direct_contrasts_both_types_mapped": 0 if mode == "v1" else sum(c["contrast_origin"] == "direct" and bool(c.get("subject_type_ids")) and bool(c.get("compared_type_ids")) for c in con),
        "derived_contrasts_with_difference": sep,
        "attributes_with_observation_requirements": len({x.get("attribute") for x in gd if x.get("required_conditions") and x["instrument_type_ids"] and x["instrument_type_ids"][0] in g}) if mode != "v1" else None,
        "source_supported_observation_statements": 0 if mode == "v1" else sum(x["guidance_origin"] == "source_supported" for x in gd),
        "reviewable_reference_images": 0 if mode == "v1" else sum(1 for i in imgs if i.get("local_research_permitted", True) and i.get("entity_ids")),
    }


def contribution(rel_dir: Path, gallery: set) -> dict:
    recs = read_jsonl(rel_dir / "knowledge_records.jsonl")
    facts = {f["fact_id"]: f for f in read_jsonl(rel_dir / "educational_facts.jsonl")}
    v1 = {(r["instrument_type_id"], r["attribute"], y["value"]) for r in recs for y in r["values"] if y["origin"] == "kb_v1"}
    out = defaultdict(Counter)
    for r in recs:
        if r["instrument_type_id"] not in gallery:
            continue
        for y in r["values"]:
            if y["origin"] != "education":
                continue
            new = (r["instrument_type_id"], r["attribute"], y["value"]) not in v1
            for s in y["source_ids"]:
                out[s]["values"] += 1
                out[s]["new_vs_v1"] += new
                out[s][f"new_{r['visual_granularity']}"] += new
                ok = any((facts.get(i) or {}).get("source_id") == s and (facts.get(i) or {}).get("evidence_status") == "directly_supported" for i in y["supporting_fact_ids"])
                out[s]["directly_supported_values"] += ok
    return {k: dict(v) for k, v in sorted(out.items())}


def compare(releases: dict[str, Path], gallery: list[str], family_of: dict, review_summary: dict | None = None) -> dict:
    res = {}
    first = next(iter(releases.values()))
    res["kb_v1"] = metrics(first, gallery, family_of, "v1")
    for name, d in releases.items():
        res[name] = {"all_values": metrics(d, gallery, family_of, "all"), "reliable_values": metrics(d, gallery, family_of, "reliable"),
                     "source_contribution": contribution(d, set(gallery)),
                     "manifest": {k: v for k, v in json.loads((d / "kb_v2_manifest.json").read_text()).items()
                                  if k in ("kb_version", "release_name", "extraction_method", "extraction_model", "added_source_ids", "blocked_source_ids")}}
    res["human_spot_check"] = review_summary or {"status": "no review decisions applied yet"}
    return res
