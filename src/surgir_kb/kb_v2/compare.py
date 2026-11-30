"""KB v1 vs KB v2 on the fixed 94 gallery types (no benchmark result, no GT, no evaluation image is used).

v1 knowledge = KB v1 records only; v2 = v1 + educational records. Both are measured with the same definitions:
usable visual record = a (type, attribute) with a present value of scope type_typical / variant_specific and visual
granularity macro / meso / fine / micro; a pair is separable at a granularity if some attribute of that granularity has
clearly different usable values for the two types (unknown never counts). Counts are unique facts / records / pairs,
never generated cards.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from itertools import combinations

from .build import differ

GRANS = ("macro", "meso", "fine", "micro")


def usable(rec: dict, v1_only: bool) -> set:
    return {y["value"] for y in rec["values"] if y["polarity"] == "present" and y["scope"] in ("type_typical", "variant_specific")
            and (not v1_only or y["origin"] == "kb_v1")}


def views(records: list[dict], gallery: set, v1_only: bool) -> dict[str, dict[str, tuple[str, set]]]:
    out = defaultdict(dict)
    for r in records:
        if r["instrument_type_id"] in gallery and r["visual_granularity"] in GRANS:
            u = usable(r, v1_only)
            if u:
                out[r["instrument_type_id"]][r["attribute"]] = (r["visual_granularity"], u)
    return out


def separable_same_family(v: dict, gallery: list[str], family_of: dict) -> set[tuple[str, str]]:
    return {(a, b) for a, b in combinations(gallery, 2) if family_of.get(a) == family_of.get(b)
            and any(differ(attr, v[a][attr][1], v[b][attr][1]) for attr in set(v.get(a, {})) & set(v.get(b, {})))}


def pair_stats(v: dict, gallery: list[str], family_of: dict) -> dict:
    res = {"same_family": Counter(), "cross_family": Counter()}
    for a, b in combinations(gallery, 2):
        grp = "same_family" if family_of.get(a) == family_of.get(b) else "cross_family"
        res[grp]["pairs"] += 1
        g = set()
        for attr in set(v.get(a, {})) & set(v.get(b, {})):
            ga, va = v[a][attr]
            if differ(attr, va, v[b][attr][1]):
                g.add(ga)
        for x in GRANS:
            res[grp][x] += x in g
        res[grp]["only_fine_or_micro"] += bool(g) and g <= {"fine", "micro"}
        res[grp]["none"] += not g
    return {k: {kk: (vv if kk == "pairs" else {"n": vv, "share": round(vv / max(1, c["pairs"]), 4)}) for kk, vv in c.items()} for k, c in res.items()}


def compare(built: dict, derived: dict, release_manifest: dict, tax: dict, v1_images: dict) -> dict:
    gallery = sorted(built["gallery_types"])
    gset = set(gallery)
    family_of = {t["id"]: t.get("family") for t in tax["types"]}
    recs = [r for r in built["records"] if r["instrument_type_id"] in gset]
    m = {}
    for lab, v1o in (("kb_v1", True), ("kb_v2", False)):
        v = views(recs, gset, v1o)
        rs = [r for r in recs if (not v1o or "KBv1" in r["sources"])]
        rs_usable = [r for r in rs if usable(r, v1o)]
        fact_ids = {i for r in rs for y in r["values"] if (not v1o or y["origin"] == "kb_v1") for i in y["supporting_fact_ids"]}
        n_v1_facts = sum(built["v1"][(r["instrument_type_id"], r["attribute"])]["n_fact_ids"] for r in rs if (r["instrument_type_id"], r["attribute"]) in built["v1"])
        edu_facts = {i for r in rs for y in r["values"] if y["origin"] == "education" for i in y["supporting_fact_ids"]} if not v1o else set()
        triples = {(r["instrument_type_id"], r["attribute"], y["value"]) for r in rs for y in r["values"] if (not v1o or y["origin"] == "kb_v1")}
        dpairs = separable_same_family(v, gallery, family_of)      # same definition for both versions
        direct = [] if v1o else [c for c in built["contrasts"] if c["contrast_origin"] == "direct"]
        direct_mapped = [c for c in direct if set(c["subject_type_ids"]) & gset and set(c["compared_type_ids"]) & gset]
        con_types = {t for p in dpairs for t in p} | {t for c in direct_mapped for t in c["subject_type_ids"] + c["compared_type_ids"] if t in gset}
        guid = [g for g in built["guidance"] if g["guidance_origin"] == "derived_guidance" and g["instrument_type_ids"][0] in gset
                and (not v1o or any(r["instrument_type_id"] == g["instrument_type_ids"][0] and r["attribute"] == g["attribute"] and usable(r, True) for r in rs))]
        src_guid = [] if v1o else [g for g in built["guidance"] if g["guidance_origin"] == "source_supported"]
        m[lab] = {
            "knowledge_sources": 3 + (0 if v1o else len(release_manifest["added_source_ids"])),
            "covered_instrument_types": len({r["instrument_type_id"] for r in rs_usable}),
            "unique_source_supported_facts": n_v1_facts + len(edu_facts),
            "unique_type_attribute_value_triples": len(triples),
            "types_with_visual_attributes": len(v),
            **{f"types_with_{g}_attributes": sum(1 for t in v if any(x[0] == g for x in v[t].values())) for g in GRANS},
            "types_with_scope_qualified_attributes": len({r["instrument_type_id"] for r in rs_usable}),
            "types_with_contrastive_knowledge": len(con_types),
            "direct_contrastive_relations": len(direct), "direct_contrastive_relations_both_types_mapped": len(direct_mapped),
            "derived_contrastive_relations": len(dpairs),
            "types_with_observation_guidance": len({g["instrument_type_ids"][0] for g in guid} | {t for g in src_guid for t in g["instrument_type_ids"] if t in gset}),
            "source_supported_observation_guidance": len(src_guid), "derived_observation_guidance": len(guid),
            "types_with_usable_full_reference_images": len(v1_images["full"] & gset),
            "types_with_usable_part_reference_images": len(v1_images["part"] & gset),
            "conflicting_attribute_records": 0 if v1o else sum(1 for r in recs if r["conflict"]),
            "pending_review_records": len(rs), "human_verified_records": 0,
            "pairs": pair_stats(v, gallery, family_of), "_separable": sorted(map(list, dpairs))}
    p1, p2 = {tuple(x) for x in m["kb_v1"].pop("_separable")}, {tuple(x) for x in m["kb_v2"].pop("_separable")}
    m["separable_same_family_pairs_change"] = {"gained": sorted(map(list, p2 - p1)), "lost": sorted(map(list, p1 - p2)),
                                               "note": "a lost pair: an educational variant statement made two previously different value sets overlap"}
    # sources
    v1_triples = {(r["instrument_type_id"], r["attribute"], y["value"]) for r in recs for y in r["values"] if y["origin"] == "kb_v1"}
    contrib = {}
    for sid in [s["source_id"] for s in release_manifest.get("_sources", [])] or ["S01", "S02", "S03", "S04", "S05", "S06"]:
        fs = [f for f in derived["facts"] if f["source_id"] == sid]
        placed = [f for f in fs if f["entity_level"] == "type" and len(f["instrument_type_ids"]) == 1 and f["instrument_type_ids"][0] in gset]
        new = {(f["instrument_type_ids"][0], f["attribute"], str(f["value"]).strip().lower().replace(" ", "_").replace("/", "_")) for f in placed} - v1_triples
        imgs = [i for i in derived["images"] if i["source_id"] == sid and i.get("kept")]
        contrib[sid] = {"facts": len(fs), "facts_on_gallery_types": len(placed), "directly_supported": sum(f["evidence_status"] == "directly_supported" for f in fs),
                        "new_triples_vs_kb_v1": len(new), "new_triples_by_granularity": dict(Counter(_gran(built, t, a) for t, a, _ in new)),
                        "family_level_facts": sum(f["entity_level"] == "family" for f in fs), "unmapped_entity_facts": sum(f["mapping_status"] == "unmapped" for f in fs),
                        "images_kept": len(imgs), "images_open_licence": sum(bool(i.get("redistribution_permitted")) for i in imgs),
                        "images_caption_or_label_linked": sum(i.get("association_basis") in ("caption", "table_cell_label") and bool(i.get("entity_ids")) for i in imgs),
                        "images_activated": 0}
    # family completeness, missing attributes, types without contrasts
    v2v = views(recs, gset, False)
    fam = defaultdict(lambda: Counter())
    for t in gallery:
        f = family_of.get(t)
        fam[f]["types"] += 1
        for g in GRANS:
            fam[f][g] += any(x[0] == g for x in v2v.get(t, {}).values())
    attrs = Counter(a for t in gallery for a in v2v.get(t, {}))
    con2 = {t for c in built["contrasts"] if c["contrast_origin"] == "derived" and c["distinguishing_attributes"] for t in c["instrument_type_ids"]}
    return {"metrics": m, "source_contribution": contrib, "family_completeness": {k: dict(v) for k, v in fam.items()},
            "attribute_coverage_v2": dict(attrs.most_common()), "types_without_contrast_v2": sorted(set(gallery) - con2),
            "n_gallery_types": len(gallery)}


def _gran(built, t, a) -> str:
    for r in built["records"]:
        if r["instrument_type_id"] == t and r["attribute"] == a:
            return r["visual_granularity"]
    return "unknown"


def write_csvs(out_dir, cmp: dict, built: dict, review_queue: list[dict], gallery: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    v1v, v2v = views(built["records"], set(gallery), True), views(built["records"], set(gallery), False)
    with open(out_dir / "kb_attribute_coverage.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["attribute", "granularity", "types_kb_v1", "types_kb_v2", "delta"])
        attrs = sorted({a for d in (v1v, v2v) for t in d for a in d[t]})
        for a in attrs:
            g = next((d[t][a][0] for d in (v2v, v1v) for t in d if a in d[t]), "")
            n1, n2 = sum(a in v1v.get(t, {}) for t in gallery), sum(a in v2v.get(t, {}) for t in gallery)
            w.writerow([a, g, n1, n2, n2 - n1])
    with open(out_dir / "kb_contrastive_coverage.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["type_a", "type_b", "family", "distinguishing_attributes", "granularities", "uses_education", "shared_attributes"])
        for c in built["contrasts"]:
            if c["contrast_origin"] == "derived":
                d = c["distinguishing_attributes"]
                w.writerow([*c["instrument_type_ids"], c["family"], "|".join(x["attribute"] for x in d), "|".join(sorted({x["visual_granularity"] for x in d})),
                            any(x["uses_education"] for x in d), "|".join(x["attribute"] for x in c["shared_attributes"])])
    with open(out_dir / "kb_conflict_review_queue.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["item_type", "item_id", "detail", "priority", "review_status"])
        for q in sorted(review_queue, key=lambda q: (q["priority"] != "high", q["item_type"])):
            w.writerow([q["item_type"], q["item_id"], q["detail"], q["priority"], q["review_status"]])
