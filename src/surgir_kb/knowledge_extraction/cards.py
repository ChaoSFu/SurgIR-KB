"""Structured knowledge cards (stage `cards`): Product, Instrument Type, Part Visual, Discriminative.

All cards are validated with the Pydantic models in schemas/models.py; invalid cards are written to
data/knowledge_cards/_rejected.jsonl with the validation error (never silently dropped).
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict

from pydantic import ValidationError

from ..common.core import Config, read_jsonl, short_hash, write_jsonl
from ..normalization.names import taxonomy, type_info
from ..schemas.models import CARD_MODELS
from .parts import obs_requirements

log = logging.getLogger("surgir_kb.cards")
VISUAL = None


def _visual_attrs() -> set:
    global VISUAL
    if VISUAL is None:
        from ..normalization.pipeline import attribute_map
        VISUAL = set(attribute_map()["visual_attributes"]) | {"serration_extent", "jaw_to_shank_length_ratio",
                                                              "jaw_width_qualitative", "tying_platform", "teeth_size"}
    return VISUAL


def _clean_fact(f: dict) -> dict:
    return {k: v for k, v in f.items() if not k.startswith("_")}


def build_product_cards(cfg: Config, norm, facts_by_pid, images_by_pid, parts_by_pid, rights, raw_variants=None) -> list[dict]:
    from ..common.core import product_id as product_id_of
    known_pids = {n["product_id"] for n in norm}
    cards = []
    for n in norm:
        pid = n["product_id"]
        facts = facts_by_pid.get(pid, [])
        g_imgs, o_imgs = [], []
        for im in images_by_pid.get(pid, []):
            if im.get("quality_status") not in ("ok", "low_resolution") or im["image_role"] in ("unrelated",):
                continue
            if im["image_role"] in ("global_photo", "global_illustration"):
                g_imgs.append(im["image_id"])
            else:
                o_imgs.append({"image_id": im["image_id"], "image_role": im["image_role"]})
        guidance = []
        for attr in sorted({f["attribute"] for f in facts if f["attribute"] in _visual_attrs()}):
            reqs = obs_requirements(attr)
            if reqs:
                guidance.append({"guidance_id": f"guide:{pid}:{attr}", "attribute": attr, "observation_requirements": reqs,
                                 "status": "derived_research_hypothesis"})
        variant_links = []
        for v in (raw_variants or {}).get(pid, []):
            if not v.get("sku"):
                continue
            tgt = product_id_of(n["manufacturer"], v["sku"])
            variant_links.append({"relation": v["relation"], "sku": v["sku"], "label": v.get("label"),
                                  "product_id": tgt if tgt in known_pids else None, "in_kb": tgt in known_pids,
                                  "source_ref_id": v["source_ref_id"]})
        cards.append({
            "product_id": pid, "manufacturer": n["manufacturer"], "sku": n["sku"], "original_name": n["original_name"],
            "normalized_name": n["normalized_name"], "canonical_type_id": n["canonical_type_id"], "type_mapping": n["type_mapping"],
            "variant_id": n["variant_id"], "specialties": n["specialties"], "family": n["family"],
            "source_refs": n["source_ref_ids"], "product_url": n["product_url"], "global_images": g_imgs, "other_images": o_imgs,
            "parts": [{"part_id": p["part_id"], "part_name": p["part_name"], "image_ids": p["reference_image_ids"]}
                      for p in parts_by_pid.get(pid, [])],
            "source_facts": [_clean_fact(f) for f in facts if f["evidence_status"] in ("explicitly_documented", "conflicting")],
            "visual_observations": [_clean_fact(f) for f in facts if f["evidence_status"] == "visually_observed"],
            "derived_guidance": guidance, "variant_links": variant_links,
            "review_status": "auto_extracted_unreviewed", "rights_status": rights,
        })
    return cards


def build_type_cards(norm, facts_by_pid, disc_cards) -> list[dict]:
    tax = taxonomy()
    by_type = defaultdict(list)
    for n in norm:
        if n["canonical_type_id"]:
            by_type[n["canonical_type_id"]].append(n)
    confusable = defaultdict(list)
    for c in disc_cards:
        if c["level"] != "type_vs_type":
            continue
        a, b = c["candidate_type_ids"]
        for x, y in ((a, b), (b, a)):
            confusable[x].append({"type_id": y, "discrimination_id": c["discrimination_id"],
                                  "n_discriminative_attributes": len(c["discriminative_attributes"]),
                                  "generation_reasons": c["generation_reasons"]})
    cards = []
    for tid, prods in sorted(by_type.items()):
        ti = type_info(tid) or {}
        pids = [p["product_id"] for p in prods]
        mfrs = sorted({p["manufacturer"] for p in prods})
        # attribute aggregation over SKU-level explicit facts
        vals = defaultdict(lambda: defaultdict(list))   # attr -> value -> fact_ids
        have = defaultdict(set)
        by_mfr = defaultdict(lambda: defaultdict(set))
        type_statements = []
        for p in prods:
            for f in facts_by_pid.get(p["product_id"], []):
                if f["evidence_status"] != "explicitly_documented" or isinstance(f["value"], list):
                    continue
                if f.get("scope") == "type":
                    type_statements.append(f)
                    continue
                if f["attribute"] not in _visual_attrs():
                    continue
                v = round(f["value"], 1) if isinstance(f["value"], float) else f["value"]
                vals[f["attribute"]][v].append(f["fact_id"])
                have[f["attribute"]].add(p["product_id"])
                by_mfr[f["attribute"]][p["manufacturer"]].add(p["product_id"])
        common, variable, mspec = [], [], []
        for attr, vmap in sorted(vals.items()):
            n_with = len(have[attr])
            sup = {"n_products": len(prods), "n_with_value": n_with, "manufacturers": sorted(by_mfr[attr])}
            if len(vmap) == 1 and n_with >= 2:
                v = next(iter(vmap))
                common.append({"attribute": attr, "value": v, "evidence_status": "explicitly_documented",
                               "fact_ids": sorted({x for xs in vmap.values() for x in xs})[:50], "support": sup,
                               "note": "identical in every KB product documenting it (observed consistency, not a universal claim)"})
            elif len(vmap) > 1:
                variable.append({"attribute": attr, "values": {str(k): len(v) for k, v in sorted(vmap.items(), key=lambda kv: str(kv[0]))},
                                 "support": sup})
            if len(mfrs) >= 2 and len(by_mfr[attr]) == 1:
                mspec.append({"attribute": attr, "manufacturer": next(iter(by_mfr[attr])), "n_products": n_with,
                              "values": sorted(map(str, vmap))})
        # manufacturer statements about the type, kept separately with their provenance
        stmt = defaultdict(lambda: {"fact_ids": [], "manufacturers": set(), "evidence": None})
        for f in type_statements:
            k = (f["attribute"], f["value"])
            stmt[k]["fact_ids"].append(f["fact_id"])
            stmt[k]["manufacturers"].add(f["product_id"].split(":")[0])
            stmt[k]["evidence"] = f["evidence_text"]
        for (attr, v), d in sorted(stmt.items(), key=lambda kv: str(kv[0])):
            common.append({"attribute": attr, "value": v, "evidence_status": "explicitly_documented", "fact_ids": d["fact_ids"],
                           "support": {"manufacturer_type_statement": True, "manufacturers": sorted(d["manufacturers"]),
                                       "n_statements": len(d["fact_ids"])},
                           "note": f"manufacturer statement about the type: '{d['evidence'][:160]}'"})
        variants = defaultdict(list)
        for p in prods:
            if p["variant_id"]:
                variants[p["variant_id"]].append(p)
        observed = sorted({p["original_name"] for p in prods})[:25]
        cards.append({
            "instrument_type_id": tid, "canonical_name": ti.get("name", tid), "aliases": ti.get("aliases", []),
            "observed_names": observed, "specialties": ti.get("specialties", []), "family": ti.get("family", ""),
            "family_name": tax["families"].get(ti.get("family", ""), {}).get("name", ""),
            "variants": [{"variant_id": v, "signature": ps[0]["variant_signature"], "product_ids": [x["product_id"] for x in ps],
                          "manufacturers": sorted({x["manufacturer"] for x in ps})} for v, ps in sorted(variants.items())],
            "product_ids": pids, "manufacturers": mfrs, "common_attributes": common, "variable_attributes": variable,
            "manufacturer_specific_attributes": mspec, "confusable_types": confusable.get(tid, []),
            "taxonomy_source": f"configs/taxonomy.yaml@{tax['version']}", "review_status": "auto_extracted_unreviewed",
        })
    return cards


def validate_cards(kind: str, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    model = CARD_MODELS[kind]
    ok, bad = [], []
    for r in rows:
        try:
            ok.append(model.model_validate(r).model_dump(mode="json"))
        except ValidationError as e:
            bad.append({"kind": kind, "id": r.get(next(iter(r))), "errors": e.errors(include_url=False)[:5]})
    return ok, bad


def run_cards(cfg: Config) -> dict:
    proc = cfg.path("processed")
    norm = read_jsonl(proc / "normalized_products.jsonl")
    facts_by_pid = defaultdict(list)
    for f in read_jsonl(proc / "facts.jsonl"):
        facts_by_pid[f["product_id"]].append(f)
    images = read_jsonl(cfg.path("manifests") / "images.jsonl")
    images_by_pid = defaultdict(list)
    for im in images:
        for pid in im.get("product_ids") or []:
            images_by_pid[pid].append(im)
    parts = read_jsonl(proc / "parts.jsonl")
    parts_by_pid = defaultdict(list)
    for p in parts:
        parts_by_pid[p["product_id"]].append(p)
    disc = read_jsonl(proc / "discriminative.jsonl")
    rights = cfg["rights"]["default_status"]
    raw_variants = {}
    for f in sorted((proc / "products").glob("*.jsonl")):
        for r in read_jsonl(f):
            raw_variants.setdefault(r["product_id"], []).extend(r.get("variants", []))
    out_dir = cfg.path("cards")
    all_bad, stats = [], {}
    built = {
        "product_cards": build_product_cards(cfg, norm, facts_by_pid, images_by_pid, parts_by_pid, rights, raw_variants),
        "instrument_type_cards": build_type_cards(norm, facts_by_pid, disc),
        "part_visual_cards": [{k: v for k, v in p.items() if k != "shared_image_product_count"} for p in parts],
        "discriminative_cards": disc,
    }
    keys = {"product_cards": "product_id", "instrument_type_cards": "instrument_type_id",
            "part_visual_cards": "part_id", "discriminative_cards": "discrimination_id"}
    for kind, rows in built.items():
        ok, bad = validate_cards(kind, rows)
        write_jsonl(out_dir / f"{kind}.jsonl", ok, sort_key=keys[kind])
        all_bad += bad
        stats[kind] = {"valid": len(ok), "rejected": len(bad)}
    write_jsonl(out_dir / "_rejected.jsonl", all_bad)
    return stats
