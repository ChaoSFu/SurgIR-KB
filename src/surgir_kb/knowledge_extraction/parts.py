"""Part-level visual knowledge (stage `parts`).

Sources of part images, in order of preference (task 9.2):
  1. Official detail images  - KLS Martin web '_n_' working-end drawings, KLS PDF 1:1 drawings,
     any manifest image whose role is part_photo / part_illustration (heuristic or reviewed).
     bbox = None (the whole official image shows the part).
  2. Frozen VLM / grounding-model localisation on global images -> `surgir-kb llm --task parts`
     (requires an API key; results are stored as candidates with review_status pending_review and
     are never promoted to facts automatically).

Output: data/processed/parts.jsonl (PartVisualCard-compatible dicts)
"""
from __future__ import annotations

import logging
from collections import defaultdict
from functools import lru_cache

from ..common.core import Config, config_file, load_yaml, read_jsonl, short_hash, write_jsonl

log = logging.getLogger("surgir_kb.parts")


@lru_cache(maxsize=1)
def observability() -> dict:
    return load_yaml(config_file("observability.yaml"))


def part_name_for(family: str | None, generic: str) -> str:
    obs = observability()
    names = obs["part_names"].get(family or "", obs["part_names"]["_default"])
    return names.get(generic) or obs["part_names"]["_default"].get(generic) or generic


def attribute_part(attribute: str, family: str | None) -> str | None:
    g = observability()["attribute_part"].get(attribute)
    if g is None:
        return None
    if g in ("whole_instrument", "jaws_and_shanks"):
        return g
    return part_name_for(family, g)


def obs_requirements(attribute: str) -> list[dict]:
    out = []
    for r in observability()["rules"].get(attribute, []):
        out.append({"requirement": r["requirement"], "rationale": r["rationale"], "status": "derived_research_hypothesis",
                    "rule_id": r["id"]})
    return out


def detail_part_slot(family: str | None) -> str:
    """Which part an official working-end detail view shows."""
    return part_name_for(family, "working_end")


def run_parts(cfg: Config) -> dict:
    norm = {n["product_id"]: n for n in read_jsonl(cfg.path("processed") / "normalized_products.jsonl")}
    facts_by_pid = defaultdict(list)
    for f in read_jsonl(cfg.path("processed") / "facts.jsonl"):
        facts_by_pid[f["product_id"]].append(f)
    images = read_jsonl(cfg.path("manifests") / "images.jsonl")
    parts = []
    stats = defaultdict(int)
    for im in images:
        if im["image_role"] not in ("part_photo", "part_illustration"):
            continue
        if im.get("quality_status") not in ("ok", "low_resolution"):
            continue
        for pid in im.get("product_ids") or [im["product_id"]]:
            n = norm.get(pid)
            if not n:
                continue
            fam = n["family"]
            pname = detail_part_slot(fam)
            attrs, fids = [], []
            for f in facts_by_pid[pid]:
                if f["evidence_status"] != "explicitly_documented" or f.get("scope", "sku") != "sku":
                    continue
                # an official working-end detail view shows the attributes located at the working end
                if observability()["attribute_part"].get(f["attribute"]) not in ("working_end", "tips", "jaws"):
                    continue
                attrs.append({"attribute": f["attribute"], "value": f["value"], "unit": f.get("unit"),
                              "evidence_status": "explicitly_documented", "fact_ids": [f["fact_id"]],
                              "note": "documented for the SKU; location on this part is a derived mapping (configs/observability.yaml)"})
                fids.append(f["fact_id"])
            reqs, seen = [], set()
            for a in attrs:
                for r in obs_requirements(a["attribute"]):
                    if r["rule_id"] not in seen:
                        seen.add(r["rule_id"])
                        reqs.append(r)
            method = "official_detail_image"
            if im["source_type"].startswith("official_pdf"):
                method += f":pdf_1to1_drawing(page {im.get('source_page')})"
            elif "kls_suffix_n" in (im.get("role_method") or ""):
                method += ":kls_web_working_end_drawing"
            elif im.get("role_review_status") == "assistant_spot_checked":
                method += ":visually_reviewed_detail_image"
            else:
                method += f":{im.get('role_method')}"
            parts.append({
                "part_id": f"part:{pid}:{pname}:{short_hash(im['image_id'], n=8)}",
                "product_id": pid, "part_name": pname, "parent_image_id": im["image_id"], "bbox_xyxy": None,
                "crop_path": None, "reference_image_ids": [im["image_id"]], "attributes": attrs,
                "observation_requirements": reqs,
                "visibility": "visible" if im.get("role_review_status") == "assistant_spot_checked" else "unknown",
                "quality_status": im["quality_status"], "localization_method": method,
                "localization_confidence": im.get("role_confidence"), "source_fact_ids": fids,
                "source_ref_ids": [x for x in [im.get("source_ref_id")] if x],
                "review_status": "assistant_spot_checked" if im.get("role_review_status") == "assistant_spot_checked" else "pending_review",
                "shared_image_product_count": len(im.get("product_ids") or []),
            })
            stats[f"parts_{pname}"] += 1
    # VLM localisation candidates (if any were produced and validated)
    for c in read_jsonl(cfg.path("processed") / "llm" / "part_localizations.jsonl"):
        if c.get("schema_valid"):
            parts.append(c["part_card"])
            stats["parts_from_vlm_candidates"] += 1
    write_jsonl(cfg.path("processed") / "parts.jsonl", parts, sort_key="part_id")
    stats["parts_total"] = len(parts)
    stats["products_with_parts"] = len({p["product_id"] for p in parts})
    return dict(stats)
