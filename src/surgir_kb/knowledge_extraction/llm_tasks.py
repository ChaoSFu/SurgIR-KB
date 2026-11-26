"""Frozen-LLM/VLM tasks (stage `llm`). Default is DRY-RUN: requests are built, cached and costed,
but nothing is sent. `--execute` sends at most `max_requests_per_run` requests within budget.

Tasks
  attributes  official product text -> attribute candidates with verbatim evidence quotes
              (post-check: quote must be a substring of the input; attribute name in vocabulary)
  parts       official global image -> part bounding boxes (VLM localisation candidates)
              (post-check: bbox geometry; crops saved with parent image id + pixel bbox;
               review_status pending_review - never promoted to verified facts automatically)
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field

from ..common.core import PROJECT_ROOT, Config, read_jsonl, short_hash, utc_now, write_jsonl
from .llm_client import BudgetExceeded, LLMClient, load_prompt
from .parts import obs_requirements, part_name_for

log = logging.getLogger("surgir_kb.llm_tasks")

ATTR_VOCAB = ["instrument_family", "instrument_type", "clinical_function", "overall_shape", "overall_length", "handle_structure",
              "jaw_structure", "tip_geometry", "blade_geometry", "serration_pattern", "serration_extent", "tooth_pattern",
              "curvature", "locking_mechanism", "material", "working_end_dimensions", "jaw_to_shank_length_ratio", "other"]


class ExtractedAttribute(BaseModel):
    attribute: str
    value: str
    unit: Optional[str]
    evidence_quote: str
    scope: Literal["sku", "type"]


class AttributeExtraction(BaseModel):
    attributes: list[ExtractedAttribute]


class LocalizedPart(BaseModel):
    part_name: str
    visible: bool
    bbox_xyxy_norm: Optional[list[float]] = Field(default=None)
    confidence: float
    note: Optional[str]


class PartLocalization(BaseModel):
    parts: list[LocalizedPart]


class ImageRoleJudgement(BaseModel):
    role: Literal["global_photo", "global_illustration", "part_photo", "part_illustration", "technical_drawing",
                  "dimension_diagram", "packaging", "unrelated", "unknown"]
    visible_parts: list[str]
    confidence: float


def product_text(p: dict) -> str:
    lines = [f"Title: {p['product_name']}"]
    for s in p["specs"]:
        if s["label"] in ("sku", "name"):
            continue
        lines.append(f"{s['label']}: {s['value']}")
    if p.get("description"):
        lines.append(f"Description: {p['description']}")
    return "\n".join(lines)


def task_attributes(cfg: Config, client: LLMClient, limit: int) -> dict:
    tmpl, phash = load_prompt("attribute_extraction", "v1")
    prods = []
    for s in ("aesculap", "sklar", "kls_martin"):
        prods += read_jsonl(cfg.path("processed") / "products" / f"{s}.jsonl")
    prods = [p for p in prods if p.get("description") or len(p["specs"]) > 4][:limit]
    out, stats = [], defaultdict(int)
    for p in prods:
        text = product_text(p)
        user = tmpl.replace("{attribute_vocabulary}", ", ".join(ATTR_VOCAB)).replace("{product_text}", text)
        try:
            r = client.run("attributes", "attribute_extraction", f"v1#{phash}", "You extract structured facts from official product text.",
                           user, AttributeExtraction)
        except BudgetExceeded as e:
            stats["stopped_budget"] += 1
            log.warning("%s", e)
            break
        stats["dry_run" if r.dry_run else ("cached" if r.from_cache else "sent")] += 1
        if r.error:
            stats["errors"] += 1
        if not r.parsed:
            continue
        for a in r.parsed.attributes:
            ok_quote = a.evidence_quote.strip() and a.evidence_quote.strip().lower() in text.lower()
            ok_vocab = a.attribute in ATTR_VOCAB
            out.append({"candidate_id": f"llmattr:{p['product_id']}:{short_hash(a.attribute, a.value, a.evidence_quote, n=10)}",
                        "product_id": p["product_id"], **a.model_dump(), "quote_verified": bool(ok_quote), "vocab_ok": ok_vocab,
                        "evidence_status": "explicitly_documented" if ok_quote and ok_vocab else "unknown",
                        "extraction_method": f"llm:{r.model}@attribute_extraction_v1#{phash}", "request_hash": r.request_hash,
                        "source_ref_id": p["source_refs"][0]["source_ref_id"], "review_status": "auto_extracted_unreviewed",
                        "created_at": utc_now()})
            stats["candidates" if ok_quote and ok_vocab else "rejected_unverifiable"] += 1
    if out:
        write_jsonl(cfg.path("processed") / "llm" / "attribute_candidates.jsonl", out, sort_key="candidate_id")
    stats["estimated_or_spent_usd"] = round(client.spent, 4)
    return dict(stats)


def task_parts(cfg: Config, client: LLMClient, limit: int) -> dict:
    tmpl, phash = load_prompt("part_localization", "v1")
    norm = {n["product_id"]: n for n in read_jsonl(cfg.path("processed") / "normalized_products.jsonl")}
    images = [i for i in read_jsonl(cfg.path("manifests") / "images.jsonl")
              if i["image_role"] in ("global_photo", "global_illustration") and i.get("quality_status") == "ok"]
    have_parts = {p["product_id"] for p in read_jsonl(cfg.path("processed") / "parts.jsonl")}
    todo = [i for i in images if any(pid in norm and pid not in have_parts for pid in i["product_ids"])][:limit]
    out, stats = [], defaultdict(int)
    for im in todo:
        pid = next(p for p in im["product_ids"] if p in norm)
        n = norm[pid]
        fam = n["family"]
        parts = sorted({part_name_for(fam, g) for g in ("working_end", "tips", "handles", "ratchet")})
        user = (tmpl.replace("{product_name}", n["original_name"]).replace("{instrument_type}", str(n["canonical_type_id"]))
                .replace("{part_list}", ", ".join(parts)))
        path = PROJECT_ROOT / im["local_path"]
        try:
            r = client.run("parts", "part_localization", f"v1#{phash}", "You localise instrument parts in images precisely.",
                           user, PartLocalization, images=[path], image_sizes=[(im["width"], im["height"])])
        except BudgetExceeded as e:
            stats["stopped_budget"] += 1
            log.warning("%s", e)
            break
        stats["dry_run" if r.dry_run else ("cached" if r.from_cache else "sent")] += 1
        if not r.parsed:
            continue
        W, H = im["width"], im["height"]
        for lp in r.parsed.parts:
            if not lp.visible or not lp.bbox_xyxy_norm or len(lp.bbox_xyxy_norm) != 4:
                continue
            x0, y0, x1, y1 = lp.bbox_xyxy_norm
            valid = 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and (x1 - x0) * (y1 - y0) > 0.001
            bbox = [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)]
            crop_rel = None
            if valid:
                crop_dir = cfg.path("parts")
                crop_dir.mkdir(parents=True, exist_ok=True)
                crop = crop_dir / f"{im['image_id'].replace(':', '_')}__{lp.part_name}.png"
                with Image.open(path) as src:
                    src.crop(tuple(int(round(v)) for v in bbox)).save(crop)   # pure crop: no resampling / synthesis
                crop_rel = str(crop.relative_to(PROJECT_ROOT))
            card = {"part_id": f"part:{pid}:{lp.part_name}:{short_hash(im['image_id'], 'vlm', n=8)}", "product_id": pid,
                    "part_name": lp.part_name, "parent_image_id": im["image_id"], "bbox_xyxy": bbox if valid else None,
                    "crop_path": crop_rel, "reference_image_ids": [im["image_id"]], "attributes": [],
                    "observation_requirements": obs_requirements("curvature") if lp.part_name in ("jaws", "blades", "tips") else [],
                    "visibility": "visible", "quality_status": "ok" if valid else "invalid_bbox",
                    "localization_method": f"vlm:{r.model}@part_localization_v1#{phash}", "localization_confidence": lp.confidence,
                    "source_fact_ids": [], "source_ref_ids": [x for x in [im.get("source_ref_id")] if x], "review_status": "pending_review"}
            out.append({"request_hash": r.request_hash, "schema_valid": valid, "part_card": card, "created_at": utc_now()})
            stats["part_candidates" if valid else "invalid_bbox"] += 1
    if out:
        write_jsonl(cfg.path("processed") / "llm" / "part_localizations.jsonl", out)
    stats["estimated_or_spent_usd"] = round(client.spent, 4)
    return dict(stats)


def task_roles(cfg: Config, client: LLMClient, limit: int) -> dict:
    """VLM image-role judgement for images that still carry only a heuristic role (Aesculap first,
    where the heuristic is weakest). Results are stored as candidates; they replace nothing until reviewed."""
    tmpl, phash = load_prompt("image_role", "v1")
    norm = {n["product_id"]: n for n in read_jsonl(cfg.path("processed") / "normalized_products.jsonl")}
    imgs = [i for i in read_jsonl(cfg.path("manifests") / "images.jsonl")
            if i.get("role_review_status") == "auto_heuristic_unreviewed" and i["source_type"].startswith("official_web")]
    imgs.sort(key=lambda i: (0 if "aesculap" in (i.get("product_id") or "") else 1, i["image_id"]))
    out, stats = [], defaultdict(int)
    for im in imgs[:limit]:
        pid = im["product_id"]
        name = norm.get(pid, {}).get("original_name", pid)
        try:
            r = client.run("roles", "image_role", f"v1#{phash}", "You classify product reference images precisely.",
                           tmpl.replace("{product_name}", name), ImageRoleJudgement,
                           images=[PROJECT_ROOT / im["local_path"]], image_sizes=[(im["width"], im["height"])])
        except BudgetExceeded as e:
            stats["stopped_budget"] += 1
            log.warning("%s", e)
            break
        stats["dry_run" if r.dry_run else ("cached" if r.from_cache else "sent")] += 1
        if r.parsed:
            out.append({"image_id": im["image_id"], "vlm_role": r.parsed.role, "visible_parts": r.parsed.visible_parts,
                        "confidence": r.parsed.confidence, "heuristic_role": im["heuristic_role"],
                        "method": f"vlm:{r.model}@image_role_v1#{phash}", "review_status": "pending_review", "created_at": utc_now()})
    if out:
        write_jsonl(cfg.path("processed") / "llm" / "image_role_candidates.jsonl", out, sort_key="image_id")
    stats["estimated_or_spent_usd"] = round(client.spent, 4)
    return dict(stats)


def run_llm_task(cfg: Config, task: str, execute: bool = False, limit: int = 5) -> dict:
    client = LLMClient(cfg, execute=execute)
    fn = {"attributes": task_attributes, "parts": task_parts, "roles": task_roles}[task]
    res = fn(cfg, client, limit)
    res["mode"] = "execute" if execute else "dry_run (nothing sent; payloads + cost estimates in data/processed/llm/cache)"
    res["model"] = client.cfg["model"]
    return res
