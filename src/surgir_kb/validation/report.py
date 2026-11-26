"""Quality / progress report (stage `report`) -> reports/quality_report.{json,md}."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from ..common.core import Config, read_json, read_jsonl, utc_now, write_json
from ..common.fetcher import FetchManifest

FIELDS = ["product_name", "sku", "category", "description", "overall_length", "curvature", "any_visual_attribute",
          "global_image", "part_image", "canonical_type", "variant"]


def run_report(cfg: Config) -> dict:
    cd, proc, man = cfg.path("cards"), cfg.path("processed"), cfg.path("manifests")
    prods = read_jsonl(cd / "product_cards.jsonl")
    raw = {}
    for f in sorted((proc / "products").glob("*.jsonl")):
        for r in read_jsonl(f):
            raw.setdefault(r["product_id"], r)
    images = read_jsonl(man / "images.jsonl")
    img = {i["image_id"]: i for i in images}
    types = read_jsonl(cd / "instrument_type_cards.jsonl")
    parts = read_jsonl(cd / "part_visual_cards.jsonl")
    disc = read_jsonl(cd / "discriminative_cards.jsonl")
    facts = read_jsonl(proc / "facts.jsonl")
    norm = {n["product_id"]: n for n in read_jsonl(proc / "normalized_products.jsonl")}
    # ------------------------------------------------------------------ scale & completeness
    by_src = defaultdict(list)
    for p in prods:
        src = "+".join(norm.get(p["product_id"], {}).get("evidence_sources", ["web"]))
        by_src[(p["manufacturer"], src)].append(p)
    completeness = {}
    for (mfr, src), ps in sorted(by_src.items()):
        c = Counter()
        for p in ps:
            r = raw.get(p["product_id"], {})
            attrs = {f["attribute"] for f in p["source_facts"]}
            c["product_name"] += bool(p["original_name"])
            c["sku"] += bool(p["sku"])
            c["category"] += bool(r.get("category_path"))
            c["description"] += bool(r.get("description"))
            c["overall_length"] += "overall_length" in attrs
            c["curvature"] += "curvature" in attrs
            c["any_visual_attribute"] += bool(attrs & {"curvature", "jaw_surface", "teeth_pattern", "tip_profile", "locking_mechanism",
                                                       "jaw_or_blade_width", "prong_count", "serration_pattern"})
            c["global_image"] += bool(p["global_images"])
            c["part_image"] += bool(p["parts"])
            c["canonical_type"] += bool(p["canonical_type_id"])
            c["variant"] += bool(p["variant_id"])
        completeness[f"{mfr} [{src}]"] = {"n_products": len(ps), **{k: round(c[k] / len(ps), 3) for k in FIELDS}}
    # ------------------------------------------------------------------ images
    img_stats = {
        "n_images": len(images),
        "by_source_type": dict(Counter(i["source_type"] for i in images)),
        "by_role": dict(Counter(i["image_role"] for i in images)),
        "by_quality": dict(Counter(i["quality_status"] for i in images)),
        "by_role_review": dict(Counter(i.get("role_review_status") for i in images)),
        "shared_by_multiple_skus": sum(1 for i in images if len(i.get("product_ids") or []) > 1),
        "with_near_duplicates": sum(1 for i in images if i.get("near_duplicate_of")),
        "median_width": sorted(i["width"] for i in images if i.get("width"))[len(images) // 2] if images else None,
    }
    from ..image_processing.pipeline import all_links
    links = all_links(cfg)
    img_stats["download_status"] = dict(Counter(l["download_status"] for l in links))
    # ------------------------------------------------------------------ knowledge
    know = {
        "facts": len(facts), "facts_by_evidence_status": dict(Counter(f["evidence_status"] for f in facts)),
        "facts_by_scope": dict(Counter(f.get("scope", "sku") for f in facts)),
        "top_attributes": dict(Counter(f["attribute"] for f in facts).most_common(25)),
        "canonical_types_with_products": len(types),
        "types_multi_manufacturer": sum(1 for t in types if len(t["manufacturers"]) > 1),
        "type_mapping_confidence": dict(Counter((p["type_mapping"] or {}).get("confidence") for p in prods)),
        "part_visual_cards": len(parts), "part_cards_by_method": dict(Counter(p["localization_method"].split(":")[0] + ":" +
                                                                               p["localization_method"].split(":")[1].split("(")[0]
                                                                               for p in parts)),
        "discriminative_cards": len(disc), "discriminative_cards_by_level": dict(Counter(c["level"] for c in disc)),
        "discriminative_cards_with_documented_difference": sum(1 for c in disc if c["discriminative_attributes"]),
        "discriminative_attributes_by_name": dict(Counter(d["attribute"] for c in disc for d in c["discriminative_attributes"]).most_common(20)),
    }
    fm = FetchManifest(man / "fetch_log.sqlite")
    fetch = {"stats": fm.stats(),
             "requests_by_source_kind": {f"{s}/{k}": n for s, k, n in fm.db.execute(
                 "select source, kind, count(*) from fetch_log group by source, kind").fetchall()},
             "non_2xx": fm.db.execute("select count(*) from fetch_log where status not between 200 and 299").fetchone()[0],
             "blocked": [dict(r) if isinstance(r, dict) else r for r in fm.list_table("blocked")][:20],
             "deferred_pending": len(fm.list_table("deferred"))}
    validation = (read_json(cfg.path("reports") / "validation_report.json") or {}).get("summary")
    audit = read_json(cfg.path("reports") / "audit" / "summary.json")
    llm_cache = list((proc / "llm" / "cache").glob("*.json")) if (proc / "llm" / "cache").exists() else []
    llm = {"cached_requests": len(llm_cache),
           "sent_requests": sum(1 for f in llm_cache if json.loads(f.read_text()).get("status") == "completed"),
           "ledger_rows": len(read_jsonl(proc / "llm" / "usage_ledger.jsonl"))}
    vmeta = read_json(proc / "vision" / "meta.json")
    vision = None
    if vmeta:
        vc = read_jsonl(proc / "vision" / "visual_confusables.jsonl")
        vision = {"encoder": f"{vmeta['model_id']}@{str(vmeta.get('revision'))[:8]}", "feature": vmeta["feature"],
                  "image_size": vmeta["image_size"], "sets": vmeta["sets"], "visual_confusable_pairs": len(vc),
                  "pairs_by_modality": dict(Counter(r["modality"] for r in vc)),
                  "discriminative_cards_with_visual_reason": sum(1 for c in disc if any(g.startswith("visual_similarity") for g in c["generation_reasons"]))}
    rep = {"generated_at": utc_now(), "vision": vision, "scale": {"products": len(prods), "manufacturers": dict(Counter(p["manufacturer"] for p in prods))},
           "field_completeness": completeness, "images": img_stats, "knowledge": know, "fetch": fetch, "validation": validation,
           "audit": audit, "llm": llm}
    write_json(cfg.path("reports") / "quality_report.json", rep)
    (cfg.path("reports") / "quality_report.md").write_text(_md(rep), encoding="utf-8")
    return {"products": len(prods), "types": len(types), "images": len(images), "report": "reports/quality_report.md"}


def _table(d: dict, cols: list[str]) -> str:
    s = "| group | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    for k, v in d.items():
        s += f"| {k} | " + " | ".join(str(v.get(c, "")) for c in cols) + " |\n"
    return s


def _md(r: dict) -> str:
    k, im = r["knowledge"], r["images"]
    out = [f"# SurgIR-KB quality report\n\nGenerated {r['generated_at']} by `surgir-kb report` (all numbers computed from the data on disk).\n",
           f"## Scale\n\nProducts: **{r['scale']['products']}** - {r['scale']['manufacturers']}\n",
           "## Field completeness (fraction of products)\n", _table(r["field_completeness"], ["n_products"] + FIELDS),
           "\n## Images\n", "```json\n" + json.dumps(im, indent=1) + "\n```\n",
           "## Knowledge\n", "```json\n" + json.dumps(k, indent=1) + "\n```\n",
           "## Acquisition log\n", "```json\n" + json.dumps(r["fetch"], indent=1, default=str)[:4000] + "\n```\n",
           "## Validation\n", "```json\n" + json.dumps(r["validation"], indent=1) + "\n```\n",
           "## Coverage audit (exact metrics; approximate matches not counted)\n", "```json\n" + json.dumps(r["audit"], indent=1) + "\n```\n",
           "## Frozen visual encoder / FAISS\n", "```json\n" + json.dumps(r.get("vision"), indent=1) + "\n```\n",
           "## LLM / VLM\n", "```json\n" + json.dumps(r["llm"], indent=1) + "\n```\n"]
    return "\n".join(out)
