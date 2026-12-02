"""KB v3 review queue: one task per equivalent item, prioritised, rendered with the KB v2 review page.

Equivalent items share one task (and one item id, stable across releases):
  claim            (type, attribute, value, polarity, scope)  - however many facts / sources state it
  alias            (entity label, alias)
  type_mapping     (source, label)
  product_group    (manufacturer, group title)                 - not one task per SKU
  image            original image hash
Decisions go through kb_v2.reviews.apply (append-only log with history); nothing becomes human_verified otherwise.

Priority: new type mappings and synonyms > macro / meso discriminative claims (attributes that separate a same-family
pair) > relative morphology > direct contrasts > conflicts between old and new knowledge > product / image associations
> new reference images > other claims. Each task shows the KB v1 values of the same type and attribute, the new value,
sources, quotes, PDF page (physical / printed) or web section, scope and (when the licence allows local display) image.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..common.core import read_jsonl
from ..kb_v2 import reviews

GRANS = ("macro", "meso", "fine", "micro")


def items(rel: Path, gallery: set, names: dict) -> list[dict]:
    recs = {r["record_id"]: r for r in read_jsonl(rel / "knowledge_records.jsonl")}
    by_ta = {(r["instrument_type_id"], r["attribute"]): r for r in recs.values()}
    facts = {f["fact_id"]: f for f in read_jsonl(rel / "educational_facts.jsonl")}
    claims = read_jsonl(rel / "claims.jsonl")
    con = read_jsonl(rel / "contrastive_cards.jsonl")
    sep = defaultdict(set)
    for c in con:
        if c["contrast_origin"] == "derived":
            for x in c.get("distinguishing_attributes") or []:
                for t in c["instrument_type_ids"]:
                    sep[t].add(x["attribute"])
    done = reviews._latest()
    out = []

    def add(item_id, item_type, score, detail, ctx, image=None):
        out.append({"item_id": item_id, "item_type": item_type, "priority_score": score, "detail": detail, "context": ctx, "image_path": image,
                    "latest_decision": done.get(item_id, {}).get("decision")})

    seen = set()
    for e in read_jsonl(rel / "entities.jsonl"):
        k = (e["source_id"], e["label"].lower())
        if e.get("status") in ("mapped_by_taxonomy_rule", "ambiguous", "unmapped") and k not in seen:
            seen.add(k)
            add(f"map:{e['source_id']}:{e['label'].lower()}", "type_mapping", 100 if e["status"] != "unmapped" else 70,
                f"{e['label']} -> {e.get('type_ids')} ({e['status']})", {"source": e["source_id"], "context": " > ".join(e.get("heading_context") or [])})
    seen = set()
    for a in read_jsonl(rel / "aliases.jsonl") if (rel / "aliases.jsonl").exists() else []:
        k = (a["label"].lower(), a["alias"].lower())
        if k not in seen:
            seen.add(k)
            add(f"alias:{a['label'].lower()}|{a['alias'].lower()}", "alias", 95, f"{a['label']} — {a['relation']} — {a['alias']}",
                {"source": a["source_id"], "quote": a.get("supporting_evidence"), "locator": a.get("source_locator")})
    for c in claims:
        t = c["instrument_type_id"]
        if c["origin"] == "kb_v1" or t not in gallery or c["visual_granularity"] not in GRANS:
            continue
        fs = [facts[i] for i in c["supporting_fact_ids"] if i in facts]
        score = 40 + (40 if c["attribute"] in sep.get(t, set()) else 0) + (20 if c["visual_granularity"] in ("macro", "meso") else 0) \
            + (15 if any(f.get("relative") for f in fs) else 0) + (10 if c["evidence_tier"] == "pending" else 0) \
            + (10 if c.get("uncorroborated_only") else 0)
        old = by_ta.get((t, c["attribute"]))
        v1 = sorted({y["value"] for y in (old or {}).get("values", []) if y["origin"] == "kb_v1"})
        f0 = fs[0] if fs else {}
        add(c["claim_id"], "claim", score,
            f"{names.get(t, t)} · {c['attribute']} = {c['value']} ({c['polarity']}, {c['scope']}, {c['visual_granularity']}, {c['evidence_tier']})",
            {"KB v1 values": ", ".join(v1) or "—", "sources": ", ".join(c["source_ids"]), "methods": ", ".join(c["methods"]),
             "quote": f0.get("supporting_evidence"), "locator": f0.get("source_locator"),
             "corroboration": "uncorroborated veterinary / commercial only" if c.get("uncorroborated_only") else None})
    for c in con:
        if c["contrast_origin"] == "direct":
            add(c["contrast_id"], "direct_contrast", 75 + (15 if c.get("subject_type_ids") and c.get("compared_type_ids") else 0),
                f"{c.get('subject_label')} vs {c.get('compared_type_ids') or c.get('compared_labels')}: {c.get('cue')}",
                {"quote": c.get("supporting_evidence"), "locator": c.get("source_locator"), "source": c.get("source_id")})
    for r in read_jsonl(rel / "conflicts.jsonl"):
        add(r["record_id"], "conflict", 90, f"{names.get(r['instrument_type_id'], r['instrument_type_id'])} · {r['attribute']}: {r['conflict']['pairs']}",
            {"values": "; ".join(f"{y['value']} [{y['scope']}; {', '.join(y['source_ids'])}]" for y in r["values"])})
    groups = defaultdict(list)
    for p in read_jsonl(rel / "products.jsonl") if (rel / "products.jsonl").exists() else []:
        groups[(p.get("manufacturer") or p["source_id"], p.get("description") or p.get("product_name"))].append(p)   # LLM products: name, maybe no SKU
    for (m, d), ps in groups.items():
        add(f"pgroup:{m}|{d}", "product_group", 60 if not ps[0].get("instrument_type_ids") else 45,
            f"{m} · {d} -> {ps[0].get('instrument_type_ids')} ({len(ps)} SKUs)", {"SKUs": ", ".join(p.get("sku") or "(no SKU)" for p in ps[:12]), "locator": ps[0].get("locator") or ps[0].get("source_locator")})
    seen = set()
    for i in read_jsonl(rel / "image_manifest.jsonl") if (rel / "image_manifest.jsonl").exists() else []:
        if i.get("origin") not in ("local_document", "web_metadata_only", "commons_open_licence") or i.get("duplicate_of"):
            continue
        k = i.get("original_image_hash") or i["image_id"]
        if k in seen:
            continue
        seen.add(k)
        score = 30 + (20 if i.get("identity") == "single_type" else 0) + (10 if i.get("product_ids") else 0)
        add(i["image_id"], "product_image" if i.get("product_ids") else "image", score,
            f"{i['source_id']} {i.get('image_type')} -> {i.get('instrument_type_candidates')} ({i.get('association_basis')})",
            {"caption": i.get("caption"), "SKUs": ", ".join(i.get("associated_skus") or []) or None, "licence": i.get("license"),
             "locator": i.get("source_locator"), "url": i.get("image_url")}, image=i.get("local_path") if i.get("stored") else None)
    return sorted(out, key=lambda x: (x["latest_decision"] is not None, -x["priority_score"], x["item_type"], x["item_id"]))


def render(rel: Path, name: str, gallery: set, names: dict, out: Path, max_items: int = 1500) -> int:
    its = items(rel, gallery, names)
    intro = ("<p>KB v3：每个等价知识只有一个审核任务（同一取值不论多少来源支持）；显示 KB v1 原有取值、新增取值、来源、原文、PDF 页码或网页章节、"
             "适用范围与证据层级。未经审核的内容一律保持 pending；本页不会自动产生 human_verified。图片仅在许可允许本地显示时展示。</p>")
    return reviews.render_items(its, name, out, max_items, intro=intro)
