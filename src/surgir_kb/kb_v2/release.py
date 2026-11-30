"""KB v2 release files and manifest (data/kb_v2/release/, git-ignored: they hold source sentences and image links).

KB v2 = KB v1 (unchanged, referenced by its content hash) + the educational layer. The ADR-compatible export
(adr_evidence_index_v2.jsonl) has the shape of SurgIR_Bench's knowledge/adr_v1 index but is `activated: false`: nothing
reads it by default, and no experiment's KB version changes in this stage.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, read_jsonl, sha256_bytes, short_hash, utc_now, write_jsonl
from . import registry

SCHEMA_VERSION = "kb_v2.schema.1.0"
# text-KB attribute -> ADR registry attribute (only clean one-to-one mappings; values mapped where names differ)
ADR_MAP = {"working_end_curvature": ("curvature", {}), "jaw_surface": ("jaw_surface", {}), "locking_mechanism": ("locking_mechanism", {"non_locking": "none"}),
           "handle_type": ("handle_design", {}), "working_end_type": ("working_end_type", {"blade_prong": "blade / prong"}),
           "prong_count": ("prong_count", {}), "serration_pattern": ("serration_pattern", {}),
           "serration_coverage": ("serration_extent", {"full_jaw": "full_jaw", "half_of_jaw": "half_of_jaw"}), "tooth_pattern": ("teeth_pattern", {})}


def git_commit() -> dict:
    import subprocess
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10).stdout.strip())
        return {"commit_sha": sha or None, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit_sha": None, "dirty": None}


def _sha(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write(reg: dict, built: dict, derived: dict, tax: dict, out_dir: Path | None = None, version: str = "rules_v1",
          extraction: dict | None = None) -> dict:
    """out_dir None = the frozen rule release (data/kb_v2/release/); every other version has its own directory."""
    out = out_dir or registry.storage(reg, "release")
    out.mkdir(parents=True, exist_ok=True)
    names = {t["id"]: t["name"] for t in tax["types"]}
    acq = {}
    for r in read_jsonl(registry.storage(reg, "manifests") / "acquisition.jsonl"):
        acq[r["source_id"]] = r
    # source registry
    facts_by_src = Counter(f["source_id"] for f in derived["facts"])
    src_rows = []
    for sid, s in reg["sources"].items():
        a = acq.get(sid, {})
        lic = s.get("licence") or {}
        if not a and sid in getattr(registry, "PHASE2_IDS", ()):
            a = {"access_status": (s.get("audit") or {}).get("access")}
        blocked = registry.licence(s, "local_research") == "not_allowed"
        src_rows.append({"source_id": sid, "source_name": s["source_name"], "source_type": s["source_type"], "canonical_url": s["canonical_url"],
                         "document_title": s["document_title"], "publisher": s["publisher"], "author": s.get("author"),
                         "published_at": s.get("published_at"), "updated_at": s.get("updated_at"), "retrieved_at": a.get("fetched_at"),
                         "content_hash": a.get("sha256"), "local_artifact_path": None if blocked else a.get("raw_path"),
                         "access_status": a.get("access_status"), "licence_status": {k: lic.get(k, "unclear") for k in registry.LICENCE_KEYS},
                         "licence_basis": lic.get("basis"), "licence_evidence": lic.get("evidence", []),
                         "permitted_usage": [u for u in registry.LICENCE_KEYS if lic.get(u) == "allowed"] + (["local_research_under_task_rule"] if lic.get("local_research") == "unclear" else []),
                         "extraction_status": "blocked_by_terms" if blocked else ("extracted" if facts_by_src.get(sid) else "no_facts"),
                         "n_facts": facts_by_src.get(sid, 0)})
    write_jsonl(out / "source_registry.jsonl", src_rows)
    # recognition cards (types with educational knowledge)
    recs_by_type = defaultdict(list)
    for r in built["records"]:
        recs_by_type[r["instrument_type_id"]].append(r)
    aliases = defaultdict(list)
    for a in derived["aliases"]:
        aliases[a["entity_id"]].append(a)
    ents = {e["entity_id"]: e for e in derived["entities"]}
    cards = []
    for t, rs in sorted(recs_by_type.items()):
        edu = [r for r in rs if any(s != "KBv1" for s in r["sources"])]
        if not edu:
            continue
        src_aliases = [{"alias": a["alias"], "relation": a["relation"], "source_id": a["source_id"], "review_status": "pending"}
                       for e in ents.values() if t in e["type_ids"] for a in aliases.get(e["entity_id"], [])]
        cards.append({"card_id": f"recog:{t}", "card_type": "recognition", "instrument_type_id": t, "canonical_name": names.get(t, t),
                      "family": rs[0]["family"], "source_stated_aliases": src_aliases,
                      "visual_attributes": [{"attribute": r["attribute"], "granularity": r["visual_granularity"], "values": r["values"]}
                                            for r in edu if r["visual_granularity"] not in ("non_visual", "unknown")],
                      "non_visual_semantics": [{"attribute": r["attribute"], "values": r["values"]} for r in edu if r["visual_granularity"] == "non_visual"],
                      "kb_v1_records": sum(1 for r in rs if "KBv1" in r["sources"]), "sources": sorted({s for r in edu for s in r["sources"]}),
                      "review_status": "pending", "schema_version": SCHEMA_VERSION})
    write_jsonl(out / "recognition_cards.jsonl", cards)
    write_jsonl(out / "knowledge_records.jsonl", built["records"])
    write_jsonl(out / "educational_facts.jsonl", derived["facts"])
    write_jsonl(out / "entities.jsonl", derived["entities"])
    write_jsonl(out / "contrastive_cards.jsonl", built["contrasts"])
    write_jsonl(out / "observation_guidance.jsonl", built["guidance"])
    write_jsonl(out / "conflicts.jsonl", [r for r in built["records"] if r["conflict"]])
    imgs = [i for i in derived["images"] if i.get("kept")]
    write_jsonl(out / "image_manifest.jsonl", [{k: v for k, v in i.items() if k not in ("kept",)} for i in imgs])
    unmapped = sorted({(e["source_id"], e["label"]) for e in derived["entities"] if e["status"] == "unmapped"})
    write_jsonl(out / "taxonomy_extension_suggestions.jsonl",
                [{"source_id": s, "label": l, "suggestion": "not in the 94-type search space or not resolvable without review; not added",
                  "review_status": "pending"} for s, l in unmapped])
    # ADR-compatible export (not activated)
    adr = []
    for r in built["records"]:
        if r["attribute"] not in ADR_MAP or not r["usable_values"]:
            continue
        name, vmap = ADR_MAP[r["attribute"]]
        vals = sorted({vmap.get(v, v) for v in r["usable_values"]})
        srcs = r["sources"]
        mans = sorted({m for y in r["values"] for m in y.get("manufacturers", [])})
        independent = len(mans) + sum(1 for s in srcs if s != "KBv1")
        scope = "variant" if any(y["scope"] == "variant_specific" for y in r["values"]) else "type_common" if independent >= 2 else "type_typical"
        adr.append({"index_id": f"{'type:' + r['instrument_type_id']}|{name}", "instrument_type_id": f"type:{r['instrument_type_id']}", "attribute_name": name,
                    "attribute_values": vals, "attribute_scope": scope, "can_support": True,
                    "can_refute": scope in ("type_common", "variant") and independent >= 2 and not r["conflict"],
                    "independent_sources": independent, "sources": srcs,
                    "supporting_fact_ids": sorted({i for y in r["values"] for i in y["supporting_fact_ids"]})[:50],
                    "review_status": "pending", "activated": False, "origin": "kb_v2_export"})
    write_jsonl(out / "adr_evidence_index_v2.jsonl", adr)
    # review queue
    q = []
    for e in derived["entities"]:
        if e["status"] in ("mapped_by_taxonomy_rule", "ambiguous"):
            q.append({"item_type": "type_mapping", "item_id": e["entity_id"], "detail": f"{e['label']} -> {e['type_ids']} ({e['status']})", "priority": "high"})
    for a in derived["aliases"]:
        q.append({"item_type": "alias", "item_id": a["relation_id"], "detail": f"{a['label']} a.k.a {a['alias']}", "priority": "high"})
    for r in built["records"]:
        if r["conflict"]:
            q.append({"item_type": "conflict", "item_id": r["record_id"], "detail": f"{r['conflict']['pairs']}", "priority": "high"})
    for f in derived["facts"]:
        if f["entity_level"] == "type" and len(f["instrument_type_ids"]) == 1:
            pr = "high" if f["evidence_status"] == "pending_review" or f["attribute_scope"] == "product_specific" else "normal"
            q.append({"item_type": "type_attribute_fact", "item_id": f["fact_id"],
                      "detail": f"{f['instrument_type_ids'][0]} {f['attribute']}={f['value']} ({f['polarity']}, {f['attribute_scope']}, {f['evidence_status']})", "priority": pr})
    for c in built["contrasts"]:
        if c["contrast_origin"] == "direct":
            q.append({"item_type": "direct_contrast", "item_id": c["contrast_id"], "detail": f"{c['subject_label']} vs {c['compared_type_ids'] or c.get('compared_labels') or 'others'}", "priority": "high"})
        elif any(x["uses_education"] for x in c["distinguishing_attributes"]):
            q.append({"item_type": "derived_contrast", "item_id": c["contrast_id"],
                      "detail": f"{c['instrument_type_ids']} {[x['attribute'] for x in c['distinguishing_attributes']]}", "priority": "normal"})
    for g in built["guidance"]:
        if g["guidance_origin"] == "source_supported":
            q.append({"item_type": "observation_guidance", "item_id": g["guidance_id"], "detail": f"{g['entity_label']}: {g['regions']}", "priority": "normal"})
    for i in imgs:
        q.append({"item_type": "image_association", "item_id": i["image_id"], "detail": f"{i['source_id']} {i.get('association_basis')} -> {i.get('entity_ids')}",
                  "priority": "high" if i.get("association_basis") in ("caption", "table_cell_label") else "low"})
    for item in q:
        item.update(review_status="pending", reviewer=None)
    write_jsonl(out / "review_queue.jsonl", q)
    files = {p.name: _sha(p) for p in sorted(out.glob("*.jsonl"))}
    base = registry.kb_v1_hash()
    manifest = {"kb_version": f"kb_v2.0+{short_hash(json.dumps(files, sort_keys=True), n=12)}", "release_name": version,
                "base_kb_version": "SurgIR-KB v1 (Aesculap, Sklar, KLS Martin)",
                "base_kb_hash": base, "added_source_ids": [r["source_id"] for r in src_rows if r["extraction_status"] == "extracted"],
                "blocked_source_ids": [r["source_id"] for r in src_rows if r["extraction_status"] == "blocked_by_terms"],
                "extraction_model": (extraction or {}).get("model"),
                "extraction_method": (extraction or {}).get("method", "deterministic rules (configs/kb_v2/lexicon.yaml); no LLM: licences do not allow third-party transmission"),
                "extraction_prompt_version": (extraction or {}).get("prompt_version"), "extraction_runs": (extraction or {}).get("runs"),
                "schema_version": SCHEMA_VERSION,
                "build_config": {"registry_sha256": _sha(registry.REGISTRY_PATH), "lexicon_sha256": _sha(PROJECT_ROOT / "configs/kb_v2/lexicon.yaml"),
                                 "taxonomy_sha256": _sha(PROJECT_ROOT / "configs/taxonomy.yaml"), "observability_sha256": _sha(PROJECT_ROOT / "configs/observability.yaml"),
                                 "text_kb_vocabulary_sha256": _sha(PROJECT_ROOT / "configs/text_kb/attributes.yaml")},
                "artifact_hashes": files, "git_commit": git_commit(), "build_timestamp": utc_now(),
                "default_for_experiments": False, "human_verified_records": 0,
                "counts": {"records": len(built["records"]), "recognition_cards": len(cards), "contrasts": dict(Counter(c["contrast_origin"] for c in built["contrasts"])),
                           "guidance": dict(Counter(g["guidance_origin"] for g in built["guidance"])), "images": len(imgs), "review_queue": len(q),
                           "conflicts": sum(1 for r in built["records"] if r["conflict"]), "adr_export_records": len(adr)}}
    (out / "kb_v2_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
