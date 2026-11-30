"""KB v2 stages: acquire -> parse (+ images) -> extract -> build -> compare -> review. Each stage reads the previous
stage's files under data/kb_v2/ and can be re-run on its own (incremental: snapshots and image downloads are cached
by the fetch log; derived files are rewritten deterministically)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, write_jsonl
from . import acquire, extract, images, parse, registry


def latest_acquisitions(reg: dict) -> dict[str, dict]:
    p = registry.storage(reg, "manifests") / "acquisition.jsonl"
    out = {}
    for r in read_jsonl(p) if p.exists() else []:
        out[r["source_id"]] = r                      # last record per source wins (append-only log)
    return out


def usable_sources(reg: dict) -> list[str]:
    return [sid for sid, s in reg["sources"].items() if registry.licence(s, "local_research") != "not_allowed"]


def stage_acquire(reg: dict, refresh: bool = False) -> list[dict]:
    return acquire.acquire_documents(reg, usable_sources(reg), refresh=refresh)


def stage_parse(reg: dict, download_images: bool = True) -> dict:
    acq = latest_acquisitions(reg)
    der = registry.storage(reg, "derived")
    all_segs, all_imgs, stats = [], [], {}
    for sid in usable_sources(reg):
        r = acq.get(sid)
        if not r or r.get("access_status") != "ok" or not r.get("raw_path"):
            stats[sid] = {"status": (r or {}).get("access_status", "not_acquired")}
            continue
        raw = PROJECT_ROOT / r["raw_path"]
        if r["kind"] == "pdf":
            segs, imgs = parse.parse_pdf(sid, raw, r["url"], der / "images" / sid)
            for im in imgs:
                im["entity_candidates"] = parse.pdf_image_candidates(segs, im)
                im["association_basis"] = "pdf_proximity"
                if im.get("local_path"):
                    im["local_path"] = str(Path(im["local_path"]).relative_to(PROJECT_ROOT))
                im["download_status"] = "extracted_from_pdf" if im.get("local_path") else "unreadable_pdf_image"
        else:
            segs, imgs = parse.parse_html(sid, raw.read_bytes(), r.get("final_url") or r["url"])
            if download_images:
                imgs = images.download(reg, sid, imgs)
        imgs = images.finalise(reg, sid, imgs)
        all_segs += segs
        all_imgs += imgs
        stats[sid] = {"status": "parsed", "segments": len(segs), "words": sum(len(s["text"].split()) for s in segs),
                      "images_found": len(imgs), "images_kept": sum(i["kept"] for i in imgs)}
    write_jsonl(der / "segments.jsonl", all_segs)
    write_jsonl(der / "images.jsonl", all_imgs)
    return stats


def stage_extract(reg: dict) -> dict:
    der = registry.storage(reg, "derived")
    segs, imgs = read_jsonl(der / "segments.jsonl"), read_jsonl(der / "images.jsonl")
    ti = extract.TypeIndex(load_yaml(PROJECT_ROOT / "configs" / "taxonomy.yaml"))
    lx = extract.load_lexicon()
    ents = extract.build_entities(segs, imgs, ti)
    out = extract.extract(segs, ents, ti, lx, {k: v["source_type"] for k, v in reg["sources"].items()})
    # image -> entity: caption / table label / section context / PDF proximity (candidates; review decides)
    for im in imgs:
        cands = []
        if im.get("association_basis") in ("caption", "table_cell_label", "section_context") and im.get("source_id") != "S01":
            hp = im.get("heading_path") or []
            if im.get("association_basis") == "table_cell_label":
                cands.append(extract.entity_id(im["source_id"], im["caption"], [h for h in hp if parse.norm(h) != parse.norm(im["caption"])]))
            elif im.get("section_entity"):
                cands.append(extract.entity_id(im["source_id"], im["section_entity"], [h for h in hp if parse.norm(h) != parse.norm(im["section_entity"])]))
        elif im.get("entity_candidates"):
            for c in im["entity_candidates"]:
                seg = next((s for s in segs if s["segment_id"] == c["segment_id"]), None)
                if seg:
                    cands.append(extract.entity_id(seg["source_id"], seg["section_entity"], [h for h in seg["heading_path"] if parse.norm(h) != parse.norm(seg["section_entity"])]))
        im["entity_ids"] = [c for c in cands if c in ents]
        im["composite_suspected"] = bool(im.get("caption") and len(extract.TypeIndex._key(im["caption"]).split()) > 2 and
                                         (" and " in im["caption"].lower() or "left to right" in im["caption"].lower()))
    write_jsonl(der / "images.jsonl", imgs)
    write_jsonl(der / "entities.jsonl", list(ents.values()))
    for k in ("facts", "contrasts", "guidance", "aliases"):
        write_jsonl(der / f"{k}.jsonl", out[k])
    return {"entities": dict(Counter(e["status"] for e in ents.values())), "facts": len(out["facts"]),
            "facts_by_source": dict(Counter(f["source_id"] for f in out["facts"])), "direct_contrasts": len(out["contrasts"]),
            "source_guidance": len(out["guidance"]), "alias_statements": len(out["aliases"])}


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)
