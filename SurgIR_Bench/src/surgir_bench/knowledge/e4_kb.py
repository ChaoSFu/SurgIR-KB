"""E4 evidence package (knowledge/e4_kb_v1): pairwise discriminative evidence, attribute vocabularies and part
reference images for AD-VRAG, derived read-only from SurgIR-KB official-catalogue knowledge.

Built once on the machine that holds SurgIR-KB (scripts/build_e4_kb.py) and copied to the server like the FineG KB.
It never reads benchmark images or labels. Sources:
  data/knowledge_cards/discriminative_cards.jsonl  level=type_vs_type cards (candidate pairs, attribute values, fact ids)
  data/processed/facts.jsonl                       official facts (product / SKU, source, conflicts)
  configs/observability.yaml                       research-derived observability rules + measurement caveats
  data/processed/vision/part_rows.jsonl + part_vectors.npy + meta.json   part reference images (frozen DINOv2)
  data/text_knowledge/image_text_links.jsonl       reference image <-> product <-> type links (type. namespace)

An attribute of a pair is usable for discrimination only if (all checked here, reasons recorded):
  comparison == different; no metric scale needed (size / dimension / weight attributes are excluded: the tray
  images carry no scale); not listed as an unresolved ambiguity; BOTH candidates have values backed by official
  facts that exist, belong to the attribute and are not marked as conflicting; the two value sets are disjoint.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common import load_yaml, read_json, read_jsonl, sha256_file, sha256_text, utc_now, write_json, write_jsonl

BUILDER_VERSION = "e4_kb_builder_v1"
# generic part slot (configs/observability.yaml attribute_part) -> part-image names accepted as a close-up of that part.
# The KB part images are close-ups of the distal working end (jaws / blades / tips); proximal parts have none.
PART_IMAGE_SLOTS = {
    "working_end": ["working_end", "jaws", "blades", "blade", "tips"],
    "jaws": ["jaws", "blades", "working_end", "blade"],
    "tips": ["tips", "jaws", "blades", "working_end", "blade"],
    "jaws_and_shanks": ["jaws", "blades", "working_end"],
}
SCALE_HINTS = ("metric scale", "metric reference")
MANUFACTURERS = {"aesculap": "Aesculap", "sklar": "Sklar", "klsmartin": "KLS Martin"}
OUTPUT_FILES = ("pair_evidence.jsonl", "attribute_vocab.json", "part_refs.jsonl", "part_vectors.npy")


def norm_type(t: str | None) -> str | None:
    """SurgIR-KB uses `type:<id>` (cards, vision, FineG) and the text KB `type.<id>` - one namespace here."""
    if not t:
        return None
    t = str(t)
    for p in ("type:", "type."):
        if t.startswith(p):
            return "type:" + t[len(p):]
    return t


def norm_value(v) -> str:
    try:
        return format(float(v), "g")
    except (TypeError, ValueError):
        return str(v).strip().lower()


def pair_key(a: str, b: str) -> str:
    return "|".join(sorted([norm_type(a), norm_type(b)]))


def manufacturer(product_id: str) -> str:
    p = str(product_id).split(":", 1)[0]
    return MANUFACTURERS.get(p, p)


def _rules(obs: dict, attr: str, card_attr: dict) -> list[dict]:
    seen, out = set(), []
    for r in list((obs.get("rules") or {}).get(attr) or []) + list(card_attr.get("observation_requirements") or []):
        rid = r.get("id") or r.get("rule_id")
        if rid in seen:
            continue
        seen.add(rid)
        out.append({"id": rid, "requirement": r.get("requirement")})
    return out


def _ambiguous_attributes(card: dict) -> set[str]:
    out = set()
    for x in card.get("unresolved_ambiguities") or []:
        if isinstance(x, dict) and x.get("attribute"):
            out.add(x["attribute"])
        elif isinstance(x, str):
            out.add(x.split(":", 1)[0].strip())
    return out


def _side(cv: dict, attr: str, facts: dict[str, dict]) -> dict:
    ids = list(cv.get("fact_ids") or [])
    found = [facts[f] for f in ids if f in facts and facts[f].get("attribute") == attr]
    clean = [f for f in found if not f.get("conflicts_with")]
    fact_vals = {norm_value(f["value"]) for f in clean}
    vals = sorted({v for v in (norm_value(x) for x in cv.get("values") or []) if v in fact_vals})
    used = [f for f in clean if norm_value(f["value"]) in vals]
    products = sorted({f["product_id"] for f in used})
    return {"values": vals, "fact_ids": sorted(f["fact_id"] for f in used), "product_ids": products,
            "manufacturers": sorted({manufacturer(p) for p in products}), "n_products_documented": cv.get("n_products_documented"),
            "n_products": cv.get("n_products"), "n_fact_ids_missing": len(ids) - len(found), "n_fact_ids_conflicting": len(found) - len(clean)}


def build_e4_kb(kb_root: Path, out: Path) -> dict:
    kb_root, out = Path(kb_root), Path(out)
    src = {"discriminative_cards": kb_root / "data/knowledge_cards/discriminative_cards.jsonl",
           "facts": kb_root / "data/processed/facts.jsonl", "observability": kb_root / "configs/observability.yaml",
           "part_rows": kb_root / "data/processed/vision/part_rows.jsonl", "part_vectors": kb_root / "data/processed/vision/part_vectors.npy",
           "vision_meta": kb_root / "data/processed/vision/meta.json", "image_text_links": kb_root / "data/text_knowledge/image_text_links.jsonl"}
    for k, p in src.items():
        if not p.exists():
            raise SystemExit(f"SurgIR-KB file missing for the E4 package: {p} ({k})")
    obs = load_yaml(src["observability"])
    caveats = set((obs.get("measurement_caveats") or {}).keys())
    cards = [c for c in read_jsonl(src["discriminative_cards"]) if c.get("level") == "type_vs_type"]
    wanted = {f for c in cards for a in c.get("discriminative_attributes") or [] for cv in a.get("candidate_values") or []
              for f in cv.get("fact_ids") or []}
    facts, product_attrs = {}, defaultdict(set)
    for f in read_jsonl(src["facts"]):
        product_attrs[f["product_id"]].add(f["attribute"])
        if f["fact_id"] in wanted:
            facts[f["fact_id"]] = f

    vocab, pairs, excluded = defaultdict(set), [], Counter()
    for c in cards:
        types = [norm_type(t) for t in c.get("candidate_type_ids") or []]
        for a in c.get("discriminative_attributes") or []:
            for cv in a.get("candidate_values") or []:
                vocab[a["attribute"]] |= {norm_value(v) for v in cv.get("values") or []}
        if len(set(types)) != 2:
            excluded["card_not_a_pair"] += 1
            continue
        ambiguous = _ambiguous_attributes(c)
        usable, rejected = [], []
        for a in c.get("discriminative_attributes") or []:
            attr = a["attribute"]
            rules = _rules(obs, attr, a)
            reason, sides = None, {}
            if a.get("comparison") != "different":
                reason = "not_different"
            elif attr in caveats or a.get("measurement_caveat") or any(h in str(r["requirement"]).lower() for r in rules for h in SCALE_HINTS):
                reason = "needs_metric_scale"
            elif attr in ambiguous:
                reason = "unresolved_ambiguity"
            else:
                cvs = {norm_type(cv["candidate"]): cv for cv in a.get("candidate_values") or []}
                if set(cvs) != set(types):
                    reason = "one_sided"
                else:
                    sides = {t: _side(cvs[t], attr, facts) for t in types}
                    if any(not s["values"] for s in sides.values()):
                        reason = "one_sided_after_fact_check"
                    elif set(sides[types[0]]["values"]) & set(sides[types[1]]["values"]):
                        reason = "values_overlap"
            if reason:
                rejected.append({"attribute": attr, "attribute_id": a.get("attribute_id"), "reason": reason})
                excluded[reason] += 1
                continue
            slot = (obs.get("attribute_part") or {}).get(attr) or "working_end"
            cov = [s["n_products_documented"] / s["n_products"] for s in sides.values() if s.get("n_products")]
            usable.append({
                "attribute_id": a.get("attribute_id"), "attribute": attr, "part": a.get("part") or slot, "part_slot": slot,
                "part_image_names": PART_IMAGE_SLOTS.get(slot, []),
                "observation_rules": rules, "observability": "rules" if rules else "generic_part_visible",
                "candidates": [{"type_id": t, **sides[t]} for t in sorted(types)],
                "coverage": round(min(cov), 4) if cov else 0.0,
                "card_reference_image_ids": {norm_type(x["candidate"]): x.get("image_ids") or [] for x in a.get("reference_image_ids") or []},
                "scope": a.get("scope"), "review_status": a.get("review_status")})
        usable.sort(key=lambda x: (-x["coverage"], -min(s["n_products_documented"] or 0 for s in x["candidates"]), x["attribute_id"] or x["attribute"]))
        pairs.append({"pair_key": pair_key(*types), "card_id": c.get("discrimination_id"), "type_ids": sorted(types),
                      "generation_reasons": c.get("generation_reasons") or [], "attributes": usable, "excluded_attributes": rejected,
                      "review_status": c.get("review_status")})
    pairs.sort(key=lambda p: p["pair_key"])
    dup = [k for k, n in Counter(p["pair_key"] for p in pairs).items() if n > 1]
    if dup:
        raise SystemExit(f"several type_vs_type cards for the same pair: {dup[:3]}")
    used_attrs = {a["attribute"] for p in pairs for a in p["attributes"]}

    # ---- part reference images (official close-ups), verified against image_text_links
    links = defaultdict(lambda: {"types": set(), "products": set()})
    for l in read_jsonl(src["image_text_links"]):
        e = links[l["reference_image_id"]]
        e["types"].add(norm_type(l.get("instrument_type_id")))
        e["products"].add(l.get("product_id"))
    rows = read_jsonl(src["part_rows"])
    V = np.load(src["part_vectors"]).astype(np.float32)
    if V.shape[0] != len(rows):
        raise SystemExit("part_vectors.npy does not match part_rows.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    refs, keep, part_skip = [], [], Counter()
    for i, r in enumerate(rows):
        ts = {norm_type(t) for t in r.get("type_ids") or []}
        if len(ts) != 1:
            part_skip["no_type" if not ts else "multi_type"] += 1
            continue
        t = next(iter(ts))
        lk = links.get(r["image_id"])
        if not lk or t not in lk["types"] or not (set(r.get("product_ids") or []) & lk["products"]):
            part_skip["link_not_verified"] += 1
            continue
        p = kb_root / r["local_path"]
        if not p.exists():
            part_skip["image_missing"] += 1
            continue
        rel = f"images/{r['image_id'].replace(':', '_')}{p.suffix.lower()}"
        shutil.copy2(p, out / rel)
        docs = sorted({a for pid in r.get("product_ids") or [] for a in product_attrs.get(pid, ())} & used_attrs)
        refs.append({"image_id": r["image_id"], "type_id": t, "part_names": r.get("part_names") or [], "product_ids": r.get("product_ids") or [],
                     "manufacturers": sorted({manufacturer(x) for x in r.get("product_ids") or []}), "modality": r.get("modality"),
                     "image_role": r.get("image_role"), "source_type": r.get("source_type"), "file": rel, "sha256": r.get("sha256"),
                     "link_verified": True, "documents_attributes": docs})
        keep.append(i)
    np.save(out / "part_vectors.npy", V[keep] if keep else np.zeros((0, V.shape[1]), np.float32))
    write_jsonl(out / "part_refs.jsonl", refs)
    write_jsonl(out / "pair_evidence.jsonl", pairs)
    write_json(out / "attribute_vocab.json", {a: sorted(vocab[a]) for a in sorted(used_attrs)})
    meta = read_json(src["vision_meta"])
    files = {n: sha256_file(out / n) for n in OUTPUT_FILES}
    m = {"e4_kb_id": out.name, "builder_version": BUILDER_VERSION, "created_at": utc_now(),
         "encoder": {k: meta.get(k) for k in ("model_id", "revision", "image_size", "preprocess_version", "feature")},
         "params": {"part_image_slots": PART_IMAGE_SLOTS, "scale_hints": list(SCALE_HINTS), "excluded_measurement_caveats": sorted(caveats)},
         "sources": {k: {"path": str(p.relative_to(kb_root)), "sha256": sha256_file(p)} for k, p in src.items()},
         "counts": {"type_vs_type_cards": len(cards), "pairs": len(pairs), "pairs_with_usable_attribute": sum(1 for p in pairs if p["attributes"]),
                    "usable_attributes": sum(len(p["attributes"]) for p in pairs), "excluded_attributes": dict(excluded),
                    "usable_attribute_names": dict(Counter(a["attribute"] for p in pairs for a in p["attributes"])),
                    "part_refs": len(refs), "part_ref_types": len({r["type_id"] for r in refs}), "part_rows_skipped": dict(part_skip)},
         "review_status": "auto_extracted_unreviewed (cards, facts and observability rules are not manually reviewed)",
         "files": files}
    m["content_hash"] = sha256_text(json.dumps(files, sort_keys=True))
    write_json(out / "e4_kb_manifest.json", m)
    return m


@dataclass
class E4KB:
    root: Path
    manifest: dict
    pairs: dict[str, dict]
    vocab: dict[str, list[str]]
    part_refs: list[dict]
    part_vectors: np.ndarray


def load_e4_kb(root: Path) -> E4KB:
    root = Path(root)
    mp = root / "e4_kb_manifest.json"
    if not mp.exists():
        raise SystemExit(f"E4 evidence package not found: {mp} (build it with scripts/build_e4_kb.py and copy knowledge/<id> to the server)")
    m = read_json(mp)
    for n, h in m["files"].items():
        if sha256_file(root / n) != h:
            raise RuntimeError(f"E4 evidence package file {n} does not match its manifest - rebuild or re-copy {root.name}")
    refs = read_jsonl(root / "part_refs.jsonl")
    V = np.load(root / "part_vectors.npy").astype(np.float32)
    if V.shape[0] != len(refs):
        raise RuntimeError("E4 part_vectors.npy does not match part_refs.jsonl")
    return E4KB(root, m, {p["pair_key"]: p for p in read_jsonl(root / "pair_evidence.jsonl")}, read_json(root / "attribute_vocab.json"), refs, V)
