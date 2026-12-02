"""KB v3 fusion and release (append-only; KB v1, KB v2 releases and LLM versions are read, never written).

Components (each one optional, all recorded in the manifest):
  rules        KB v2 rule facts (data/kb_v2/derived_rules_plus_new: S01-S05, S10, S11)
  llm          LLM extraction versions (data/kb_v2/llm/<version>/), one per source group
  structured   deterministic structured parses: catalog SKU rows (T05, T07) and EyeRounds item captions (S15) - names,
               aliases stated as "aka", catalog numbers, sizes, images (metadata) - never free-text inference
  images       unified image manifest: KB v2 page images, local-document images, EyeRounds metadata, Commons (S13)
KB v1 enters through kb_v2.build.build (unchanged).

Fusion rules:
  * one claim per (type, attribute, value, polarity, scope): every fact stating it is evidence; independent support =
    distinct sources (a rule fact and an LLM fact from the same sentence are one source). Increments count claims.
  * veterinary / commercial-aggregator facts need corroboration by a human professional source or KB v1; until then
    they stay pending and never refute.
  * catalog product facts are sku_specific; a catalog lists VARIANTS only when >= 2 products of one type carry
    different values (then variant_specific, basis recorded). A product value is never promoted to type_typical.
  * conflicts keep both sides with their sources (kb_v2.build); no last-write-wins, no majority vote.
  * text-valued attributes never count as a difference between two types (kept as statements, flagged for review).
  * nothing becomes human_verified unless a reviewer's decision in data/kb_v2/reviews/review_log.jsonl says so.
  * configs/kb_v3/release_guards.yaml is applied to the bundle first: type mapping guards on the entity's own label
    (the taxonomy rules also read the heading path), source errata held at pending_review, and scope rules for a source
    whose statements are about listed products (apply_guards).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, sha256_text, short_hash, utc_now, write_jsonl
from ..kb_v2 import build, extract, llm_extract, registry, release, reviews
from . import sources

KB2 = PROJECT_ROOT / "data" / "kb_v2"
SCHEMA_V2 = PROJECT_ROOT / "configs" / "kb_v3" / "llm_schema_v2.yaml"
CATALOG_ATTR = {"working_end_curvature": ("working_end_curvature", None), "tip_configuration": ("tip_shape", lambda v: v.replace("/", "_")),
                "pattern_weight": ("pattern_weight", None), "jaw_surface": ("jaw_surface", None),
                "overall_length_mm": ("overall_length", None), "working_end_angle_deg": ("angle", None),
                "working_end_length_mm": ("working_end_length", None)}
HUMAN_PRO = ("professional_education", "manufacturer", "open_textbook", None)
GUARDS = PROJECT_ROOT / "configs" / "kb_v3" / "release_guards.yaml"


def text_attributes() -> set[str]:
    out = {a for a, m in load_yaml(SCHEMA_V2)["attributes"].items() if m["type"] == "text"}
    vocab = load_yaml(PROJECT_ROOT / "configs" / "text_kb" / "attributes.yaml")
    out |= {a for a, m in (vocab.get("attributes") or {}).items() if isinstance(m, dict) and m.get("type") == "text"}
    return out


# Values the KB v3 schema (configs/kb_v3/llm_schema_v2.yaml) added to an enum that name what an existing value names in
# KB v1 / KB v2, so they never count as a difference or a conflict: KB v1 codes the working end of hooks (Graefe muscle
# hook, iris hook) and rakes as 'prong', the LLM says 'hook' / 'tine'; a 'cutting_edge' is the edge of a blade or of
# cutting jaws (rongeur); a rongeur 'beak' is its jaws; serrations on 'half_of_jaw' are 'partial' ones (one claim at two
# granularities). Groups: any two values of one group are compatible.
COMPATIBLE_V3 = {"working_end_type": [{"hook", "prong", "tine"}, {"cutting_edge", "blade"}, {"cutting_edge", "jaws"}, {"beak", "jaws"}],
                 "serration_coverage": [{"half_of_jaw", "partial"}]}


def lexicon_v3() -> dict:
    lx = extract.load_lexicon()
    attrs = dict(lx.get("attributes") or {})
    for path in (llm_extract.SCHEMA_PATH, SCHEMA_V2):
        for a, m in load_yaml(path)["attributes"].items():
            attrs.setdefault(a, {"granularity": m["granularity"], "part": m["part"]})
    return dict(lx, attributes=attrs, compatible=COMPATIBLE_V3)


# ------------------------------------------------------------------------------------------------ structured parses
def catalog_bundle(reg: dict, ti) -> dict:
    """Catalog SKU rows -> products + sku_specific facts; >=2 differing products of one type -> variant_specific."""
    products, facts = [], []
    for tid in reg["groups"]["manufacturer_catalog"]:
        p = sources.storage(reg["v3"], "derived") / tid / "products.jsonl"
        for pr in read_jsonl(p) if p.exists() else []:
            products.append(pr)
            if len(pr.get("instrument_type_ids") or []) != 1:
                continue
            for k, v in (pr.get("specs") or {}).items():
                if k not in CATALOG_ATTR:
                    continue
                attr, conv = CATALOG_ATTR[k]
                val = conv(v) if conv else v
                ev = f"{pr['sku']} {pr.get('description') or ''} {' '.join(pr.get('spec_text') or [])}".strip()
                facts.append({"fact_id": f"catfact:{short_hash(pr['product_id'] + attr + str(val), n=16)}", "entity_id": f"prod:{pr['product_id']}",
                              "entity_label": pr.get("description") or pr["sku"], "entity_level": "type", "mapping_status": pr["mapping_status"],
                              "instrument_type_ids": pr["instrument_type_ids"], "family": pr.get("family"), "attribute": attr, "value": val,
                              "polarity": "present", "qualifier": [], "attribute_scope": "sku_specific", "product_id": pr["product_id"],
                              "visual_granularity": None, "source_id": tid, "source_type": "manufacturer_catalog", "source_domain": "human",
                              "source_trust": "manufacturer", "segment_id": None, "source_locator": pr["locator"], "supporting_evidence": ev,
                              "evidence_status": "directly_supported", "extraction_method": "structured_parse:catalog_layout",
                              "knowledge_origin": "source_fact", "review_status": "pending"})
    by = defaultdict(lambda: defaultdict(set))
    for f in facts:
        by[(f["instrument_type_ids"][0], f["attribute"])][str(f["value"])].add(f["product_id"])
    for f in facts:
        vals = by[(f["instrument_type_ids"][0], f["attribute"])]
        if len(vals) >= 2 and sum(len(v) for v in vals.values()) >= 2 and not all(build.compatible(f["attribute"], a, b, COMPATIBLE_V3) for a in vals for b in vals):
            f["attribute_scope"] = "variant_specific"
            f["scope_basis"] = f"catalog lists {len(vals)} values over {sum(len(v) for v in vals.values())} products of this type"
    return {"products": products, "facts": facts}


def eyerounds_bundle(reg: dict, ti) -> dict:
    """S15 item captions / links: entities, 'aka' aliases (stated synonyms) and catalog numbers (products)."""
    p = sources.storage(reg["v3"], "derived") / "web" / "segments.jsonl"
    segs = [s for s in (read_jsonl(p) if p.exists() else []) if s["source_id"] == "S15" and s.get("section_entity")]
    ents, aliases, products = {}, [], []
    for s in segs:
        name = s["section_entity"]
        ctx = [h for h in s["heading_path"][:-1]]
        eid = f"ent:S15:{extract.slug(name)}:{short_hash('|'.join(ctx[:1]), n=6)}"
        if eid not in ents:
            m = ti.map(name, ctx)
            ents[eid] = {"entity_id": eid, "source_id": "S15", "label": name, "heading_context": ctx, **m, "source_aliases": [], "specialty": "ophthalmology"}
        for a in s.get("aliases") or []:
            aliases.append({"relation_id": f"rel:{short_hash(eid + a, n=12)}", "entity_id": eid, "label": name, "alias": a, "relation": "synonym",
                            "source_id": "S15", "segment_id": s["segment_id"], "source_locator": s["locator"], "supporting_evidence": s["text"][:300],
                            "extraction_method": "structured_parse:eyerounds_caption", "evidence_status": "directly_supported"})
        if s.get("catalog_number"):
            maker, _, num = s["catalog_number"].partition(" ")
            products.append({"product_id": f"{maker}:{num or maker}", "sku": num or maker, "manufacturer": maker if num else None, "description": name,
                             "instrument_type_ids": ents[eid]["type_ids"], "mapping_status": ents[eid]["status"], "source_id": "S15",
                             "locator": s["locator"], "extraction_method": "structured_parse:eyerounds_caption", "review_status": "pending"})
    uniq = {}
    for pr in products:
        uniq.setdefault(pr["product_id"], pr)
    return {"entities": list(ents.values()), "aliases": list({a["relation_id"]: a for a in aliases}.values()), "products": list(uniq.values())}


# ------------------------------------------------------------------------------------------------ images
def image_manifest(reg: dict, ti, rules_images: list[dict]) -> list[dict]:
    out = []
    for i in rules_images:
        if i.get("kept"):
            out.append({"image_id": i["image_id"], "source_id": i["source_id"], "source_locator": i.get("locator") or i.get("source_url"),
                        "caption": i.get("caption"), "association_basis": i.get("association_basis"), "instrument_type_candidates": [],
                        "entity_ids": i.get("entity_ids"), "image_type": "full_instrument_photograph_or_illustration", "associated_part": "unknown",
                        "original_image_hash": i.get("sha256") or i.get("original_image_hash"), "license": i.get("licence_status"),
                        "stored": True, "local_path": i.get("local_path"), "origin": "kb_v2_rules_release", "review_status": "pending", "activated": False})
    for tid in [t for g in ("textbook", "manufacturer_catalog") for t in reg["groups"][g]]:
        p = sources.storage(reg["v3"], "derived") / tid / "images.jsonl"
        for i in read_jsonl(p) if p.exists() else []:
            out.append(dict(i, origin="local_document"))
    p = sources.storage(reg["v3"], "derived") / "web" / "images.jsonl"
    for i in read_jsonl(p) if p.exists() else []:
        m = ti.map(i.get("item_label") or "", [])
        out.append(dict(i, instrument_type_candidates=m["type_ids"] if m["status"] in ("mapped_exact", "mapped_by_taxonomy_rule") else [],
                        mapping_status=m["status"], origin="web_metadata_only"))
    p = KB2 / "commons" / "images.jsonl"
    for i in read_jsonl(p) if p.exists() else []:
        out.append({"image_id": i["image_id"], "source_id": "S13", "source_locator": i["source_url"], "caption": i.get("description"),
                    "association_basis": f"commons_category ({i.get('identity_confidence')})", "instrument_type_candidates": [i["instrument_type"]],
                    "image_type": "full_instrument_photograph" if i.get("part") == "whole_instrument_or_unknown" else "part_closeup",
                    "associated_part": i.get("part"), "original_image_hash": i.get("original_image_hash"), "license": i.get("licence"),
                    "author": i.get("author"), "stored": bool(i.get("local_path")), "local_path": i.get("local_path"), "origin": "commons_open_licence",
                    "review_status": "pending", "activated": False})
    for i in out:
        if not i.get("instrument_type_candidates"):
            lab = " ".join(x for x in (i.get("associated_label"), i.get("caption")) if x)
            i["instrument_type_candidates"] = sorted(ti.mentions(lab)) if lab else []
        i["identity"] = ("single_type" if len(i["instrument_type_candidates"]) == 1 else "several_types" if i["instrument_type_candidates"] else "unmapped")
    by_hash = defaultdict(list)
    for i in out:
        if i.get("original_image_hash"):
            by_hash[i["original_image_hash"]].append(i)
    for h, group in by_hash.items():
        types = {t for g in group for t in g["instrument_type_candidates"]}
        for g in group:
            g["duplicate_of"] = group[0]["image_id"] if g is not group[0] else None
            g["same_image_for_several_types"] = len(types) > 1
    for i in out:
        i.setdefault("review_status", "pending")
        i["activated"] = False                                  # nothing is activated in this phase
    return out


# ------------------------------------------------------------------------------------------------ fusion
def rules_on_segments(reg: dict, ti, segs: list[dict]) -> dict:
    """The KB v2 rule lexicon applied to new sources: a deterministic LOWER-BOUND baseline (not KB v3 extraction)."""
    ents = extract.build_entities(segs, [], ti)
    ex = extract.extract(segs, ents, ti, extract.load_lexicon(), {k: v["source_type"] for k, v in reg["sources"].items()})
    for f in ex["facts"]:
        s = reg["sources"][f["source_id"]]
        f.update(source_domain=s.get("domain", "human"), source_trust=s.get("trust"), knowledge_origin="source_fact",
                 extraction_method="rules:lexicon_v3_baseline")
        if s.get("source_type") == "manufacturer_catalog" and f["attribute_scope"] in ("type_typical", "type_invariant"):
            f["attribute_scope"] = "product_specific"
    return {**ex, "entities": list(ents.values())}


def load_components(reg: dict, ti, llm_versions: list[str], with_rules: bool = True, with_structured: bool = True,
                    rules_new_segments: list[dict] | None = None) -> dict:
    b = {k: [] for k in ("facts", "contrasts", "guidance", "aliases", "entities", "images", "products", "sets")}
    comps = {}
    if rules_new_segments:
        rn = rules_on_segments(reg, ti, rules_new_segments)
        for k in ("facts", "contrasts", "guidance", "aliases", "entities"):
            b[k] += rn.get(k, [])
        comps["rules_baseline_new_sources"] = {"facts": len(rn["facts"]), "sources": sorted({s["source_id"] for s in rules_new_segments})}
    if with_rules:
        d = KB2 / "derived_rules_plus_new"
        for k in ("facts", "contrasts", "guidance", "aliases", "entities", "images"):
            rows = read_jsonl(d / f"{k}.jsonl") if (d / f"{k}.jsonl").exists() else []
            for r in rows:
                r.setdefault("extraction_method", "rules:configs/kb_v2/lexicon.yaml")
            b[k] += rows
        comps["rules"] = {"path": "data/kb_v2/derived_rules_plus_new", "facts": len(b["facts"])}
    for v in llm_versions:
        d = llm_extract.load_version(v)
        for k in d:
            b[k] += d[k]
        rm = KB2 / "llm" / v / "run_manifest.json"
        comps[f"llm:{v}"] = json.loads(rm.read_text()) if rm.exists() else {"version": v, "missing_run_manifest": True}
    if with_structured:
        cat = catalog_bundle(reg, ti)
        eye = eyerounds_bundle(reg, ti)
        b["facts"] += cat["facts"]
        b["products"] += cat["products"] + eye["products"]
        b["entities"] += eye["entities"]
        b["aliases"] += eye["aliases"]
        comps["structured"] = {"catalog_facts": len(cat["facts"]), "catalog_products": len(cat["products"]),
                               "eyerounds_entities": len(eye["entities"]), "eyerounds_aliases": len(eye["aliases"]), "eyerounds_products": len(eye["products"])}
    comps["release_guards"] = apply_guards(b)
    for f in b["facts"]:
        f["source_group"] = sources.group_of(reg, f["source_id"])
        f["method_family"] = f["extraction_method"].split(":")[0]
    return {"bundle": b, "components": comps}


def apply_guards(b: dict, path: Path = GUARDS) -> dict:
    """configs/kb_v3/release_guards.yaml on the bundle of this release (copies read from the stored outputs, which stay
    as produced). A type mapping guard checks the entity's own label (only where a label is present) and removes the
    type id, keeping the original in `mapping_guard`; a record left without a type becomes unmapped. A source erratum
    holds the facts of the named segments at pending_review (`source_erratum`). A scope rule lowers the attribute scope
    of a source's facts (`scope_guard` keeps the original)."""
    if not path.exists():
        return {}
    g = load_yaml(path)
    rules = [dict(r, req=re.compile(r["require_label"], re.I) if r.get("require_label") else None,
                  exc=re.compile(r["exclude_label"], re.I) if r.get("exclude_label") else None) for r in g.get("type_mapping") or []]
    n = Counter()

    def split(tids: list | None, label: str | None, sid: str | None) -> tuple[list, list]:
        keep, why = [], []
        for t in tids or []:
            r = next((r for r in rules if label and r["type"] == t and (not r.get("sources") or sid in r["sources"])
                      and ((r["req"] and not r["req"].search(label)) or (r["exc"] and r["exc"].search(label)))), None)
            (why.append({"type": t, "label": label, "reason": " ".join(r["reason"].split())}) if r else keep.append(t))
        return keep, why

    for kind, lab, ids in (("facts", "entity_label", "instrument_type_ids"), ("products", "label", "instrument_type_ids"),
                           ("entities", "label", "type_ids"), ("guidance", "entity_label", "instrument_type_ids"),
                           ("contrasts", "subject_label", "subject_type_ids"), ("contrasts", "compared_labels", "compared_type_ids")):
        for x in b.get(kind, []):
            label = " | ".join(x[lab]) if isinstance(x.get(lab), list) else x.get(lab)
            keep, why = split(x.get(ids), label, x.get("source_id"))
            if not why:
                continue
            x[ids] = keep
            x.setdefault("mapping_guard", []).extend(why)
            if not keep and ids in ("instrument_type_ids", "type_ids"):
                for k in ("mapping_status", "status"):
                    if k in x:
                        x[k] = "unmapped"
                if "family" in x:
                    x["family"] = None
            n[f"type_guard_{kind}"] += 1
    for e in g.get("source_errata") or []:
        segs = set(e["segment_ids"])
        for kind in ("facts", "contrasts", "guidance", "aliases", "products"):
            for x in b.get(kind, []):
                if x.get("source_id") == e["source_id"] and x.get("segment_id") in segs:
                    x["evidence_status"] = "pending_review"
                    x["source_erratum"] = " ".join(e["reason"].split())
                    n[f"erratum_{kind}"] += 1
    for s in g.get("scope") or []:
        for f in b.get("facts", []):
            if f.get("source_id") == s["source_id"] and f.get("attribute_scope") in s["from"]:
                f["scope_guard"] = {"from": f["attribute_scope"], "reason": " ".join(s["reason"].split())}
                f["attribute_scope"] = s["to"]
                n["scope_facts"] += 1
    return {"config": str(path.relative_to(PROJECT_ROOT)), "version": g.get("version"), "sha256": sha256_text(path.read_text(encoding="utf-8")),
            "applied": dict(sorted(n.items()))}


def corroborate(facts: list[dict], v1: dict) -> None:
    """Veterinary / commercial facts: corroborated if a human professional source or KB v1 states the same value."""
    human = defaultdict(set)
    for f in facts:
        if f.get("source_domain", "human") == "human" and f.get("source_trust") != "commercial_or_aggregator" and len(f.get("instrument_type_ids") or []) == 1:
            human[(f["instrument_type_ids"][0], f["attribute"])].add(build._norm_val(f["value"]))
    for (t, a), r in v1.items():
        human[(t, a)] |= set(r["values"])
    for f in facts:
        weak = f.get("source_domain") == "veterinary" or f.get("source_trust") == "commercial_or_aggregator"
        if not weak:
            continue
        ok = len(f.get("instrument_type_ids") or []) == 1 and build._norm_val(f["value"]) in human[(f["instrument_type_ids"][0], f["attribute"])]
        f["corroboration"] = "corroborated_by_human_source" if ok else "uncorroborated"
        if not ok:
            f["evidence_status"] = "pending_review"
            f["can_refute"] = False


def apply_claim_decisions(facts: list[dict], decisions: dict) -> list[dict]:
    """Reviewer decisions on claim ids (one task per equivalent claim) apply to every fact stating that claim."""
    out = []
    for f in facts:
        ts = f.get("instrument_type_ids") or []
        if len(ts) == 1:
            d = decisions.get(f"claim:{ts[0]}|{f['attribute']}|{build._norm_val(f['value'])}|{f['polarity']}|{f['attribute_scope']}")
            if d == "reject":
                continue
            if d == "accept":
                f["review_status"] = "human_verified"
        out.append(f)
    return out


def claims(records: list[dict], facts: dict, decisions: dict) -> list[dict]:
    out = []
    for r in records:
        for y in r["values"]:
            cid = f"claim:{r['instrument_type_id']}|{r['attribute']}|{y['value']}|{y['polarity']}|{y['scope']}"
            fs = [facts[i] for i in y["supporting_fact_ids"] if i in facts]
            methods = sorted({f.get("method_family", "rules") for f in fs} | ({"kb_v1"} if y["origin"] == "kb_v1" else set()))
            if decisions.get(cid) == "accept" or any(f.get("review_status") == "human_verified" for f in fs):
                tier = "human_confirmed"
            elif y["origin"] == "kb_v1":
                tier = "kb_v1"
            elif any(f.get("verifier_verdict") == "supported" and f.get("evidence_status") == "directly_supported" for f in fs):
                tier = "llm_verified"
            elif any(f.get("evidence_status") == "directly_supported" and f.get("corroboration") != "uncorroborated" for f in fs):
                tier = "source_supported"
            else:
                tier = "pending"
            out.append({"claim_id": cid, "instrument_type_id": r["instrument_type_id"], "attribute": r["attribute"], "value": y["value"],
                        "polarity": y["polarity"], "scope": y["scope"], "visual_granularity": r["visual_granularity"], "origin": y["origin"],
                        "source_ids": y["source_ids"], "independent_sources": len(set(y["source_ids"])), "methods": methods,
                        "source_groups": sorted({f.get("source_group") or "kb_v1" for f in fs} | ({"kb_v1"} if y["origin"] == "kb_v1" else set())),
                        "supporting_fact_ids": y["supporting_fact_ids"][:60], "evidence_tier": tier,
                        "uncorroborated_only": bool(fs) and all(f.get("corroboration") == "uncorroborated" for f in fs),
                        "review_status": "human_verified" if tier == "human_confirmed" else "pending"})
    return out


def release_v3(reg: dict, tax: dict, name: str, llm_versions: list[str], with_rules: bool = True, with_structured: bool = True, log=print,
               rules_new_segments: list[dict] | None = None) -> dict:
    ti = extract.TypeIndex(tax)
    comp = load_components(reg, ti, llm_versions, with_rules, with_structured, rules_new_segments)
    b = comp["bundle"]
    v1 = build.v1_records()
    corroborate(b["facts"], v1)
    b = reviews.apply_to_bundle(b)
    decisions = {k: v["decision"] for k, v in reviews._latest().items()}
    b["facts"] = apply_claim_decisions(b["facts"], decisions)
    lx = lexicon_v3()
    built = build.build(b, lexicon=lx)
    txt = text_attributes()
    for c in built["contrasts"]:
        if c["contrast_origin"] == "derived":
            ok = lambda x: x["attribute"] not in txt or x.get("sources") == ["KBv1"]   # noqa: E731  free text never decides
            keep = [x for x in c["distinguishing_attributes"] if ok(x)]
            c["text_differences_need_review"] = [x["attribute"] for x in c["distinguishing_attributes"] if not ok(x)]
            c["distinguishing_attributes"] = keep
            c["evidence_status"] = "derived_from_supported_facts" if keep else "insufficient"
    out = sources.storage(reg["v3"], "releases") / name
    if (out / "kb_v3_manifest.json").exists():
        hist = out.parent / "_history"
        hist.mkdir(parents=True, exist_ok=True)
        old = json.loads((out / "kb_v3_manifest.json").read_text())
        (hist / f"{name}__{old['kb_version']}.json").write_text(json.dumps(old, indent=1), encoding="utf-8")
    reg_rel = dict(reg, sources={k: v for k, v in reg["sources"].items()})
    man2 = release.write(reg_rel, built, b, tax, out_dir=out, version=name,
                         extraction={"method": "KB v3 fusion: " + ", ".join(comp["components"]), "model": None, "runs": None})
    fid = {f["fact_id"]: f for f in b["facts"]}
    cl = claims(built["records"], fid, decisions)
    imgs = image_manifest(reg, ti, b["images"])
    write_jsonl(out / "claims.jsonl", cl)
    write_jsonl(out / "products.jsonl", b["products"])
    write_jsonl(out / "sets.jsonl", b["sets"])
    write_jsonl(out / "aliases.jsonl", b["aliases"])
    write_jsonl(out / "image_manifest.jsonl", imgs)
    unresolved = [e for e in b["entities"] if e.get("status") in ("unmapped", "ambiguous")]
    groups = Counter((p.get("manufacturer") or p["source_id"], p.get("description")) for p in b["products"] if not p.get("instrument_type_ids"))
    write_jsonl(out / "unresolved_mappings.jsonl",
                [{"kind": "entity", "entity_id": e["entity_id"], "source_id": e["source_id"], "label": e["label"], "status": e["status"],
                  "candidates": e.get("type_ids")} for e in unresolved]
                + [{"kind": "product_group", "manufacturer": m, "label": d, "n_products": n, "status": "unmapped"} for (m, d), n in groups.items()])
    write_jsonl(out / "source_registry_v3.jsonl", sources.unified_rows(reg, __import__("surgir_kb.kb_v2.permissions", fromlist=["x"]).load_manifest(
        "configs/kb_v2/source_permissions.local.yaml")))
    runs = [v for k, v in comp["components"].items() if k.startswith("llm:")]
    files = {p.name: sha256_text(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.jsonl"))}
    perm = PROJECT_ROOT / "configs" / "kb_v2" / "source_permissions.local.yaml"
    man = {"kb_version": f"kb_v3.0+{short_hash(json.dumps(files, sort_keys=True), n=12)}", "release_name": name,
           "base_kb_version": "SurgIR-KB v1 (Aesculap, Sklar, KLS Martin)", "base_kb_hash": registry.kb_v1_hash(),
           "source_ids": sorted({f["source_id"] for f in b["facts"]} | {p["source_id"] for p in b["products"]} | {i["source_id"] for i in imgs}),
           "components": comp["components"],
           "extraction_model": sorted({f"{r.get('provider')}/{r.get('model_name')}" for r in runs if r.get("model_name")}) or None,
           "model_config": [r.get("model_config") for r in runs if r.get("model_config")] or None,
           "extraction_prompt_version": sorted({r.get("prompt_version") for r in runs if r.get("prompt_version")}) or None,
           "schema_version": {"kb": release.SCHEMA_VERSION, "llm": sorted({r.get("schema_version") for r in runs if r.get("schema_version")}) or None},
           "source_permission_hash": {"registry_v3": sha256_text(sources.V3_PATH.read_text())[:16],
                                      "local_manifest": sha256_text(perm.read_text())[:16] if perm.exists() else None},
           "artifact_hashes": files, "git_commit": release.git_commit(), "build_timestamp": utc_now(),
           "default_for_experiments": False, "human_verified_claims": sum(c["evidence_tier"] == "human_confirmed" for c in cl),
           "counts": {**man2["counts"], "claims": len(cl), "claim_tiers": dict(Counter(c["evidence_tier"] for c in cl)), "products": len(b["products"]),
                      "sets": len(b["sets"]), "images": len(imgs), "unresolved_mappings": len(unresolved) + len(groups)}}
    (out / "kb_v3_manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"release {name}: {man['kb_version']} claims {len(cl)} images {len(imgs)} products {len(b['products'])}")
    return man
