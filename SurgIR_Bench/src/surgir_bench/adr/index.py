"""Discriminative Evidence Index (ADR, adr_v1): a read-only derivation of SurgIR-KB.

One record per (instrument type, attribute) for every KB type card and every attribute of the registry
(configs/adr_v1.yaml: discrete, visually checkable attributes; no absolute dimensions):

  instrument_type -> attribute -> values -> supporting SKU facts -> reference images

* Values come only from SKU facts that are `explicitly_documented` for the type's products (KB type cards' product lists).
  A product that documents two incompatible values for one attribute is a conflict and left out.
* Scope of the (type, attribute) knowledge:
    type_common   one value (up to compatible values), >= common_min_products products from >= common_min_manufacturers
    type_typical  one value, >= common_min_products products, fewer manufacturers
    variant       several incompatible values across products (e.g. curved and straight versions)
    sku_specific  one value documented by a single product
    conflict      only conflicting products
    unknown       nothing documented
  Only `usable_scopes` support or refute; a type is refuted only by knowledge documented by >= refute_min_products
  products from >= refute_min_manufacturers (never by SKU-specific knowledge).
* Reference images: official working-end close-ups (E4 package) of products documenting the value, and, for attributes
  visible at whole-instrument scale, the FineG global images of such products. A close-up shows the documented SKU, but
  nothing has checked that the attribute is resolvable in it: every link is `usable_pending_review` at best. Shared images
  whose products disagree, and low-resolution close-ups for fine-detail attributes, are unusable.
Nothing is generated: no fact, value or image that the KB does not hold.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..common import load_yaml, read_jsonl, sha256_file

INDEX_VERSION = "adr_index_v1"
SCOPES = ("type_common", "type_typical", "variant", "sku_specific", "conflict", "unknown")


def norm(v) -> str:
    return str(v).strip()


def compat_pairs(cfg: dict) -> dict[str, set[frozenset]]:
    out: dict[str, set[frozenset]] = defaultdict(set)
    for a, pairs in (cfg["index"].get("compatible_values") or {}).items():
        for p in pairs:
            out[a].add(frozenset(norm(x) for x in p))
    return out


def compatible(attr: str, v1: str, v2: str, cp: dict) -> bool:
    return v1 == v2 or frozenset((v1, v2)) in cp.get(attr, set())


def incompatible_sets(attr: str, s1, s2, cp: dict) -> bool:
    """True if no value of s1 is compatible with a value of s2 (a clear difference)."""
    return bool(s1) and bool(s2) and not any(compatible(attr, x, y, cp) for x in s1 for y in s2)


def single_state(attr: str, vals, cp: dict) -> bool:
    vals = sorted(vals)
    return all(compatible(attr, x, y, cp) for i, x in enumerate(vals) for y in vals[i + 1:])


def manufacturer(product_id: str) -> str:
    return product_id.split(":", 1)[0]


def classify(attr: str, by_product: dict[str, set], conflicts: list[str], sc: dict, cp: dict) -> dict:
    vals = set().union(*by_product.values()) if by_product else set()
    n_doc = len(by_product)
    n_man = len({manufacturer(p) for p in by_product})
    if not by_product:
        scope = "conflict" if conflicts else "unknown"
    elif not single_state(attr, vals, cp):
        scope = "variant"
    elif n_doc >= sc["common_min_products"] and n_man >= sc["common_min_manufacturers"]:
        scope = "type_common"
    elif n_doc >= sc["common_min_products"]:
        scope = "type_typical"
    else:
        scope = "sku_specific"
    can_refute = scope in ("type_common", "variant") and n_doc >= sc["refute_min_products"] and n_man >= sc["refute_min_manufacturers"]
    return {"attribute_scope": scope, "attribute_values": sorted(vals), "n_products_documented": n_doc, "n_manufacturers_documented": n_man,
            "can_refute": bool(can_refute)}


def _short(p: Path, kb_root: Path) -> str:
    try:
        return str(p.resolve().relative_to(kb_root.resolve()))
    except ValueError:
        return f"{p.parent.name}/{p.name}"


def vocabulary(records: list[dict]) -> dict[str, list[str]]:
    """Attribute -> every value the KB documents for it (any type): the values offered to the VLM."""
    out: dict[str, set] = defaultdict(set)
    for r in records:
        out[r["attribute_name"]].update(r["attribute_values"])
    return {a: sorted(v) for a, v in sorted(out.items())}


def build(kb_root: Path, e4_root: Path, fineg_root: Path, cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """-> (index records, image links, source provenance)."""
    ic = cfg["index"]
    reg = ic["attributes"]
    sc = ic["scope"]
    cp = compat_pairs(cfg)
    usable = set(ic["usable_scopes"])
    fine = set(ic["images"]["fine_detail_attributes"])
    src = {"type_cards": kb_root / "data/knowledge_cards/instrument_type_cards.jsonl", "facts": kb_root / "data/processed/facts.jsonl",
           "part_visual_cards": kb_root / "data/knowledge_cards/part_visual_cards.jsonl", "observability": kb_root / "configs/observability.yaml",
           "e4_part_refs": e4_root / "part_refs.jsonl", "fineg_representatives": fineg_root / "representatives.jsonl"}
    cards = read_jsonl(src["type_cards"])
    facts = [f for f in read_jsonl(src["facts"]) if f["attribute"] in reg]
    obs = load_yaml(src["observability"])
    pcards = read_jsonl(src["part_visual_cards"])
    prefs = {p["image_id"]: p for p in read_jsonl(src["e4_part_refs"])}
    reps = read_jsonl(src["fineg_representatives"])

    fb: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for f in facts:
        if f["evidence_status"] == "explicitly_documented":
            fb[(f["product_id"], f["attribute"])].append(f)
    conflicting_fact = {(f["product_id"], f["attribute"]) for f in facts if f["evidence_status"] == "conflicting" or f.get("conflicts_with")}

    # product -> (attribute -> set of values) after dropping products with incompatible values
    def product_values(pid: str, attr: str) -> tuple[set | None, list[dict]]:
        fs = fb.get((pid, attr), [])
        vals = {norm(f["value"]) for f in fs}
        if not vals:
            return None, []
        if (pid, attr) in conflicting_fact or not single_state(attr, vals, cp):
            return {"__conflict__"}, fs
        return vals, fs

    # image -> attribute -> values, from the part cards of every product that shares the image
    part_img: dict[str, dict] = defaultdict(lambda: {"products": set(), "spot_checked": False, "quality": set(), "attrs": defaultdict(set),
                                                     "fact_ids": defaultdict(set)})
    for c in pcards:
        d = part_img[c["parent_image_id"]]
        d["products"].add(c["product_id"])
        d["spot_checked"] |= c.get("review_status") == "assistant_spot_checked"
        d["quality"].add(c.get("quality_status"))
        for at in c.get("attributes") or []:
            if at["attribute"] in reg and at.get("evidence_status") == "explicitly_documented":
                d["attrs"][at["attribute"]].add(norm(at["value"]))
                d["fact_ids"][at["attribute"]].update(at.get("fact_ids") or [])

    records, links = [], []
    for card in sorted(cards, key=lambda c: c["instrument_type_id"]):
        t = card["instrument_type_id"]
        prods = sorted(card.get("product_ids") or [])
        pset = set(prods)
        for attr in reg:
            by_p, conflicts, fact_ids, src_refs = {}, [], set(), set()
            for p in prods:
                vals, fs = product_values(p, attr)
                if vals is None:
                    continue
                if "__conflict__" in vals:
                    conflicts.append(p)
                    continue
                by_p[p] = vals
                fact_ids.update(f["fact_id"] for f in fs)
                src_refs.update(f["source_ref_id"] for f in fs if f.get("source_ref_id"))
            rec = {"index_id": f"{t}|{attr}", "instrument_type_id": t, "family": card.get("family"), "attribute_name": attr,
                   **classify(attr, by_p, conflicts, sc, cp), "n_products_type": len(prods), "conflicting_products": sorted(conflicts),
                   "value_support": {v: {"n_products": sum(v in s for s in by_p.values()),
                                         "manufacturers": sorted({manufacturer(p) for p, s in by_p.items() if v in s})}
                                     for v in sorted(set().union(*by_p.values()) if by_p else set())},
                   "supporting_fact_ids": sorted(fact_ids), "source_reference_ids": sorted(src_refs)}
            rec["can_support"] = rec["attribute_scope"] in usable
            rec["can_refute"] = rec["can_refute"] and rec["can_support"]
            pri = (cfg["selection"]["observability_prior"].get(attr) or {})
            rec["applicable_views"] = sorted(v for v, x in pri.items() if x >= 0.5)
            rec["required_observation"] = [{"id": r["id"], "requirement": r["requirement"]} for r in (obs.get("rules") or {}).get(attr, [])]
            # reference images
            imgs = []
            for img_id, d in sorted(part_img.items()):
                if attr not in d["attrs"] or not (d["products"] & pset) or img_id not in prefs:
                    continue
                vals = d["attrs"][attr]
                status = "usable_pending_review"
                if not single_state(attr, vals, cp):
                    status = "unusable:shared_image_with_conflicting_values"
                elif not d["products"] <= pset:
                    status = "unusable:image_shared_with_other_types"
                elif attr in fine and "low_resolution" in d["quality"] and "ok" not in d["quality"]:
                    status = "unusable:low_resolution_for_fine_detail"
                imgs.append({"image_id": img_id, "file": f"e4_kb_v1/{prefs[img_id]['file']}", "values": sorted(vals),
                             "tier": "part_spot_checked" if d["spot_checked"] else "part_unchecked", "modality": prefs[img_id].get("modality"),
                             "part_names": prefs[img_id].get("part_names"), "products": sorted(d["products"]),
                             "fact_ids": sorted(d["fact_ids"][attr]), "status": status})
            if reg[attr].get("whole_view"):
                for r in reps:
                    if r["type_id"] != t:
                        continue
                    pv = [by_p[p] for p in r.get("product_ids") or [] if p in by_p]
                    if not pv:
                        continue
                    vals = set().union(*pv)
                    undocumented = [p for p in r.get("product_ids") or [] if p not in by_p]
                    status = "usable_pending_review" if single_state(attr, vals, cp) else "unusable:shared_image_with_conflicting_values"
                    imgs.append({"image_id": r["image_id"], "file": f"fineg_kb_v1/{r['file']}", "values": sorted(vals), "tier": "global_whole_view",
                                 "modality": r.get("modality"), "part_names": ["whole_instrument"], "products": sorted(r.get("product_ids") or []),
                                 "fact_ids": sorted(f["fact_id"] for p in r.get("product_ids") or [] for f in fb.get((p, attr), [])),
                                 "status": status, "undocumented_products": len(undocumented)})
            tier_rank = {x: i for i, x in enumerate(cfg["index"]["images"]["tiers"])}
            imgs.sort(key=lambda x: (x["status"] != "usable_pending_review", tier_rank.get(x["tier"], 9), x["image_id"]))
            rec["reference_images"] = imgs
            rec["reference_image_ids"] = [x["image_id"] for x in imgs if x["status"] == "usable_pending_review"]
            rec["review_status"] = "auto_derived_unreviewed"
            records.append(rec)
            links += [{"index_id": rec["index_id"], "instrument_type_id": t, "attribute_name": attr, **x} for x in imgs]
    prov = {k: {"path": _short(p, kb_root), "sha256": sha256_file(p)} for k, p in src.items()}
    return records, links, prov
