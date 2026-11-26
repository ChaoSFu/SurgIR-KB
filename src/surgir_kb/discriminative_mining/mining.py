"""Phase 5: discriminative knowledge construction (stage `discriminate`).

Candidate relations (no exhaustive all-pairs comparison):
  1. type vs type inside the same instrument family
  2. configured cross-family seed pairs with similar global morphology
  3. variant vs variant inside a canonical type that differ in exactly ONE documented variant
     attribute (length steps: only neighbouring sizes)

Comparison (per visual attribute) uses ONLY explicitly documented official facts:
  * different            - both sides documented, value sets disjoint (numeric: ranges disjoint)
  * same                 - both sides documented with one identical value
  * intra_class_variation- overlapping but not identical value sets
  * unknown              - at least one side undocumented  -> never reported as a difference
  * conflicting          - conflicting facts involved        -> excluded
Reference images: part images (preferred) or global images of each side; an image file shared by
products on both sides is never used as discriminative evidence.
"""
from __future__ import annotations

import itertools
import logging
from collections import defaultdict

from ..common.core import Config, config_file, load_yaml, read_jsonl, short_hash, write_jsonl
from ..knowledge_extraction.parts import attribute_part, obs_requirements, observability
from ..normalization.names import type_info

log = logging.getLogger("surgir_kb.discriminate")

NUMERIC = {"overall_length", "jaw_or_blade_width", "jaw_or_blade_depth", "tip_width", "teeth_size", "angle_deg",
           "prong_count", "handle_number", "gauge"}
COMPARED = ["curvature", "angle_deg", "tip_profile", "teeth_pattern", "toothed", "teeth_size", "tip_width", "jaw_surface",
            "serration_pattern", "serration_extent", "jaw_to_shank_length_ratio", "tying_platform", "fenestrated",
            "locking_mechanism", "handle_design", "tungsten_carbide_inserts", "prong_count", "prong_pattern", "prong_tip",
            "jaw_or_blade_width", "jaw_or_blade_depth", "figure_size", "overall_length", "pattern_weight",
            "jaw_width_qualitative", "working_end_type", "handle_number", "gauge", "blade_edge"]


class KB:
    def __init__(self, cfg: Config):
        self.norm = {n["product_id"]: n for n in read_jsonl(cfg.path("processed") / "normalized_products.jsonl")}
        self.facts = defaultdict(list)
        for f in read_jsonl(cfg.path("processed") / "facts.jsonl"):
            self.facts[f["product_id"]].append(f)
        self.images = {i["image_id"]: i for i in read_jsonl(cfg.path("manifests") / "images.jsonl")}
        self.img_by_pid = defaultdict(list)
        for i in self.images.values():
            for pid in i.get("product_ids") or []:
                self.img_by_pid[pid].append(i)
        self.parts_by_pid = defaultdict(list)
        for p in read_jsonl(cfg.path("processed") / "parts.jsonl"):
            self.parts_by_pid[p["product_id"]].append(p)
        self.by_type = defaultdict(list)
        self.by_variant = defaultdict(list)
        for pid, n in self.norm.items():
            if n["canonical_type_id"]:
                self.by_type[n["canonical_type_id"]].append(pid)
            if n["variant_id"]:
                self.by_variant[n["variant_id"]].append(pid)

    def values(self, pids: list[str], attr: str) -> tuple[dict, set, list]:
        """value -> fact_ids, products documenting it, conflicting fact ids."""
        vals, have, confl = defaultdict(list), set(), []
        for pid in pids:
            for f in self.facts[pid]:
                if f["attribute"] != attr:
                    continue
                if f["evidence_status"] == "conflicting":
                    confl.append(f["fact_id"])
                    continue
                if f["evidence_status"] != "explicitly_documented":
                    continue
                v = f["value"]
                if isinstance(v, list):
                    continue
                if attr in NUMERIC and isinstance(v, (int, float)) and not isinstance(v, bool):
                    v = round(float(v), 1)
                vals[v].append(f["fact_id"])
                have.add(pid)
        return dict(vals), have, confl


def _num_cmp(a: list[float], b: list[float]) -> str:
    tol = lambda x: max(1.0, 0.02 * abs(x))  # noqa: E731
    amin, amax, bmin, bmax = min(a), max(a), min(b), max(b)
    if amax + tol(amax) < bmin or bmax + tol(bmax) < amin:
        return "different"
    if len(set(a)) == 1 and len(set(b)) == 1:
        return "same"
    return "intra_class_variation"


def compare_attr(kb: KB, attr: str, sides: list[tuple[str, list[str]]]) -> dict | None:
    data = []
    for name, pids in sides:
        vals, have, confl = kb.values(pids, attr)
        data.append({"candidate": name, "vals": vals, "have": have, "n": len(pids), "confl": confl})
    if any(d["confl"] for d in data) and not all(d["vals"] for d in data):
        status = "conflicting"
    elif not all(d["vals"] for d in data):
        if not any(d["vals"] for d in data):
            return None
        status = "unknown"
    elif attr in NUMERIC and all(isinstance(k, (int, float)) and not isinstance(k, bool) for d in data for k in d["vals"]):
        status = _num_cmp(list(data[0]["vals"]), list(data[1]["vals"]))
    else:
        a, b = set(data[0]["vals"]), set(data[1]["vals"])
        if a.isdisjoint(b):
            status = "different"
        elif a == b and len(a) == 1:
            status = "same"
        else:
            status = "intra_class_variation"
    return {"attribute": attr, "status": status, "data": data}


def _ref_images(kb: KB, pids: list[str], other_pids: set[str], part: str | None) -> list[str]:
    """Part images first, then global images; exclude images shared with the other side, and
    images that are pHash near-duplicates of an image of the other side (not independent evidence)."""
    other_imgs = {im["image_id"] for p in other_pids for im in kb.img_by_pid.get(p, [])}
    out = []
    for pid in pids:
        for p in kb.parts_by_pid.get(pid, []):
            if part is None or p["part_name"] == part:
                iid = p["parent_image_id"]
                im = kb.images.get(iid, {})
                if not set(im.get("product_ids") or []) & other_pids and iid not in out \
                        and not set(im.get("near_duplicate_of") or []) & other_imgs:
                    out.append(iid)
    if not out:
        for pid in pids:
            for im in kb.img_by_pid.get(pid, []):
                if im["image_role"].startswith("global_") and im.get("quality_status") == "ok" \
                        and not set(im.get("product_ids") or []) & other_pids and im["image_id"] not in out \
                        and not set(im.get("near_duplicate_of") or []) & other_imgs:
                    out.append(im["image_id"])
    return out[:4]


def build_card(kb: KB, level: str, sides: list[tuple[str, list[str]]], reasons: list[str], type_ids: list[str],
               variant_ids: list[str] | None = None) -> dict:
    caveats = observability().get("measurement_caveats", {})
    fam = kb.norm[sides[0][1][0]]["family"] if sides[0][1] else None
    all_pids = [p for _, ps in sides for p in ps]
    shared, disc, unknown, intra, unresolved = [], [], [], [], []
    for attr in COMPARED:
        c = compare_attr(kb, attr, sides)
        if c is None:
            continue
        cand_vals = [{"candidate": d["candidate"], "values": sorted(map(str, d["vals"])),
                      "fact_ids": sorted({x for v in d["vals"].values() for x in v}),
                      "n_products_documented": len(d["have"]), "n_products": d["n"]} for d in c["data"]]
        if c["status"] == "same":
            shared.append({"attribute": attr, "value": cand_vals[0]["values"][0],
                           "fact_ids": sorted({x for cv in cand_vals for x in cv["fact_ids"]})})
        elif c["status"] == "unknown":
            unknown.append({"attribute": attr, "documented_for": [cv["candidate"] for cv in cand_vals if cv["values"]],
                            "missing_for": [cv["candidate"] for cv in cand_vals if not cv["values"]]})
        elif c["status"] == "intra_class_variation":
            intra.append({"attribute": attr, "candidate_values": cand_vals})
        elif c["status"] == "conflicting":
            unresolved.append(f"{attr}: conflicting official values for at least one candidate; excluded")
        else:  # different
            part = attribute_part(attr, fam)
            refs = []
            for name, pids in sides:
                other = set(all_pids) - set(pids)
                refs.append({"candidate": name, "image_ids": _ref_images(kb, pids, other, part)})
            documenting = {p for d in c["data"] for p in d["have"]}
            mfrs = sorted({kb.norm[p]["manufacturer"] for p in documenting})
            scope_bits = [f"{cv['candidate']}: {cv['n_products_documented']}/{cv['n_products']} products documented" for cv in cand_vals]
            type_stmt = any(f.get("scope") == "type" for p in documenting for f in kb.facts[p] if f["attribute"] == attr)
            scope = f"{level}; " + "; ".join(scope_bits) + f"; manufacturers: {', '.join(mfrs)}"
            if type_stmt:
                scope += "; includes manufacturer statements about the instrument type"
            disc.append({
                "attribute_id": f"dattr:{short_hash(attr, *[s[0] for s in sides], n=10)}", "attribute": attr, "part": part,
                "comparison": "different", "candidate_values": cand_vals, "reference_image_ids": refs,
                "observation_requirements": obs_requirements(attr),
                "supporting_fact_ids": sorted({x for cv in cand_vals for x in cv["fact_ids"]}), "scope": scope,
                "measurement_caveat": caveats.get(attr), "review_status": "auto_extracted_unreviewed",
            })
    if not disc:
        unresolved.append("no documented attribute differs between the candidates; not separable with current KB facts")
    size_only = disc and all(d["attribute"] in caveats for d in disc)
    if size_only:
        unresolved.append("candidates differ only in absolute dimensions; not decidable from an unscaled image without metric reference")
    did = "disc:" + short_hash(level, *sorted(s[0] for s in sides), n=14)
    return {
        "discrimination_id": did, "level": level, "candidate_type_ids": sorted(set(type_ids)),
        "candidate_variant_ids": variant_ids or [], "candidate_product_ids": sorted(all_pids), "generation_reasons": reasons,
        "shared_attributes": shared, "discriminative_attributes": disc, "unknown_attributes": unknown,
        "intra_class_variation": intra, "unresolved_ambiguities": unresolved, "review_status": "auto_extracted_unreviewed",
    }


def run_discriminative(cfg: Config) -> dict:
    kb = KB(cfg)
    seeds = load_yaml(config_file("discrimination_seeds.yaml"))
    cards, stats = [], defaultdict(int)
    types = sorted(kb.by_type)
    fam_of = {t: (type_info(t) or {}).get("family") for t in types}
    pairs = set()
    for a, b in itertools.combinations(types, 2):
        if fam_of[a] and fam_of[a] == fam_of[b]:
            pairs.add((a, b, f"same_family:{fam_of[a]}"))
    for a, b in seeds.get("cross_family_pairs", []):
        if a in kb.by_type and b in kb.by_type:
            pairs.add((min(a, b), max(a, b), "seed:cross_family_similar_morphology"))
    # visual-similarity candidates (frozen DINOv2 centroids, `surgir-kb vision confusables`)
    for v in read_jsonl(cfg.path("processed") / "vision" / "visual_confusables.jsonl"):
        a, b = v["type_a"], v["type_b"]
        if a in kb.by_type and b in kb.by_type:
            pairs.add((min(a, b), max(a, b), f"visual_similarity:dinov2(cos={v['cosine']:.2f},z={v['z']:.1f},{v['modality']})"))
            stats["visual_candidate_pairs"] += 1
    merged = defaultdict(list)
    for a, b, r in pairs:
        merged[(a, b)].append(r)
    for (a, b), reasons in sorted(merged.items()):
        cards.append(build_card(kb, "type_vs_type", [(a, kb.by_type[a]), (b, kb.by_type[b])], sorted(reasons), [a, b]))
        stats["type_vs_type"] += 1
    # variant pairs differing in exactly one documented signature attribute
    maxp = int(seeds.get("max_variant_pairs_per_type", 40))
    for t in types:
        vids = sorted({kb.norm[p]["variant_id"] for p in kb.by_type[t] if kb.norm[p]["variant_id"]})
        sig = {v: kb.norm[kb.by_variant[v][0]]["variant_signature"] for v in vids}
        cand = []
        for va, vb in itertools.combinations(vids, 2):
            sa, sb = sig[va], sig[vb]
            keys = [k for k in sa if sa[k] not in ("unknown", None) and sb.get(k) not in ("unknown", None)]
            diff = [k for k in keys if sa[k] != sb[k]]
            if len(diff) != 1 or not keys:
                continue
            if set(k for k in sa if sa[k] not in ("unknown", None)) != set(k for k in sb if sb[k] not in ("unknown", None)):
                continue
            k = diff[0]
            if k in NUMERIC:
                # neighbouring sizes only
                others = sorted({sig[v][k] for v in vids if all(sig[v].get(x) == sa.get(x) for x in keys if x != k)
                                 and isinstance(sig[v][k], (int, float))})
                if isinstance(sa[k], (int, float)) and isinstance(sb[k], (int, float)) and others:
                    ia, ib = others.index(sa[k]), others.index(sb[k])
                    if abs(ia - ib) != 1:
                        continue
            cand.append((va, vb, k))
        for va, vb, k in cand[:maxp]:
            cards.append(build_card(kb, "variant_vs_variant", [(va, kb.by_variant[va]), (vb, kb.by_variant[vb])],
                                    [f"same_type_variants:differs_in={k}"], [t], [va, vb]))
            stats["variant_vs_variant"] += 1
    write_jsonl(cfg.path("processed") / "discriminative.jsonl", cards, sort_key="discrimination_id")
    stats["cards"] = len(cards)
    stats["cards_with_discriminative_attributes"] = sum(1 for c in cards if c["discriminative_attributes"])
    stats["discriminative_attributes"] = sum(len(c["discriminative_attributes"]) for c in cards)
    return dict(stats)
