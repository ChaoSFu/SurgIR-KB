"""ADR planning (no VLM, no ground truth): candidate-conditioned discriminability, attribute selection, contrastive evidence.

Input per sample: the frozen R14 Top-K candidate types (rank order) and the Discriminative Evidence Index.
* Discriminability of an attribute over the candidate set: candidate pairs whose usable knowledge has clearly different
  (incompatible) values, divided by ALL K(K-1)/2 pairs (unknown or conflicting knowledge never counts as a difference),
  pairs weighted equally.
* "Valid reference knowledge": usable knowledge (with supporting facts) for >= min_known_candidates candidates.
* Selection, at most `max_attributes`, ties broken by the fixed priority:
    A1 fixed      candidate-independent priority list, among the valid attributes
    A2 candidate  discriminability > 0, highest first
    A3 observe    discriminability x observability prior (max over the two views) > 0, highest first
* Contrastive evidence per selected attribute: up to `max_images_per_attribute` value states, the first from the
  best-ranked candidate group, the next from the best-ranked group whose value is incompatible with the ones already
  chosen; for each, a usable reference image of a candidate of that group (index tier order), else text only.
  References are anonymous (no type names, no ranks) and listed in value order, not rank order. Attributes listed in
  `evidence.text_only_attributes` (adr_v2: the fine-detail ones) get no image, only the value text.
"""
from __future__ import annotations

from ..common import stable_hash
from .index import compatible, incompatible_sets

STRATEGIES = {"A1": "fixed", "A2": "candidate_aware", "A3": "observation_aware"}
PLAN_VERSION = "adr_plan_v1"


def entry_values(e: dict | None) -> list[str] | None:
    return e["attribute_values"] if e and e.get("can_support") else None


def attribute_stats(cands: list[str], index: dict[str, dict], cfg: dict) -> list[dict]:
    sel = cfg["selection"]
    cp = _cp(cfg)
    n = len(cands)
    total = n * (n - 1) // 2
    pri = sel["fixed_priority"]
    out = []
    for attr in cfg["index"]["attributes"]:
        vals = {t: entry_values(index.get(f"{t}|{attr}")) for t in cands}
        known = [t for t in cands if vals[t]]
        pairs = sum(1 for i, a in enumerate(cands) for b in cands[i + 1:] if vals[a] and vals[b] and incompatible_sets(attr, vals[a], vals[b], cp))
        prior = sel["observability_prior"].get(attr) or {}
        best_view = max(prior, key=lambda v: (prior[v], v == "topCam")) if prior else None
        with_img = [t for t in known if index[f"{t}|{attr}"]["reference_image_ids"]]
        d = pairs / total if total else 0.0
        out.append({"attribute": attr, "discriminability_score": round(d, 6), "known_candidate_count": len(known),
                    "discriminable_candidate_pairs": pairs, "candidate_pairs": total,
                    "observability_prior": max(prior.values()) if prior else 0.0, "preferred_view": best_view,
                    "observation_score": round(d * (max(prior.values()) if prior else 0.0), 6),
                    "reference_availability": {"known_candidates_with_image": len(with_img), "known_candidates": len(known)},
                    "valid": len(known) >= int(sel["min_known_candidates"]),
                    "priority": pri.index(attr) if attr in pri else len(pri)})
    return out


def select(stats: list[dict], strategy: str, cfg: dict) -> list[dict]:
    m = int(cfg["selection"]["max_attributes"])
    valid = [s for s in stats if s["valid"]]
    if strategy == "A1":
        ranked = sorted(valid, key=lambda s: s["priority"])
        key = "priority"
    elif strategy == "A2":
        ranked = sorted((s for s in valid if s["discriminability_score"] > 0), key=lambda s: (-s["discriminability_score"], s["priority"]))
        key = "discriminability_score"
    elif strategy == "A3":
        ranked = sorted((s for s in valid if s["observation_score"] > 0), key=lambda s: (-s["observation_score"], s["priority"]))
        key = "observation_score"
    else:
        raise ValueError(f"strategy must be one of {sorted(STRATEGIES)}")
    chosen = {s["attribute"] for s in ranked[:m]}
    for s in stats:
        if s["attribute"] in chosen:
            s["selected_status"] = "selected"
        elif not s["valid"]:
            s["selected_status"] = f"not_selected:known_for_{s['known_candidate_count']}_candidates"
        elif strategy != "A1" and s[key] <= 0:
            s["selected_status"] = "not_selected:no_discriminable_pair" if strategy == "A2" else "not_selected:zero_observation_score"
        else:
            s["selected_status"] = "not_selected:budget"
    return [dict(s, selection_key=key, selection_value=s[key]) for s in ranked[:m]]


def _cp(cfg: dict):
    from .index import compat_pairs
    return compat_pairs(cfg)


def evidence(attr: str, cands: list[str], index: dict[str, dict], cfg: dict, used: set[str]) -> list[dict]:
    cp = _cp(cfg)
    k = int(cfg["evidence"]["max_images_per_attribute"])
    groups: dict[str, list[str]] = {}
    for t in cands:                                            # candidates in R14 rank order
        for v in entry_values(index.get(f"{t}|{attr}")) or []:
            groups.setdefault(v, []).append(t)
    order = sorted(groups, key=lambda v: (cands.index(groups[v][0]), v))
    chosen: list[str] = []
    for v in order:
        if len(chosen) >= k:
            break
        if all(not compatible(attr, v, c, cp) for c in chosen):
            chosen.append(v)
    out = []
    text_only = attr in set((cfg.get("evidence") or {}).get("text_only_attributes") or [])
    for v in chosen:
        ref = None
        for t in ([] if text_only else groups[v]):
            imgs = [x for x in index[f"{t}|{attr}"]["reference_images"] if x["status"] == "usable_pending_review"
                    and all(compatible(attr, v, y, cp) for y in x["values"])]
            fresh = [x for x in imgs if x["image_id"] not in used] or imgs
            if fresh:
                ref = dict(fresh[0], type_id=t)
                break
        e = index[f"{groups[v][0]}|{attr}"]
        item = {"value": v, "knowledge_modality": "image+text" if ref else "text",
                "candidate_types_with_value": groups[v], "supporting_fact_ids": e["supporting_fact_ids"][:20]}
        if ref:
            used.add(ref["image_id"])
            item.update(image_id=ref["image_id"], file=ref["file"], tier=ref["tier"], modality=ref["modality"], image_type_id=ref["type_id"],
                        image_fact_ids=ref["fact_ids"][:20], image_products=ref["products"])
        out.append(item)
    out.sort(key=lambda x: x["value"])                         # display order independent of the candidate ranks
    for i, x in enumerate(out):
        x["ref_label"] = "ABCDEFGH"[i]
    return out


def make_plan(row: dict, strategy: str, index: dict[str, dict], cfg: dict) -> dict:
    cands = [c["type_id"] for c in row["candidates"]]
    stats = attribute_stats(cands, index, cfg)
    sel = select(stats, strategy, cfg)
    used: set[str] = set()
    selected = []
    for i, s in enumerate(sel, 1):
        selected.append({"slot": i, "attribute": s["attribute"], "selection_key": s["selection_key"], "selection_value": s["selection_value"],
                         "discriminability_score": s["discriminability_score"], "observability_prior": s["observability_prior"],
                         "preferred_view": s["preferred_view"], "evidence": evidence(s["attribute"], cands, index, cfg, used)})
    matrix = {s["attribute"]: {t: entry_values(index.get(f"{t}|{s['attribute']}")) for t in cands}
              for s in stats if s["known_candidate_count"] > 0}
    plan = {"plan_version": PLAN_VERSION, "sample_id": row["sample_id"], "image_pair": row["image_pair"], "variant": strategy,
            "strategy": STRATEGIES[strategy], "candidates": cands, "attribute_stats": stats, "selected": selected, "matrix": matrix,
            "n_selected": len(selected), "n_effective": sum(1 for s in selected if s["discriminability_score"] > 0)}
    plan["plan_hash"] = stable_hash({k: plan[k] for k in ("candidates", "selected", "variant")})
    return plan
