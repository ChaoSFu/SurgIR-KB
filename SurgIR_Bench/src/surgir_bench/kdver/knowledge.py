"""Stage 1: candidate-conditional discriminative knowledge from the frozen KB v1 (read only, no new facts).

Attribute index (one entry per type x attribute x card entry), scope classes:
  TYPE_STATEMENT     common attribute backed by a manufacturer statement about the type          -> usable
  PRODUCT_CONSENSUS  common attribute identical in every product documenting it, >= min products -> usable
  PRODUCT_SINGLE     documented by one product only (type-level generalisation unsupported)      -> excluded
  VARIANT            variable attribute (values differ across products / variants)               -> excluded
  MANUFACTURER       manufacturer-specific attribute                                              -> excluded
Unknown is not absent: a pair is compared on an attribute only when both types have usable values for it.
Regions come from the KB's research-derived part slots (configs/observability.yaml) through a semantic slot -> region map;
no rule mentions a class.
"""
from __future__ import annotations

from collections import defaultdict

USABLE = ("TYPE_STATEMENT", "PRODUCT_CONSENSUS")
LOCAL = ("WORKING_END", "CENTRAL_REGION", "HANDLE")
STATUS = ("SELECTED", "KNOWLEDGE_AMBIGUOUS", "FULL_ONLY", "NO_KNOWLEDGE", "NO_AVAILABLE_PART")


def norm_value(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return "true" if v else "false"
    s = str(v).strip().lower()
    return None if s in ("", "unknown", "none", "null") else s


def dimension_of(attr: str, dims: dict[str, list[str]]) -> str:
    for d, members in dims.items():
        if attr in members:
            return d
    return attr


def region_of(attr: str, obs: dict, slot_region: dict[str, str]) -> str | None:
    slot = (obs.get("attribute_part") or {}).get(attr)
    return slot_region.get(slot) if slot else None


def build_index(cards: dict[str, dict], types: list[str], facts: dict[str, dict], obs: dict, cfg: dict) -> list[dict]:
    """-> attribute entries for the given types (every card entry, usable or not, with the reason)."""
    nv, minp, dims, slot_region = set(cfg["non_visual"]), int(cfg["min_products_for_consensus"]), cfg["dimensions"], cfg["slot_region"]
    out = []
    for t in types:
        c = cards[t]
        rows = []
        for a in c.get("common_attributes") or []:
            sup = a.get("support") or {}
            if sup.get("manufacturer_type_statement"):
                scope = "TYPE_STATEMENT"
            else:
                scope = "PRODUCT_CONSENSUS" if int(sup.get("n_with_value") or 0) >= minp else "PRODUCT_SINGLE"
            rows.append((a["attribute"], [norm_value(a.get("value"))], scope, list(a.get("fact_ids") or []), a.get("evidence_status")))
        for a in c.get("variable_attributes") or []:
            rows.append((a["attribute"], sorted({norm_value(k) for k in (a.get("values") or {})} - {None}), "VARIANT", [], "explicitly_documented"))
        for a in c.get("manufacturer_specific_attributes") or []:
            rows.append((a["attribute"], sorted({norm_value(v) for v in a.get("values") or []} - {None}), "MANUFACTURER", [], "explicitly_documented"))
        for attr, vals, scope, fids, ev in rows:
            conflict = ev == "conflicting" or any((facts.get(f) or {}).get("conflicts_with") or (facts.get(f) or {}).get("evidence_status") == "conflicting"
                                                  for f in fids)
            region = region_of(attr, obs, slot_region)
            visual = region is not None and attr not in nv
            vals = [v for v in vals if v is not None]
            out.append({"type_id": t, "attribute": attr, "dimension": dimension_of(attr, dims), "values": vals, "part_slot": (obs.get("attribute_part") or {}).get(attr),
                        "region": region, "scope": scope, "deterministic": scope in ("TYPE_STATEMENT", "PRODUCT_CONSENSUS", "PRODUCT_SINGLE"),
                        "fact_ids": fids, "conflict": bool(conflict), "visually_observable": visual})
    # internal conflict: usable entries of one type and attribute with different values -> the whole attribute is excluded
    usable = defaultdict(set)
    for e in out:
        if e["scope"] in USABLE and not e["conflict"] and e["visually_observable"] and e["values"]:
            usable[(e["type_id"], e["attribute"])].update(e["values"])
    for e in out:
        e["internal_conflict"] = len(usable.get((e["type_id"], e["attribute"]), ())) > 1
        e["usable"] = (e["scope"] in USABLE and not e["conflict"] and not e["internal_conflict"] and e["visually_observable"] and bool(e["values"]))
        e["exclusion"] = None if e["usable"] else next(r for r, ok in (
            ("scope:" + e["scope"], e["scope"] in USABLE), ("conflict", not e["conflict"]), ("internal_conflict", not e["internal_conflict"]),
            ("not_visually_observable", e["visually_observable"]), ("unknown_value", bool(e["values"])), ("other", False)) if not ok)
    return out


def usable_values(index: list[dict]) -> dict[str, dict[str, set]]:
    """type -> attribute -> set of usable deterministic values (de-duplicated across repeated sources)."""
    u: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for e in index:
        if e["usable"]:
            u[e["type_id"]][e["attribute"]].update(e["values"])
    return {t: dict(v) for t, v in u.items()}


def pair_differences(u: dict, a: str, b: str, dims: dict, regions: dict[str, str]) -> dict:
    """Discriminative dimensions of the pair (symmetric): both usable, value sets disjoint. -> {dimension: {region, attrs}}."""
    ua, ub = u.get(a, {}), u.get(b, {})
    out: dict[str, dict] = {}
    for attr in sorted(set(ua) & set(ub)):
        if ua[attr].isdisjoint(ub[attr]):
            d = dimension_of(attr, dims)
            r = regions[attr]
            ent = out.setdefault(d, {"region": r, "attributes": []})
            if ent["region"] != r:
                raise ValueError(f"dimension {d} spans two regions")
            ent["attributes"].append({"attribute": attr, a: sorted(ua[attr]), b: sorted(ub[attr])})
    return out


def region_counts(diff: dict) -> dict[str, int]:
    c: dict[str, int] = defaultdict(int)
    for d in diff.values():
        c[d["region"]] += 1
    return dict(c)


def select(diff: dict, available: set[str]) -> tuple[str, str | None]:
    """Knowledge selection among the available local regions, before any visual matching -> (status, region)."""
    if not diff:
        return "NO_KNOWLEDGE", None
    cnt = region_counts(diff)
    loc = {r: cnt.get(r, 0) for r in LOCAL if r in available}
    if not any(cnt.get(r, 0) for r in LOCAL):
        return "FULL_ONLY", None
    if not any(loc.values()):
        return "NO_AVAILABLE_PART", None
    best = max(loc.values())
    top = [r for r, v in loc.items() if v == best]
    return ("SELECTED", top[0]) if len(top) == 1 else ("KNOWLEDGE_AMBIGUOUS", None)


def attr_regions(index: list[dict]) -> dict[str, str]:
    return {e["attribute"]: e["region"] for e in index if e["region"]}
