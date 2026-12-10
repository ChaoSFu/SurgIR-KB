"""Read-only knowledge adapters of Phase 8 (protocol sections 6-8). Nothing here reads GT or writes to a KB.

Every adapter returns per gallery type a list of additions {attribute, values, ids, ...} in the vocabulary the arm renders,
plus a log with counts (selected, dropped as already known, types, texts). Missing knowledge is never turned into a
negative value; product-level facts are never promoted to type level.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from ..retrieval import knowledge_controls as kc
from ..retrieval import multigranular as mg
from ..retrieval import type_text

VIS_GRAN = ("macro", "meso", "micro", "fine")
GLOBAL_GRAN = ("macro", "meso")
LOCAL_GRAN = ("micro", "fine")
SCOPES = ("type_typical", "type_invariant", "variant_specific")
POOL_TIERS = ("kb_v1", "source_supported", "llm_verified")
MAX_VALUES = 3


def short_map(types: list[str]) -> dict[str, str]:
    return {t.split(":", 1)[1]: t for t in types}


# ------------------------------------------------------------------------------------------------ K02: KB v2 release
def kb_v2_pseudo_claims(records: list[dict]) -> tuple[list[dict], dict]:
    """KB v2 release values -> claim-shaped rows for the frozen K2 filter (education origin, directly supported only)."""
    rows, n = [], Counter()
    for r in records:
        for v in r.get("values") or []:
            n["values"] += 1
            if v.get("origin") != "education":
                continue
            n["education"] += 1
            if v.get("evidence_status") != "directly_supported":
                n["not_directly_supported"] += 1
                continue
            rows.append({"claim_id": f"{r['record_id']}|{v.get('polarity', 'present')}|{v['value']}", "instrument_type_id": r["instrument_type_id"],
                         "attribute": r["attribute"], "value": str(v["value"]), "polarity": v.get("polarity", "present"),
                         "scope": v.get("scope"), "visual_granularity": r.get("visual_granularity"), "origin": "education",
                         "evidence_tier": "source_supported", "source_ids": v.get("source_ids") or [],
                         "kb_v2_evidence_status": v.get("evidence_status")})
    return rows, dict(n)


def additions_from_claims(claims: list[dict], cards: dict, types: list[str], legacy_map: dict, compatible: dict) -> tuple[dict, dict]:
    """The frozen K2 selection (knowledge_controls.kb_v3_additions) on any claim list."""
    return kc.kb_v3_additions(claims, cards, types, legacy_map, compatible)


# ------------------------------------------------------------------------------------------------ K06: text KB 1.0
def text_kb_additions(type_cards: list[dict], fact_method: dict[str, str], cards: dict, types: list[str], legacy_map: dict) -> tuple[dict, dict]:
    """Text KB 1.0 type cards -> additions in the R13 attribute vocabulary, minus attributes K1 already states.

    Type level: common_attributes with status type_common, >= 2 supporting products, no conflicting product, one value.
    Variant level: variable_attributes (status variable) as a candidate set of the <= 3 values with most products.
    Single-product / manufacturer-specific / conflicting entries and every non-visual attribute are left out."""
    inv = {}
    for k1_attr, m in legacy_map.items():
        if k1_attr in type_text.VISUAL_ATTRIBUTES:
            inv.setdefault(m["attribute"], k1_attr)
    short = short_map(types)
    out, log = {}, {"type_level": 0, "variant_level": 0, "dropped_known": 0, "dropped_non_visual": 0, "dropped_single_or_conflicting": 0,
                    "support": Counter()}
    for c in type_cards:
        t = short.get(c["card_id"].split(".", 1)[1]) if "." in c["card_id"] else None
        if t is None:
            continue
        have = {a["attribute"] for a in mg.attribute_values(cards[t])} if t in cards else set()
        rows = []
        cand = [(a, "type_level") for a in c.get("common_attributes") or []] + [(a, "variant_level") for a in c.get("variable_attributes") or []]
        for a, level in cand:
            r13 = inv.get(a["attribute"])
            if r13 is None:
                log["dropped_non_visual"] += 1
                continue
            if level == "type_level" and not (a.get("status") == "type_common" and a.get("n_products_supporting", 0) >= 2
                                              and a.get("n_products_conflicting", 0) == 0 and len(a.get("values") or {}) == 1):
                log["dropped_single_or_conflicting"] += 1
                continue
            if level == "variant_level" and a.get("status") != "variable":
                log["dropped_single_or_conflicting"] += 1
                continue
            if r13 in have or any(x["attribute"] == r13 for x in rows):
                log["dropped_known"] += 1
                continue
            vals = [v for v, _ in sorted((a.get("values") or {}).items(), key=lambda kv: (-kv[1], kv[0]))][:MAX_VALUES]
            methods = sorted({fact_method.get(f, "missing") for f in a.get("supporting_fact_ids") or []})
            support = "llm_only" if methods == ["llm"] else ("rule_only" if methods == ["rule"] else "llm_and_rule" if set(methods) >= {"llm", "rule"} else "+".join(methods))
            log[level] += 1
            log["support"][support] += 1
            rows.append({"attribute": r13, "text_kb_attribute": a["attribute"], "values": [str(v).replace("_", " ") for v in vals], "level": level,
                         "support": support, "fact_ids": (a.get("supporting_fact_ids") or [])[:20]})
        if rows:
            out[t] = rows
    log["support"] = dict(log["support"])
    log["types_with_additions"] = sorted(out)
    log["texts_added"] = sum(len(v) for v in out.values())
    return out, log


# ------------------------------------------------------------------------------------------------ 8B / 8C pool (KB v3 qwen4max)
def kind_of(claim: dict) -> str:
    g = claim.get("visual_granularity")
    if g in GLOBAL_GRAN:
        return "global_morphology"
    if g in LOCAL_GRAN:
        return "local_morphology"
    if claim["attribute"] == "clinical_function":
        return "function"
    if g == "non_visual":
        return "material_specification"
    return "unclassified"


def pool_8b(claims: list[dict], types: list[str]) -> tuple[dict, dict]:
    """{type: {attribute: {kind, granularity, values (<= 3 by support), claim_ids, tiers}}} from the fixed pool:
    tiers kb_v1 / source_supported / llm_verified, scopes type_typical / type_invariant / variant_specific."""
    short = short_map(types)
    acc: dict[str, dict[str, dict]] = defaultdict(dict)
    log = Counter()
    for c in claims:
        t = short.get(c["instrument_type_id"])
        if t is None:
            log["not_gallery_type"] += 1
            continue
        if c.get("evidence_tier") not in POOL_TIERS:
            log[f"excluded_tier_{c.get('evidence_tier')}"] += 1
            continue
        if c.get("scope") not in SCOPES:
            log[f"excluded_scope_{c.get('scope')}"] += 1
            continue
        k = kind_of(c)
        if k == "unclassified":
            log["excluded_unclassified_granularity"] += 1
            continue
        e = acc[t].setdefault(c["attribute"], {"attribute": c["attribute"], "kind": k, "granularity": c.get("visual_granularity"),
                                               "counts": Counter(), "claim_ids": [], "tiers": Counter()})
        e["counts"][kc._render(c["attribute"], str(c["value"]), c.get("polarity", "present"))] += 1
        e["claim_ids"].append(c["claim_id"])
        e["tiers"][c["evidence_tier"]] += 1
        log[f"kept_{k}"] += 1
    pool = {}
    for t, attrs in acc.items():
        pool[t] = {}
        for a, e in sorted(attrs.items()):
            vals = [v for v, _ in sorted(e["counts"].items(), key=lambda kv: (-kv[1], kv[0]))][:MAX_VALUES]
            pool[t][a] = {"attribute": a, "kind": e["kind"], "granularity": e["granularity"], "values": vals,
                          "present_values": [v for v in vals if not v.startswith("no ")], "claim_ids": e["claim_ids"][:20],
                          "tiers": dict(e["tiers"])}
    return pool, dict(log)


def discriminative(pool: dict, cards: dict, types: list[str], compatible: dict) -> tuple[dict, dict]:
    """Per type: morphology attributes whose present values differ (not compatible) from >= 1 same-family type that also
    has a present value. Missing values never count. -> ({type: {attribute: first differing type}}, log)."""
    import sys
    from pathlib import Path
    kb_src = Path(__file__).resolve().parents[4] / "src"
    if str(kb_src) not in sys.path:
        sys.path.insert(0, str(kb_src))
    from surgir_kb.kb_v2.build import differ
    fam = {t: (cards.get(t) or {}).get("family") for t in types}
    out, n_pairs = {}, 0
    for t in types:
        for a, e in (pool.get(t) or {}).items():
            if e["kind"] not in ("global_morphology", "local_morphology") or not e["present_values"]:
                continue
            for u in sorted(types):
                if u == t or fam.get(u) != fam.get(t) or fam.get(t) is None:
                    continue
                f = (pool.get(u) or {}).get(a)
                if f and f["present_values"] and differ(a, set(e["present_values"]), set(f["present_values"]), compatible):
                    out.setdefault(t, {})[a] = u
                    n_pairs += 1
                    break
    return out, {"types_with_discriminative": len(out), "discriminative_attributes": sum(len(v) for v in out.values())}
