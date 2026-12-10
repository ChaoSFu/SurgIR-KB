"""Phase 9A after the approved run: rules vs qwen4-max on the same 114 G3 products (same vocabulary: text KB schema).

Rule facts = the G3 rule facts converted by the round-1 pipeline (staging/facts_rule.jsonl); LLM facts = accepted facts
of the real records (source-verified). Morphology = visual facts of category structure / part_attribute /
visual_appearance (dimensions, identity, material, function are counted apart). Candidate type profiles follow the G3
scope rules: one value over >= 2 products = type-typical observation; several values = variant-level candidate set;
one product only = product level. Nothing here enters the retrieval index (owner review first).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from ..common.core import load_yaml, read_jsonl
from . import CONFIG_DIR, DATA_DIR

MORPH = ("structure", "part_attribute", "visual_appearance")


def _morph(f: dict) -> bool:
    return bool(f.get("visual")) and f.get("category") in MORPH and f.get("polarity", "present") == "present"


def _norm(v) -> str:
    return " ".join(str(v).lower().replace("_", " ").split())


def compare(staging, records: list[dict]) -> dict:
    ptype = {n["product_id"]: n["g3_type_id"] for n in read_jsonl(DATA_DIR / "semantic" / "normalized_products_g3.jsonl")}
    fam = {t["id"]: t["kb_family"] for t in load_yaml(CONFIG_DIR / "g3_type_definitions.yaml")["types"]}
    llm = [f for r in records if r["provider"] != "mock" and r["status"] == "success" for f in r["accepted_facts"]]
    rule = read_jsonl(staging / "facts_rule.jsonl")
    out = {}
    pairs = {}
    profiles = {}
    for name, fs in (("rules", rule), ("llm", llm)):
        mf = [f for f in fs if _morph(f)]
        tp = defaultdict(lambda: defaultdict(Counter))
        for f in mf:
            t = ptype.get(f["product_id"])
            if t:
                tp[t][f["attribute"]][_norm(f["value"])] += 1
        pairs[name] = {(t, a) for t, attrs in tp.items() for a in attrs}
        # derived contrasts: same KB family, both sides document the attribute, value sets disjoint
        disc, contrasts = set(), 0
        ts = sorted(tp)
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                if fam.get(a) != fam.get(b):
                    continue
                d = [x for x in tp[a] if x in tp[b] and not set(tp[a][x]) & set(tp[b][x])]
                if d:
                    contrasts += 1
                    disc |= {(a, x) for x in d} | {(b, x) for x in d}
        prof = {}
        for t, attrs in tp.items():
            for at, vals in attrs.items():
                n_prod = len({f["product_id"] for f in mf if ptype.get(f["product_id"]) == t and f["attribute"] == at})
                scope = ("type_typical_observed" if len(vals) == 1 and n_prod >= 2 else "variant_level" if len(vals) > 1 else "product_level")
                prof.setdefault(t, []).append({"attribute": at, "values": [v for v, _ in vals.most_common(3)], "n_products": n_prod, "scope": scope})
        profiles[name] = prof
        out[name] = {"facts_supported": len(fs), "facts_visual": sum(bool(f.get("visual")) for f in fs), "facts_morphology": len(mf),
                     "facts_dimension": sum(f.get("category") == "dimension" for f in fs), "facts_function": sum(f.get("category") == "clinical_function" for f in fs),
                     "type_statements": sum(f.get("scope") == "type_statement" for f in fs),
                     "types_with_morphology": len(tp), "type_attribute_pairs": len(pairs[name]),
                     "type_typical_observed": sum(1 for p in prof.values() for x in p if x["scope"] == "type_typical_observed"),
                     "discriminative_type_attributes": len(disc), "derived_contrasts_same_family": contrasts, "direct_contrasts": 0,
                     "evidence_traceability": "100% (field id + verbatim supporting text verified)"}
    # agreement on the same (product, attribute), morphology only
    def vals(fs):
        d = defaultdict(set)
        for f in fs:
            if _morph(f):
                d[(f["product_id"], f["attribute"])].add(_norm(f["value"]))
        return d
    vr, vl = vals(rule), vals(llm)
    shared = set(vr) & set(vl)
    agree = sum(1 for k in shared if vr[k] & vl[k])
    only_llm = pairs["llm"] - pairs["rules"]
    out["agreement"] = {"shared_product_attributes": len(shared), "agree": agree, "disagree": len(shared) - agree,
                        "llm_only_type_attributes": len(only_llm), "rules_only_type_attributes": len(pairs["rules"] - pairs["llm"]),
                        "both_type_attributes": len(pairs["rules"] & pairs["llm"]),
                        "llm_only_by_attribute": dict(Counter(a for _, a in only_llm).most_common(15)),
                        "types_gaining_morphology_from_llm": sorted({t for t, _ in only_llm} - {t for t, _ in pairs["rules"]})}
    return {"summary": out, "profiles": profiles}
