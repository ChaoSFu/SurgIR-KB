"""Part-level candidate knowledge index of Phase 12 (V2K), built from existing knowledge only (no new fact, no LLM call).

Sources: the KB v1 attribute index (Phase 10B.3), KB v3 educational facts (rule and qwen4-max extractions of the allowed
sources), and KB v1.2 (Phase 11A.2 reviewed attributes). Every fact keeps its level:
  type / type_consensus  type-level statement, or all documented products agree     -> matched (weight 1)
  variant               variant-dependent                                           -> matched as support (weight 0.5)
  product / manufacturer one product, SKU or manufacturer                           -> indexed, never matched
  non_visual             use, size, material ...                                    -> indexed, never matched
Absent knowledge is never read as an absent attribute. Texts are template phrases (vocab.render): no source wording, no class
name except in the K00 name text.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

from . import vocab as V

INDEX_VERSION = "v2k_kindex_v1"
MATCH_LEVELS = {"type": 1.0, "type_consensus": 1.0, "variant": 0.5}
KB1_LEVEL = {"TYPE_STATEMENT": "type", "PRODUCT_CONSENSUS": "type_consensus", "VARIANT": "variant", "MANUFACTURER": "manufacturer"}
KB3_LEVEL = {"type_typical": "type", "type_invariant": "type", "variant_specific": "variant", "product_specific": "product", "sku_specific": "product"}
KB12_VALUES = {"teeth_present": ("working_end", "tip_teeth", "present"), "no_teeth": ("working_end", "tip_teeth", "absent"),
               "full_jaw_length": ("working_end", "serration_extent", "full_length"),
               "distal_half_only": ("working_end", "serration_extent", "partial"),
               "widened_fenestrated": ("working_end", "fenestration", "present"),
               "narrow_not_fenestrated": ("working_end", "fenestration", "absent")}
KB12_MATCH_ROLES = {"primary_typical", "primary_supportive", "conditional_supportive"}


def _fact(type_id, part, attribute, value, vocab_attr, level, source, ids, visual=True, note=None) -> dict:
    v = str(value).strip().lower()[:80] if value is not None else None
    text = V.render(part, vocab_attr, v) if vocab_attr and v else f"{part.replace('_', ' ')} {str(attribute).replace('_', ' ')}: {v}"
    if level == "variant":
        text += " (some variants)"
    return {"type_id": type_id, "part": part, "attribute": vocab_attr or attribute, "kb_attribute": attribute, "value": v, "vocab": bool(vocab_attr),
            "level": level, "source": source, "ids": sorted(set(ids or []))[:8], "visual": visual, "text": text, "note": note}


def from_kb1(rows: list[dict]) -> list[dict]:
    out = []
    for x in rows:
        a, t = x["attribute"], x["type_id"]
        lvl = KB1_LEVEL.get(x["scope"], "product")
        if a in V.KB1_NON_VISUAL:
            out += [_fact(t, "overall", a, v, None, "non_visual", "kb1", x.get("fact_ids"), visual=False) for v in x["values"]]
        elif a in V.KB1_MANUFACTURER_SPECIFIC:
            out += [_fact(t, "working_end", a, v, None, "manufacturer", "kb1", x.get("fact_ids")) for v in x["values"]]
        elif a in V.KB1_MAP:
            part, att, vm = V.KB1_MAP[a]
            for v in x["values"]:
                nv = vm.get(str(v).lower())
                out.append(_fact(t, part, a, nv or v, att if nv else None, lvl, "kb1", x.get("fact_ids")))
        elif a in V.KB1_TEXT_PART:
            out += [_fact(t, V.KB1_TEXT_PART[a], a, v, None, lvl, "kb1", x.get("fact_ids")) for v in x["values"]]
    return out


def from_kb3(rows: list[dict], source: str) -> list[dict]:
    out = []
    for x in rows:
        for t0 in x.get("instrument_type_ids") or []:
            t = t0 if str(t0).startswith("type:") else f"type:{t0}"         # KB v3 stores bare type ids
            lvl = KB3_LEVEL.get(x.get("attribute_scope"), "product")
            a = x["attribute"]
            if a in V.KB3_NON_VISUAL or x.get("visual") is False:
                out.append(_fact(t, "overall", a, x.get("value"), None, "non_visual", source, [x["fact_id"]], visual=False))
                continue
            n = V.norm_kb3(a, x.get("value"), x.get("polarity"))
            if n is None:
                continue
            part, att, nv = n
            val = nv if (att and nv) else (("not " if x.get("polarity") == "absent" else "") + str(x.get("value") or ""))
            out.append(_fact(t, part, a, val, att if (att and nv) else None, lvl, source, [x["fact_id"]]))
    return out


def from_kb12(cards: list[dict]) -> list[dict]:
    """KB v1.2 attributes: value_to_candidate gives the candidate a reviewed value supports (role kept, never upgraded)."""
    out = []
    for c in cards:
        side = {"a": c["candidate_a_kb_types"], "b": c["candidate_b_kb_types"]}
        for x in c.get("discriminative_attributes", []):
            role = x.get("role_v12")
            for val, s in (x.get("value_to_candidate") or {}).items():
                for t in side.get(s, []):
                    m = KB12_VALUES.get(val)
                    lvl = "type" if role in KB12_MATCH_ROLES else "variant"
                    if m:
                        out.append(_fact(t, m[0], x.get("attribute_name"), m[2], m[1], lvl, "kb12", [x.get("attribute_sha256")],
                                         note=f"{c['pair_id']} role {role}" + ("; 11B: does not fit the dataset's Kelly (historical diagnostic)" if c["pair_id"] == "P03" else "")))
                    else:
                        out.append(_fact(t, "working_end", x.get("attribute_name"), val, None, lvl, "kb12", [x.get("attribute_sha256")],
                                         note=f"{c['pair_id']} role {role}"))
    return out


def dedupe(facts: list[dict]) -> list[dict]:
    """One fact per (type, part, attribute, value, level); sources and ids are merged."""
    by = {}
    for f in facts:
        k = (f["type_id"], f["part"], f["attribute"], f["value"], f["level"])
        if k in by:
            g = by[k]
            g["source"] = "+".join(sorted(set(g["source"].split("+")) | {f["source"]}))
            g["ids"] = sorted(set(g["ids"]) | set(f["ids"]))[:8]
        else:
            by[k] = dict(f)
    return sorted(by.values(), key=lambda f: (f["type_id"], V.PARTS.index(f["part"]) if f["part"] in V.PARTS else 9, f["attribute"], str(f["value"])))


def build(kb1: list[dict], kb3: dict[str, list[dict]], kb12: list[dict], type_cards: list[dict], types: list[str]) -> dict:
    facts = from_kb1(kb1) + [f for src, rows in kb3.items() for f in from_kb3(rows, src)] + from_kb12(kb12)
    facts = [f for f in dedupe(facts) if f["type_id"] in set(types)]
    cards = {c["instrument_type_id"]: c for c in type_cards}
    fn = defaultdict(list)
    for f in [f for f in from_kb3([r for rows in kb3.values() for r in rows], "kb3") if f["kb_attribute"] == "clinical_function"]:
        fn[f["type_id"]].append(f["value"])
    idx = {}
    for t in types:
        c = cards.get(t, {})
        ft = [f for f in facts if f["type_id"] == t]
        idx[t] = {"type_id": t, "name": c.get("canonical_name", t), "aliases": sorted(set(c.get("aliases") or [])), "family": c.get("family_name"),
                  "facts": ft, "functions": sorted(set(v for v in fn.get(t, []) if v))[:6]}
    return {"version": INDEX_VERSION, "vocab": V.VOCAB_VERSION, "types": idx}


def matchable(f: dict) -> bool:
    return f["visual"] and f["level"] in MATCH_LEVELS


def eval_knowledge(index: dict, eval_type: str, members: list[str]) -> dict:
    """Knowledge of an evaluation type = the union of its KB members (merged types), with the member recorded."""
    facts = []
    for t in members:
        facts += [{**f, "member": t} for f in index["types"].get(t, {}).get("facts", [])]
    names = [n for t in members for n in [index["types"].get(t, {}).get("name", t), *index["types"].get(t, {}).get("aliases", [])]]
    fam = next((index["types"][t]["family"] for t in members if index["types"].get(t, {}).get("family")), None)
    fun = sorted({v for t in members for v in index["types"].get(t, {}).get("functions", [])})
    return {"eval_type": eval_type, "members": members, "facts": facts, "names": names, "family": fam, "functions": fun}


def texts(k: dict) -> dict:
    """K00 names, K01 general (family + documented use, no name), K02 flat visual, K03 per part (matchable facts only)."""
    vis = [f for f in k["facts"] if matchable(f)]
    parts = {p: sorted({f["text"] for f in vis if f["part"] == p}) for p in V.PARTS}
    flat = sorted({f["text"] for f in vis})
    gen = ([f"a {k['family'].lower()}"] if k.get("family") else []) + [f"used for {v}" for v in k.get("functions", [])]
    return {"K00": "; ".join(dict.fromkeys(n.lower() for n in k["names"])), "K01": "; ".join(gen), "K02": "; ".join(flat),
            "K03": {p: "; ".join(v) for p, v in parts.items() if v}}


def structured(k: dict) -> dict:
    """{(part, attribute): {value: weight}} of the matchable vocab facts (variant 0.5, type 1; the max per value)."""
    out = defaultdict(dict)
    for f in k["facts"]:
        if matchable(f) and f["vocab"] and f["value"] not in V.NON_EVIDENCE:
            key = (f["part"], f["attribute"])
            out[key][f["value"]] = max(out[key].get(f["value"], 0.0), MATCH_LEVELS[f["level"]])
    return dict(out)


def index_hash(index: dict) -> str:
    return hashlib.sha256(json.dumps(index, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def audit(index: dict, types: list[str]) -> dict:
    per_part, per_level, per_type = Counter(), Counter(), {}
    for t in types:
        fs = index["types"][t]["facts"]
        per_type[t] = sum(matchable(f) for f in fs)
        for p in V.PARTS:
            per_part[p] += any(matchable(f) and f["part"] == p for f in fs)
        for f in fs:
            per_level[f["level"]] += 1
    n = len(types)
    return {"n_types": n, "types_with_matchable_knowledge_per_part": {p: per_part[p] for p in V.PARTS},
            "part_coverage": {p: round(per_part[p] / n, 4) for p in V.PARTS}, "facts_by_level": dict(per_level),
            "type_level_share": round((per_level["type"] + per_level["type_consensus"]) / max(1, sum(per_level.values())), 4),
            "matchable_facts_per_type": {"min": min(per_type.values()), "median": sorted(per_type.values())[n // 2], "max": max(per_type.values()),
                                         "zero": sorted(t for t, v in per_type.items() if v == 0)}}
