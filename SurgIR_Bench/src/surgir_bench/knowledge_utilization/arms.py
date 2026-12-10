"""Text arms of Phase 8 (protocol sections 5-8). Each arm = per type a list of texts and an aggregation rule.

Aggregations (scoring.py):
  mean_embedding   L2(mean of L2 text embeddings), cosine with the query   (the frozen R13 rule)
  single           one text per type                                       (= mean_embedding of one text)
  sim_mean / sim_max / sim_top3   mean / max / top-3 mean of the query-text cosines (fewer than 3 texts: all of them)
  name_preserving  0.5 * cos(name text) + 0.5 * mean cos(attribute texts) (no attribute text: the name cosine)
"""
from __future__ import annotations

from ..retrieval import knowledge_controls as kc
from ..retrieval import multigranular as mg
from ..retrieval import type_text

ZS_TEMPLATE = "a photo of a surgical instrument called {name}."   # bp1/zeroshot.py TEMPLATE (B06)


def name_text(name: str) -> str:
    return kc.name_text(name)


def attr_text(canon: str, attribute: str, values: list[str], label: str | None = None) -> str:
    return f"a photo of a {canon} with {label or attribute.replace('_', ' ')}: {' or '.join(values)}."


def additions_texts(canon: str, adds: list[dict], r13_labels: bool = False) -> list[str]:
    return [attr_text(canon, a["attribute"], a["values"], type_text._label(a["attribute"]) if r13_labels else None) for a in adds]


def repeat_k1(card: dict, aliases: list[str], n: int) -> list[str]:
    """Control A: n texts repeating the type's own K1 attribute texts cyclically (its name text when it has none)."""
    if n <= 0:
        return []
    attrs = [x["text"] for x in type_text.type_texts(card, aliases) if x["kind"] == "attribute"] or [name_text(card["canonical_name"])]
    return [attrs[i % len(attrs)] for i in range(n)]


def knowledge_version_arms(types, cards, aliases, adds: dict[str, dict]) -> tuple[dict, dict]:
    """Phase 8A. adds: {arm id: {type: additions}} for K02..K06 (K06 rendered with R13 attribute labels).
    -> ({arm: {type: [texts]}}, {arm: per-arm text stats})."""
    arms = {"K00": {t: [ZS_TEMPLATE.format(name=cards[t]["canonical_name"])] for t in types},
            "K01": {t: kc.k1_texts(cards[t], aliases.get(t, [])) for t in types}}
    for arm, a in adds.items():
        lab = arm == "K06"
        arms[arm] = {t: arms["K01"][t] + additions_texts(cards[t]["canonical_name"], a.get(t, []), lab) for t in types}
        arms[f"CA-{arm}"] = {t: arms["K01"][t] + repeat_k1(cards[t], aliases.get(t, []), len(a.get(t, []))) for t in types}
    if "K04" in adds and "K05" in adds:
        both = {}
        for t in types:
            a4 = {x["attribute"]: x for x in adds["K04"].get(t, [])}
            a5 = {x["attribute"]: x for x in adds["K05"].get(t, [])}
            common = sorted(set(a4) & set(a5))
            if common:
                both[t] = common
        for arm, src in (("K04m", "K04"), ("K05m", "K05")):
            a = {x["attribute"]: x for t in types for x in adds[src].get(t, [])}
            arms[arm] = {t: arms["K01"][t] + [attr_text(cards[t]["canonical_name"], x["attribute"], x["values"])
                                                 for x in adds[src].get(t, []) if x["attribute"] in both.get(t, [])] for t in types}
        arms["_matched_types"] = both
    stats = {arm: {"texts": sum(len(v) for v in d.values()), "added_texts": sum(len(v) for v in d.values()) - sum(len(arms["K01"][t]) for t in types)
                   if arm not in ("K00", "K01") else 0, "types_with_additions": sum(1 for t in types if len(d[t]) > len(arms["K01"][t]))}
             for arm, d in arms.items() if not arm.startswith("_")}
    return arms, stats


def visual_selection_arms(types, cards, aliases, pool: dict, disc: dict) -> dict:
    """Phase 8B: T01-T07, M1, M2 from the fixed pool (names / aliases from the KB v1 name dictionary)."""
    out = {k: {} for k in ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "M1", "M2")}
    for t in types:
        canon = cards[t]["canonical_name"]
        n1 = [name_text(canon)]
        n2 = n1 + [name_text(a) for a in aliases.get(t, []) if a and a.lower() != canon.lower()]
        p = pool.get(t, {})
        glob = [attr_text(canon, a, e["values"]) for a, e in p.items() if e["kind"] == "global_morphology"]
        loc = [attr_text(canon, a, e["values"]) for a, e in p.items() if e["kind"] == "local_morphology"]
        fun = [attr_text(canon, a, e["values"], "clinical function") for a, e in p.items() if e["kind"] == "function"]
        d = disc.get(t, {})
        dis = [attr_text(canon, a, p[a]["values"]) for a in sorted(d)]
        con, seen = [], set()                      # one contrast text per differing same-family type (its first attribute)
        for a, u in sorted(d.items()):
            if u in seen:
                continue
            seen.add(u)
            con.append(f"a {canon}, unlike a {cards[u]['canonical_name']}, has {a.replace('_', ' ')}: {' or '.join(p[a]['present_values'])}.")
        out["T01"][t] = n1
        out["T02"][t] = n2
        out["T03"][t] = n2 + glob + loc
        out["T04"][t] = n2 + fun
        out["T05"][t] = n2 + glob + loc + fun
        out["T06"][t] = n2 + dis
        out["T07"][t] = n2 + glob + loc + con
        out["M1"][t] = n2 + glob
        out["M2"][t] = n2 + loc
    return out


def representation_arms(types, cards, aliases, pool: dict, disc: dict, n_tokens) -> tuple[dict, dict]:
    """Phase 8C: per type the text groups of A01-A07 / NP. n_tokens(text) -> int (the encoder's tokenizer).
    -> ({arm: {"agg": rule, "texts": {type: [texts]}, ["name"/"attr": ...]}}, log)."""
    groups = {}
    log = {"compact_attributes_cut": 0, "compact_attributes_kept": 0}
    for t in types:
        canon = cards[t]["canonical_name"]
        names = [name_text(canon)] + [name_text(a) for a in aliases.get(t, []) if a and a.lower() != canon.lower()]
        p = pool.get(t, {})
        morph = [(a, e) for a, e in p.items() if e["kind"] in ("global_morphology", "local_morphology")]
        order = {"macro": 0, "meso": 1, "micro": 2, "fine": 3}
        morph.sort(key=lambda ae: (order.get(ae[1]["granularity"], 9), ae[0]))
        atomic = [attr_text(canon, a, e["values"]) for a, e in morph]
        dis = [attr_text(canon, a, p[a]["values"]) for a in sorted(disc.get(t, {}))]
        compact = f"a photo of a {canon}, a surgical instrument"
        parts = []
        for a, e in morph:
            cand = compact + (" with " if not parts else "; ") + f"{a.replace('_', ' ')}: {' or '.join(e['values'])}"
            if n_tokens(cand + ".") <= 64:
                compact = cand
                parts.append(a)
            else:
                log["compact_attributes_cut"] += 1
        log["compact_attributes_kept"] += len(parts)
        groups[t] = {"names": names, "atomic": atomic, "disc": dis, "compact": compact + "."}
    arms = {"A01": {"agg": "single", "texts": {t: [g["compact"]] for t, g in groups.items()}},
            "A02": {"agg": "mean_embedding", "texts": {t: g["names"] + g["atomic"] for t, g in groups.items()}},
            "A03": {"agg": "sim_mean", "texts": {t: g["names"] + g["atomic"] for t, g in groups.items()}},
            "A04": {"agg": "sim_max", "texts": {t: g["names"] + g["atomic"] for t, g in groups.items()}},
            "A05": {"agg": "sim_top3", "texts": {t: g["names"] + g["atomic"] for t, g in groups.items()}},
            "A06": {"agg": "sim_mean", "texts": {t: g["names"] + g["disc"] for t, g in groups.items()}},
            "A07": {"agg": "sim_top3", "texts": {t: g["names"] + g["disc"] for t, g in groups.items()}},
            "NP": {"agg": "name_preserving", "name": {t: [name_text(cards[t]["canonical_name"])] for t in types},
                   "attr": {t: g["atomic"] for t, g in groups.items()}}}
    arms["NP"]["texts"] = {t: arms["NP"]["name"][t] + arms["NP"]["attr"][t] for t in types}
    return arms, log


def morphology_inventory(card: dict) -> list[dict]:
    return mg.attribute_values(card)
