"""Consolidate the reviewed qwen4-max G3 morphology knowledge into candidate knowledge units (Phase 9A, pre-approval).

Input: the review items (page build), one imported decisions file (its review type is carried through: an AI-assisted
pre-review is never treated as human or expert verification), the consolidation config
(configs/kb_extension_g3/llm_review_consolidation_v1.yaml) and the source facts.

Unit = (G3 type, semantic dimension, canonical value). Rules:
- Duplicates are merged: an item marked `duplicate` adds its facts to the named units as provenance only; scope and counts
  use the facts of accepted primary items, so one piece of knowledge yields at most one candidate text.
- Scope never exceeds the evidence (no unconditional product -> type generalisation): per (type, dimension), >= 2 products
  with one canonical value allow type_typical, >= 2 products with several values allow variant_level, one product allows
  product_level only. The reviewer's scope is capped by that ceiling; a cap, a single-manufacturer type-typical unit and
  an LLM-tagged type statement go to the owner queue instead of being promoted.
- Facts of products whose identity is doubtful (image review uncertain / no, or unconfirmed identity) never count.
- Candidate contrasts: same KB family, same dimension (one part, one granularity), type_typical on both sides, canonical
  values in different exclusive groups of that dimension. Variant-level differences are reported, never counted.
Nothing is written to kb_v1_extended_g3, KB v1 or any index.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .llm_compare import _morph, _norm

SCOPES = ("product_level", "variant_level", "type_typical")
RANK = {s: i for i, s in enumerate(SCOPES)}
AI_SCOPE = {"accept_type_typical": "type_typical", "accept_variant": "variant_level", "accept_product_level": "product_level"}
REVIEW_TYPES = ("ai_assisted_pre_review", "human_review", "expert_review")
IMAGE_NOTE = re.compile(r"核图|图片|图像|原图")
HUMAN_VERIFICATION = ("identity", "attribution", "image")      # the independent human queue; the rest are owner decisions
QUEUE_QUESTIONS = {
    "identity": "支持产品的类型身份待确认：确认该产品是否属于本类型；未确认前其事实不计入。",
    "attribution": "属性归属待确认：确认原字段描述的是哪个部位、哪个维度（例如曲度指杆部还是工作端）。",
    "image": "需要看图确认：审核意见要求用产品图片核对该形态。",
    "unsure": "AI 初审未能决定：需要负责人决定接受、修改或拒绝。",
    "edit_approval": "AI 初审修改了取值：确认更正后的取值仍由原文支持。",
    "external_claim": "审核意见引用了知识库来源之外的证据：该说法不能作为证据，需负责人核实或删除。",
    "schema_conflict": "与 KB v1 既有词表冲突：决定沿用 KB v1 取值还是采用审核意见。",
    "scope_promotion": "审核意见的范围高于证据允许的上限（或只来自一个厂商）：决定是否提升为类型典型。",
    "r13_schema": "该维度在 R13 中没有对应属性：决定是否在 R13 新增属性，或保持不进入 R13（本轮不新增）。",
    "r13_value": "R13 属性已存在，但 KB v1 词表中没有这个取值：确认是否接受新取值。",
}


def _targets(spec) -> list[tuple]:
    if spec and isinstance(spec[0], (list, tuple)):
        return [(s[0], str(s[1]), s[2] if len(s) > 2 else None) for s in spec]
    return [(spec[0], str(spec[1]), spec[2] if len(spec) > 2 else None)]


def map_value(entry: dict, value) -> tuple[list, str | None]:
    """-> ([(dimension, canonical, label)], drop reason or None)."""
    v = _norm(value)
    for k, why in (entry.get("drop") or {}).items():
        if _norm(k) == v:
            return [], why
    for k, why in (entry.get("drop_prefix") or {}).items():
        if v.startswith(_norm(k)):
            return [], why
    m = {_norm(k): s for k, s in (entry.get("map") or {}).items()}
    if v in m:
        return _targets(m[v]), None
    if entry.get("all"):
        return _targets(entry["all"]), None
    return [], "unmapped"


def validate(cfg: dict, items: list[dict], decisions: dict) -> list[str]:
    errs, dims, ids = [], cfg["dimensions"], {i["item_id"] for i in items}
    r13 = Counter(d["r13"] for d in dims.values() if d.get("r13"))
    errs += [f"R13 attribute {a} mapped from {n} dimensions" for a, n in r13.items() if n > 1]
    for i in items:
        iid, e = i["item_id"], cfg["items"].get(i["item_id"])
        dec = (decisions.get(iid) or {}).get("decision")
        if e is None:
            errs.append(f"{iid}: no consolidation entry")
            continue
        role = e.get("role", "primary")
        if dec is None:
            errs.append(f"{iid}: no decision")
        if dec == "reject" and role not in ("duplicate", "excluded"):
            errs.append(f"{iid}: rejected but role {role}")
        if role == "excluded" and dec != "reject":
            errs.append(f"{iid}: excluded without a reject decision")
        if role == "duplicate" and not e.get("of"):
            errs.append(f"{iid}: duplicate without targets")
        errs += [f"{iid}: duplicate target {t} unknown" for t in e.get("of") or [] if t not in ids]
        if dec == "edit" and "ai_scope" not in e:
            errs.append(f"{iid}: edit without ai_scope")
        if dec in AI_SCOPE or dec == "edit" or role == "duplicate":
            for ev in i["evidence"]:
                tg, why = map_value(e, ev["value"])
                if why == "unmapped":
                    errs.append(f"{iid}: value {ev['value']!r} unmapped")
                errs += [f"{iid}: unknown dimension {d}" for d, _, _ in tg if d not in dims]
    errs += [f"{k}: entry for an unknown item" for k in cfg["items"] if k not in ids]
    return errs


def _group(dim_cfg: dict, value: str):
    ex = dim_cfg.get("exclusive")
    if ex == "by_value":
        return value
    for gi, g in enumerate(ex or []):
        if value in [str(x) for x in g]:
            return gi
    return None


def ceiling(n_products: int, n_values: int, product_only: bool = False) -> str:
    if product_only or n_products < 2:
        return "product_level"
    return "type_typical" if n_values == 1 else "variant_level"


def strict_contrasts(scoped: dict, dims: dict, fam: dict) -> dict:
    """scoped: (type, dim) -> {"scope", "values"}. -> {"contrasts": [...], "variant_differences": [...]}"""
    by_dim = defaultdict(dict)
    for (t, d), s in scoped.items():
        by_dim[d][t] = s
    out, var = [], []
    for d, ts in sorted(by_dim.items()):
        dc = dims[d]
        if not dc.get("exclusive"):
            continue
        names = sorted(ts)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if fam.get(a) != fam.get(b):
                    continue
                sa, sb = ts[a], ts[b]
                ga = {_group(dc, v) for v in sa["values"]}
                gb = {_group(dc, v) for v in sb["values"]}
                if None in ga or None in gb or ga & gb:
                    continue
                row = {"type_a": a, "type_b": b, "dimension": d, "values_a": sorted(sa["values"]), "values_b": sorted(sb["values"]),
                       "scope_a": sa["scope"], "scope_b": sb["scope"]}
                if sa["scope"] == sb["scope"] == "type_typical":
                    out.append(row)
                elif "product_level" not in (sa["scope"], sb["scope"]):
                    var.append(row)
    return {"contrasts": out, "variant_differences": var}


def default_units(facts: list[dict], ptype: dict, cfg: dict, doubtful: set[str]) -> dict:
    """Unreviewed facts (rules or raw LLM) -> (type, dim) -> {"scope", "values"} with the attribute_defaults mapping and the
    evidence ceiling only (no review). Used to recount contrasts under the strict logic."""
    dims, amap, lex = cfg["dimensions"], cfg["attribute_defaults"], {_norm(k): str(v) for k, v in cfg["value_lexicon"].items()}
    vals = defaultdict(lambda: defaultdict(set))
    for f in facts:
        t, d = ptype.get(f["product_id"]), amap.get(f["attribute"])
        if not t or not d or not _morph(f) or f["product_id"] in doubtful:
            continue
        v = _norm(f["value"])
        vals[(t, d)][lex.get(v, v.replace(" ", "_"))].add(f["product_id"])
    out = {}
    for k, vs in vals.items():
        prods = set().union(*vs.values())
        out[k] = {"scope": ceiling(len(prods), len(vs), dims[k[1]].get("product_only", False)), "values": set(vs),
                  "n_products": len(prods)}
    return out


def unsupported_words(fact: dict) -> list[str]:
    """Content words of the value found neither in the verbatim quote nor in the source field label."""
    stop = {"a", "an", "the", "of", "and", "with", "or", "to", "at", "in", "on", "for", "handle", "tip", "end", "ended", "working",
            "style", "shaped", "type", "configuration", "s", "x"}

    def stem(w: str) -> str:
        for suf in ("ed", "s"):
            if w.endswith(suf) and len(w) > len(suf) + 2:
                return w[: -len(suf)]
        return w

    src = {stem(w) for w in re.findall(r"[a-z]+", f"{fact.get('supporting_text') or ''} {fact.get('field_label') or ''}".lower())}
    return [w for w in re.findall(r"[a-z]+", str(fact["value"]).lower()) if w not in stop and stem(w) not in src]


def consolidate(items: list[dict], decisions: dict, review_type: str, cfg: dict, facts_by_id: dict, doubtful: set[str],
                fam: dict, type_names: dict, kb_v1_vocab: dict) -> dict:
    if review_type not in REVIEW_TYPES:
        raise ValueError(f"unknown review type {review_type}")
    dims = cfg["dimensions"]
    units, item_rows, dropped = {}, [], []
    for it in items:
        iid, t = it["item_id"], it["type_id"]
        e, d = cfg["items"][iid], decisions[iid]
        dec, role = d["decision"], cfg["items"][iid].get("role", "primary")
        status = ("held" if dec == "unsure" else "excluded" if role == "excluded" else "provenance" if role == "duplicate" else "accepted")
        ai_scope = e.get("ai_scope") if dec == "edit" else AI_SCOPE.get(dec)
        n_used = 0
        for ev in it["evidence"]:
            f = facts_by_id.get(ev["fact_id"], {})
            if status == "excluded":
                dropped.append({"item_id": iid, "fact_id": ev["fact_id"], "reason": e.get("reason", "rejected")})
                continue
            tg, why = map_value(e, ev["value"])
            if ev["product_id"] in doubtful:
                why = "identity_uncertain"
            if why:
                if status != "held" or why == "identity_uncertain":
                    dropped.append({"item_id": iid, "fact_id": ev["fact_id"], "reason": why})
                continue
            n_used += 1
            for dim, canon, label in tg:
                u = units.setdefault((t, dim, canon), {"type_id": t, "type_name": type_names.get(t, t), "dimension": dim, "value": canon,
                                                       "labels": set(), "primary_facts": set(), "provenance_facts": set(), "held_facts": set(),
                                                       "items": defaultdict(set), "ai_scopes": [], "products": set(), "manufacturers": set(),
                                                       "llm_type_statement": False})
                u["items"][status].add(iid)
                if label:
                    u["labels"].add(label)
                if status == "accepted":
                    u["primary_facts"].add(ev["fact_id"])
                    u["products"].add(ev["product_id"])
                    u["manufacturers"].add(ev["product_id"].split(":")[0])
                    u["llm_type_statement"] |= f.get("scope") == "type_statement"
                    if ai_scope:
                        u["ai_scopes"].append(ai_scope)
                elif status == "provenance":
                    u["provenance_facts"].add(ev["fact_id"])
                else:
                    u["held_facts"].add(ev["fact_id"])
        item_rows.append({"item_id": iid, "decision": dec, "role": role, "status": status, "ai_scope": ai_scope,
                          "duplicate_of": e.get("of"), "facts_used": n_used, "n_facts": len(it["evidence"])})
    # scope per (type, dimension) over effective units
    eff = {k: u for k, u in units.items() if u["items"].get("accepted")}
    by_td = defaultdict(list)
    for (t, dim, _), u in eff.items():
        by_td[(t, dim)].append(u)
    scoped = {}
    for (t, dim), us in by_td.items():
        prods = set().union(*(u["products"] for u in us))
        ceil = ceiling(len(prods), len(us), dims[dim].get("product_only", False))
        for u in us:
            proposed = max(u["ai_scopes"], key=RANK.get) if u["ai_scopes"] else "product_level"
            u["ceiling"] = ceil
            u["proposed_scope"] = proposed
            u["scope"] = min(proposed, ceil, key=RANK.get)
            u["capped"] = RANK[proposed] > RANK[ceil]
            u["single_manufacturer"] = len(set().union(*(x["manufacturers"] for x in us))) == 1
        top = min((u["scope"] for u in us), key=RANK.get)
        scoped[(t, dim)] = {"scope": top, "values": {u["value"] for u in us}, "n_products": len(prods)}
    for k, u in units.items():
        if k not in eff:
            u["scope"] = None
            u["status"] = "held" if u["items"].get("held") else "provenance_only"
        else:
            u["status"] = "effective"
    # R13 suggestions (existing attributes only) and candidate texts (one per type and R13 attribute)
    texts = {}
    for (t, dim), s in scoped.items():
        dc = dims[dim]
        if not dc.get("r13") or dc.get("product_only") or s["scope"] == "product_level":
            continue
        a = dc["r13"]
        vmap = (cfg.get("r13_values") or {}).get(dim, {})
        us = sorted(by_td[(t, dim)], key=lambda u: (-len(u["products"]), u["value"]))
        rvals = [str(vmap.get(u["value"], u["value"])) for u in us][:3]
        for u in us:
            u["r13_attribute"] = a
            u["r13_value"] = str(vmap.get(u["value"], u["value"]))
            u["r13_value_in_kb_v1"] = u["r13_value"] in kb_v1_vocab.get(a, set())
        label = a.replace("_deg", " in degrees").replace("_", " ")
        texts[(t, a)] = {"type_id": t, "r13_attribute": a, "scope": s["scope"],
                         "text": f"a photo of a {type_names.get(t, t)} with {label}: {' or '.join(v.replace('_', ' ') for v in rvals)}."}
    con = strict_contrasts({k: v for k, v in scoped.items() if v["scope"] != "product_level"}, dims, fam)
    return {"review_type": review_type, "units": units, "items": item_rows, "dropped": dropped, "scoped": scoped,
            "texts": texts, "contrasts": con}


def build_queue(items: list[dict], decisions: dict, cfg: dict, result: dict, doubtful: set[str]) -> list[dict]:
    q = []
    for it in items:
        iid, e, d = it["item_id"], cfg["items"][it["item_id"]], decisions[it["item_id"]]
        cats = list(e.get("queue") or [])
        if IMAGE_NOTE.search(d.get("note") or ""):
            cats.append("image")
        if any(ev["product_id"] in doubtful for ev in it["evidence"]):
            cats.append("identity")
        if d["decision"] == "unsure":
            cats.append("unsure")
        if d["decision"] == "edit":
            cats.append("edit_approval")
        for c in dict.fromkeys(cats):
            q.append({"category": c, "item_id": iid, "type_id": it["type_id"], "attribute": it["attribute"], "ai_decision": d["decision"],
                      "question": QUEUE_QUESTIONS[c], "why": e.get("why"), "ai_note": d.get("note"),
                      "doubtful_products": sorted({ev["product_id"] for ev in it["evidence"] if ev["product_id"] in doubtful})})
    dims = cfg["dimensions"]
    unmapped = defaultdict(set)
    new_vals = defaultdict(set)
    for (t, dim, v), u in result["units"].items():
        if u["status"] != "effective":
            continue
        if u["capped"] or (u["scope"] == "type_typical" and u["single_manufacturer"]):
            why = (f"审核意见 {u['proposed_scope']}，证据上限 {u['ceiling']}" if u["capped"] else "类型典型只来自一个厂商")
            if u["llm_type_statement"]:
                why += "；有 LLM 标注的厂商类型陈述（该标注不可靠，需核实）"
            q.append({"category": "scope_promotion", "unit": f"{t}::{dim}={v}", "type_id": t, "question": QUEUE_QUESTIONS["scope_promotion"],
                      "why": why, "items": sorted(u["items"]["accepted"]), "n_products": len(u["products"]),
                      "manufacturers": sorted(u["manufacturers"])})
        if u["scope"] != "product_level" and not dims[dim].get("r13") and not dims[dim].get("product_only"):
            unmapped[dim].add(t)
        if u.get("r13_attribute") and not u.get("r13_value_in_kb_v1"):
            new_vals[(u["r13_attribute"], u["r13_value"])].add(t)
    for dim, ts in sorted(unmapped.items()):
        q.append({"category": "r13_schema", "dimension": dim, "types": sorted(ts), "question": QUEUE_QUESTIONS["r13_schema"]})
    for (a, v), ts in sorted(new_vals.items()):
        q.append({"category": "r13_value", "r13_attribute": a, "value": v, "types": sorted(ts), "question": QUEUE_QUESTIONS["r13_value"]})
    for n, row in enumerate(q, 1):
        row["queue_id"] = f"q{n:03d}"
        row["queue"] = "human_verification" if row["category"] in HUMAN_VERIFICATION else "owner_decision"
    return q


def strict_side(scoped: dict, dims: dict, fam: dict) -> dict:
    con = strict_contrasts({k: v for k, v in scoped.items() if v["scope"] != "product_level"}, dims, fam)
    disc = {(c["type_a"], c["dimension"]) for c in con["contrasts"]} | {(c["type_b"], c["dimension"]) for c in con["contrasts"]}
    return {"type_dimension_pairs": len(scoped), "types": len({t for t, _ in scoped}),
            "type_typical": sum(v["scope"] == "type_typical" for v in scoped.values()),
            "variant_level": sum(v["scope"] == "variant_level" for v in scoped.values()),
            "product_level": sum(v["scope"] == "product_level" for v in scoped.values()),
            "discriminative_type_dimensions": len(disc), "contrasts": len(con["contrasts"]),
            "contrast_type_pairs": len({(c["type_a"], c["type_b"]) for c in con["contrasts"]}),
            "variant_level_differences": len(con["variant_differences"])}


def summarize(items: list[dict], result: dict, rules_scoped: dict, raw_scoped: dict, dims: dict, fam: dict) -> dict:
    eff = [u for u in result["units"].values() if u["status"] == "effective"]
    non_product = [u for u in eff if u["scope"] != "product_level"]
    by_scope = Counter(u["scope"] for u in eff)
    side = lambda s: strict_side(s, dims, fam)  # noqa: E731
    rev = side(result["scoped"])
    disc_rev = {(c["type_a"], c["dimension"]) for c in result["contrasts"]["contrasts"]} | \
               {(c["type_b"], c["dimension"]) for c in result["contrasts"]["contrasts"]}
    return {"review_type": result["review_type"],
            "items": dict(Counter(r["status"] for r in result["items"])),
            "decisions": dict(Counter(r["decision"] for r in result["items"])),
            "units_effective": len(eff), "units_held": sum(u["status"] == "held" for u in result["units"].values()),
            "units_by_scope": dict(by_scope), "units_capped": sum(u["capped"] for u in eff),
            "effective_facts": len(set().union(*(u["primary_facts"] for u in eff))) if eff else 0,
            "provenance_facts": len(set().union(*(u["provenance_facts"] for u in result["units"].values()))),
            "dropped_facts": dict(Counter(x["reason"] for x in result["dropped"])),
            "types_with_effective_unit": len({u["type_id"] for u in eff}),
            "types_with_type_or_variant_unit": len({u["type_id"] for u in non_product}),
            "types_with_r13_candidate_text": len({t for t, _ in result["texts"]}),
            "r13_candidate_texts": len(result["texts"]),
            "r13_unmapped_effective_units": sum(1 for u in non_product if not u.get("r13_attribute")),
            "discriminative_type_dimensions": len(disc_rev), "contrasts": result["contrasts"]["contrasts"],
            "variant_level_differences": result["contrasts"]["variant_differences"], "direct_contrasts": 0,
            "strict_logic": {"rules": side(rules_scoped), "llm_raw": side(raw_scoped), "llm_reviewed": rev}}
