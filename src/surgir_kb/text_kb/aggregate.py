"""Name normalisation and three-level aggregation (family -> instrument type -> variant) over verified facts.

Rules (no silent merging, no over-generalisation):
* type assignment and canonical names come from the version-managed SurgIR-KB taxonomy (configs/taxonomy.yaml,
  rule-matched); LLM-proposed type names / aliases are recorded for review, never auto-verified;
* variant = instrument type + the full signature of variant-defining attributes (explicit value, or unknown);
  products merge only if every variant attribute is identical (unknown matches only unknown); lengths are
  compared on the manufacturer's own nominal value (180 mm and 7 in are NOT merged);
* type-level 'type_common' needs >= 2 manufacturers agreeing with no dissent; a value documented by one
  manufacturer only stays 'manufacturer_specific'; differing values of variant attributes are 'variable'
  (intra-type variation), of other attributes 'conflicting' (-> unresolved_conflicts, all source facts kept);
* LLM statements with scope type_statement are listed separately with their product / fact ids.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from ..common.core import config_file, load_yaml, short_hash
from .schema import (AttributeSummary, FamilyCard, ProductCard, SourceDocument, TextFact, TypeCard, VariantCard)
from .vocabulary import Vocab, canon_text

GROUP_NAMES = {"forceps": "Forceps", "clamps": "Clamps", "scissors": "Scissors", "needle_holders": "Needle Holders",
               "retractors": "Retractors", "scalpel_handles": "Scalpel Handles", "hooks": "Hooks", "probes": "Probes",
               "specula": "Specula", "cannulas": "Cannulas", "elevators": "Elevators / Raspatories", "measuring": "Measuring Instruments",
               "orthopaedics": "Orthopaedic Instruments"}
SUMMARY_SKIP = {"instrument_family", "instrument_type", "alias", "eponym", "manufacturer_category", "manufacturer_type",
                "manufacturer_line", "clinical_function"}


def taxonomy() -> dict:
    t = load_yaml(config_file("taxonomy.yaml"))
    types = {f"type:{x['id']}": x for x in t["types"]}
    return {"version": t.get("version"), "families": t["families"], "types": types}


def family_id_of(tax: dict, family: str | None) -> str | None:
    if not family or family not in tax["families"]:
        return None
    return f"family.{tax['families'][family]['group']}"


def type_card_id(type_id: str) -> str:
    return "type." + type_id.split(":", 1)[1]


def display(attribute: str, value) -> str:
    v = str(value)
    neg = {"non_locking": "non-locking", "non_toothed": "non-toothed", "without_tc_inserts": "without tungsten carbide inserts",
           "with_tc_inserts": "with tungsten carbide inserts", "non_fenestrated": "non-fenestrated", "no_tying_platform": "without tying platform"}
    if v in neg:
        return neg[v]
    if isinstance(value, float):
        return f"{value:g}"
    return v.replace("_", " ")


def length_label(facts: list[TextFact]) -> tuple[str | None, list[float]]:
    """Primary nominal length of one product: the manufacturer's metric statement if any, else the inch statement."""
    lens = [f for f in facts if f.attribute == "overall_length" and f.scope == "product"]
    metric = sorted({round(f.normalized_value, 1) for f in lens if f.original_unit in ("mm", "cm")})
    if metric:
        return ("/".join(f"{x:g} mm" for x in metric) if len(metric) > 1 else f"{metric[0]:g} mm"), metric
    inch = sorted({float(f.original_value) for f in lens if f.original_unit == "inch"})
    if inch:
        return ("/".join(f"{x:g} in" for x in inch)), [round(x * 25.4, 1) for x in inch]
    return None, []


def vnorm(value) -> str | float | int:
    """Comparison key for free-text values: case, spacing, 'No.'/'#'/'size' prefixes and '1 x 2' vs '1x2' do not
    create a different value. Numbers and enum codes pass through unchanged."""
    import re
    if not isinstance(value, str):
        return value
    s = canon_text(value).replace("_", " ")
    s = re.sub(r"\([^)]*\)", " ", s)                                   # explanatory parentheses
    s = re.sub(r"^(no\.\s*|no\s+(?=\d)|nr\.?\s*|number\s+|#\s*|size\s+|fig\.\s*)", "", s)   # word-bounded ('non...' kept)
    s = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d)", "x", s)
    s = re.sub(r"\s+(teeth|tooth|prongs?|tines?)$", "", s)               # '2x3 teeth' == '2x3'
    s = re.sub(r"\s*(°|deg(ree)?s?)$", "", s)
    s = re.sub(r"[.;,]+$", "", s).strip()
    try:
        return float(s)                                                    # '45 °' == 45.0
    except ValueError:
        pass
    return s.replace(" ", "_") if re.fullmatch(r"[a-z_ ]+", s) else s


def collapse_specific(vals: set) -> set:
    """A value that is a less specific form of another value of the same product is not a conflict:
    'blunt' vs 'blunt/blunt', 'curved' vs 'curved_sideways' -> keep the more specific one."""
    vs = {str(v) for v in vals}
    keep = {v for v in vs if not any(w != v and (w.startswith(v + "_") or w.startswith(v + "/")) for w in vs)}
    return {v for v in vals if str(v) in keep}


def product_states(facts: list[TextFact], vocab: Vocab) -> dict[str, set]:
    st = defaultdict(set)
    for f in facts:
        if f.attribute == "overall_length" or f.attribute.startswith("other:"):   # product + type_statement scope (own page)
            continue
        st[f.attribute].add(vnorm(f.value))
    for a in list(st):
        st[a] = collapse_specific(st[a])
    lab, _ = length_label(facts)
    if lab:
        st["overall_length"].add(lab)
    return st


def variant_signature(states: dict[str, set], vocab: Vocab) -> dict:
    sig = {}
    for a, vals in states.items():
        if not (vocab.spec(a) or {}).get("variant"):
            continue
        sig[a] = sorted(map(str, vals))[0] if len(vals) == 1 else "__conflict__:" + "|".join(sorted(map(str, vals)))
    return dict(sorted(sig.items()))


def summarise(attribute: str, part: str, per_product: dict[str, set], manuf: dict[str, str], fact_ids: dict[str, list[str]],
              is_variant_attr: bool) -> AttributeSummary:
    known = {p: v for p, v in per_product.items() if v}
    counts = Counter(str(x) for v in known.values() for x in v)
    mans = sorted({manuf[p] for p in known})
    distinct = set(counts)
    if len(distinct) == 1:
        status = "type_common" if len(mans) >= 2 and len(known) >= 2 else ("manufacturer_specific" if len(known) >= 2 else "single_product")
        supporting = len(known)
        conflicting = 0
    else:
        status = "variable" if is_variant_attr else "conflicting"
        top = counts.most_common(1)[0][0]
        supporting = sum(1 for v in known.values() if top in map(str, v))
        conflicting = len(known) - supporting
    return AttributeSummary(attribute=attribute, part=part, values=dict(counts.most_common()), status=status, n_products_known=len(known),
                            n_products_supporting=supporting, n_products_conflicting=conflicting, n_products_total=len(per_product),
                            manufacturers=mans, supporting_fact_ids=sorted({i for p in known for i in fact_ids.get(p, [])}),
                            supporting_product_ids=sorted(known))


def aggregate(docs: list[SourceDocument], facts: list[TextFact], vocab: Vocab) -> dict:
    tax = taxonomy()
    by_prod = defaultdict(list)
    for f in facts:
        by_prod[f.product_id].append(f)
    docs_by = {d.product_id: d for d in docs}
    review, conflicts = [], []

    # ------------------------------------------------------------------ products + variants
    product_cards, variant_members = {}, defaultdict(list)
    states_by_prod = {}
    for d in docs:
        fs = by_prod.get(d.product_id, [])
        st = product_states(fs, vocab)
        states_by_prod[d.product_id] = st
        fam = family_id_of(tax, d.family_id)
        tid = d.canonical_type_id
        sig = variant_signature(st, vocab)
        vid = None
        if tid:
            vid = f"variant.{tid.split(':', 1)[1]}.{short_hash(tid, sorted(sig.items()), n=10)}"
            variant_members[vid].append(d.product_id)
        _, metric = length_label(fs)
        multi = {a: {str(v) for v in vals} for a, vals in st.items()
                 if len(vals) > 1 and a != "overall_length" and not (vocab.spec(a) or {}).get("multi_valued")
                 and (vocab.spec(a) or {}).get("type") in ("enum", "number", "count")}      # free text describes, cannot contradict
        if len(metric) > 1:
            multi["overall_length"] = {f"{x:g} mm" for x in metric}
        for a, vals in multi.items():
            if True:
                fids = [f.fact_id for f in fs if f.attribute == a]
                conflicts.append({"conflict_id": "conflict:" + short_hash(d.product_id, a, n=12), "level": "product", "product_id": d.product_id,
                                  "instrument_type_id": tid, "attribute": a,
                                  "values": [{"value": v, "fact_ids": [f.fact_id for f in fs if f.attribute == a and _vkey(f) == v],
                                              "sources": sorted({f"{f.field_label}@{f.locator}" for f in fs if f.attribute == a and _vkey(f) == v})}
                                             for v in sorted(vals)],
                                  "status": "unresolved", "note": "one product, several values (different sources / fields); all facts kept",
                                  "n_fact_ids": len(fids)})
        cat = lambda c: [_fact_view(f) for f in fs if f.category in c]   # noqa: E731
        llm_type = next((f for f in fs if f.attribute == "instrument_type"), None)
        if llm_type and tid:
            agree = _name_matches_type(str(llm_type.value), tax["types"].get(tid, {}))
            if not agree:
                review.append({"kind": "llm_type_disagrees_with_taxonomy", "product_id": d.product_id, "taxonomy_type": tid,
                               "llm_type": llm_type.value, "fact_id": llm_type.fact_id, "priority": 2})
        product_cards[d.product_id] = ProductCard(
            card_id=f"product.{d.product_id}", product_id=d.product_id, manufacturer=d.manufacturer, sku=d.sku, original_name=d.original_name,
            family_id=fam, canonical_type=tax["types"].get(tid, {}).get("name") if tid else None, instrument_type_id=type_card_id(tid) if tid else None,
            variant_id=vid, variant_attributes=[{"attribute": a, "value": v} for a, v in sig.items()],
            aliases=[_fact_view(f) for f in fs if f.attribute == "alias"], visual_features=cat({"visual_appearance", "structure"}),
            part_attributes=cat({"part_attribute", "material"}), dimensions=cat({"dimension"}),
            clinical_function=next((_fact_view(f) for f in fs if f.attribute == "clinical_function"), None),
            source_facts=sorted(f.fact_id for f in fs),
            source_refs=[{"source_ref_id": a, "url": b or None, "pdf_filename": c or None, "page": p or None}
                         for a, b, c, p in sorted({(x.source_ref_id, x.url or "", x.pdf_filename or "", x.page or 0) for x in d.fields})],
            reference_image_ids=d.image_ids, review_status="pending")
        if not tid:
            review.append({"kind": "product_without_instrument_type", "product_id": d.product_id, "family_id": fam,
                           "mapping_status": d.type_mapping_status, "priority": 3})

    # ------------------------------------------------------------------ variant cards
    variant_cards = {}
    for vid, pids in variant_members.items():
        tid = docs_by[pids[0]].canonical_type_id
        sig = {a["attribute"]: a["value"] for a in product_cards[pids[0]].variant_attributes}
        fam = product_cards[pids[0]].family_id or "family.unassigned"
        tname = tax["types"][tid]["name"]
        sig_fact_ids = sorted({f.fact_id for p in pids for f in by_prod.get(p, []) if f.attribute in sig})
        vis = [_fact_view(f) for p in pids for f in by_prod.get(p, []) if f.visual and f.category in ("visual_appearance", "structure")
               and f.attribute not in sig]
        def part_name(a, v):
            kind = (vocab.spec(a) or {}).get("type")
            return display(a, v) if kind == "enum" or a in ("tip_shape", "overall_length") else f"{a.replace('_', ' ')} {display(a, v)}"
        name = tname + (", " + ", ".join(part_name(a, v) for a, v in sig.items() if not str(v).startswith("__conflict__"))
                        if sig else " (no variant attributes documented)")
        variant_cards[vid] = VariantCard(
            card_id=vid, family_id=fam, instrument_type_id=type_card_id(tid), canonical_name=name, variant_signature=sig,
            variant_attributes=[{"attribute": a, "value": v, "part": (vocab.spec(a) or {}).get("part")} for a, v in sig.items()],
            visual_features=_dedupe_views(vis), product_ids=sorted(pids), manufacturers=sorted({docs_by[p].manufacturer for p in pids}),
            reference_image_ids=[i for p in sorted(pids) for i in docs_by[p].image_ids][:20], supporting_fact_ids=sig_fact_ids)

    # ------------------------------------------------------------------ type cards
    manuf = {d.product_id: d.manufacturer for d in docs}
    type_cards = {}
    by_type = defaultdict(list)
    for d in docs:
        if d.canonical_type_id:
            by_type[d.canonical_type_id].append(d.product_id)
    for tid, pids in sorted(by_type.items()):
        t = tax["types"][tid]
        attrs = sorted({a for p in pids for a in states_by_prod[p]} - SUMMARY_SKIP)
        summaries = []
        for a in attrs:
            per = {p: states_by_prod[p].get(a, set()) for p in pids}
            fids = {p: [f.fact_id for f in by_prod.get(p, []) if f.attribute == a] for p in pids}
            spec = vocab.spec(a) or {}
            s = summarise(a, spec.get("part", "instrument"), per, manuf, fids,
                          bool(spec.get("variant") or spec.get("multi_valued") or spec.get("type") == "text"))
            summaries.append(s)
            if s.status == "conflicting":
                conflicts.append({"conflict_id": "conflict:" + short_hash(tid, a, n=12), "level": "instrument_type", "instrument_type_id": type_card_id(tid),
                                  "attribute": a, "values": [{"value": v, "n_products": n} for v, n in s.values.items()],
                                  "fact_ids": s.supporting_fact_ids, "status": "unresolved",
                                  "note": "non-variant attribute differs between products of one type (design difference or mapping error)"})
        names = sorted({(p, docs_by[p].original_name) for p in pids})
        aliases = [a for a in t.get("aliases") or [] if canon_text(a) != canon_text(t["name"])]
        proposed = []
        for p in pids:
            for f in by_prod.get(p, []):
                if f.attribute == "alias" and canon_text(str(f.value)) not in {canon_text(x) for x in aliases + [t["name"]]}:
                    proposed.append({"name": f.value, "product_id": p, "fact_id": f.fact_id, "status": "proposed_unverified"})
        for pa in proposed:
            review.append({"kind": "proposed_alias", "instrument_type_id": type_card_id(tid), **pa, "priority": 3})
        stmts = [{"attribute": f.attribute, "value": f.value, "product_id": f.product_id, "fact_id": f.fact_id, "supporting_text": f.supporting_text}
                 for p in pids for f in by_prod.get(p, []) if f.scope == "type_statement"]
        funcs = [{"text": f.value, "product_id": f.product_id, "fact_id": f.fact_id} for p in pids for f in by_prod.get(p, [])
                 if f.attribute == "clinical_function"]
        fam = family_id_of(tax, t.get("family")) or "family.unassigned"
        vids = sorted({product_cards[p].variant_id for p in pids if product_cards[p].variant_id})
        common = [s for s in summaries if s.status == "type_common"]
        type_cards[tid] = TypeCard(
            card_id=type_card_id(tid), family_id=fam, canonical_name=t["name"], aliases=aliases, proposed_aliases=proposed[:50],
            observed_names=[{"product_id": p, "name": n} for p, n in names][:200],
            normalization={"rule": {k: t.get(k) for k in ("match", "require", "exclude") if t.get(k)}, "taxonomy_version": tax["version"],
                           "status": "rule_matched_unreviewed", "sub_family": t.get("family")},
            typical_visual_features=[s for s in common if (vocab.spec(s.attribute) or {}).get("visual")], common_attributes=common,
            variable_attributes=[s for s in summaries if s.status in ("variable", "conflicting")],
            manufacturer_specific_attributes=[s for s in summaries if s.status in ("manufacturer_specific", "single_product")],
            type_statements=stmts, clinical_functions=funcs, variant_ids=vids, product_ids=sorted(pids),
            manufacturers=sorted({manuf[p] for p in pids}), reference_image_ids=[i for p in sorted(pids) for i in docs_by[p].image_ids][:30],
            supporting_fact_ids=sorted({i for s in summaries for i in s.supporting_fact_ids} | {x["fact_id"] for x in stmts + funcs}))

    # ------------------------------------------------------------------ family cards
    fam_types, fam_prods = defaultdict(set), defaultdict(set)
    for d in docs:
        fid = family_id_of(tax, d.family_id)
        if fid:
            fam_prods[fid].add(d.product_id)
            if d.canonical_type_id:
                fam_types[fid].add(d.canonical_type_id)
    family_cards = {}
    for fid in sorted(fam_prods):
        group = fid.split(".", 1)[1]
        pids = sorted(fam_prods[fid])
        attrs = sorted({a for p in pids for a in states_by_prod[p]} - SUMMARY_SKIP - {"overall_length"})
        sums = []
        for a in attrs:
            per = {p: states_by_prod[p].get(a, set()) for p in pids}
            spec = vocab.spec(a) or {}
            s = summarise(a, spec.get("part", "instrument"), per, manuf,
                          {p: [f.fact_id for f in by_prod.get(p, []) if f.attribute == a] for p in pids},
                          bool(spec.get("variant") or spec.get("multi_valued")))
            types_known = {docs_by[p].canonical_type_id for p in s.supporting_product_ids if docs_by[p].canonical_type_id}
            if s.status == "type_common" and len(types_known) >= 2:
                sums.append(s)
        subs = sorted({(k, v["name"]) for k, v in tax["families"].items() if v["group"] == group})
        family_cards[fid] = FamilyCard(
            card_id=fid, canonical_name=GROUP_NAMES.get(group, group.replace("_", " ").title()),
            sub_families=[{"id": k, "name": n} for k, n in subs],
            common_visual_features=[{"attribute": s.attribute, "value": next(iter(s.values)), "n_products": s.n_products_known,
                                     "manufacturers": s.manufacturers} for s in sums if (vocab.spec(s.attribute) or {}).get("visual")],
            common_parts=sorted({s.part for s in sums}), common_attributes=sums,
            instrument_type_ids=sorted(type_card_id(t) for t in fam_types[fid]), product_ids=pids,
            supporting_fact_ids=sorted({i for s in sums for i in s.supporting_fact_ids}))
    for d in docs:
        pc = product_cards[d.product_id]
        if not pc.source_facts:
            review.append({"kind": "product_without_facts", "product_id": d.product_id, "priority": 2})
    for f in facts:
        if f.verification.value_in_support is False:
            review.append({"kind": "fact_value_not_literally_in_support", "fact_id": f.fact_id, "product_id": f.product_id,
                           "attribute": f.attribute, "value": f.value, "priority": 1})
        if f.attribute.startswith("other:"):
            review.append({"kind": "attribute_outside_vocabulary", "fact_id": f.fact_id, "product_id": f.product_id, "attribute": f.attribute, "priority": 2})
    for c in conflicts:
        review.append({"kind": "conflict", "conflict_id": c["conflict_id"], "attribute": c["attribute"], "priority": 1})
    for i, r in enumerate(review):
        r["review_id"] = "rq:" + short_hash(i, sorted((k, str(v)) for k, v in r.items()), n=12)
    return {"product_cards": product_cards, "variant_cards": variant_cards, "type_cards": type_cards, "family_cards": family_cards,
            "conflicts": conflicts, "review_queue": review, "taxonomy_version": tax["version"],
            "name_dictionary": [{"instrument_type_id": type_card_id(tid), "canonical_name": c.canonical_name, "verified_aliases": c.aliases,
                                 "verified_by": "configs/taxonomy.yaml (manufacturer naming)", "proposed_aliases": c.proposed_aliases,
                                 "observed_names": c.observed_names, "normalization_rule": c.normalization["rule"],
                                 "normalization_status": "rule_matched_unreviewed"} for tid, c in type_cards.items()]}


def _vkey(f: TextFact) -> str:
    return f"{round(f.normalized_value, 1):g} mm" if f.attribute == "overall_length" and f.normalized_value is not None else str(vnorm(f.value))


def _fact_view(f: TextFact) -> dict:
    v = {"attribute": f.attribute, "part": f.part, "value": f.value, "polarity": f.polarity, "fact_id": f.fact_id}
    if f.normalized_value is not None:
        v.update(original_value=f.original_value, original_unit=f.original_unit, normalized_value=f.normalized_value,
                 normalized_unit=f.normalized_unit, measurement_type=f.measurement_type)
        if f.nominal_pair:
            v["nominal_pair"] = {k: f.nominal_pair[k] for k in ("metric_mm", "inch", "difference_mm")}
    return v


def _dedupe_views(views: list[dict]) -> list[dict]:
    seen, out = set(), []
    for v in views:
        k = (v["attribute"], str(v["value"]), v["polarity"])
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def _name_matches_type(name: str, t: dict) -> bool:
    import re
    n = canon_text(name)
    names = [t.get("name", "")] + list(t.get("aliases") or [])
    if any(canon_text(x) == n for x in names):
        return True
    pat = t.get("match")
    return bool(pat and re.search(pat, n))
