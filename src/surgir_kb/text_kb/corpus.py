"""Retrieval text (deterministic templates over verified facts), retrieval corpus and image <-> text links.

Templates only serialise facts already in the cards - no LLM, no new facts. Visual attributes come first; names
and verified aliases are included; no prices, stock, SKUs or marketing text. Type text states only type_common
facts as typical; manufacturer-specific and variable attributes are labelled as such; variant text states the
variant's own attribute values (no reference-instrument wording).
"""
from __future__ import annotations

from ..common.core import short_hash
from .aggregate import display
from .schema import CorpusDoc, FamilyCard, ProductCard, TypeCard, VariantCard
from .vocabulary import Vocab


def _label(a: str) -> str:
    return a.replace("_", " ")


def _summary_values(s, max_values: int = 4) -> str:
    vals = list(s.values)[:max_values]
    return " or ".join(display(s.attribute, v) for v in vals) + (" (and others)" if len(s.values) > max_values else "")


def _visual_first(items, vocab: Vocab, key=lambda x: x.attribute):
    return sorted(items, key=lambda x: (not (vocab.spec(key(x)) or {}).get("visual"), key(x)))


def family_text(c: FamilyCard, type_names: dict[str, str], vocab: Vocab) -> str:
    t = [f"Instrument family: {c.canonical_name}."]
    if c.sub_families:
        t.append("Sub-families: " + "; ".join(s["name"] for s in c.sub_families) + ".")
    if c.common_attributes:
        t.append("Common features documented by several manufacturers across instrument types: " +
                 "; ".join(f"{_label(s.attribute)}: {_summary_values(s)}" for s in _visual_first(c.common_attributes, vocab)) + ".")
    names = [type_names[i] for i in c.instrument_type_ids if i in type_names]
    if names:
        t.append(f"Instrument types ({len(names)}): " + ", ".join(names[:25]) + (", ..." if len(names) > 25 else "") + ".")
    return " ".join(t)


def type_text(c: TypeCard, family_name: str, vocab: Vocab) -> str:
    t = [f"Instrument family: {family_name}.", f"Instrument type: {c.canonical_name}."]
    if c.aliases:
        t.append("Aliases: " + ", ".join(c.aliases) + ".")
    vis = lambda s: bool((vocab.spec(s.attribute) or {}).get("visual"))      # noqa: E731
    if c.typical_visual_features or c.common_attributes:
        items = [s for s in _visual_first(c.common_attributes, vocab) if vis(s)]
        if items:
            t.append("Typical features (all documenting products agree, >= 2 manufacturers): " +
                     "; ".join(f"{_label(s.attribute)}: {_summary_values(s)}" for s in items) + ".")
    var = [s for s in _visual_first(c.variable_attributes, vocab) if s.attribute != "overall_length" and vis(s) and s.status == "variable"]
    if var:
        t.append("Variant-dependent features: " + "; ".join(f"{_label(s.attribute)}: {_summary_values(s)}" for s in var[:8]) + ".")
    lens = next((s for s in c.variable_attributes + c.common_attributes + c.manufacturer_specific_attributes if s.attribute == "overall_length"), None)
    if lens:
        mm = sorted({float(v.split()[0]) for v in lens.values if v.endswith(" mm") and "/" not in v})
        if mm:
            t.append(f"Catalogue lengths: {mm[0]:g}-{mm[-1]:g} mm." if len(mm) > 1 else f"Catalogue length: {mm[0]:g} mm.")
    ms = [s for s in _visual_first(c.manufacturer_specific_attributes, vocab) if s.attribute != "overall_length" and vis(s)]
    if ms:
        t.append("Manufacturer-specific: " + "; ".join(f"{', '.join(s.manufacturers)}: {_label(s.attribute)} {_summary_values(s, 2)}" for s in ms[:6]) + ".")
    spec_s = next((s for s in c.common_attributes + c.variable_attributes + c.manufacturer_specific_attributes if s.attribute == "specialty"), None)
    if spec_s:
        t.append("Used in: " + ", ".join(list(spec_s.values)[:4]) + ".")
    if c.clinical_functions:
        t.append("Function (official text): " + c.clinical_functions[0]["text"].rstrip(".") + ".")
    t.append(f"Manufacturers: {', '.join(c.manufacturers)}.")
    return " ".join(t)


def variant_text(c: VariantCard, type_name: str, family_name: str, length_note: str | None) -> str:
    t = [f"Instrument type: {type_name} (family: {family_name}).", f"Variant: {c.canonical_name}."]
    attrs = [a for a in c.variant_attributes if a["attribute"] != "overall_length" and not str(a["value"]).startswith("__conflict__")]
    if attrs:
        t.append("Variant attributes: " + "; ".join(f"{_label(a['attribute'])}: {display(a['attribute'], a['value'])}" for a in attrs) + ".")
    if length_note:
        t.append(length_note)
    vis = [v for v in c.visual_features if v["attribute"] not in {a["attribute"] for a in c.variant_attributes}][:6]
    if vis:
        t.append("Other documented features: " + "; ".join(f"{_label(v['attribute'])}: {display(v['attribute'], v['value'])}" for v in vis) + ".")
    t.append(f"Manufacturers: {', '.join(c.manufacturers)}.")
    return " ".join(t)


def product_text(c: ProductCard, family_name: str | None) -> str:
    t = [f"Product: {c.original_name} ({c.manufacturer})."]
    if c.canonical_type:
        t.append(f"Instrument type: {c.canonical_type}" + (f" (family: {family_name})." if family_name else "."))
    feats = c.visual_features + c.part_attributes
    if feats:
        t.append("Features: " + "; ".join(f"{_label(f['attribute'])}: {display(f['attribute'], f['value'])}" for f in feats[:12]) + ".")
    dims = [d for d in c.dimensions]
    if dims:
        def dim(d):
            if d.get("normalized_value") is None:
                return f"{_label(d['attribute'])} {display(d['attribute'], d['value'])}"
            s = f"{_label(d['attribute'])} {d.get('original_value')} {d.get('original_unit') or ''}".rstrip()
            return s + (f" (= {d['normalized_value']:g} mm)" if d.get("original_unit") not in ("mm", None) else "")
        t.append("Dimensions: " + "; ".join(dim(d) for d in dims[:6]) + ".")
    return " ".join(t)


def length_note(c: VariantCard, product_cards: dict[str, ProductCard]) -> str | None:
    la = next((a for a in c.variant_attributes if a["attribute"] == "overall_length"), None)
    if not la or str(la["value"]).startswith("__conflict__"):
        return None
    pairs = sorted({(d["nominal_pair"]["metric_mm"], d["nominal_pair"]["inch"]) for p in c.product_ids
                    for d in product_cards[p].dimensions if d.get("nominal_pair")})
    s = f"Nominal overall length: {la['value']}"
    if pairs:
        s += " (manufacturer also states " + ", ".join(f'{i:g}"' for _, i in pairs[:2]) + ")"
    return s + "."


def build_corpus(cards: dict, vocab: Vocab, knowledge_version: str) -> tuple[list[CorpusDoc], dict]:
    fam = cards["family_cards"]
    types = cards["type_cards"]
    tname = {c.card_id: c.canonical_name for c in types.values()}
    fname = {c.card_id: c.canonical_name for c in fam.values()}
    docs = []
    for c in fam.values():
        c.retrieval_text = family_text(c, tname, vocab)
        docs.append(_doc(c, "family", c.card_id, None, None, [], c.product_ids, [], c.supporting_fact_ids, knowledge_version))
    for c in types.values():
        c.retrieval_text = type_text(c, fname.get(c.family_id, "unassigned"), vocab)
        docs.append(_doc(c, "instrument_type", c.family_id, c.card_id, None, c.manufacturers, c.product_ids, c.reference_image_ids,
                         c.supporting_fact_ids, knowledge_version))
    for c in cards["variant_cards"].values():
        c.retrieval_text = variant_text(c, tname.get(c.instrument_type_id, c.instrument_type_id), fname.get(c.family_id, "unassigned"),
                                        length_note(c, cards["product_cards"]))
        docs.append(_doc(c, "instrument_variant", c.family_id, c.instrument_type_id, c.card_id, c.manufacturers, c.product_ids,
                         c.reference_image_ids, c.supporting_fact_ids, knowledge_version))
    for c in cards["product_cards"].values():
        c.retrieval_text = product_text(c, fname.get(c.family_id))
        docs.append(_doc(c, "product", c.family_id, c.instrument_type_id, c.variant_id, [c.manufacturer], [c.product_id],
                         c.reference_image_ids, c.source_facts, knowledge_version))
    return docs, {"family": len(fam), "instrument_type": len(types), "instrument_variant": len(cards["variant_cards"]),
                  "product": len(cards["product_cards"])}


def _doc(c, card_type, family_id, type_id, variant_id, manufacturers, product_ids, images, fact_ids, version) -> CorpusDoc:
    return CorpusDoc(document_id="doc." + c.card_id, card_id=c.card_id, card_type=card_type, family_id=family_id, instrument_type_id=type_id,
                     variant_id=variant_id, manufacturers=sorted(manufacturers), text=c.retrieval_text, product_ids=sorted(product_ids),
                     reference_image_ids=list(images)[:30], source_fact_ids=list(fact_ids), review_status=c.review_status, knowledge_version=version)


def image_text_links(cards: dict, image_roles: dict[str, str]) -> list[dict]:
    out = []
    for pc in cards["product_cards"].values():
        for iid in pc.reference_image_ids:
            out.append({"link_id": "itl:" + short_hash(iid, pc.product_id, n=12), "reference_image_id": iid, "image_role": image_roles.get(iid),
                        "product_id": pc.product_id, "product_card_id": pc.card_id, "variant_id": pc.variant_id,
                        "instrument_type_id": pc.instrument_type_id, "family_id": pc.family_id,
                        "text_card_ids": [x for x in (pc.card_id, pc.variant_id, pc.instrument_type_id, pc.family_id) if x]})
    return out
