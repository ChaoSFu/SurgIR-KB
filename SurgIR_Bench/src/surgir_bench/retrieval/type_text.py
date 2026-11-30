"""Deterministic short texts per KB type for image-to-text retrieval (R13), built from existing SurgIR-KB knowledge only.

Sources (read-only): data/knowledge_cards/instrument_type_cards.jsonl (canonical name, family, attributes agreed by
every documenting product = common_attributes, and variant-dependent values = variable_attributes) and
data/text_knowledge/name_dictionary.jsonl (verified aliases). Nothing is written back and nothing is added by hand.

Every type gets the same templates (one short sentence each, within the text encoder's length limit):
  "a photo of a {name}, a surgical instrument."                       canonical name and each verified alias
  "a photo of a {canonical}, a surgical instrument from the {family} family."
  "a photo of a {canonical} with {attribute}: {value}."               visually checkable attributes only
Visually checkable = VISUAL_ATTRIBUTES, fixed from the type-card schema; measurements, materials, weights, product
options and organisational fields are excluded. Variant-dependent values keep at most the 3 most frequent.
"""
from __future__ import annotations

import re

TEXT_VERSION = "type_text_v1"
VISUAL_ATTRIBUTES = ("working_end_type", "jaw_surface", "jaw_design", "handle_design", "locking_mechanism", "curvature", "toothed",
                     "teeth_pattern", "serration_pattern", "serration_extent", "tip_profile", "prong_count", "prong_tip", "blade_edge",
                     "fenestrated", "tying_platform", "jaw_width_qualitative", "jaw_to_shank_length_ratio", "angle_deg")


def _label(attr: str) -> str:
    return attr.replace("_deg", " in degrees").replace("_", " ")


def _value(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).replace("_", " ")


def _family(name: str | None) -> str:
    return re.sub(r"\s*\(.*?\)", "", name or "").strip() or "surgical instrument"


def type_texts(card: dict, verified_aliases: list[str]) -> list[dict]:
    """-> [{"text", "kind": name | family | attribute, "attribute"?}] for one KB type card."""
    canon = card["canonical_name"]
    out = [{"text": f"a photo of a {canon}, a surgical instrument.", "kind": "name"}]
    for a in verified_aliases:
        if a and a.lower() != canon.lower():
            out.append({"text": f"a photo of a {a}, a surgical instrument.", "kind": "name"})
    out.append({"text": f"a photo of a {canon}, a surgical instrument from the {_family(card.get('family_name'))} family.", "kind": "family"})
    seen = set()
    for a in card.get("common_attributes") or []:
        if a["attribute"] in VISUAL_ATTRIBUTES and a["attribute"] not in seen:
            seen.add(a["attribute"])
            out.append({"text": f"a photo of a {canon} with {_label(a['attribute'])}: {_value(a['value'])}.", "kind": "attribute",
                        "attribute": a["attribute"], "evidence": "all documenting products agree"})
    for a in card.get("variable_attributes") or []:
        if a["attribute"] in VISUAL_ATTRIBUTES and a["attribute"] not in seen:
            seen.add(a["attribute"])
            vals = [k for k, _ in sorted((a.get("values") or {}).items(), key=lambda kv: (-kv[1], kv[0]))][:3]
            if vals:
                out.append({"text": f"a photo of a {canon} with {_label(a['attribute'])}: {' or '.join(_value(v) for v in vals)}.",
                            "kind": "attribute", "attribute": a["attribute"], "evidence": "variant-dependent"})
    return out


def build(cards: list[dict], name_dictionary: list[dict], types: list[str]) -> tuple[dict[str, list[dict]], dict]:
    """-> ({type_id: texts}, coverage) for the gallery types; ids in either 'type:x' or 'type.x' form are accepted."""
    norm = lambda t: t.replace("type.", "type:", 1)  # noqa: E731
    by_card = {norm(c["instrument_type_id"]): c for c in cards}
    aliases = {norm(d["instrument_type_id"]): d.get("verified_aliases") or [] for d in name_dictionary}
    texts, missing = {}, []
    for t in types:
        c = by_card.get(t)
        if c is None:
            missing.append(t)
            continue
        texts[t] = type_texts(c, aliases.get(t, []))
    n_attr = {t: sum(x["kind"] == "attribute" for x in v) for t, v in texts.items()}
    cov = {"version": TEXT_VERSION, "types": len(types), "types_with_card": len(texts), "types_without_card": missing,
           "texts": sum(len(v) for v in texts.values()), "types_with_visual_attribute_text": sum(1 for n in n_attr.values() if n),
           "types_name_and_family_only": sorted(t for t, n in n_attr.items() if not n),
           "attribute_texts_per_type": {str(k): sum(1 for n in n_attr.values() if n == k) for k in sorted(set(n_attr.values()))},
           "types_with_verified_alias": sum(1 for t in texts if aliases.get(t))}
    return texts, cov
