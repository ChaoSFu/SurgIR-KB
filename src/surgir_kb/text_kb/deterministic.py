"""Deterministic (rule-based) text facts.

Re-uses the SurgIR-KB rule facts (data/processed/facts.jsonl: label/free-text parsers over the official pages and
PDF rows, each with raw_label, evidence_text and locator) and maps them onto the part-specific text-KB vocabulary.
Each fact is linked to the exact SourceField it came from and re-verified: the evidence text must occur in that
field, numbers must occur in the evidence. Dimensions keep the original value and unit (cm / inch / mm), are
normalised to mm, and the manufacturer's own mm <-> inch statement in one field is linked as a nominal pair
(e.g. 180 mm (7"): 7 in = 177.8 mm - a nominal correspondence, not a strict conversion).
"""
from __future__ import annotations

from collections import defaultdict

from ..common.core import short_hash
from .schema import SourceDocument, SourceField, TextFact, Verification
from .vocabulary import Vocab, canon_text, supporting_text_found, to_mm, value_in_support

RULE_METHOD = "rule:surgir_kb.normalization"
DROP = {"sterility", "reusability", "weight"}             # administrative, not instrument knowledge


def fact_id(product_id: str, attribute: str, part: str, value, polarity: str, field_id: str, method: str, extra: str = "") -> str:
    return "tf:" + short_hash(product_id, attribute, part, str(value), polarity, field_id, method.split(":")[0] + ":" + method.split(":")[1]
                              if method.count(":") else method, extra, n=16)


def _find_field(doc: SourceDocument, legacy: dict) -> SourceField | None:
    ev = legacy.get("evidence_text") or legacy.get("raw_value") or ""
    cands = [f for f in doc.fields if f.source_ref_id == legacy.get("source_ref_id")] or doc.fields
    for f in cands:                                         # exact locator first
        if f.locator == legacy.get("locator") and supporting_text_found(ev, f.text):
            return f
    for f in cands:
        if supporting_text_found(ev, f.text):
            return f
    return None


def _dimension(legacy: dict) -> tuple:
    """-> (original_value, original_unit, normalized_mm)"""
    conv = legacy.get("conversion") or {}
    if legacy.get("unit") == "in":
        return legacy["value"], "inch", conv.get("to_mm") or to_mm(legacy["value"], "in")
    if conv.get("from_unit"):
        unit = "inch" if conv["from_unit"] in ("inch", "in") else conv["from_unit"]
        return conv.get("from_value"), unit, float(legacy["value"])
    return legacy["value"], legacy.get("unit") or "mm", float(legacy["value"])


def _expand(legacy_facts: list[dict]):
    """List-valued legacy facts (e.g. several specialties in one field) become one statement per value."""
    for lf in legacy_facts:
        if isinstance(lf.get("value"), list):
            for v in lf["value"]:
                yield {**lf, "value": v, "raw_value": v if isinstance(v, str) else lf.get("raw_value")}
        else:
            yield lf


def legacy_to_text_facts(docs: dict[str, SourceDocument], legacy_facts: list[dict], vocab: Vocab) -> tuple[list[TextFact], list[dict]]:
    accepted: dict[str, TextFact] = {}
    rejected = []
    for lf in _expand(legacy_facts):
        if lf["attribute"] in DROP:
            continue
        m = vocab.legacy_map.get(lf["attribute"])
        doc = docs.get(lf["product_id"])
        if not m or not doc:
            rejected.append({"legacy_fact_id": lf["fact_id"], "reason": "unmapped attribute" if not m else "product not in source documents",
                             "attribute": lf["attribute"]})
            continue
        if m.get("only_values") and str(lf["value"]) not in m["only_values"]:
            continue                                         # e.g. design=standard is not an 'ends' statement
        attr = m["attribute"]
        spec = vocab.spec(attr)
        field = _find_field(doc, lf)
        support = lf.get("evidence_text") or lf.get("raw_value") or ""
        if field is None:
            rejected.append({"legacy_fact_id": lf["fact_id"], "product_id": lf["product_id"], "attribute": attr,
                             "reason": "evidence text not found in any source field", "supporting_text": support})
            continue
        raw_val = (m.get("values") or {}).get(str(lf["value"]), lf["value"])
        orig_v, orig_u, norm_v, norm_u, mtype = None, None, None, None, None
        if spec["type"] == "number":
            if spec.get("unit") == "length":
                orig_v, orig_u, norm_v = _dimension(lf)
                norm_u, mtype = "mm", "nominal"
                value = round(float(norm_v), 3)
            else:
                value, orig_v, orig_u = float(lf["value"]), lf["value"], lf.get("unit") or ("deg" if attr == "angle" else None)
            ok_value = value_in_support(vocab, attr, value, orig_v, support)
        else:
            value, in_vocab = vocab.normalize_value(attr, raw_val)
            orig_v = lf.get("raw_value") if lf.get("raw_value") and len(str(lf.get("raw_value"))) < 80 else lf["value"]
            ok_value = value_in_support(vocab, attr, value, lf.get("raw_value"), support) if attr not in (
                "tooth_presence", "fenestrated", "tying_platform", "tungsten_carbide_inserts") else None
        polarity = "absent" if vocab.is_negative(attr, value) else "present"
        if spec["type"] in ("number", "count") and ok_value is False:
            rejected.append({"legacy_fact_id": lf["fact_id"], "product_id": lf["product_id"], "attribute": attr,
                             "reason": "numeric value not found in the supporting text", "value": value, "supporting_text": support})
            continue
        fid = fact_id(doc.product_id, attr, spec["part"], value, polarity, field.field_id, RULE_METHOD, str(orig_u or ""))
        if fid in accepted:
            continue                                         # same statement from the same field (e.g. nominal_length duplicate)
        accepted[fid] = TextFact(
            fact_id=fid, product_id=doc.product_id, manufacturer=doc.manufacturer, attribute=attr, part=spec["part"],
            category=spec["category"], value=value, polarity=polarity, original_value=orig_v, original_unit=orig_u,
            normalized_value=float(norm_v) if norm_v is not None else None, normalized_unit=norm_u, measurement_type=mtype,
            scope="product", source_ref_id=field.source_ref_id, source_field_id=field.field_id, source_url=field.url,
            pdf_filename=field.pdf_filename, page=field.page, field_label=field.label, locator=field.locator,
            supporting_text=field.text if canon_text(support) == canon_text(field.text) else support,
            source_content_hash=field.content_sha256, extraction_method=RULE_METHOD, legacy_fact_id=lf["fact_id"],
            verification=Verification(supporting_text_found=True, value_in_support=ok_value), visual=bool(spec.get("visual")))
    facts = list(accepted.values())
    _link_nominal_pairs(facts)
    return facts, rejected


def _link_nominal_pairs(facts: list[TextFact]) -> None:
    """Same product + same field states the length in mm/cm AND in inches: record the manufacturer's correspondence."""
    by = defaultdict(list)
    for f in facts:
        if f.attribute == "overall_length":
            by[(f.product_id, f.source_field_id)].append(f)
    for group in by.values():
        metric = [f for f in group if f.original_unit in ("mm", "cm")]
        inch = [f for f in group if f.original_unit == "inch"]
        if len(metric) == 1 and len(inch) == 1:
            m, i = metric[0], inch[0]
            pair = {"metric_mm": m.normalized_value, "inch": float(i.original_value), "inch_in_mm": i.normalized_value,
                    "difference_mm": round(abs(m.normalized_value - i.normalized_value), 3), "field_id": m.source_field_id,
                    "note": "manufacturer nominal correspondence stated in one field; not a strict unit conversion"}
            for f in (m, i):
                f.nominal_pair = {**pair, "pair_fact_id": (i if f is m else m).fact_id}
