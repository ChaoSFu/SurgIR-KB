"""Name-blind multi-grained visual description (prompt v2k_describe_v1, parser v2k_parse_v1) and the frozen view merge.

Calls (one per unique image and call kind, cached):
  top   TopCam original        -> all five parts
  crop  TopCam working-end crop (original pixels, aspect kept)  -> working end only
  side  SideView original       -> working end only
Inputs:  V01 = top;  V02 = top + crop;  V03 = top + side.  Overall / joint / shank / handle always come from the top call; the
working end comes from the close-up call when its value is definitive, else from the top call. Two definitive values that
disagree are a conflict: both are kept, the attribute gives no evidence. No candidate name, knowledge, label, path or file
name reaches the model.
"""
from __future__ import annotations

import hashlib

from ..kave.parse import extract_json
from ..kave.prompts import UNKNOWN_REASONS_EN, VIEW_TEXT
from . import vocab as V

PROMPT_VERSION = "v2k_describe_v1"
PARSER_VERSION = "v2k_parse_v1"
CALL_PARTS = {"top": list(V.PARTS), "crop": ["working_end"], "side": ["working_end"]}
SYNONYM = {"yes": "present", "true": "present", "no": "absent", "false": "absent", "none_visible": "none", "n/a": "not_applicable",
           "na": "not_applicable", "not applicable": "not_applicable", "unclear": "unknown", "cannot_determine": "unknown"}
PART_TEXT = {"overall": "the whole instrument: outline, proportions, symmetry, open / closed state",
             "working_end": "the working end: jaws, blades, prongs or tips, their curvature, inner surface, serrations, tip teeth, openings",
             "joint": "the joint or hinge where the two arms are connected",
             "shank": "the shanks or shaft between the joint and the handle",
             "handle": "the handle: finger rings, ratchet / locking catch, spring"}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt(call: str) -> str:
    parts = CALL_PARTS[call]
    lines = [f"The image is {VIEW_TEXT[call]}." if call != "top" else "The image is a photograph of a whole surgical instrument.",
             "", "Describe only what is visible in this image. Do not name the instrument, its use or its manufacturer, and do not guess.",
             f"Describe {'these parts' if len(parts) > 1 else 'this part'}:"]
    lines += [f"- {p}: {PART_TEXT[p]}" for p in parts]
    lines += ["", "For each part give a short visual description (one or two sentences, visible structure only) and set every attribute to exactly",
              'one allowed value. "absent" means you can clearly see that it is not there. Use "unknown" if it cannot be seen (then give the reason',
              'in unknown_reasons) and "not_applicable" if the attribute does not exist on this kind of part. Never write "absent" for something you',
              "cannot see.", "", "Allowed values:"]
    for p in parts:
        for a, vals in V.SCHEMA[p].items():
            lines.append(f"{p}.{a}: {' | '.join(vals)} | unknown | not_applicable")
    lines += ["", "Unknown reasons: " + " | ".join(UNKNOWN_REASONS_EN), "", "Answer with one JSON object only, in this form:"]
    ex = ", ".join(f'"{p}": {{"description": "...", "attributes": {{' + ", ".join(f'"{a}": "..."' for a in V.SCHEMA[p]) + "}}" for p in parts)
    lines.append("{" + ex + ', "unknown_reasons": {"<part>.<attribute>": "<reason>"}}')
    return "\n".join(lines)


def _val(x) -> str:
    v = str(x if x is not None else "unknown").strip().lower().replace(" ", "_")
    return SYNONYM.get(v, SYNONYM.get(v.replace("_", " "), v))


def parse(call: str, text: str | None) -> dict:
    """-> {"ok", "parts": {part: {"description", "attributes": {attr: value}}}, "unknown_reasons", "invalid": [...]}"""
    j = extract_json(text)
    out = {"ok": isinstance(j, dict), "parts": {}, "unknown_reasons": {}, "invalid": [], "parser": PARSER_VERSION}
    if not isinstance(j, dict):
        return out
    for p in CALL_PARTS[call]:
        blk = j.get(p) if isinstance(j.get(p), dict) else {}
        attrs_in = blk.get("attributes") if isinstance(blk.get("attributes"), dict) else {}
        attrs = {}
        for a in V.SCHEMA[p]:
            v = _val(attrs_in.get(a))
            if not V.valid(p, a, v):
                out["invalid"].append(f"{p}.{a}={v}")
                v = "unknown"
            attrs[a] = v
        out["parts"][p] = {"description": str(blk.get("description") or "").strip()[:600], "attributes": attrs}
    ur = j.get("unknown_reasons") if isinstance(j.get("unknown_reasons"), dict) else {}
    out["unknown_reasons"] = {str(k): (str(v) if str(v) in UNKNOWN_REASONS_EN else "other") for k, v in ur.items()}
    return out


def definitive(v) -> bool:
    return v not in V.NON_EVIDENCE and v != "invalid"


def merge(mode: str, calls: dict) -> dict:
    """calls: {"top": parsed, "crop": parsed, "side": parsed}. -> {part: {"description", "attributes": {attr: {"value", "source",
    "conflict"}}}} for V01 / V02 / V03 (HOSPI: V01 / V02 only)."""
    close = {"V01": None, "V02": "crop", "V03": "side"}[mode]
    top = (calls.get("top") or {}).get("parts", {})
    cl = ((calls.get(close) or {}).get("parts", {}) if close else {}).get("working_end")
    out = {}
    for p in V.PARTS:
        t = top.get(p) or {"description": "", "attributes": {}}
        if p != "working_end" or not cl:
            out[p] = {"description": t["description"], "attributes": {a: {"value": v, "source": "top", "conflict": None}
                                                                     for a, v in t["attributes"].items()}}
            continue
        attrs = {}
        for a in V.SCHEMA[p]:
            tv, cv = t["attributes"].get(a, "unknown"), cl["attributes"].get(a, "unknown")
            if definitive(tv) and definitive(cv) and tv != cv:
                attrs[a] = {"value": "unknown", "source": None, "conflict": {"top": tv, close: cv}}
            elif definitive(cv):
                attrs[a] = {"value": cv, "source": close, "conflict": None}
            else:
                attrs[a] = {"value": tv, "source": "top" if definitive(tv) else None, "conflict": None}
        out[p] = {"description": cl["description"] or t["description"], "attributes": attrs, "top_description": t["description"]}
    return out


def part_text(m: dict, part: str) -> str:
    blk = m.get(part) or {}
    phr = [V.render(part, a, x["value"]) for a, x in (blk.get("attributes") or {}).items() if definitive(x["value"])]
    desc = blk.get("description") or ""
    return "; ".join([d for d in [desc.rstrip(".").lower()] if d] + phr)


def query_texts(m: dict) -> dict:
    parts = {p: part_text(m, p) for p in V.PARTS}
    return {"overall": parts["overall"], "flat": "; ".join(t for t in parts.values() if t), "parts": {p: t for p, t in parts.items() if t}}


def observed(m: dict) -> dict:
    """{(part, attribute): value} of the definitive, non-conflicting merged values (S03 evidence)."""
    return {(p, a): x["value"] for p, blk in m.items() for a, x in (blk.get("attributes") or {}).items() if definitive(x["value"]) and not x.get("conflict")}
