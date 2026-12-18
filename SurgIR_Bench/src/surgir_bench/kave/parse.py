"""Parsing of Phase 11B responses (parser kave_parse_v1). A response that cannot be parsed is never re-asked: a choice
becomes UNKNOWN (parse_error), an observation becomes unknown for every attribute (parse_error)."""
from __future__ import annotations

import json
import re

PARSER_VERSION = "kave_parse_v1"
SUFFICIENCY = ("sufficient", "insufficient")


def extract_json(text: str | None):
    """First JSON object in the text (```json fences allowed, escaped quotes handled); None if there is none."""
    if not text:
        return None
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    start = t.find("{")
    while start >= 0:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


def _norm(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().strip('"').strip()
    return s.lower().replace(" ", "_").replace("-", "_") if s else None


def parse_choice(text: str | None) -> dict:
    obj = extract_json(text)
    if obj is None:
        m = re.fullmatch(r"\s*\(?([ABab])\)?[.\s]*", text or "")
        if m:
            return {"choice": m.group(1).upper(), "status": "ok_bare_letter", "reason": ""}
        return {"choice": "UNKNOWN", "status": "parse_error", "reason": ""}
    c = str(obj.get("choice", "")).strip().upper()
    if c not in ("A", "B", "UNKNOWN"):
        return {"choice": "UNKNOWN", "status": "invalid_choice", "reason": str(obj.get("reason", ""))[:300], "raw_choice": c[:40]}
    return {"choice": c, "status": "ok", "reason": str(obj.get("reason", ""))[:300]}


def parse_observation(text: str | None, attrs: list[dict]) -> dict:
    """-> {status, jaw_state, attributes: {short_id: {value, visibility, unknown_reason, reason_text, applicable_state,
    evidence_region, evidence_sufficiency, enum_ok, present}}}. Out-of-vocabulary values become unknown / other (enum_ok False)."""
    obj = extract_json(text)
    out = {"status": "ok", "jaw_state": {"value": "unknown", "unknown_reason": "other", "enum_ok": False}, "attributes": {}}
    if obj is None:
        out["status"] = "parse_error"
    js = (obj or {}).get("jaw_state")
    jv = _norm(js.get("value") if isinstance(js, dict) else js)
    if jv in ("open", "partially_open", "closed", "unknown"):
        out["jaw_state"] = {"value": jv, "unknown_reason": _norm(js.get("unknown_reason")) if isinstance(js, dict) else None, "enum_ok": True}
    rows = (obj or {}).get("attributes")
    if isinstance(rows, dict):
        rows = [dict(v, attribute_id=k) if isinstance(v, dict) else {"attribute_id": k} for k, v in rows.items()]
    by = {}
    for r in rows or []:
        if isinstance(r, dict):
            k = _norm(r.get("attribute_id")) or ""
            by[k.split(".")[-1]] = r
    for a in attrs:
        r = by.get(a["short_id"])
        vis_vals = list((a.get("visibility") or {}).get("values") or [])
        if r is None:
            out["attributes"][a["short_id"]] = {"value": "unknown", "visibility": None, "unknown_reason": "other",
                                                "reason_text": "attribute missing from the response", "enum_ok": False, "present": False,
                                                "applicable_state": None, "evidence_region": "", "evidence_sufficiency": None}
            continue
        v, vis, ur = _norm(r.get("observed_value", r.get("value"))), _norm(r.get("visibility")), _norm(r.get("unknown_reason"))
        enum_ok = v in a["values"] and vis in vis_vals and (ur is None or ur in ("null", "none") or ur in _REASONS)
        if v not in a["values"]:
            v = "unknown"
        if vis not in vis_vals:
            vis = None
        if ur in ("null", "none"):
            ur = None
        if v == "unknown" and ur not in _REASONS:
            ur = "other"
        suff = _norm(r.get("evidence_sufficiency"))
        out["attributes"][a["short_id"]] = {
            "value": v, "visibility": vis, "unknown_reason": ur if v == "unknown" else None,
            "reason_text": str(r.get("reason_text") or ("out-of-vocabulary output" if not enum_ok else ""))[:300],
            "applicable_state": r.get("applicable_state") if isinstance(r.get("applicable_state"), bool) else None,
            "evidence_region": str(r.get("evidence_region") or "")[:200],
            "evidence_sufficiency": suff if suff in SUFFICIENCY else None, "enum_ok": bool(enum_ok), "present": True}
    return out


_REASONS = ("region_out_of_frame", "occluded", "resolution_insufficient", "partial_view", "viewpoint_unsuitable",
            "state_not_applicable", "ambiguous_appearance", "other")
