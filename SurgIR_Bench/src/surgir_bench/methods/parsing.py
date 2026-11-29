"""Deterministic parsing of a raw model response into {L1, L2, L3} (frozen, version `parser_v1`).

Order: strip <think>...</think> blocks -> whole text as JSON -> fenced ```json block -> first balanced
{...} object that holds L1/L2/L3 keys. No JSON repair, no LLM, no second request.
  status  ok       all three levels present
          partial  1-2 levels present (missing levels are scored as missing, i.e. not correct)
          failed   no usable object (counted as JSON parse failure)
  format_compliant  True only if the response (after removing thinking blocks / surrounding whitespace /
                    a single code fence) is exactly one JSON object - reported, not used for scoring.
"""
from __future__ import annotations

import json
import re

PARSER_VERSION = "parser_v1"
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*(.*?)\s*```\s*$", re.S)
_KEY = re.compile(r"^\s*\"?\s*l\s*([123])\b", re.I)


def _strip_thinking(text: str) -> tuple[str, bool]:
    t = _THINK.sub("", text)
    stripped = t != text
    if "</think>" in t.lower():                    # opening tag consumed by the template / unbalanced
        t = re.split(r"</think>", t, flags=re.I)[-1]
        stripped = True
    return t.strip(), stripped


strip_thinking = _strip_thinking               # public name (E2 / E4 JSON parsers)


def _balanced_objects(s: str):
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                yield s[start: i + 1]


def _value(v):
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        return ", ".join(str(x) for x in v if x is not None)
    if isinstance(v, dict):
        vals = [x for x in v.values() if isinstance(x, str)]
        return ", ".join(vals) if vals else json.dumps(v, ensure_ascii=False)
    return str(v)


def _levels(obj) -> dict | None:
    if not isinstance(obj, dict):
        return None
    out = {}
    for k, v in obj.items():
        m = _KEY.match(str(k))
        if m and f"L{m.group(1)}" not in out:
            out[f"L{m.group(1)}"] = _value(v)
    return out or None


def parse_response(text: str | None) -> dict:
    res = {"parser_version": PARSER_VERSION, "status": "failed", "prediction": None, "format_compliant": False,
           "thinking_stripped": False, "error": None}
    if text is None:
        res["error"] = "no response text"
        return res
    body, res["thinking_stripped"] = _strip_thinking(text)
    candidates = []
    fm = _FENCE.match(body)
    whole = fm.group(1) if fm else body
    candidates.append(("whole", whole))
    candidates += [("embedded", c) for c in _balanced_objects(body)]
    for kind, c in candidates:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        lv = _levels(obj)
        if lv:
            res["prediction"] = {k: lv.get(k) for k in ("L1", "L2", "L3")}
            res["status"] = "ok" if len(lv) == 3 else "partial"
            res["format_compliant"] = kind == "whole"
            return res
    res["error"] = "no JSON object with L1/L2/L3 keys found"
    return res
