"""Reference selection and anonymous knowledge cards of Phase 13 (CCEM). GT-free, no model call, no new fact."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from ..v2k import knowledge_index as KI
from ..v2k import vocab as V

CARD_VERSION = "ccem_card_v1"
SHOWN_LEVELS = ("type", "type_consensus", "variant")
LEVEL_TAG = {"type": "typical", "type_consensus": "typical (all documented products)", "variant": "some variants only"}
# generic observation rules (when an attribute can be judged at all); they say nothing about any class
OBSERVE = {"overall.jaw_state": "judge from the whole instrument",
           "working_end.tip_teeth": "only if the very tips of both jaws are visible; teeth that cannot be seen are unknown",
           "working_end.serration_extent": "only if the inner jaw surface is visible along its length; partial visibility is unknown",
           "working_end.jaw_surface": "only if the inner jaw surface is visible",
           "working_end.fenestration": "only if the jaw face is seen from the front or the side",
           "joint.type": "only if the joint is visible at sufficient resolution",
           "handle.ratchet": "only if the area between the finger rings is visible"}


def select_reference(qvec: np.ndarray, R: np.ndarray, ref_rows: list[int], n_ang: int) -> dict:
    """The candidate's reference with the highest frozen I2I score: max over angles of q . R[ref * n_ang + a]; ties -> lower index."""
    best = None
    for r in sorted(ref_rows):
        s = R[r * n_ang:(r + 1) * n_ang] @ qvec
        a = int(np.argmax(s))
        v = float(s[a])
        if best is None or v > best["score"] + 1e-12:
            best = {"ref_index": r, "score": round(v, 6), "best_angle_index": a}
    return best


def scrub(text: str, names: list[str]) -> str:
    """Remove every instrument name / alias (longest first, case-insensitive, word bounded)."""
    out = text
    for n in sorted({n for n in names if n and len(n) >= 3}, key=len, reverse=True):
        out = re.sub(r"(?i)(?<![a-z])" + re.escape(n) + r"(?![a-z])", "[instrument]", out)
    return out


def card(k: dict, all_names: list[str]) -> dict:
    """Anonymous knowledge card of one candidate (evaluation type = union of its KB members)."""
    facts = [f for f in k["facts"] if KI.matchable(f) and f["level"] in SHOWN_LEVELS]
    lines, seen = {p: [] for p in V.PARTS}, set()
    rank = {"type": 0, "type_consensus": 1, "variant": 2}
    for f in sorted(facts, key=lambda f: (V.PARTS.index(f["part"]) if f["part"] in V.PARTS else 9, f["attribute"], str(f["value"]), rank[f["level"]])):
        t = scrub(f["text"].replace(" (some variants)", ""), all_names)
        pt = f["part"].replace("_", " ")
        if t.startswith(f"{pt} {pt} "):                       # "working end working end geometry" -> "working end geometry"
            t = t[len(pt) + 1:]
        key = (f["part"], t)                                  # one line per statement, strongest level first
        if key in seen:
            continue
        seen.add(key)
        lines[f["part"]].append({"text": t, "level": f["level"], "tag": LEVEL_TAG[f["level"]], "vocab": f["vocab"],
                                 "attribute": f["attribute"], "value": f["value"], "sources": f["ids"][:4]})
    st = KI.structured({"facts": facts})
    type_only = KI.structured({"facts": [f for f in facts if f["level"] != "variant"]})
    for p, xs in lines.items():                               # existing sources that disagree are shown as such (no fact added or removed)
        for x in xs:
            vals = type_only.get((p, x["attribute"])) if x["vocab"] else None
            if vals and len(vals) > 1 and x["level"] != "variant":
                x["tag"] += "; sources disagree"
    body = {"version": CARD_VERSION, "parts": {p: v for p, v in lines.items() if v},
            "expected": {f"{p}.{a}": vals for (p, a), vals in sorted(st.items())},
            "expected_type_level": {f"{p}.{a}": sorted(vals) for (p, a), vals in sorted(type_only.items())},
            "n_facts": len(facts), "n_hidden_product_or_nonvisual": len(k["facts"]) - len(facts)}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def card_text(c: dict) -> str:
    """The knowledge block shown to Qwen (no name, no source wording beyond the template phrases)."""
    if not c["parts"]:
        return "No visual knowledge is documented for this candidate."
    out = []
    for p in V.PARTS:
        for x in c["parts"].get(p, []):
            out.append(f"- {x['text']} [{x['tag']}]")
    return "\n".join(out)
