"""Candidate-conditioned comparison prompts (ccem_compare_v1) and their parser (ccem_parse_v1).

One call = one query (TopCam, or TopCam + SideView) and ONE anonymous candidate: its knowledge card (C01), one reference image
(C02), or both (C03). The same 18 attributes, output format and decoding for every mode. Qwen never names a class, never says
whether the query belongs to the candidate and gives no similarity score.
"""
from __future__ import annotations

import hashlib

from ..kave.parse import extract_json
from ..v2k import describe as D
from ..v2k import vocab as V
from . import cards as K

PROMPT_VERSION = "ccem_compare_v1"
PARSER_VERSION = "ccem_parse_v1"
KEYS = [f"{p}.{a}" for p in V.PARTS for a in V.SCHEMA[p]]
RELATIONS = ("match", "different", "unknown", "not_applicable")
COMPARABILITY = ("comparable", "view_differs", "state_differs", "occluded", "low_resolution", "not_visible")
REL_SYN = {"same": "match", "matches": "match", "similar": "match", "differ": "different", "differs": "different", "mismatch": "different",
           "na": "not_applicable", "n/a": "not_applicable", "unclear": "unknown", "uncertain": "unknown"}
IMAGE_TEXT = {"top": "QUERY image (top view): a photograph of the whole query instrument.",
              "side": "QUERY image (side view): a photograph of the SAME query instrument from the side, mainly showing the working end.",
              "reference": ("REFERENCE image: a catalogue image of one product of the candidate class. It may be a drawing, may show another "
                            "variant or size, and may be in another orientation or jaw state.")}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def layout(mode: str, query_views: list[str], knowledge: str | None) -> list[tuple[str, str]]:
    """[(kind, value)]: kind "text" (value = the text) or "image" (value = top | side | reference), in the order sent."""
    ref = mode in ("C02", "C03")
    kn = mode in ("C01", "C03")
    out = [("text", "You compare a surgical instrument shown in the QUERY image" + ("s" if len(query_views) > 1 else "") +
            " with ONE anonymous candidate instrument class" + (" (its knowledge" + (" and one reference image)" if ref else ")") if kn else " (one reference image)") + ".")]
    for v in query_views:
        out += [("text", IMAGE_TEXT[v]), ("image", v)]
    if ref:
        out += [("text", IMAGE_TEXT["reference"]), ("image", "reference")]
    if kn:
        out.append(("text", "CANDIDATE KNOWLEDGE (from reference texts; it says what is typical for the candidate class, NOT what the query shows):\n"
                    + (knowledge or "No visual knowledge is documented for this candidate.")))
    rules = ["", "Rules:",
             "- Do not name any instrument, its use or its maker. Do not decide whether the query belongs to the candidate.",
             "- Report only what you can see. Write \"unknown\" if you cannot see it; never write \"absent\" for something you cannot see.",
             "- Do not extend a partly visible serration to the whole jaw. Teeth that are not visible are unknown, not absent."]
    if ref:
        rules += ["- q = value in the query image, r = value in the reference image, judged separately on each image.",
                  "- rel = \"match\" only if q and r are both definite and the same; \"different\" only if both are definite, differ, and the part is comparable.",
                  "- If the view, the jaw state, occlusion or resolution make the part not comparable, set rel = \"unknown\" and say why in cmp.",
                  "- A difference that may only be a product variant or size is still recorded (say so in why); one reference product never rules out the class."]
    if kn:
        rules += ["- The knowledge tells you where to look; every value you write must come from the images, never from the knowledge."]
    if mode == "C01":
        rules += ["- q = value in the query image. rel compares q with the candidate knowledge: \"match\" if q is a value the knowledge lists, "
                  "\"different\" if q is definite and the knowledge lists only other values as typical, otherwise \"unknown\"."]
    if len(query_views) > 1:
        rules += ["- v = the query image your q comes from: \"top\" or \"side\" (use the side view for the working end when it shows it better)."]
    rules += ["", "Observation conditions:"] + [f"- {k}: {t}" for k, t in K.OBSERVE.items()]
    rules += ["", "Attributes and allowed values (plus unknown | not_applicable):"] + [f"- {p}.{a}: {' | '.join(V.SCHEMA[p][a])}" for p in V.PARTS for a in V.SCHEMA[p]]
    fields = ['"q": "..."'] + (['"r": "..."'] if ref else []) + ['"rel": "match|different|unknown|not_applicable"',
                                                                 '"cmp": "comparable|view_differs|state_differs|occluded|low_resolution|not_visible"']
    fields += (['"v": "top|side"'] if len(query_views) > 1 else []) + ['"why": "at most 8 words, only if rel is different or cmp is not comparable"']
    rules += ["", "Answer with one JSON object only: one entry per attribute above, in this form:",
              '{"<part>.<attribute>": {' + ", ".join(fields) + "}, ...}"]
    out.append(("text", "\n".join(rules)))
    return out


def prompt_text(lay: list[tuple[str, str]]) -> str:
    """All text segments with image placeholders (the cache-key text; images enter the key by their ids)."""
    return "\n".join(v if k == "text" else f"<image:{v}>" for k, v in lay)


def _norm(x, allowed, syn=None) -> str:
    v = str(x if x is not None else "unknown").strip().lower().replace(" ", "_")
    v = (syn or {}).get(v, (syn or {}).get(v.replace("_", " "), v))
    return v if v in allowed else "invalid"


def parse(mode: str, text: str | None, query_views: list[str]) -> dict:
    """-> {"ok", "comparisons": [...], "invalid": [...]}; one comparison per attribute (missing -> unknown)."""
    j = extract_json(text)
    out = {"ok": isinstance(j, dict), "comparisons": [], "invalid": [], "parser": PARSER_VERSION}
    if not isinstance(j, dict):
        return out
    ref = mode in ("C02", "C03")
    for key in KEYS:
        part, att = key.split(".", 1)
        e = j.get(key) if isinstance(j.get(key), dict) else {}
        q = D._val(e.get("q"))
        if not V.valid(part, att, q):
            out["invalid"].append(f"{key}.q={q}")
            q = "unknown"
        r = None
        if ref:
            r = D._val(e.get("r"))
            if not V.valid(part, att, r):
                out["invalid"].append(f"{key}.r={r}")
                r = "unknown"
        rel = _norm(e.get("rel"), RELATIONS, REL_SYN)
        if rel == "invalid":
            out["invalid"].append(f"{key}.rel")
            rel = "unknown"
        cmp_ = _norm(e.get("cmp") or "comparable", COMPARABILITY)
        if cmp_ == "invalid":
            out["invalid"].append(f"{key}.cmp")
            cmp_ = "not_visible"
        view = (str(e.get("v") or "").lower() or None) if len(query_views) > 1 else query_views[0]
        out["comparisons"].append({"part": part, "attribute": att, "query_observation": q, "reference_observation": r, "relation_model": rel,
                                   "comparability": cmp_, "query_evidence_view": view if view in ("top", "side") else None,
                                   "reference_evidence_view": "reference_image" if ref else None, "reason": str(e.get("why") or "")[:120],
                                   "present_in_response": bool(e)})
    return out
