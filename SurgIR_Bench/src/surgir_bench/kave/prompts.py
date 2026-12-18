"""Frozen prompt templates of Phase 11B (version kave_prompts_v1). Choice prompts show the two candidate names in the given
order; observation prompts never show a candidate name or a value-to-candidate mapping."""
from __future__ import annotations

import hashlib

PROMPT_VERSION = "kave_prompts_v1"
VIEW_ORDER = ("top", "crop", "side")
VIEW_TEXT = {
    "top": "a top-view photograph of the whole instrument lying on a tray",
    "crop": "an enlarged crop of the working end of the instrument, cut from the top-view photograph at its original resolution",
    "side": "a side-view close-up photograph of the working end of the same instrument",
}
UNKNOWN_REASONS_EN = {
    "region_out_of_frame": "the relevant region is outside the image or cut off",
    "occluded": "occluded (tray, the other jaw, another object or glare)",
    "resolution_insufficient": "too small or blurred to see even at full resolution",
    "partial_view": "only part of the region is visible, not enough to decide",
    "viewpoint_unsuitable": "the viewing angle does not show the structure (for example only its edge)",
    "state_not_applicable": "the instrument state does not allow the judgement (for example open jaws for a closed-jaw feature)",
    "ambiguous_appearance": "the appearance lies between two values",
    "other": "another reason (write it in reason_text)",
}
JAW_STATES = {"open": "clearly open", "partially_open": "partly open (tips apart, small opening)",
              "closed": "closed or nearly closed (tips touching or almost touching)", "unknown": "cannot be determined"}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ordered(views) -> list[str]:
    s = set(views)
    return [v for v in VIEW_ORDER if v in s]


def image_block(views) -> str:
    v = ordered(views)
    if len(v) == 1:
        return f"The image is {VIEW_TEXT[v[0]]}."
    return "\n".join(f"Image {i}: {VIEW_TEXT[x]}." for i, x in enumerate(v, 1))


def general_block(texts: dict) -> str:
    return ("General type knowledge from the instrument knowledge base:\n"
            f"A: {texts['A']}\nB: {texts['B']}")


def contrastive_block(attrs: list[dict]) -> str:
    """Decision attributes only (exploratory and observation-only content never enters a prompt)."""
    lines = ["Discriminative knowledge for these two candidates (typical type-level differences, not absolute rules):"]
    for i, a in enumerate(attrs, 1):
        p = a["prompt"]
        lines.append(f"{i}. {p['name']}: look at {p['region']}. Needed view: {p['required_view']}.")
        for c in ("A", "B"):
            if a["typical"].get(c):
                lines.append(f"   {c} typically: {a['typical'][c]}.")
        lines.append(f"   How to use: {p['strength']}.")
        if p.get("unusable_when"):
            lines.append(f"   Do not use this cue when {p['unusable_when']}.")
        if a.get("applicable_states"):
            st = ", ".join(f"{k} = {' / '.join(v)}" for k, v in a["applicable_states"].items())
            lines.append(f"   Applies only when {st}.")
    lines.append("If a cue cannot be observed in the image(s), do not guess it.")
    return "\n".join(lines)


def choice_prompt(views, names: dict, knowledge: str | None = None) -> str:
    parts = [image_block(views), "",
             "The instrument is one of these two candidate types:", f"A: {names['A']}", f"B: {names['B']}"]
    if knowledge:
        parts += ["", knowledge]
    parts += ["", "Decide which candidate it is. Answer with one JSON object only, no other text:",
              '{"choice": "A" or "B" or "UNKNOWN", "reason": "<one short sentence about the visible evidence>"}',
              'Use "UNKNOWN" only if the image(s) do not allow a decision.']
    return "\n".join(parts)


def observe_prompt(views, attrs: list[dict]) -> str:
    """Name-blind, mapping-blind observation of the pair's pilot attributes (decision and exploratory)."""
    out = [image_block(views), "",
           "Describe only what is visible on the working end of the instrument. Do not try to identify or name the instrument.",
           "Not seeing a structure is not evidence that it is absent. If only part of a region is visible, do not infer the rest.", "",
           "First report the jaw state, one of: " + "; ".join(f"{k} ({v})" for k, v in JAW_STATES.items()) + ".", "",
           "Then report each attribute below."]
    for a in attrs:
        p = a["prompt"]
        out += [f'Attribute "{a["short_id"]}" - {p["name"]}',
                f"  Look at: {p['region']}.",
                f"  Question: {p['question']}",
                "  visibility, one of: " + "; ".join(f"{k} ({v})" for k, v in p["visibility"].items()) + ".",
                "  observed_value, one of: " + "; ".join(f"{k} ({v})" for k, v in p["values"].items()) + ".",
                f"  Rules: {p['rules']}"]
        if a.get("applicable_states"):
            out.append("  This attribute applies only when " +
                       ", ".join(f"{k} is {' or '.join(v)}" for k, v in a["applicable_states"].items()) +
                       '; otherwise answer "unknown" with unknown_reason "state_not_applicable".')
    out += ["", "unknown_reason (only when the value is unknown), one of: " + "; ".join(f"{k} ({v})" for k, v in UNKNOWN_REASONS_EN.items()) + ".",
            "", "Answer with one JSON object only, no other text:",
            '{"jaw_state": {"value": "...", "unknown_reason": null}, "attributes": [{"attribute_id": "...", "visibility": "...", '
            '"observed_value": "...", "applicable_state": true, "evidence_region": "<where, in which image>", '
            '"evidence_sufficiency": "sufficient" or "insufficient", "unknown_reason": null, "reason_text": ""}]}',
            "Give one entry per attribute, in the order listed."]
    return "\n".join(out)
