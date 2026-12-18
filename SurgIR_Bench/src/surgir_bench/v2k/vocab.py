"""Shared part / attribute vocabulary of Phase 12 (V2K), frozen as vocab_v1.

The same controlled values are used by the Qwen description schema (query side) and by the knowledge normalisation
(candidate side), so structured matching (S03) compares like with like. Free-text values that no rule maps stay in the
knowledge text (S01 / S02) but never enter S03. "unknown" and "not_applicable" never count as evidence.
"""
from __future__ import annotations

import re

VOCAB_VERSION = "vocab_v1"
PARTS = ("overall", "working_end", "joint", "shank", "handle")
NON_EVIDENCE = {"unknown", "not_applicable", None, ""}

# part -> attribute -> allowed values (besides unknown / not_applicable)
SCHEMA: dict[str, dict[str, list[str]]] = {
    "overall": {"jaw_state": ["open", "partially_open", "closed"], "symmetry": ["symmetric", "asymmetric"],
                "overall_curvature": ["straight", "curved", "angled"]},
    "working_end": {"type": ["jaws", "blades", "prongs", "single_blade", "loop_or_ring", "hook", "other"],
                    "curvature": ["straight", "curved", "angled"],
                    "jaw_surface": ["serrated", "smooth", "fine_longitudinal_grooves", "teeth", "other"],
                    "serration_extent": ["full_length", "partial", "none"],
                    "tip_teeth": ["present", "absent"], "fenestration": ["present", "absent"],
                    "tip_shape": ["pointed", "blunt", "rounded"]},
    "joint": {"present": ["present", "absent"], "type": ["box_lock", "screw_or_pivot", "spring", "other"]},
    "shank": {"relative_length": ["long", "medium", "short"], "curvature": ["straight", "curved", "angled"],
              "thickness": ["slender", "thick"]},
    "handle": {"ring_handle": ["present", "absent"], "ratchet": ["present", "absent"], "spring": ["present", "absent"]},
}

# ---------------------------------------------------------------------------------------- knowledge normalisation (frozen)
# KB v1 attribute index (Phase 10B.3) attribute -> (part, vocab attribute, value map)
KB1_MAP: dict[str, tuple[str, str, dict[str, str]]] = {
    "curvature": ("working_end", "curvature", {"straight": "straight", "curved": "curved", "angled": "angled", "curved_sideways": "curved"}),
    "jaw_surface": ("working_end", "jaw_surface", {"serrated": "serrated", "smooth": "smooth", "fine_teeth": "teeth"}),
    "toothed": ("working_end", "tip_teeth", {"true": "present", "false": "absent"}),
    "fenestrated": ("working_end", "fenestration", {"true": "present", "false": "absent"}),
    "serration_extent": ("working_end", "serration_extent", {"full_jaw": "full_length", "half_of_jaw": "partial"}),
    "tip_profile": ("working_end", "tip_shape", {"sharp/sharp": "pointed", "blunt/blunt": "blunt"}),
    "prong_tip": ("working_end", "tip_shape", {"sharp": "pointed", "blunt": "blunt"}),
    "working_end_type": ("working_end", "type", {"blade": "blades", "prong": "prongs"}),
    "handle_design": ("handle", "ring_handle", {"ring_handle": "present"}),
    "locking_mechanism": ("handle", "ratchet", {"ratchet": "present"}),
}
# KB v1 attributes that are kept as text only (visual, no vocab attribute) and the non-visual ones (never matched)
KB1_TEXT_PART = {"teeth_pattern": "working_end", "serration_pattern": "working_end", "jaw_design": "working_end", "tying_platform": "working_end",
                 "jaw_width_qualitative": "working_end", "blade_edge": "working_end", "prong_count": "working_end",
                 "jaw_to_shank_length_ratio": "shank", "pattern_weight": "overall"}
KB1_NON_VISUAL = {"overall_length", "jaw_or_blade_width", "jaw_or_blade_depth", "tip_width", "angle_deg", "figure_size", "teeth_size",
                  "handle_number"}
KB1_MANUFACTURER_SPECIFIC = {"tungsten_carbide_inserts"}

# KB v3 educational facts: attribute -> (part, vocab attribute or None, [(regex, value)])
KB3_MAP: dict[str, tuple[str, str | None, list[tuple[str, str]]]] = {
    "working_end_curvature": ("working_end", "curvature", [(r"right[- ]?angle|angled|angulat", "angled"), (r"curv|bent", "curved"),
                                                           (r"straight", "straight")]),
    "tooth_presence": ("working_end", "tip_teeth", []),        # polarity decides (present / absent)
    "jaw_surface": ("working_end", "jaw_surface", [(r"longitudinal|atraumatic", "fine_longitudinal_grooves"), (r"serrat|ridg|groov", "serrated"),
                                                   (r"smooth", "smooth"), (r"teeth|tooth", "teeth")]),
    "serration_coverage": ("working_end", "serration_extent", [(r"full|entire|whole|all the way", "full_length"),
                                                               (r"half|partial|distal|tip only|part of", "partial")]),
    "fenestrated": ("working_end", "fenestration", []),         # polarity decides
    "tip_shape": ("working_end", "tip_shape", [(r"point|sharp", "pointed"), (r"round", "rounded"), (r"blunt", "blunt")]),
    "prong_tip_shape": ("working_end", "tip_shape", [(r"sharp|point", "pointed"), (r"blunt", "blunt")]),
    "working_end_type": ("working_end", "type", [(r"blade", "blades"), (r"prong|rake", "prongs"), (r"jaw", "jaws"), (r"ring|loop", "loop_or_ring"),
                                                 (r"hook", "hook")]),
    "working_end_geometry": ("working_end", None, []),
    "locking_mechanism": ("handle", "ratchet", [(r"ratchet|lock", "present")]),
    "handle_type": ("handle", "ring_handle", [(r"ring|finger", "present")]),
    "joint_structure": ("joint", "type", [(r"box", "box_lock"), (r"screw|pivot|rivet", "screw_or_pivot"), (r"spring", "spring")]),
    "shaft_structure": ("shank", None, []),
    "overall_morphology": ("overall", None, []),
    "serration_pattern": ("working_end", None, []),
    "tooth_pattern": ("working_end", None, []),
    "ends": ("working_end", None, []),
    "retention_mode": ("handle", None, []),
    "blade_edge": ("working_end", None, []),
}
KB3_NON_VISUAL = {"clinical_function", "overall_length", "material", "working_end_length", "angle", "pattern_weight"}


def norm_kb3(attribute: str, value: str | None, polarity: str | None) -> tuple[str, str | None, str | None] | None:
    """KB v3 fact -> (part, vocab attribute or None, vocab value or None); None if the attribute is not a visual part fact."""
    if attribute not in KB3_MAP:
        return None
    part, att, rules = KB3_MAP[attribute]
    if att is None:
        return part, None, None
    if not rules:                                              # presence attributes: the extracted polarity
        return part, att, {"present": "present", "absent": "absent"}.get(polarity or "", None)
    v = (value or "").lower()
    for rx, out in rules:
        if re.search(rx, v):
            if polarity == "absent" and out == "present":
                return part, att, "absent"
            return part, att, out
    return part, att, None


def render(part: str, attribute: str, value: str) -> str:
    """Template phrase shared by the query and knowledge texts (no class name)."""
    a = attribute.replace("_", " ")
    v = value.replace("_", " ")
    if value in ("present", "absent"):
        return f"{part.replace('_', ' ')} {a}: {'yes' if value == 'present' else 'no'}"
    return f"{part.replace('_', ' ')} {a}: {v}"


def valid(part: str, attribute: str, value: str | None) -> bool:
    return value in SCHEMA.get(part, {}).get(attribute, []) or value in ("unknown", "not_applicable")
