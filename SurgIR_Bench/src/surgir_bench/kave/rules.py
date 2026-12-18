"""Observation consistency rules. Same logic as scripts/phase11a1_common.check_observation (and the 11A.1 review page);
tests/test_phase11b.py checks the two implementations against each other."""
from __future__ import annotations

import json

UNKNOWN_REASONS = ("region_out_of_frame", "occluded", "resolution_insufficient", "partial_view", "viewpoint_unsuitable",
                   "state_not_applicable", "ambiguous_appearance", "other")


def _canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def check_observation(attr: dict, obs: dict, states: dict, unknown_reasons=UNKNOWN_REASONS) -> list[str]:
    """Violations of one attribute observation {value, visibility, unknown_reason, reason_text}; states {"jaw_state": v}."""
    out = []
    vis_field = (attr.get("visibility") or {}).get("field", "visibility")
    value, vis = obs.get("value"), obs.get("visibility")
    if not value:
        out.append("observed value missing")
    if not vis:
        out.append(f"{vis_field} missing")
    if value == "unknown":
        r = obs.get("unknown_reason")
        if not r:
            out.append("unknown requires an UNKNOWN reason")
        elif r not in unknown_reasons:
            out.append(f"unknown UNKNOWN reason {r}")
        elif r == "other" and not (obs.get("reason_text") or "").strip():
            out.append("UNKNOWN reason 'other' requires a text")
    for var in (attr.get("applicable_states") or {}):
        if not states.get(var):
            out.append(f"state {var} missing")
    for rule in attr.get("consistency_rules") or []:
        fired = False
        if "when_value_in" in rule:
            fired = value in rule["when_value_in"]
        elif "when_visibility_in" in rule:
            fired = vis in rule["when_visibility_in"]
        elif "when_state_not_in" in rule:
            fired = any(states.get(var) and states.get(var) not in allowed for var, allowed in rule["when_state_not_in"].items())
        if not fired or not value or not vis:
            continue
        bad = False
        if "require_visibility_in" in rule and vis not in rule["require_visibility_in"]:
            bad = True
        if "require_value_in" in rule and value not in rule["require_value_in"]:
            bad = True
        if "forbid_value_in" in rule and value in rule["forbid_value_in"]:
            bad = True
        if "require_reason" in rule and value == "unknown" and obs.get("unknown_reason") != rule["require_reason"]:
            bad = True
        if bad:
            out.append(rule.get("message") or _canon(rule))
    return out


def is_definitive(attr: dict, obs: dict, states: dict) -> tuple[bool, list[str]]:
    """A consistent observation whose value is neither unknown nor missing (state applicability is part of the rules)."""
    v = check_observation(attr, obs, states)
    value = obs.get("value")
    return (not v and value not in (None, "", "unknown")), v
