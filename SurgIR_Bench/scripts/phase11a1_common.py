"""Shared helpers of the Phase 11A.1 scripts (docs/phase11a1_protocol.md). Read-only on every KB and on all Phase 11A outputs."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a_common as C  # noqa: E402

CONFIG = "configs/phase11a1.yaml"
REVIEW_FIELDS = {"review_status", "reviewer", "review_method"}
VOLATILE_CARD_FIELDS = {"built_at", "knowledge_version_hash"}
EV_RE = re.compile(r"ev:[0-9a-f]{12}")


def cfg1() -> dict:
    return C.load_yaml(C.resolve_path(CONFIG))


def revision(c1: dict) -> dict:
    return C.load_yaml(C.resolve_path(c1["revision"]))


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha_obj(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def attribute_sha256(attr: dict) -> str:
    """Hash of an attribute's content (public view), without review fields and without its own hash."""
    return sha_obj({k: v for k, v in attr.items() if k not in REVIEW_FIELDS | {"attribute_sha256"}})


def knowledge_version_hash(cards: list[dict]) -> str:
    """Hash of the public KB content: cards in pair order, build time removed."""
    rows = [canonical({k: v for k, v in x.items() if k not in VOLATILE_CARD_FIELDS}) for x in sorted(cards, key=lambda x: x["pair_id"])]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def cited_ids(obj) -> set[str]:
    return set(EV_RE.findall(canonical(obj)))


def merged_draft(base: dict, rev: dict) -> dict:
    """11A draft with the 11A.1 overlay applied (pair-level keys replaced; other pairs untouched)."""
    d = copy.deepcopy(base)
    for pid, upd in (rev.get("pairs") or {}).items():
        d["pairs"].setdefault(pid, {}).update(copy.deepcopy(upd))
    return d


# ---------------------------------------------------------------------------------------------------------------------------
# Observation consistency (the visual review page implements the same rules in JavaScript).

def check_observation(attr: dict, obs: dict, states: dict, unknown_reasons: dict) -> list[str]:
    """Violations of one attribute observation. obs: {value, visibility, unknown_reason, reason_text};
    states: {"jaw_state": value}. Returns human-readable messages (empty = consistent)."""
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
            out.append(rule.get("message") or canonical(rule))
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# Whitelist (configs/phase11a1_knowledge_whitelist.yaml)

ELIGIBLE = ("NEEDS_HUMAN_REVIEW", "VERIFIED")
APPROVALS = ("pending", "approved", "needs_revision", "rejected")


def load_whitelist(c1: dict, version: dict) -> tuple[dict, str]:
    """Whitelist entries by attribute id and the file sha256. Refuses a whitelist bound to another knowledge version or with an
    attribute hash that no longer matches the KB."""
    p = C.resolve_path(c1["whitelist"])
    w = C.load_yaml(p)
    if w.get("knowledge_version_hash") != version["knowledge_version_hash"]:
        raise SystemExit(f"whitelist is bound to knowledge version {str(w.get('knowledge_version_hash'))[:12]}, KB is "
                         f"{version['knowledge_version_hash'][:12]}: run scripts/phase11a1_whitelist.py init")
    entries = {}
    for e in w.get("entries") or []:
        a = version["attributes"].get(e["attribute_id"])
        if a is None or a["attribute_sha256"] != e["attribute_sha256"]:
            raise SystemExit(f"whitelist entry {e['attribute_id']} does not match the KB attribute hash")
        if e.get("approval") not in APPROVALS:
            raise SystemExit(f"whitelist entry {e['attribute_id']}: unknown approval {e.get('approval')}")
        if e["approval"] == "approved" and not ((e.get("review") or {}).get("reviewer") and (e.get("review") or {}).get("method")):
            raise SystemExit(f"whitelist entry {e['attribute_id']} is approved without reviewer and method")
        if a.get("deferred") and e["approval"] == "approved":
            raise SystemExit(f"deferred attribute {e['attribute_id']} cannot be approved")
        entries[e["attribute_id"]] = e
    return entries, hashlib.sha256(p.read_bytes()).hexdigest()


__all__ = ["cfg1", "revision", "canonical", "sha_obj", "attribute_sha256", "knowledge_version_hash", "cited_ids", "merged_draft",
           "check_observation", "load_whitelist", "ELIGIBLE", "APPROVALS"]
