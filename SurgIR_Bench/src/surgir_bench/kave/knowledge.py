"""KB v1.2 (KB v1.1 + the 11A.2 overlay built from the researcher's AI-assisted human review) and the pilot views used by
KAVE. Hashing follows Phase 11A.1: attribute_sha256 = sha256 of the canonical attribute without review fields;
knowledge_version_hash = sha256 over the canonical cards in pair order without build time and the hash itself."""
from __future__ import annotations

import copy
import hashlib
import json

from .rules import check_observation

REVIEW_FIELDS = {"review_status", "reviewer", "review_method", "review_11a2"}
VOLATILE_CARD_FIELDS = {"built_at", "knowledge_version_hash"}
PILOT_ROLES = ("primary_typical", "primary_supportive", "conditional_supportive", "exploratory_observation")
DECISION_USES = ("two_sided", "support_only", "none")


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha_obj(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def attribute_sha256(attr: dict) -> str:
    return sha_obj({k: v for k, v in attr.items() if k not in REVIEW_FIELDS | {"attribute_sha256"}})


def knowledge_version_hash(cards: list[dict]) -> str:
    rows = [canonical({k: v for k, v in x.items() if k not in VOLATILE_CARD_FIELDS}) for x in sorted(cards, key=lambda x: x["pair_id"])]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def attributes(card: dict) -> list[dict]:
    return [a for a in card.get("discriminative_attributes") or [] if isinstance(a, dict) and a.get("attribute_id")]


def attr_index(cards: list[dict]) -> dict:
    return {a["attribute_id"]: a for c in cards for a in attributes(c)}


# ---------------------------------------------------------------------------------------------------------------------------
# Review audit (the researcher's AI-assisted human review export)

def audit_review(review: dict, cards_v11: list[dict], expect: dict) -> dict:
    """Integrity of the review file against KB v1.1. Returns {ok, checks, problems, ...}; never modifies anything."""
    attrs = attr_index(cards_v11)
    cards = {c["pair_id"]: c for c in cards_v11}
    problems, checks = [], {}

    def chk(name, ok, detail=None):
        checks[name] = bool(ok)
        if not ok:
            problems.append(f"{name}: {detail}" if detail else name)

    for k in ("schema", "annotation_source", "knowledge_version_hash", "whitelist_sha256"):
        if k in expect:
            chk(f"{k} matches", review.get(k) == expect[k], f"{review.get(k)!r} != {expect[k]!r}")
    chk("knowledge version is KB v1.1", review.get("knowledge_version_hash") == knowledge_version_hash(cards_v11))
    kn, vi = review.get("knowledge") or [], review.get("visual") or []
    chk("knowledge entries", len(kn) == expect.get("n_knowledge", len(kn)), len(kn))
    chk("visual entries", len(vi) == expect.get("n_visual", len(vi)), len(vi))
    bad_k = [k["attribute_id"] for k in kn if (attrs.get(k["attribute_id"]) or {}).get("attribute_sha256") != k.get("attribute_sha256")]
    chk("knowledge attribute hashes", not bad_k, bad_k)
    statuses = {}
    for k in kn:
        s = ((k.get("review") or {}).get("human_review") or {}).get("status")
        statuses[s] = statuses.get(s, 0) + 1
    chk("every knowledge entry reviewed", statuses.get("confirmed", 0) + statuses.get("modified", 0) == len(kn), statuses)
    bad_v, viol, vstat, n_obs = [], [], {}, 0
    for v in vi:
        s = ((v.get("review") or {}).get("human_review") or {}).get("status")
        vstat[s] = vstat.get(s, 0) + 1
        B = (v.get("review") or {}).get("B") or {}
        states = {n: (x or {}).get("value") for n, x in (B.get("states") or {}).items()}
        for an, o in (B.get("obs") or {}).items():
            n_obs += 1
            a = attrs.get(an)
            if a is None or a["attribute_sha256"] != o.get("attribute_sha256"):
                bad_v.append(f"{v.get('id')}:{an}")
                continue
            msgs = check_observation(a, o, states, cards[v["pair"]].get("unknown_reasons") or {})
            if msgs:
                viol.append({"id": v.get("id"), "attribute": an, "violations": msgs})
    chk("visual attribute hashes", not bad_v, bad_v[:5])
    chk("every visual item reviewed", vstat.get("confirmed", 0) + vstat.get("modified", 0) == len(vi), vstat)
    chk("observation consistency", not viol, viol[:3])
    lim = review.get("limitations") or []
    return {"ok": not problems, "checks": checks, "problems": problems, "n_knowledge": len(kn), "n_visual": len(vi),
            "n_observations": n_obs, "consistency_violations": viol, "knowledge_review_status": statuses,
            "visual_review_status": vstat, "limitations_declared": lim,
            "provenance": "AI_DRAFT_WITH_HUMAN_REVIEW (not an independent blind annotation; no Stage A / B locks; nothing VERIFIED)"}


# ---------------------------------------------------------------------------------------------------------------------------
# KB v1.2

def build_v12(cards_v11: list[dict], overlay: dict, review: dict, built_at: str) -> tuple[list[dict], dict, dict]:
    """Apply the overlay; returns (public cards, version record, review record). Refuses VERIFIED or unknown roles."""
    rev = {k["attribute_id"]: k for k in review.get("knowledge") or []}
    ov = overlay.get("attributes") or {}
    roles = set(overlay.get("roles") or {})
    pilot_pairs = set(overlay.get("pilot_pairs") or [])
    cards, record = [], []
    known = attr_index(cards_v11)
    for aid in ov:
        if aid not in known:
            raise SystemExit(f"overlay attribute {aid} is not in KB v1.1")
    for c0 in cards_v11:
        c = copy.deepcopy(c0)
        changed = []
        for a in attributes(c):
            aid = a["attribute_id"]
            if a.get("review_status") == "VERIFIED":
                raise SystemExit(f"{aid} is VERIFIED in KB v1.1 - not expected")
            o = ov.get(aid)
            if not o:
                continue
            if o["role"] not in roles:
                raise SystemExit(f"{aid}: unknown role {o['role']}")
            if o.get("decision_use", "none") not in DECISION_USES:
                raise SystemExit(f"{aid}: unknown decision_use {o.get('decision_use')}")
            old_sha = a["attribute_sha256"]
            a["role_v12"] = o["role"]
            a["decision_use"] = o.get("decision_use", "none")
            if o.get("rule_strength"):
                a["rule_strength"] = dict(o["rule_strength"])
            r = o.get("revision") or {}
            if r.get("value_to_candidate") is not None:
                a["value_to_candidate"] = dict(r["value_to_candidate"])
            a["observation_only_values"] = list(r.get("observation_only_values") or [])
            if r.get("note") or o.get("note"):
                a["revision_note_11a2"] = r.get("note") or o.get("note")
            if o.get("prompt_en"):
                a["prompt_en"] = copy.deepcopy(o["prompt_en"])
            k = rev.get(aid)
            if k:
                rv = k.get("review") or {}
                hr = rv.get("human_review") or {}
                a["review_status"] = "AI_ASSISTED_REVIEWED"
                a["review_11a2"] = {"decision": rv.get("decision"), "reviewer_role": rv.get("role"), "method": rv.get("method"),
                                    "note": rv.get("note") or "", "status": hr.get("status"), "reviewer": hr.get("reviewer"),
                                    "reviewed_at": hr.get("reviewed_at"), "provenance": hr.get("provenance"),
                                    "reviewed_attribute_sha256_v11": k.get("attribute_sha256")}
            a["attribute_sha256"] = attribute_sha256(a)
            changed.append(aid)
            record.append({"attribute_id": aid, "pair": c["pair_id"], "attribute_sha256_v11": old_sha, "attribute_sha256_v12": a["attribute_sha256"],
                           "role_v11": a.get("proposed_role"), "role_v12": o["role"], "decision_use": a["decision_use"],
                           "in_pilot": c["pair_id"] in pilot_pairs and o["role"] in PILOT_ROLES,
                           "review": a.get("review_11a2"), "ai_suggestion": ((k or {}).get("ai_suggestion") or {}).get("ai_suggestion"),
                           "ai_suggested_role": ((k or {}).get("ai_suggestion") or {}).get("suggested_role"),
                           "value_to_candidate_v12": a.get("value_to_candidate"), "observation_only_values": a["observation_only_values"]})
        c["schema"] = "phase11a2-contrastive-card/v1"
        c["kb_version"] = "1.2"
        c["pilot_11b"] = c["pair_id"] in pilot_pairs
        c["revised_in_11a2"] = changed
        c["built_at"] = built_at
        cards.append(c)
    h = knowledge_version_hash(cards)
    for c in cards:
        c["knowledge_version_hash"] = h
    if any(a.get("review_status") == "VERIFIED" for c in cards for a in attributes(c)):
        raise SystemExit("VERIFIED is reserved for professional verification")
    version = {"schema": "phase11a2-knowledge-version/v1", "version": "11A.2", "label": "KB v1.2 (KB v1.1 + 11A.2 reviewed overlay)",
               "created_at": built_at, "knowledge_version_hash": h, "base_knowledge_version_hash": knowledge_version_hash(cards_v11),
               "hash_method": "as Phase 11A.1; review fields (review_status, reviewer, review_method, review_11a2) are not hashed",
               "attributes": {a["attribute_id"]: {"attribute_sha256": a["attribute_sha256"], "role_v12": a.get("role_v12"),
                                                  "decision_use": a.get("decision_use"), "review_status": a.get("review_status")}
                              for c in cards for a in attributes(c)},
               "pilot_pairs": sorted(pilot_pairs), "verified": 0}
    return cards, version, {"schema": "phase11a2-knowledge-review-record/v1", "created_at": built_at, "knowledge_version_hash": h,
                            "base_knowledge_version_hash": version["base_knowledge_version_hash"],
                            "provenance": "researcher's AI-assisted human review (reviewer F) + the 11A.2 specification; not VERIFIED",
                            "limitations": review.get("limitations") or [], "attributes": record}


# ---------------------------------------------------------------------------------------------------------------------------
# Pilot views (what KAVE and the knowledge prompts use)

def pilot_view(card: dict, cand_a_type: str) -> dict:
    """Attributes of a pilot pair expressed in the item's own A / B order. `cand_a_type` = the item's candidate A."""
    flip = card["candidate_a"] != cand_a_type
    to_item = {"a": "B" if flip else "A", "b": "A" if flip else "B"}
    out = []
    for a in attributes(card):
        role = a.get("role_v12")
        if role not in PILOT_ROLES:
            continue
        p = a.get("prompt_en") or {}
        out.append({"attribute_id": a["attribute_id"], "short_id": a["attribute_id"].split(".", 1)[1], "role": role,
                    "decision_use": a.get("decision_use", "none") if role != "exploratory_observation" else "none",
                    "values": list(a["allowed_observed_values"]), "visibility": a.get("visibility") or {},
                    "consistency_rules": a.get("consistency_rules") or [], "applicable_states": a.get("applicable_states"),
                    "value_to_candidate": {v: to_item[s] for v, s in (a.get("value_to_candidate") or {}).items()},
                    "observation_only_values": list(a.get("observation_only_values") or []),
                    "rule_strength": a.get("rule_strength") or {}, "prompt": p,
                    "typical": {to_item[s]: t for s, t in (p.get("typical") or {}).items()}, "attribute_sha256": a["attribute_sha256"]})
    return {"pair": card["pair_id"], "flip": flip, "attributes": out}


def decision_attributes(view: dict) -> list[dict]:
    return [a for a in view["attributes"] if a["decision_use"] != "none"]


def general_texts(type_cards: list[dict], types: list[str], exclude: list[str]) -> dict:
    """B02: family + KB v1 common attributes, without the excluded (discriminative) ones."""
    by = {r["instrument_type_id"]: r for r in type_cards}
    out = {}
    for t in types:
        r = by.get(t)
        if not r:
            raise SystemExit(f"type card {t} missing")
        seen, parts = set(), []
        for a in r.get("common_attributes") or []:
            k, v = a["attribute"], a["value"]
            if k in exclude or (k, str(v)) in seen:
                continue
            seen.add((k, str(v)))
            parts.append(f"{k.replace('_', ' ')}: {str(v).replace('_', ' ')}")
        out[t] = f"{r['canonical_name']} belongs to the family {r['family_name']}." + \
                 (f" Attributes common to the documented products: {'; '.join(parts)}." if parts else "")
    return out
