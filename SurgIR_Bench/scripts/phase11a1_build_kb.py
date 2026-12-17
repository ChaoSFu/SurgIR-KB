#!/usr/bin/env python3
"""Phase 11A.1: build KB v1.1 = Phase 11A draft + revision overlay (docs/phase11a1_protocol.md section 2).

  python scripts/phase11a1_build_kb.py
  -> ../reports/phase11a1_contrastive_kb.jsonl (committed, no third-party text), reports/phase11a1_contrastive_kb_full.jsonl (local),
     ../reports/phase11a1_knowledge_version.json (committed: knowledge_version_hash, attribute hashes)

The 11A statuses (scripts/phase11a_build_kb.py, protocol 3.5 / 3.6) are reused unchanged; VERIFIED is never assigned here.
The 11A draft, the 11A KB and the evidence pool are read only.
"""
from __future__ import annotations

import collections
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a1_common as C1  # noqa: E402
import phase11a_build_kb as BK  # noqa: E402
import phase11a_common as C  # noqa: E402
from surgir_bench.common import sha256_file, utc_now  # noqa: E402

EXTRA = ("value_labels", "visibility", "partial_detail", "consistency_rules", "applicable_states", "rule_strength", "rule_notes",
         "mapping_notes", "proposed_role", "deferred", "deferral_reason", "revision")


def enrich(cards: list[dict], draft: dict, rev: dict, c1: dict) -> list[dict]:
    roles = rev.get("roles") or {}
    states_for = set(c1["pilot"]["state_variables_for"])
    out = []
    for card in cards:
        card = copy.deepcopy(card)
        dp = draft["pairs"].get(card["pair_id"]) or {}
        by_name = {d["attribute"]: d for d in dp.get("discriminative", [])}
        for a in card["discriminative_attributes"]:
            d = by_name[a["attribute_name"]]
            for k in EXTRA:
                if k in d:
                    a[k] = copy.deepcopy(d[k])
            a.setdefault("visibility", copy.deepcopy(rev["default_visibility"]))
            a.setdefault("consistency_rules", [])
            a.setdefault("revision", [])
            a["deferred"] = bool(a.get("deferred"))
            a.setdefault("proposed_role", roles.get(a["attribute_id"], "not_in_pilot"))
        card["schema"] = "phase11a1-contrastive-card/v1"
        card["kb_version"] = rev["version"]
        card["state_variables"] = {k: copy.deepcopy(v) for k, v in rev["state_variables"].items()} if card["pair_id"] in states_for else {}
        card["unknown_reasons"] = copy.deepcopy(rev["unknown_reasons"])
        card["revised_in_11a1"] = card["pair_id"] in (rev.get("pairs") or {})
        card["generated_by"] = "assistant draft from the evidence pool + 11A.1 revision overlay (not expert-verified)"
        out.append(card)
    return out


def add_hashes(public: list[dict], full: list[dict]) -> dict:
    hashes = {}
    for pc, fc in zip(public, full):
        for pa, fa in zip(pc["discriminative_attributes"], fc["discriminative_attributes"]):
            h = C1.attribute_sha256(pa)
            pa["attribute_sha256"] = fa["attribute_sha256"] = h
            hashes[pa["attribute_id"]] = {"attribute_sha256": h, "review_status": pa["review_status"], "auto_status": pa["auto_status"],
                                          "proposed_role": pa["proposed_role"], "deferred": pa["deferred"], "pair_id": pc["pair_id"]}
    return hashes


def main() -> int:
    c1 = C1.cfg1()
    c = C.load_yaml(C.resolve_path(c1["base_config"]))
    rev = C1.revision(c1)
    base_path, rev_path = C.resolve_path(c1["base_draft"]), C.resolve_path(c1["revision"])
    draft = C1.merged_draft(C.load_yaml(base_path), rev)
    pool_path = C.resolve_path("reports/phase11a_evidence_pool.json")
    pool = {e["ev_id"]: e for e in C.read_json(pool_path)["evidence"]}
    excluded = rev.get("excluded_evidence") or {}
    for pid, dp in draft["pairs"].items():
        bad = sorted(C1.cited_ids(dp) & set(excluded))
        if bad:
            raise SystemExit(f"{pid} cites excluded evidence {bad}")
    missing = sorted(set(excluded) - set(pool))
    if missing:
        raise SystemExit(f"excluded evidence ids not in the pool: {missing}")
    pats = C.type_patterns(C.all_types(c))
    full = enrich(BK.build(draft, pool, c, pats, full=True), draft, rev, c1)
    public = enrich(BK.build(draft, pool, c, pats, full=False), draft, rev, c1)
    bad = [(x["pair_id"], x["unknown_evidence_ids"]) for x in full if x["unknown_evidence_ids"]]
    if bad:
        raise SystemExit(f"draft cites evidence ids that are not in the pool: {bad}")
    if any("quote" in e for card in public for a in card["discriminative_attributes"] for side in a["supporting_evidence"].values() for e in side):
        raise SystemExit("public KB would contain source text")
    if any(a["review_status"] == "VERIFIED" for x in full for a in x["discriminative_attributes"]):
        raise SystemExit("VERIFIED can only come from a human review")
    hashes = add_hashes(public, full)
    kvh = C1.knowledge_version_hash(public)
    for x in public + full:
        x["knowledge_version_hash"] = kvh
    C.write_jsonl(C.resolve_path(c1["outputs"]["kb_full"]), full)
    C.write_jsonl(C.resolve_path(c1["outputs"]["kb_public"]), public)
    st = collections.Counter(a["review_status"] for x in public for a in x["discriminative_attributes"])
    version = {"schema": "phase11a1-knowledge-version/v1", "version": rev["version"], "label": rev["label"], "created_at": utc_now(),
               "knowledge_version_hash": kvh,
               "hash_method": "sha256 over the canonical JSON (sorted keys) of the public cards in pair order, built_at and knowledge_version_hash removed; "
                              "attribute_sha256 = sha256 of the public attribute without review fields",
               "inputs": {"base_draft_sha256": sha256_file(base_path), "revision_sha256": sha256_file(rev_path),
                          "evidence_pool_sha256": sha256_file(pool_path), "base_config_sha256": sha256_file(C.resolve_path(c1["base_config"]))},
               "attribute_status": dict(st), "pair_status": {x["pair_id"]: x["pair_status"] for x in public},
               "excluded_evidence": excluded, "attributes": hashes}
    C.write(C.resolve_path(c1["outputs"]["version"]), version)
    print("knowledge_version_hash", kvh[:16], dict(st))
    print({x["pair_id"]: [(a["attribute_name"], a["review_status"], a["proposed_role"]) for a in x["discriminative_attributes"]] for x in public
           if x["pair_id"] in c1["pilot"]["pairs"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
