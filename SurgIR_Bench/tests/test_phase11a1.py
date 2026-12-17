"""Phase 11A.1 helpers: revision overlay, observation consistency rules, version / attribute hashes, whitelist binding, page
payload and AI-assisted draft (synthetic inputs plus the committed revision config; no dataset image, no model)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import phase11a1_ai_draft as AD  # noqa: E402
import phase11a1_common as C1  # noqa: E402
import phase11a1_composition as CO  # noqa: E402
import phase11a1_visual_html as VH1  # noqa: E402
import phase11a1_whitelist as WL  # noqa: E402
import phase11a_common as C  # noqa: E402

REV = C.load_yaml(Path(__file__).resolve().parents[1] / "configs" / "phase11a1_revision.yaml")
UR = REV["unknown_reasons"]


def attr(pid: str, name: str) -> dict:
    return next(a for a in REV["pairs"][pid]["discriminative"] if a["attribute"] == name)


def test_overlay_replaces_only_named_pairs_and_cites_no_excluded_evidence():
    base = {"pairs": {"P03": {"discriminative": [{"attribute": "x"}], "shared": [1]}, "P06": {"discriminative": [{"attribute": "y"}]}}}
    m = C1.merged_draft(base, {"pairs": {"P03": {"discriminative": [{"attribute": "z"}]}}})
    assert m["pairs"]["P03"] == {"discriminative": [{"attribute": "z"}], "shared": [1]}
    assert m["pairs"]["P06"] == base["pairs"]["P06"] and base["pairs"]["P03"]["discriminative"] == [{"attribute": "x"}]
    assert not C1.cited_ids(REV["pairs"]) & set(REV["excluded_evidence"])


def test_serration_extent_partial_view_cannot_be_distal_half_only():
    a = attr("P03", "serration_extent")
    ok = {"value": "distal_half_only", "visibility": "complete_extent_visible"}
    assert C1.check_observation(a, ok, {}, UR) == []
    assert C1.check_observation(a, {"value": "distal_half_only", "visibility": "partial_visible"}, {}, UR)
    assert C1.check_observation(a, {"value": "full_jaw_length", "visibility": "truncated_or_occluded"}, {}, UR)
    assert C1.check_observation(a, {"value": "unknown", "visibility": "partial_visible"}, {}, UR)            # reason missing
    assert C1.check_observation(a, {"value": "unknown", "visibility": "partial_visible", "unknown_reason": "partial_view"}, {}, UR) == []
    assert C1.check_observation(a, {"value": "unknown", "visibility": "partial_visible", "unknown_reason": "other"}, {}, UR)
    assert attr("P03", "jaw_to_shank_length_ratio")["deferred"] is True


def test_closure_shape_only_for_closed_jaws_and_tip_teeth_visibility():
    a = attr("P05", "jaw_closure_shape")
    good = {"value": "gap_between_bowed_jaws", "visibility": "whole_region_visible"}
    assert C1.check_observation(a, good, {"jaw_state": "closed"}, UR) == []
    assert C1.check_observation(a, good, {"jaw_state": "partially_open"}, UR)
    assert C1.check_observation(a, good, {}, UR)                                                               # state missing
    na = {"value": "unknown", "visibility": "whole_region_visible", "unknown_reason": "state_not_applicable"}
    assert C1.check_observation(a, na, {"jaw_state": "open"}, UR) == []
    assert C1.check_observation(a, {**na, "unknown_reason": "occluded"}, {"jaw_state": "open"}, UR)
    t = attr("P05", "tip_teeth")
    assert C1.check_observation(t, {"value": "no_teeth", "visibility": "tip_end_partial"}, {}, UR)
    assert C1.check_observation(t, {"value": "no_teeth", "visibility": "tip_end_clear"}, {}, UR) == []
    assert C1.check_observation(t, {"value": "teeth_present", "visibility": "tip_end_not_visible"}, {}, UR)
    assert t["rule_strength"]["teeth_present"] == "supportive_not_exclusive" and t["variant_exceptions"]


def test_hashes_ignore_build_time_and_review_fields():
    card = {"pair_id": "P01", "built_at": "t1", "x": 1, "discriminative_attributes": []}
    h = C1.knowledge_version_hash([card])
    assert h == C1.knowledge_version_hash([{**card, "built_at": "t2", "knowledge_version_hash": "zzz"}])
    assert h != C1.knowledge_version_hash([{**card, "x": 2}])
    a = {"attribute_id": "P01.a", "label": "l", "review_status": "NEEDS_HUMAN_REVIEW", "reviewer": None}
    assert C1.attribute_sha256(a) == C1.attribute_sha256({**a, "reviewer": "someone", "review_status": "VERIFIED", "attribute_sha256": "x"})
    assert C1.attribute_sha256(a) != C1.attribute_sha256({**a, "label": "m"})


def _version():
    return {"version": "11A.1", "knowledge_version_hash": "k" * 64,
            "attributes": {"P03.s": {"attribute_sha256": "a" * 64, "review_status": "NEEDS_HUMAN_REVIEW", "proposed_role": "primary", "deferred": False},
                           "P03.r": {"attribute_sha256": "b" * 64, "review_status": "NEEDS_HUMAN_REVIEW", "proposed_role": "excluded", "deferred": True},
                           "P01.v": {"attribute_sha256": "c" * 64, "review_status": "VARIANT_DEPENDENT", "proposed_role": "not_in_pilot", "deferred": False},
                           "P05.t": {"attribute_sha256": "d" * 64, "review_status": "NEEDS_HUMAN_REVIEW", "proposed_role": "primary", "deferred": False}}}


def test_whitelist_init_and_apply():
    v = _version()
    ents = WL.init_entries(v, None)
    assert [e["attribute_id"] for e in ents] == ["P03.s", "P05.t"] and all(e["approval"] == "pending" for e in ents)
    w = {"knowledge_version_hash": v["knowledge_version_hash"], "entries": copy.deepcopy(ents)}
    rev = {"schema": "phase11a1-knowledge-review/v1", "annotation_source": "human", "knowledge_version_hash": v["knowledge_version_hash"], "reviewer": "R",
           "reviews": {"P03.s": {"decision": "confirm", "method": "重读原文", "attribute_sha256": "a" * 64},
                       "P05.t": {"decision": "confirm", "method": "", "attribute_sha256": "d" * 64}}}
    w2, n = WL.apply_review(copy.deepcopy(w), rev)
    assert {e["attribute_id"]: e["approval"] for e in w2["entries"]} == {"P03.s": "approved", "P05.t": "pending"}   # confirm without method
    stale = copy.deepcopy(rev)
    stale["reviews"]["P03.s"]["attribute_sha256"] = "x" * 64
    assert WL.apply_review(copy.deepcopy(w), stale)[1]["stale"] == 1
    for bad in ({**rev, "annotation_source": "ai_assisted"}, {**rev, "knowledge_version_hash": "o" * 64}, {**rev, "reviewer": ""}):
        with pytest.raises(SystemExit):
            WL.apply_review(copy.deepcopy(w), bad)
    kept = WL.init_entries(v, w2)
    assert {e["attribute_id"]: e["approval"] for e in kept}["P03.s"] == "approved"
    v2 = copy.deepcopy(v)
    v2["attributes"]["P03.s"]["attribute_sha256"] = "e" * 64
    assert {e["attribute_id"]: e["approval"] for e in WL.init_entries(v2, w2)}["P03.s"] == "pending"           # changed attribute: reset


def test_load_whitelist_refuses_other_version_or_hash(tmp_path, monkeypatch):
    v = _version()
    p = tmp_path / "wl.yaml"
    monkeypatch.setattr(C, "resolve_path", lambda x: p if x == "wl" else Path(x))

    def check(w):
        WL.dump(p, w)
        return C1.load_whitelist({"whitelist": "wl"}, v)

    ents = WL.init_entries(v, None)
    assert set(check({"knowledge_version_hash": v["knowledge_version_hash"], "entries": ents})[0]) == {"P03.s", "P05.t"}
    with pytest.raises(SystemExit):
        check({"knowledge_version_hash": "o" * 64, "entries": ents})
    with pytest.raises(SystemExit):
        check({"knowledge_version_hash": v["knowledge_version_hash"], "entries": [{**ents[0], "attribute_sha256": "x" * 64}]})
    with pytest.raises(SystemExit):
        check({"knowledge_version_hash": v["knowledge_version_hash"], "entries": [{**ents[0], "approval": "approved", "review": {"reviewer": "R"}}]})


def test_visual_payload_shows_only_approved_knowledge_and_hides_deferred():
    def a(aid, sha, deferred=False):
        return {"attribute_id": aid, "attribute_name": aid.split(".")[1], "attribute_sha256": sha, "deferred": deferred, "label": aid,
                "verification_question": "q", "allowed_observed_values": ["x", "y", "unknown"], "visibility": {"field": "visibility", "values": ["clear"]},
                "candidate_a_expected_value": "va", "candidate_b_expected_value": "vb", "value_to_candidate": {"x": "a", "y": "b"},
                "supporting_evidence": {"a": [], "b": [], "contrastive": []}, "proposed_role": "primary"}
    card = {"candidate_a": "type:k", "candidate_b": "type:c", "state_variables": {"jaw_state": {"label": "s", "values": ["open"]}},
            "discriminative_attributes": [a("P03.s", "1"), a("P03.r", "2", deferred=True), a("P03.p", "3")]}
    wl = {"P03.s": {"attribute_sha256": "1", "approval": "approved", "review": {"reviewer": "R"}}, "P03.r": {"attribute_sha256": "2", "approval": "approved"},
          "P03.p": {"attribute_sha256": "3", "approval": "pending"}}
    obs, know, states = VH1.payload(card, "type:c", wl)                       # item shows Crile as A: mapping flips
    assert [o["id"] for o in obs] == ["P03.s", "P03.p"] and [k["id"] for k in know] == ["P03.s"]
    assert know[0]["A"] == "vb" and know[0]["map"] == {"x": "B", "y": "A"} and states[0]["id"] == "jaw_state"
    assert VH1.payload(card, "type:c", {**wl, "P03.s": {**wl["P03.s"], "attribute_sha256": "9"}})[1] == []      # stale hash: not shown


def test_ai_draft_checks_pairs_and_expands_rest():
    members = {"P03": ["V1", "V2"], "P05": ["V3", "V4", "V5"]}
    obs = {"source_note": "n", "reviewed_pages": {"P03": "p3", "P05": "p5"},
           "groups": [{"pair": "P05", "attribute": "t", "category": "c1", "text": "x", "to_check": "y", "items": ["V3"]},
                      {"pair": "P05", "attribute": "s", "category": "rest", "text": "x", "to_check": "y", "items": "rest_of_pair"}]}
    d = AD.build(obs, members, {"knowledge_version_hash": "k"})
    assert d["annotation_source"] == "ai_assisted" and d["reviewer"] is None and d["locked"] is False and d["verified"] is False
    assert sorted(d["items"]) == ["V3", "V4", "V5"] and [n["category"] for n in d["items"]["V4"]["ai_notes"]] == ["rest"]
    with pytest.raises(SystemExit):
        AD.build({**obs, "groups": [{**obs["groups"][0], "items": ["V1"]}]}, members, {"knowledge_version_hash": "k"})


def test_exact_mcnemar_floor():
    f = CO.mcnemar_floor(28, 0.05)
    assert f["floor_case"]["b"] == 6 and f["floor_case"]["c"] == 0 and f["floor_net_pp"] == 21.4
    assert CO.mcnemar_floor(12, 0.05)["floor_net_pp"] == 50.0
