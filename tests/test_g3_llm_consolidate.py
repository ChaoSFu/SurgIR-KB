"""Phase 9A consolidation of reviewed G3 LLM knowledge: duplicates, scope ceilings, doubtful products, strict contrasts."""
from __future__ import annotations

from pathlib import Path

import pytest

from surgir_kb.common.core import load_yaml
from surgir_kb.kb_extension_g3 import llm_consolidate as LC

ROOT = Path(__file__).resolve().parents[1]

DIMS = {"working_end_form": {"exclusive": [["blade"], ["prong", "hook"]], "r13": "working_end_type"},
        "handle_form": {"exclusive": [["ring_handle"], ["single_piece_handle"]], "r13": "handle_design"},
        "blade_outline": {"r13": None}}
CFG = {"dimensions": DIMS, "r13_values": {}, "items": {
    "g3:a::working_end_type": {"map": {"blade": ["working_end_form", "blade"]}},
    "g3:a::tip_configuration": {"role": "duplicate", "of": ["g3:a::working_end_type"], "map": {"blade": ["working_end_form", "blade"]}},
    "g3:b::working_end_type": {"map": {"prong": ["working_end_form", "prong"]}},
    "g3:c::working_end_type": {"map": {"hook": ["working_end_form", "hook"]}},
    "g3:a::handle_type": {"map": {"ring handle": ["handle_form", "ring_handle"]}},
    "g3:a::overall_appearance": {"role": "excluded", "reason": "composite_title"}}}
FAM = {"g3:a": "retractors", "g3:b": "retractors", "g3:c": "retractors"}


def _item(iid, evs):
    t, a = iid.split("::")
    return {"item_id": iid, "type_id": t, "attribute": a,
            "evidence": [{"fact_id": f"{iid}:{n}", "product_id": p, "value": v} for n, (p, v) in enumerate(evs)]}


ITEMS = [_item("g3:a::working_end_type", [("m1:p1", "blade"), ("m2:p2", "blade")]),
         _item("g3:a::tip_configuration", [("m1:p9", "blade")]),
         _item("g3:b::working_end_type", [("m1:p3", "prong"), ("m1:p4", "prong"), ("m1:bad", "prong")]),
         _item("g3:c::working_end_type", [("m1:p5", "hook"), ("m2:p6", "hook")]),
         _item("g3:a::handle_type", [("m1:p1", "ring handle")]),
         _item("g3:a::overall_appearance", [("m1:p1", "long title")])]
DEC = {"g3:a::working_end_type": {"decision": "accept_type_typical", "note": ""},
       "g3:a::tip_configuration": {"decision": "accept_variant", "note": ""},
       "g3:b::working_end_type": {"decision": "accept_type_typical", "note": "需核图"},
       "g3:c::working_end_type": {"decision": "accept_type_typical", "note": ""},
       "g3:a::handle_type": {"decision": "accept_type_typical", "note": ""},
       "g3:a::overall_appearance": {"decision": "reject", "note": ""}}


@pytest.fixture()
def res():
    return LC.consolidate(ITEMS, DEC, "ai_assisted_pre_review", CFG, {}, {"m1:bad"}, FAM, {}, {"working_end_type": {"blade", "prong"}})


def test_validate_catches_bad_config():
    assert LC.validate(CFG, ITEMS, DEC) == []
    bad = {**CFG, "items": {**CFG["items"], "g3:a::working_end_type": {"map": {}}}}
    assert any("unmapped" in e for e in LC.validate(bad, ITEMS, DEC))
    bad = {**CFG, "items": {**CFG["items"], "g3:a::overall_appearance": {"map": {}}}}
    assert any("rejected but role primary" in e for e in LC.validate(bad, ITEMS, DEC))


def test_duplicates_are_provenance_and_scope_is_capped(res):
    u = res["units"][("g3:a", "working_end_form", "blade")]
    assert u["products"] == {"m1:p1", "m2:p2"} and u["provenance_facts"] == {"g3:a::tip_configuration:0"}   # p9 not counted
    assert u["scope"] == "type_typical"
    ring = res["units"][("g3:a", "handle_form", "ring_handle")]
    assert ring["proposed_scope"] == "type_typical" and ring["scope"] == "product_level" and ring["capped"]
    assert ring.get("r13_attribute") is None                       # product-level knowledge never becomes an R13 text
    assert ("g3:a", "working_end_type") in res["texts"] and ("g3:a", "handle_design") not in res["texts"]


def test_doubtful_products_never_count(res):
    u = res["units"][("g3:b", "working_end_form", "prong")]
    assert u["products"] == {"m1:p3", "m1:p4"} and u["single_manufacturer"]
    assert any(d["reason"] == "identity_uncertain" for d in res["dropped"])
    assert any(d["reason"] == "composite_title" for d in res["dropped"])


def test_strict_contrasts_need_exclusive_groups(res):
    pairs = {(c["type_a"], c["type_b"]) for c in res["contrasts"]["contrasts"]}
    assert pairs == {("g3:a", "g3:b"), ("g3:a", "g3:c")}            # prong vs hook are compatible: no contrast
    scoped = {("g3:a", "working_end_form"): {"scope": "variant_level", "values": {"blade"}},
              ("g3:b", "working_end_form"): {"scope": "type_typical", "values": {"prong"}}}
    out = LC.strict_contrasts(scoped, DIMS, FAM)
    assert out["contrasts"] == [] and len(out["variant_differences"]) == 1
    scoped[("g3:b", "working_end_form")] = {"scope": "type_typical", "values": {"unknown_value"}}
    assert LC.strict_contrasts(scoped, DIMS, FAM)["variant_differences"] == []   # unclassified values never contrast


def test_queue_groups(res):
    q = LC.build_queue(ITEMS, DEC, CFG, res, {"m1:bad"})
    cats = {(x["category"], x["queue"]) for x in q}
    assert ("image", "human_verification") in cats and ("identity", "human_verification") in cats
    assert ("scope_promotion", "owner_decision") in cats


def test_ceiling():
    assert LC.ceiling(1, 1) == "product_level" and LC.ceiling(2, 1) == "type_typical" and LC.ceiling(3, 2) == "variant_level"
    assert LC.ceiling(5, 1, product_only=True) == "product_level"


def test_real_config_is_consistent():
    cfg = load_yaml(ROOT / "configs" / "kb_extension_g3" / "llm_review_consolidation_v1.yaml")
    assert cfg["review_build"] == "5da53cf2ac7f" and len(cfg["items"]) == 91
    r13 = [d["r13"] for d in cfg["dimensions"].values() if d.get("r13")]
    assert len(r13) == len(set(r13))                                # one dimension per R13 attribute
    tt = pytest.importorskip("surgir_bench.retrieval.type_text")    # R13 schema: no attribute is invented
    assert set(r13) <= set(tt.VISUAL_ATTRIBUTES)
