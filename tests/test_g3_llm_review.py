"""Phase 9A review page for the G3 LLM knowledge: item building, quality flags, HTML escaping, decision import."""
from __future__ import annotations

import pytest

from surgir_kb.kb_extension_g3 import llm_review as R


def _fact(fid, pid, attr, value, category="part_attribute", visual=True, **kw):
    return {"fact_id": fid, "product_id": pid, "attribute": attr, "value": value, "category": category, "visual": visual,
            "polarity": "present", "scope": "product", "supporting_text": kw.get("text", value), "field_label": "description",
            "source_url": "https://example.org/p", "part": kw.get("part")}


PTYPE = {"p1": "g3:awl", "p2": "g3:awl", "p3": "g3:depth_gauge", "p4": "g3:depth_gauge", "p5": "g3:drill_bit"}
FAM = {"g3:awl": "ortho", "g3:depth_gauge": "ortho", "g3:drill_bit": "drills"}
DEFS = {"g3:awl": {"id": "g3:awl", "canonical_name": "Awl"}, "g3:depth_gauge": {"id": "g3:depth_gauge", "canonical_name": "Depth Gauge"},
        "g3:drill_bit": {"id": "g3:drill_bit", "canonical_name": "Drill Bit"}}
PRODUCTS = {"p1": {"original_name": "Shoulder Awl, straight, 200 mm"}, "p2": {"original_name": "Rush Awl"},
            "p3": {"original_name": "Depth Gauge"}, "p4": {"original_name": "Depth Gauge mini"}, "p5": {"original_name": "Drill bit figure 2"}}
LLM = [_fact("f1", "p1", "handle_geometry", "grip handle"), _fact("f2", "p2", "handle_geometry", "grip handle"),
       _fact("f3", "p3", "handle_geometry", "graduated handle <script>x</script>"), _fact("f4", "p4", "handle_geometry", "graduated handle"),
       _fact("f5", "p5", "figure_size", "figure 2"), _fact("f6", "p1", "tip_shape", "pointed"),
       _fact("f7", "p2", "overall_appearance", "a long straight awl with a grip handle and a hook"),
       _fact("f8", "p3", "clinical_function", "measures screw length", category="clinical_function", visual=False)]
RULE = [_fact("r1", "p1", "tip_shape", "blunt")]
RECORDS = [{"provider": "openai_compatible", "status": "success", "accepted_facts": LLM},
           {"provider": "mock", "status": "success", "accepted_facts": [_fact("m1", "p5", "tip_shape", "mock")]}]
REFS = [{"image_id": "i1", "product_id": "p4", "product_ids": ["p4"], "type_match": "uncertain", "local_path": "data/x.jpg"}]


@pytest.fixture()
def items():
    return {i["item_id"]: i for i in R.build_items(RECORDS, RULE, PTYPE, FAM, DEFS, PRODUCTS, REFS)}


def test_items_sections_and_partners(items):
    assert set(items) == {"g3:awl::handle_geometry", "g3:depth_gauge::handle_geometry", "g3:drill_bit::figure_size",
                          "g3:awl::tip_shape", "g3:awl::overall_appearance"}          # morphology only, mock and function facts excluded
    awl = items["g3:awl::handle_geometry"]
    assert awl["section"] == "llm_only_disc" and awl["proposed_scope"] == "type_typical_observed"
    assert awl["separates_from"][0]["type_id"] == "g3:depth_gauge"
    assert items["g3:awl::tip_shape"]["section"] == "both" and items["g3:awl::tip_shape"]["rule_values_same_type"] == ["blunt"]


def test_flags(items):
    assert "rule_disagree" in items["g3:awl::tip_shape"]["flags"]
    assert "spec_code" in items["g3:drill_bit::figure_size"]["flags"]
    assert "long_phrase" in items["g3:awl::overall_appearance"]["flags"]
    assert "identity_uncertain" in items["g3:depth_gauge::handle_geometry"]["flags"]
    assert "single_product" in items["g3:awl::tip_shape"]["flags"] and "single_product" not in items["g3:awl::handle_geometry"]["flags"]
    assert "type_name_echo" in R.flags_for(DEFS["g3:awl"], [_fact("x", "p1", "working_end_type", "awl")], PRODUCTS, set(), {})


def test_html_escapes_and_has_no_raw_script(items, tmp_path):
    out = tmp_path / "review" / "page.html"
    build = R.render_html(list(items.values()), R.context_facts(RECORDS, PTYPE), DEFS, REFS, out)
    page = out.read_text()
    assert "<script>x</script>" not in page and "&lt;script&gt;x&lt;/script&gt;" in page
    assert build in page and "measures screw length" in page


def test_import_decisions(items):
    it = items["g3:awl::handle_geometry"]
    good = {"content_sha": it["content_sha"], "decision": "accept_type_typical"}
    exp = {"page": R.PAGE_ID, "reviewer": "owner", "decisions": {it["item_id"]: good,
           "g3:awl::tip_shape": {"content_sha": "stale", "decision": "reject"},
           "g3:drill_bit::figure_size": {"content_sha": items["g3:drill_bit::figure_size"]["content_sha"], "decision": "edit", "value": " "},
           "g3:other::x": good}}
    res = R.import_decisions(exp, list(items.values()), "human_review")
    assert [d["item_id"] for d in res["accepted"]] == [it["item_id"]] and res["accepted"][0]["reviewer"] == "owner"
    assert res["accepted"][0]["human_verified"] and not res["accepted"][0]["owner_approved"]
    assert {r["item_id"]: r["reason"].split(":")[0] for r in res["refused"]} == {
        "g3:awl::tip_shape": "stale", "g3:drill_bit::figure_size": "edit without a corrected value", "g3:other::x": "unknown item"}
    with pytest.raises(ValueError):
        R.import_decisions({**exp, "reviewer": ""}, list(items.values()), "human_review")
    with pytest.raises(ValueError):
        R.import_decisions({**exp, "page": "other"}, list(items.values()), "human_review")
    with pytest.raises(ValueError):
        R.import_decisions({**exp, "build_id": "000000000000"}, list(items.values()), "human_review")


def test_ai_reviewer_is_never_human_verification(items):
    it = items["g3:awl::handle_geometry"]
    exp = {"page": R.PAGE_ID, "reviewer": "ChatGPT — AI textual pre-review",
           "decisions": {it["item_id"]: {"content_sha": it["content_sha"], "decision": "accept_variant"}}}
    for rt in ("human_review", "expert_review"):
        with pytest.raises(ValueError):
            R.import_decisions(exp, list(items.values()), rt)
    row = R.import_decisions(exp, list(items.values()), "ai_assisted_pre_review")["accepted"][0]
    assert row["review_type"] == "ai_assisted_pre_review" and not row["human_verified"] and not row["expert_verified"]
