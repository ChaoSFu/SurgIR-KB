"""Phase 11A knowledge-construction helpers (synthetic inputs; no dataset image, no model)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import phase11a_build_kb as BK  # noqa: E402
import phase11a_common as C  # noqa: E402
import phase11a_visual_html as VH  # noqa: E402

PATS = {"type:kelly": re.compile(r"\bkelly\b"), "type:crile": re.compile(r"\bcrile\b")}


def ev(i, kind="edu_fact", types=("type:kelly",), mapped=("type:kelly",), quote="Kelly jaws", ok=True, scope="type_typical", method="rule", src="S08"):
    return {"ev_id": i, "kind": kind, "type_ids": list(types), "mapped_type_ids": list(mapped), "quote": quote, "quote_verified": ok,
            "scope": scope, "method": method, "source_id": src}


def test_norm_and_quote_in():
    assert C.norm("Inter-\n digitating   “striations”") == 'interdigitating "striations"'
    assert C.quote_in("entire jaw length", "…present the ENTIRE  jaw\nlength on Crile")
    assert not C.quote_in("", "anything")


def test_supports_requires_verified_quote_and_named_or_mapped_type():
    assert BK.supports(ev("e1"), ["type:kelly"], PATS)
    assert not BK.supports(ev("e2", ok=False), ["type:kelly"], PATS)                        # quote not found in the source
    assert not BK.supports(ev("e3", mapped=(), quote="Tips are oval, fenestrated"), ["type:kelly"], PATS)   # keyword tag only
    assert BK.supports(ev("e4", mapped=(), quote="A Kelly has serrations"), ["type:kelly"], PATS)          # named in the quote
    assert BK.supports(ev("e5", kind="kb1_product", mapped=(), quote=""), ["type:kelly"], PATS)


def _side(levels, sup=("x",)):
    return {"supporting": list(sup), "levels": list(levels), "independent_sources": ["S"], "llm_only": False}


def test_attribute_status_rules():
    none = {"supporting": [], "levels": [], "independent_sources": [], "llm_only": False}
    assert BK.attr_status({"non_visual": True}, _side(["type_level"]), _side(["type_level"]), none)[0] == "NON_VISUAL"
    assert BK.attr_status({"conflicting": True}, _side(["type_level"]), _side(["type_level"]), none)[0] == "CONFLICTING_EVIDENCE"
    assert BK.attr_status({}, _side(["type_level"]), {**none}, none)[0] == "NO_VALID_KNOWLEDGE"
    assert BK.attr_status({}, _side(["type_level"]), _side(["product_level"]), none)[0] == "VARIANT_DEPENDENT"
    assert BK.attr_status({"variant_dependent": True}, _side(["type_level"]), _side(["type_level"]), none)[0] == "VARIANT_DEPENDENT"
    assert BK.attr_status({}, _side(["type_level"]), _side(["type_level"]), none)[0] == "NEEDS_HUMAN_REVIEW"
    assert BK.attr_status({}, none, none, _side(["contrastive"]))[0] == "NEEDS_HUMAN_REVIEW"     # one contrastive sentence covers both
    assert BK.attr_status({}, _side(["variant_dependent"]), _side(["variant_dependent"]), none)[0] == "VARIANT_DEPENDENT"


def test_merged_type_needs_every_member_beyond_product_level():
    ok = {"supporting": ["x"], "levels": ["type_level"]}
    assert BK.merged_member_problem({"type:d": ok, "type:t": ok}) is None
    assert "product-level" in BK.merged_member_problem({"type:d": {"supporting": ["y"], "levels": ["product_level"]}, "type:t": ok})
    assert "no supporting" in BK.merged_member_problem({"type:d": {"supporting": [], "levels": []}, "type:t": ok})


def test_level_and_public_view_have_no_text():
    assert BK.level(ev("a", kind="edu_contrast")) == "contrastive"
    assert BK.level(ev("b", scope="product_specific")) == "product_level"
    assert BK.level(ev("c", kind="kb1_disc_card")) == "product_level"
    assert BK.level(ev("d")) == "type_level"
    e = {**ev("e", quote="secret source sentence"), "quote_sha256": C.sha("secret source sentence")}
    pub, full = BK.evidence_view(e, False), BK.evidence_view(e, True)
    assert "quote" not in pub and pub["quote_chars"] == len("secret source sentence") and full["quote"] == "secret source sentence"


def test_side_check_rejects_and_counts_sources():
    pool = {"e1": ev("e1", src="S08"), "e2": ev("e2", src="S09"), "e3": ev("e3", ok=False)}
    s = BK.side_check(["e1", "e2", "e3", "missing"], ["type:kelly"], pool, PATS)
    assert s["supporting"] == ["e1", "e2"] and s["rejected"] == ["e3"] and s["missing"] == ["missing"]
    assert s["independent_sources"] == ["S08", "S09"] and s["levels"] == ["type_level"]


def test_visual_payload_maps_values_to_item_order():
    card = {"candidate_a": "type:kelly", "candidate_b": "type:crile",
            "discriminative_attributes": [{"attribute_id": "P03.x", "attribute_name": "x", "label": "X", "verification_question": "q?",
                                           "allowed_observed_values": ["full", "half", "unknown"], "visual_region": "jaws",
                                           "review_status": "NEEDS_HUMAN_REVIEW", "candidate_a_expected_value": "half",
                                           "candidate_b_expected_value": "full", "supporting_evidence": {"a": [], "b": [], "contrastive": []}},
                                          {"attribute_id": "P03.len", "attribute_name": "len", "review_status": "NON_VISUAL", "verification_question": "q"},
                                          {"attribute_id": "P03.v", "attribute_name": "v", "verification_question": "q2", "allowed_observed_values": ["a"],
                                           "review_status": "VARIANT_DEPENDENT", "supporting_evidence": {"a": [], "b": [], "contrastive": []}}]}
    obs, know = VH.attr_payload(card, "type:crile")                    # item's A is the card's b
    assert [o["id"] for o in obs] == ["P03.x", "P03.v"]                # non-visual attributes are not observed
    assert len(know) == 1 and know[0]["A"] == "full" and know[0]["B"] == "half"
    assert "expected" not in str(obs)                                  # observation stage carries no value-to-class mapping
    assert VH.data_uri(b"\x89PNG", ".png").startswith("data:image/png;base64,")
