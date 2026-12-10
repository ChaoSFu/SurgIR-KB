"""Phase 8 knowledge-utilisation study: unit tests on synthetic inputs (no model, no GT, no KB file needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from surgir_bench.knowledge_utilization import arms as A
from surgir_bench.knowledge_utilization import evaluation as EV
from surgir_bench.knowledge_utilization import knowledge as K
from surgir_bench.knowledge_utilization import scoring as S

TYPES = ["type:a", "type:b"]


def _l2(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _card(name, family="fam", common=None, variable=None):
    return {"instrument_type_id": f"type:{name}", "canonical_name": name.title(), "family": family, "family_name": "Fam",
            "common_attributes": common or [], "variable_attributes": variable or []}


# ------------------------------------------------------------------------------------------------ scoring
def test_text_aggregations_differ_and_are_deterministic():
    E = {"t1": _l2([1, 0, 0]), "t2": _l2([0, 1, 0]), "t3": _l2([1, 1, 0]), "u1": _l2([0, 0, 1])}
    q = _l2([[1, 0.2, 0.1]])
    arm = {"texts": {"type:a": ["t1", "t2", "t3"], "type:b": ["u1"]}}
    me = S.text_scores([q, q], E, TYPES, {**arm, "agg": "mean_embedding"})
    sm = S.text_scores([q, q], E, TYPES, {**arm, "agg": "sim_mean"})
    mx = S.text_scores([q, q], E, TYPES, {**arm, "agg": "sim_max"})
    t3 = S.text_scores([q, q], E, TYPES, {**arm, "agg": "sim_top3"})
    assert not np.allclose(me, sm)                                # mean embedding (normalised) != mean similarity
    assert np.isclose(mx[0, 0], max(float(q[0] @ E[k]) for k in ("t1", "t2", "t3")))
    assert np.isclose(t3[0, 1], float(q[0] @ E["u1"]))            # fewer than 3 texts: all of them
    assert np.array_equal(me, S.text_scores([q, q], E, TYPES, {**arm, "agg": "mean_embedding"}))


def test_name_preserving_falls_back_to_name_without_attributes():
    E = {"n": _l2([1, 0]), "a": _l2([0, 1])}
    q = _l2([[0.6, 0.8]])
    arm = {"agg": "name_preserving", "name": {"type:a": ["n"], "type:b": ["n"]}, "attr": {"type:a": ["a"], "type:b": []}}
    sc = S.text_scores([q], E, TYPES, arm)
    assert np.isclose(sc[0, 0], 0.5 * 0.6 + 0.5 * 0.8) and np.isclose(sc[0, 1], 0.6)


def test_image_aggregation_uses_references_not_rotations_and_marks_missing_forms():
    angles = [0, 90, 180, 270]
    R = _l2(np.random.default_rng(0).normal(size=(3 * 4, 5)))
    q = _l2(np.random.default_rng(1).normal(size=(2, 5)))
    Sref = S.ref_scores(q, R, angles, "rotated_refs")
    assert Sref.shape == (2, 3)                                   # one score per original reference
    keep = np.array([True, False, False])
    sc = S.image_type_scores(Sref, ["type:a", "type:b", "type:b"], TYPES, "max", keep)
    assert np.isfinite(sc[:, 0]).all() and np.isinf(sc[:, 1]).all()  # type:b has no reference of this form: not covered


# ------------------------------------------------------------------------------------------------ knowledge adapters
def test_kb_v2_pseudo_claims_keep_only_directly_supported_education_values():
    recs = [{"record_id": "r1", "instrument_type_id": "a", "attribute": "tip_shape", "visual_granularity": "fine",
             "values": [{"value": "blunt", "origin": "education", "evidence_status": "directly_supported", "scope": "type_typical"},
                        {"value": "sharp", "origin": "education", "evidence_status": "pending_review", "scope": "type_typical"},
                        {"value": "x", "origin": "kb_v1", "evidence_status": "directly_supported", "scope": "type_typical"}]}]
    rows, n = K.kb_v2_pseudo_claims(recs)
    assert [r["value"] for r in rows] == ["blunt"] and n["not_directly_supported"] == 1


def test_text_kb_adapter_keeps_scope_and_drops_known_single_product_and_non_visual():
    cards = {"type:a": _card("a", common=[{"attribute": "curvature", "value": "curved"}])}
    legacy = {"curvature": {"attribute": "working_end_curvature"}, "tip_profile": {"attribute": "tip_shape"},
              "overall_length": {"attribute": "overall_length"}, "jaw_surface": {"attribute": "jaw_surface"}}
    tk = [{"card_id": "type.a",
           "common_attributes": [{"attribute": "tip_shape", "values": {"blunt": 3}, "status": "type_common", "n_products_supporting": 3,
                                  "n_products_conflicting": 0, "supporting_fact_ids": ["f1"]},
                                 {"attribute": "jaw_surface", "values": {"serrated": 1}, "status": "type_common", "n_products_supporting": 1,
                                  "n_products_conflicting": 0, "supporting_fact_ids": ["f2"]}],
           "variable_attributes": [{"attribute": "working_end_curvature", "values": {"straight": 2, "curved": 1}, "status": "variable"},
                                   {"attribute": "overall_length", "values": {"140 mm": 2}, "status": "variable"}]}]
    out, log = K.text_kb_additions(tk, {"f1": "llm"}, cards, ["type:a"], legacy)
    assert [(x["attribute"], x["values"], x["level"], x["support"]) for x in out["type:a"]] == [("tip_profile", ["blunt"], "type_level", "llm_only")]
    assert log["dropped_known"] == 1 and log["dropped_single_or_conflicting"] == 1 and log["dropped_non_visual"] == 1


def test_pool_excludes_pending_and_product_scope_and_classifies_kinds():
    claims = [{"claim_id": "c1", "instrument_type_id": "a", "attribute": "handle_type", "value": "ring", "polarity": "present", "scope": "type_typical",
               "visual_granularity": "macro", "evidence_tier": "kb_v1"},
              {"claim_id": "c2", "instrument_type_id": "a", "attribute": "tip_shape", "value": "blunt", "polarity": "present", "scope": "type_typical",
               "visual_granularity": "fine", "evidence_tier": "pending"},
              {"claim_id": "c3", "instrument_type_id": "a", "attribute": "jaw_surface", "value": "smooth", "polarity": "present", "scope": "sku_specific",
               "visual_granularity": "micro", "evidence_tier": "llm_verified"},
              {"claim_id": "c4", "instrument_type_id": "a", "attribute": "clinical_function", "value": "cutting", "polarity": "present",
               "scope": "type_typical", "visual_granularity": "non_visual", "evidence_tier": "llm_verified"}]
    pool, log = K.pool_8b(claims, TYPES)
    assert sorted(pool["type:a"]) == ["clinical_function", "handle_type"]
    assert pool["type:a"]["handle_type"]["kind"] == "global_morphology" and pool["type:a"]["clinical_function"]["kind"] == "function"
    assert log["excluded_tier_pending"] == 1 and log["excluded_scope_sku_specific"] == 1


def test_missing_knowledge_is_not_a_difference():
    cards = {"type:a": _card("a"), "type:b": _card("b"), "type:c": _card("c")}
    pool = {"type:a": {"tip_shape": {"kind": "local_morphology", "values": ["blunt"], "present_values": ["blunt"]}},
            "type:b": {},                                                        # b documents nothing: no difference
            "type:c": {"tip_shape": {"kind": "local_morphology", "values": ["blunt"], "present_values": ["blunt"]}}}
    d, _ = K.discriminative(pool, cards, ["type:a", "type:b", "type:c"], {})
    assert d == {}
    pool["type:c"]["tip_shape"]["present_values"] = ["sharp"]
    d, _ = K.discriminative(pool, cards, ["type:a", "type:b", "type:c"], {})
    assert d == {"type:a": {"tip_shape": "type:c"}, "type:c": {"tip_shape": "type:a"}}


def test_count_controls_match_added_text_numbers_and_matched_fields():
    cards = {"type:a": _card("a", common=[{"attribute": "curvature", "value": "curved"}]), "type:b": _card("b")}
    aliases = {}
    adds = {"K04": {"type:a": [{"attribute": "tip_shape", "values": ["blunt"]}]},
            "K05": {"type:a": [{"attribute": "tip_shape", "values": ["blunt"]}, {"attribute": "jaw_surface", "values": ["smooth"]}],
                    "type:b": [{"attribute": "tip_shape", "values": ["sharp"]}]}}
    arms, stats = A.knowledge_version_arms(TYPES, cards, aliases, adds)
    k1 = arms["K01"]
    assert len(arms["CA-K05"]["type:a"]) - len(k1["type:a"]) == 2 and len(arms["CA-K05"]["type:b"]) - len(k1["type:b"]) == 1
    assert set(arms["CA-K05"]["type:a"][len(k1["type:a"]):]) <= set(k1["type:a"])     # repetition, not new knowledge
    assert arms["_matched_types"] == {"type:a": ["tip_shape"]}
    assert len(arms["K05m"]["type:a"]) == len(arms["K04m"]["type:a"]) == len(k1["type:a"]) + 1 and arms["K05m"]["type:b"] == k1["type:b"]


# ------------------------------------------------------------------------------------------------ evaluation
def _cmp(dm, lo, hi, dl, llo=-0.1, lhi=0.1):
    return {"dMRR": dm, "dMRR_ci_dup": [lo, hi], "dL2": dl, "dL2_ci_dup": [llo, lhi]}


def test_decision_rules():
    assert EV.decide(_cmp(0.02, 0.005, 0.04, 0.01), 0.0, {"dMRR": 0.03}) == "SUPPORTED"
    assert EV.decide(_cmp(0.02, -0.01, 0.04, 0.01), 0.0, None) == "PARTIALLY_SUPPORTED"
    assert EV.decide(_cmp(-0.01, -0.03, 0.01, 0.02), 0.0, None) == "INCONCLUSIVE"
    assert EV.decide(_cmp(-0.02, -0.04, -0.001, -0.01), 0.0, None) == "NOT_SUPPORTED"
    assert EV.decide({}, None, None) == "NOT_EVALUATED"
    assert EV.decide(_cmp(0.02, 0.005, 0.04, 0.01), -0.05, None) == "PARTIALLY_SUPPORTED"     # macro-F1 drop blocks SUPPORTED


def test_candidate_space_restriction_and_reciprocal_rank():
    tax = {"eval_type": {"type:a": "type:a", "type:b": "type:b", "type:c": "type:c"}, "type_l1": {"type:a": "X", "type:b": "X", "type:c": "Y"}}
    gtl = {"s": {"type": "type:b", "L1": "X"}}
    full = EV.per_sample({"s": ["type:c", "type:a", "type:b"]}, ["s"], gtl, tax)
    sub = EV.per_sample({"s": ["type:c", "type:a", "type:b"]}, ["s"], gtl, tax, {"type:a", "type:b"})
    assert full["s"]["rank"] == 3 and np.isclose(full["s"]["rr"], 1 / 3) and sub["s"]["rank"] == 2 and sub["s"]["pred"] == "type:a"


def test_ranking_side_never_reads_ground_truth():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "phase8_rank.py").read_text()
    for forbidden in ("ground_truth", "gt_labels", "load_ground_truth", "evaluated_results"):
        assert forbidden not in src.replace("ground_truth_read", "")
    for mod in ("knowledge.py", "arms.py", "scoring.py"):
        assert "ground_truth" not in (Path(__file__).resolve().parents[1] / "src" / "surgir_bench" / "knowledge_utilization" / mod).read_text()


def test_rrf_rule_unchanged():
    from surgir_bench.retrieval import views
    sc = views.rrf(["type:a", "type:b"], ["type:b", "type:a"], TYPES)
    assert np.allclose(sc, [1 / 61 + 1 / 62, 1 / 62 + 1 / 61])
