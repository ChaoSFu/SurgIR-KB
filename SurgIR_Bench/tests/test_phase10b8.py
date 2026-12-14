"""Phase 10B.8 (offline): family filtering and the hierarchical probe, within-family discrimination statistics, rule-based failure
labels, the KB pair check, frozen config and the absence of model inference in the analysis code."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AN = load("phase10b8_analysis")
KN = load("phase10b8_knowledge")
FAM = {"a1": "F", "a2": "F", "b1": "G", "x": None}.get


def test_family_top_and_probe():
    r = ["b1", "x", "a2", "a1"]
    assert AN.family_top(r, "F", FAM) == "a2" and AN.family_top(r, "H", FAM) is None
    assert AN.family_top(r, "F", FAM, scope={"b1", "a1"}) == "a1"
    assert AN.probe_top(r, "F", FAM) == "a2" and AN.probe_top(r, None, FAM) == "b1"     # unknown family: no filter
    assert AN.probe_top(r, "H", FAM) == "b1"                                           # empty family: unfiltered first


def test_within_family_statistics():
    sc = {"g": 0.5, "s1": 0.7, "s2": 0.2, "c1": 0.1, "c2": 0.9}
    x = AN.within_family(sc, {"g"}, ["s1", "s2"], ["c1", "c2"])
    assert x["win_same"] == 0.5 and x["win_cross"] == 0.5 and x["win_strongest_same"] == 0.0
    assert x["rank"] == 2 and x["top1"] is False and x["top3"] and x["rr"] == 0.5 and x["margin_strongest_same"] == pytest.approx(-0.2)
    y = AN.within_family({"g1": 0.3, "g2": 0.8, "s": 0.5}, {"g1", "g2"}, ["s"], [])
    assert y["top1"] and y["win_same"] == 1.0 and y["win_cross"] is None                 # GT score = max over its KB types
    z = AN.within_family({"g": 1.0, "c": 0.0}, {"g"}, [], ["c"])                         # no same-family negative
    assert z["win_same"] is None and z["rank"] == 1 and "win_strongest_same" not in z
    t = AN.within_family({"g": 0.5, "s": 0.5}, {"g"}, ["s"], [])
    assert t["win_same"] == 0.5 and t["rank"] == 1                                        # tie: frozen order rule (type id)


def test_classify_pair_rules():
    base = {"merged_type_involved": False, "differing_attributes": ["curvature"], "card_different_attributes": [], "min_refs": 5, "min_photos": 2,
            "branch_win": {"raw_i2i": 0.2, "qwen_i2i_both": 0.3, "f_t02": 0.1, "r14": 0.2, "name_alias_i2t": 0.4}, "f_t02_errors": 3}
    assert AN.classify_pair(base) == ["visual_representation_not_separating"]
    assert AN.classify_pair({**base, "differing_attributes": [], "card_different_attributes": []})[0] == "knowledge_missing"
    assert "image_information_possibly_insufficient" in AN.classify_pair({**base, "differing_attributes": ["toothed"]})
    assert "references_insufficient" in AN.classify_pair({**base, "min_refs": 1}) and \
        "visual_representation_not_separating" not in AN.classify_pair({**base, "min_refs": 1})
    assert "fusion_ranking_error" in AN.classify_pair({**base, "branch_win": {**base["branch_win"], "name_alias_i2t": 0.6}})
    assert AN.classify_pair({**base, "merged_type_involved": True})[0] == "taxonomy_or_annotation_ambiguity"
    assert AN.classify_pair({**base, "branch_win": {"raw_i2i": 0.6, "qwen_i2i_both": 0.6}, "f_t02_errors": 0}) == ["uncertain"]


def test_kb_check():
    idx = [{"type_id": "t:a", "attribute": "curvature", "values": ["curved"], "visually_observable": True, "usable": True, "region": "WORKING_END",
            "exclusion": None, "conflict": False, "internal_conflict": False, "scope": "PRODUCT_CONSENSUS"},
           {"type_id": "t:b", "attribute": "curvature", "values": ["straight"], "visually_observable": True, "usable": True, "region": "WORKING_END",
            "exclusion": None, "conflict": False, "internal_conflict": True, "scope": "PRODUCT_CONSENSUS"}]
    pairs = {"t:b|t:a": {"working_end_geometry": {"region": "WORKING_END", "attributes": [{"attribute": "curvature", "t:a": ["curved"], "t:b": ["straight"]}]}}}
    cards = [{"level": "type_vs_type", "candidate_type_ids": ["t:a", "t:b"], "discriminative_attributes": [{"attribute": "toothed", "comparison": "different"},
                                                                                                         {"attribute": "x", "comparison": "same"}]}]
    reps = [{"type_id": "t:a", "modality": "photo"}, {"type_id": "t:a", "modality": "illustration"}, {"type_id": "t:b", "modality": "illustration"}]
    k = KN.kb_check(["t:a"], ["t:b"], idx, pairs, cards, reps)
    assert k["differing_attributes"] == ["curvature"] and k["card_different_attributes"] == ["toothed"]
    assert k["comparable_value_differences"][0]["usable_both"] and len(k["variant_conflicts"]) == 1
    assert k["min_refs"] == 1 and k["min_photos"] == 0 and k["differing_observable_non_fine"] == ["curvature"] and not k["differing_fine_only"]


def test_frozen_config_and_no_inference():
    import yaml
    cfg = yaml.safe_load((BENCH / "configs/phase10b8.yaml").read_text())
    assert cfg["thresholds"]["effective_within_family_top1"] == 0.70 and cfg["d03_probe"]["unknown_family"] == "no_filter"
    assert cfg["branches_d02"]["discriminative_i2t"] == {"text_arm": "T06"}
    for f in ("phase10b8_analysis.py", "phase10b8_knowledge.py"):
        src = (BENCH / "scripts" / f).read_text()
        for s in ("predict_parts", "make_client", "PatchEncoder", ".encode(", "hospi", "sideView"):
            assert s not in src, (f, s)
