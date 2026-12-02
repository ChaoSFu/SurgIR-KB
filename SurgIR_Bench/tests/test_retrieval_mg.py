"""Multimodal retrieval study, phase 1 (offline, synthetic data): multi-granular texts keep the R13 knowledge inventory
and drop names from structure texts, the group mapping is complete, group fusion with T0 / neutral fallback, full
94-type rankings, the type-text audit checks, test-split refusal and ground-truth isolation of the ranking side."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import BENCH

from surgir_bench.retrieval import multigranular as mg
from surgir_bench.retrieval import type_text

CARD = {"instrument_type_id": "type:kelly", "canonical_name": "Kelly Hemostatic Forceps", "family_name": "Hemostatic Forceps (ring)",
        "common_attributes": [{"attribute": "jaw_surface", "value": "serrated"}, {"attribute": "pattern_weight", "value": "delicate"},
                              {"attribute": "handle_design", "value": "ring_handle"}, {"attribute": "locking_mechanism", "value": "ratchet"}],
        "variable_attributes": [{"attribute": "curvature", "values": {"curved": 11, "straight": 3}},
                                {"attribute": "locking_mechanism", "values": {"none": 6, "ratchet": 4}},
                                {"attribute": "prong_count", "values": {"1": 4, "2": 2, "3": 2, "6": 1}}]}
PLAIN = {"instrument_type_id": "type:plain", "canonical_name": "Plain Probe", "family_name": "Probes"}
NAMES = [{"instrument_type_id": "type.kelly", "verified_aliases": ["Kelly Clamp"]}]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_groups_cover_exactly_the_r13_attributes():
    assert set(mg.ATTRIBUTE_GROUP) == set(type_text.VISUAL_ATTRIBUTES)
    assert set(mg.ATTRIBUTE_GROUP.values()) == set(mg.MORPH_GROUPS)
    assert {a for a, g in mg.ATTRIBUTE_GROUP.items() if g == "global_morphology"} == {"curvature", "angle_deg", "jaw_to_shank_length_ratio"}
    assert {a for a, g in mg.ATTRIBUTE_GROUP.items() if g == "handle_joint_locking"} == {"handle_design", "locking_mechanism"}
    assert mg.VIEW_GROUPS == {"topCam": ("identity", "global_morphology", "handle_joint_locking"), "sideView": ("working_end",)}


def test_mg_texts_keep_the_r13_inventory_without_names():
    texts, cov = mg.build([CARD, PLAIN], NAMES, ["type:kelly", "type:plain", "type:absent"])
    r13, _ = type_text.build([CARD, PLAIN], NAMES, ["type:kelly", "type:plain", "type:absent"])
    k = texts["type:kelly"]
    ident = [x["text"] for x in k if x["group"] == "identity"]
    assert ident == [x["text"] for x in r13["type:kelly"] if x["kind"] in ("name", "family")]          # identity = R13 name / family texts
    morph = [x for x in k if x["group"] != "identity"]
    r13_attr = [x["text"] for x in r13["type:kelly"] if x["kind"] == "attribute"]
    assert [mg.attribute_text("Kelly Hemostatic Forceps", x["attribute"], x["values"]) for x in morph] == r13_attr  # same facts, same order
    joined = " ".join(x["text"] for x in morph).lower()
    assert not any(w in joined for w in ("kelly", "hemostatic", "forceps", "clamp"))                    # no name, alias or family
    assert all(x["text"].startswith("a photo of a surgical instrument with ") for x in morph)
    groups = {x["attribute"]: x["group"] for x in morph}
    assert groups == {"jaw_surface": "working_end", "handle_design": "handle_joint_locking", "locking_mechanism": "handle_joint_locking",
                      "curvature": "global_morphology", "prong_count": "working_end"}
    lock = next(x for x in morph if x["attribute"] == "locking_mechanism")
    assert lock["values"] == ["ratchet"] and "alternatives" not in lock                                  # the common value wins, as in R13
    curv = next(x for x in morph if x["attribute"] == "curvature")
    assert curv["text"] == "a photo of a surgical instrument with curvature: curved or straight."
    assert curv["alternatives"] == ["a photo of a surgical instrument with curvature: curved.",
                                    "a photo of a surgical instrument with curvature: straight."]
    assert next(x for x in morph if x["attribute"] == "prong_count")["values"] == ["1", "2", "3"]       # 3 most frequent, as in R13
    assert cov["types_without_card"] == ["type:absent"] and cov["types_without_morphology"] == ["type:plain"]
    assert cov["types_per_group"] == {"identity": 2, "global_morphology": 1, "handle_joint_locking": 1, "working_end": 1}
    assert mg.channel_texts(texts, "T1")["type:plain"] == ["a photo of a Plain Probe, a surgical instrument.",
                                                         "a photo of a Plain Probe, a surgical instrument from the Probes family."]
    assert "type:plain" not in mg.channel_texts(texts, "T2") and len(mg.channel_texts(texts, "T2")["type:kelly"]) == 5
    assert len(mg.channel_texts(texts, "global_morphology", best=True)["type:kelly"]) == 2
    assert mg.build([CARD, PLAIN], NAMES, ["type:kelly", "type:plain"]) == mg.build([CARD, PLAIN], NAMES, ["type:kelly", "type:plain"])


def test_attribute_inventory_matches_r13_on_the_kb():
    path = BENCH.parent / "data/knowledge_cards/instrument_type_cards.jsonl"
    if not path.exists():
        pytest.skip("KB v1 type cards not present")
    cards = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for c in cards:
        r13 = [x["text"] for x in type_text.type_texts(c, []) if x["kind"] == "attribute"]
        assert [mg.attribute_text(c["canonical_name"], a["attribute"], a["values"]) for a in mg.attribute_values(c)] == r13


def test_vectors_cosine_and_best_text():
    E = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0]), "c": np.array([1.0, 0.0])}
    V = mg.mean_vectors(E, {"t1": ["A", "B"], "t3": ["c"]}, ["t1", "t2", "t3"])
    assert np.allclose(V[0], [2 ** -0.5, 2 ** -0.5]) and np.isnan(V[1]).all() and np.allclose(V[2], [1, 0])   # renormalised after the mean
    Q = np.array([[1.0, 0.0]])
    S = mg.cosine(Q, V)
    assert np.isclose(S[0, 0], 2 ** -0.5) and np.isnan(S[0, 1]) and np.isclose(S[0, 2], 1.0)
    B = mg.best_text(E, Q, {"t1": ["a", "b"]}, ["t1", "t2"])
    assert np.isclose(B[0, 0], 1.0) and np.isnan(B[0, 1])


def test_zfuse_uses_t0_or_neutral_for_missing_groups():
    fallback = np.array([[3.0, 2.0, 1.0, 0.0]])
    full = np.array([[0.0, 1.0, 2.0, 3.0]])
    part = np.array([[1.0, np.nan, 3.0, np.nan]])
    fused, n_fb = mg.zfuse([full, part], fallback)
    zf = (fallback - fallback.mean()) / fallback.std()
    zp = np.array([-1.0, 0.0, 1.0, 0.0])                                   # z over the two types that have the group
    zfull = (full - full.mean()) / full.std()
    assert np.allclose(fused, (zfull + np.where(np.isnan(part), zf, zp)) / 2)
    assert n_fb.tolist() == [0, 1, 0, 1]
    neutral, _ = mg.zfuse([full, part], fallback, neutral=True)
    assert np.allclose(neutral, (zfull + np.array([[-1.0, 0.0, 1.0, 0.0]])) / 2)


def test_rankings_span_the_full_type_space():
    types = ["t:a", "t:b", "t:c", "t:d"]
    order, n = mg.full_order(np.array([0.1, np.nan, 0.5, -np.inf]), types)
    assert order == ["t:c", "t:a", "t:b", "t:d"] and n == 2
    rows = mg.rankings(np.array([[0.1, np.nan, 0.5, 0.5]]), types, ["s1"])
    assert rows[0]["ranking"] == ["t:c", "t:d", "t:a", "t:b"] and rows[0]["n_scored"] == 3 and rows[0]["scores"][-1] is None


def test_ranking_side_is_isolated_and_fixed():
    mod = _script("retrieval_mg")
    with pytest.raises(SystemExit):
        mod.refuse_test(Path("benchmark/splits/test_v2_seed42.json"), {"name": "test_v2"})
    with pytest.raises(SystemExit):
        mod.refuse_test(Path("benchmark/splits/x.json"), {"name": "test_v2"})
    stage3 = _script("retrieval_stage3")
    for a, b in ((["a", "b", "c"], ["c", "a"]), (["b"], ["a", "b", "c", "d"])):
        assert np.allclose(mod.rrf(a, b, ["a", "b", "c", "d"], 60), stage3.rrf(a, b, ["a", "b", "c", "d"], 60))   # same rule as R14
    s = {"text": {"within_group": "mean", "within_group_diagnostic": "best", "across_groups": "zmean_t0_fallback", "across_views": "mean"},
         "fusion": {"rule": "rrf", "visual": "R12b"}, "view_aware": {k: list(v) for k, v in mg.VIEW_GROUPS.items()}}
    mod.check_settings(s)
    for bad in ({**s, "fusion": {"rule": "weighted", "visual": "R12b"}}, {**s, "view_aware": {"topCam": ["identity"], "sideView": ["working_end"]}}):
        with pytest.raises(SystemExit):
            mod.check_settings(bad)
    src = "".join((BENCH / p).read_text() for p in ("scripts/retrieval_mg.py", "src/surgir_bench/retrieval/multigranular.py", "scripts/type_text_audit.py"))
    assert "ground_truth" not in src.replace("ground_truth_read", "") and "evaluated_results" not in src and "test_v2" not in src
    cfg = __import__("surgir_bench.common", fromlist=["load_yaml"]).load_yaml(BENCH / "configs/retrieval_mg.yaml")
    mod.check_settings(cfg)
    assert cfg["fusion"]["k"] == 60 and "T3-neutral" not in cfg["fusion"]["texts"] and set(cfg["selection"]["candidates"]) == {"T3", "T4"}


def test_type_text_audit_flags_conflicts_and_truncation():
    audit = _script("type_text_audit")

    class Tok:                                     # one token per word plus an end-of-sequence token
        def __call__(self, s, **kw):
            return {"input_ids": list(range(len(s.split()) + 1))}

        def decode(self, ids):
            return f"<{len(ids)} tokens>"

    names = [{"instrument_type_id": "type.kelly", "verified_aliases": ["Kelly Clamp", "Kelly-Clamp"]}]
    rep = audit.audit([CARD, PLAIN], names, ["type:kelly", "type:plain"], Tok(), 12)
    k = rep["per_type"]["type:kelly"]
    assert k["n_texts"] == 9 and k["coverage"]["n_verified_aliases"] == 2 and k["coverage"]["groups"]["identity"] == 4
    assert [c["attribute"] for c in k["variant_conflicts"]] == ["curvature"]
    assert k["common_and_variable_disagree"][0]["values_not_in_text"] == ["none"]
    assert k["values_dropped_by_top3_rule"] == [{"attribute": "prong_count", "dropped_values": ["6"]}]
    assert k["repeated_names_after_normalising"] == ["a photo of a kelly clamp a surgical instrument"]
    assert rep["summary"]["tokens"]["over_limit"] > 0 and all(t["cut"].startswith("<") for t in rep["summary"]["truncated_texts"])
    assert rep["per_type"]["type:plain"]["identity_share_of_mean"] == 1.0
    assert audit.val("True") == "yes" and audit.val(False) == "no"
