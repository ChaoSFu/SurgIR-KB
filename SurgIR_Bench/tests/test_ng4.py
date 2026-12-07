"""Next Generation phase 4: family prototypes, slot-preserving priors, fused family orders, freeze and evaluation guards."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from surgir_bench.retrieval import hierarchy as hz

BENCH = Path(__file__).resolve().parents[1]
FAM = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C", "d1": "D"}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_family_prototypes_weight_types_equally():
    v = {"a1": [np.array([1.0, 0.0])] * 9, "a2": [np.array([0.0, 1.0])], "b1": [np.array([3.0, 4.0])]}
    tp, fp = hz.family_prototypes(v, FAM)
    assert np.allclose(tp["b1"], [0.6, 0.8])
    assert np.allclose(fp["A"], np.array([1.0, 1.0]) / np.sqrt(2))       # 9 images of a1 do not outweigh a2
    assert set(fp) == {"A", "B"}


def test_slot_preserving_aux_keeps_uncovered_families_in_place():
    top = ["c1", "a1", "d1", "b1", "a2", "b2"]
    aux = hz.aux_ranking_slots(top, FAM, ["B", "A"], covered={"A", "B"})
    assert aux[0] == "c1" and aux[2] == "d1"                           # no prototype: same slots
    assert aux == ["c1", "b1", "d1", "b2", "a1", "a2"]
    assert hz.aux_ranking_slots(top, FAM, ["B", "A", "C", "D"], {"A", "B", "C", "D"}) == hz.aux_ranking(top, FAM, ["B", "A", "C", "D"])
    fused = hz.rrf_rerank(top + ["x"], aux, k=6)
    assert sorted(fused[:6]) == sorted(top) and fused[6:] == ["x"]


def test_fuse_family_orders_is_neutral_for_missing_families():
    o2 = ["A", "B", "C", "D"]
    o3 = ["B", "A"]                                                     # C, D have no prototype
    fused = hz.fuse_family_orders(o2, o3)
    assert set(fused) == set(o2)
    assert fused.index("C") < fused.index("D")                          # imputed with their own H2 ranks
    assert hz.fuse_family_orders(o2, []) == o2                          # no prototype at all: the H2 order


def test_reference_images_use_reviewed_whole_images_only():
    p = load_script("ng4_prototypes")

    class Inv:
        groups = {"g1": {"global": ["i1", "i2"], "part": ["p1"]}, "g2": {"global": ["i3"], "part": ["p2"]}, "g3": {"global": ["i4"], "part": []}}

    review = {"i1": {"review_view": "whole"}, "i2": {"review_view": "partial"}, "p1": {"review_view": "we"},
              "i3": {"review_view": "whole"}, "p2": {"review_view": "mismatch"}}              # i4 unreviewed
    assert p.reference_images(Inv(), review) == ["i1"]                 # g2 has a mismatch; i4 was never reviewed
    with pytest.raises(SystemExit, match="dev_v2 only"):
        p.refuse_test(Path("test_v2_seed42.json"), {"name": "test_v2"})


def test_retrieval_family_summary():
    e = load_script("eval_ng4_retrieval")
    s = e.fam_summary([1, 2, None, 4])
    assert s["Family R@1"] == 0.25 and s["Family R@3"] == 0.5 and s["Family MRR"] == round((1 + 0.5 + 0 + 0.25) / 4, 6)


def test_freeze_refuses_a_prior_whose_rule_did_not_pass(tmp_path, monkeypatch):
    f = load_script("ng4_freeze_candidates")
    p2 = tmp_path / "p2"
    (p2 / "B0").mkdir(parents=True)
    (p2 / "B0" / "candidates.jsonl").write_text(json.dumps({"sample_id": "s", "ranking": ["a1"]}) + "\n")
    from surgir_bench.common import sha256_file
    man = {"sample_list": {"name": "dev_v2"}, "n_samples": 1, "kb_v1_hash": {}, "shared": {}, "top_k_kept": 20,
           "generators": {"B0": {"name": "R14", "output": {"sha256": sha256_file(p2 / "B0" / "candidates.jsonl")}}}}
    (p2 / "manifest.json").write_text(json.dumps(man))
    rep = tmp_path / "rep.json"
    rep.write_text(json.dumps({"decision": {"H3_recognition_run": {"pass": False}}}))
    monkeypatch.setattr(sys, "argv", ["x", "--with", "H3", "--p2", str(p2), "--retrieval-report", str(rep),
                                     "--out", str(tmp_path / "out"), "--ng3", str(tmp_path), "--ng4", str(tmp_path)])
    with pytest.raises(SystemExit, match="did not pass"):
        f.main()
    man["sample_list"]["name"] = "test_v2"
    (p2 / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(SystemExit, match="dev_v2 only"):
        f.main()
