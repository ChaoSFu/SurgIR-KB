"""Phase 10B.5 (offline): box cleaning, type scores and the frozen combination, region coverage / precision / area ratio,
pair construction (GT representative, reference availability, same family, wrong Top-1), aggregation over unique images,
paired comparison with corrected / corrupted counts, Spearman with ties, GT isolation of the inference side."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RUN = load("run_phase10b5")
EV = load("eval_phase10b5")


def test_clean_box_rounds_outwards_and_clips():
    assert RUN.clean_box([1.2, 2.7, 10.1, 20.0], 100, 50) == ([1, 2, 11, 20], None)
    assert RUN.clean_box([-5, -1, 120, 60], 100, 50) == ([0, 0, 100, 50], None)
    assert RUN.clean_box(None, 10, 10) == (None, "missing")
    assert RUN.clean_box([5, 5, 5, 9], 10, 10)[1] == "empty_after_clip"
    assert RUN.clean_box([1, 2, 3], 10, 10)[1] == "malformed"


def test_type_score_and_frozen_combination():
    q = np.array([1.0, 0.0])
    R = np.array([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]])
    assert RUN.type_score(q, R) == 1.0 and RUN.type_score(None, R) is None and RUN.type_score(q, None) is None
    assert RUN.combine(0.4, 0.8) == pytest.approx(0.6) and RUN.combine(None, 0.8) is None
    assert set(RUN.ARMS) == {f"V0{i}" for i in range(8)} and RUN.COMBOS == {"V06": ("V01", "V03"), "V07": ("V01", "V05")}


def test_region_metrics():
    m = RUN.region_metrics([0, 0, 10, 10], [5, 0, 15, 10])
    assert m["coverage"] == pytest.approx(0.5) and m["precision"] == pytest.approx(0.5) and m["area_ratio"] == pytest.approx(1.0)
    big = RUN.region_metrics([0, 0, 20, 20], [0, 0, 10, 10])
    assert big["coverage"] == 1.0 and big["precision"] == pytest.approx(0.25) and big["area_ratio"] == pytest.approx(4.0)
    miss = RUN.region_metrics(None, [0, 0, 10, 10])
    assert miss["coverage"] == 0.0 and miss["precision"] is None and miss["area_ratio"] is None and miss["missing"] is True
    assert RUN.region_metrics([0, 0, 1, 1], None)["iou"] is None


def test_pairs_for_gt_representative_and_flags():
    ev = {"a1": "A", "a2": "A", "b": "B", "c": "C", "d": "D"}
    fam = {"A": "f1", "B": "f1", "C": "f2", "D": "f2"}.get
    famt = lambda t: fam(ev.get(t, t))  # noqa: E731
    head = ["b", "a1", "c", "a2", "d"]
    refs = {"a1": 0, "a2": 2, "b": 1, "c": 0, "d": 3}
    gr, P = EV.pairs_for(head, "A", ev, famt, lambda t: refs[t] > 0)
    assert gr == "a2"                                  # best-ranked GT KB type WITH a pilot reference
    assert [e["other"] for e in P] == ["b", "d"]       # c has no reference; a1 is the GT evaluation type
    assert P[0]["top1"] and P[0]["same_family"] and not P[1]["top1"] and not P[1]["same_family"]
    assert P[0]["rank_gt"] == 4 and P[0]["rank_other"] == 1
    assert EV.pairs_for(head, "A", ev, famt, lambda t: t == "b") == (None, [])
    _, P2 = EV.pairs_for(["a2", "b"], "A", ev, famt, lambda t: True)
    assert not P2[0]["top1"]                           # Top-1 is correct: no wrong-Top-1 pair


def test_agg_compare_and_counts():
    units = {"q1": [{"w": {"A": 1.0, "B": 0.0}, "same_family": True, "top1": False},
                    {"w": {"A": 0.5, "B": 0.5}, "same_family": False, "top1": True}],
             "q2": [{"w": {"A": 0.0, "B": 1.0}, "same_family": True, "top1": False}],
             "q3": [{"w": {"A": None, "B": 1.0}, "same_family": True, "top1": False}]}
    assert EV.agg(units, "A") == {"win": 0.375, "units": 2, "pairs": 3}
    assert EV.agg(units, "B", need=("A",))["units"] == 2
    c = EV.compare(units, "A", "B", 200, 0, False)
    assert c["diff"] == pytest.approx((0.5 + -1.0) / 2) and c["corrected"] == 1 and c["corrupted"] == 1 and "ci95" not in c
    cb = EV.compare(units, "A", "B", 200, 0, True)
    assert "ci95" in cb and cb["ci95"][0] <= cb["diff"] <= cb["ci95"][1]
    assert EV.compare({"q": []}, "A", "B", 10, 0, True) == {"evaluated": False, "units": 0, "pairs": 0}
    assert EV.win(0.3, 0.3) == 0.5 and EV.win(None, 1.0) is None


def test_spearman_and_holm():
    assert EV.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert EV.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert EV.spearman([1, 1], [1, 2]) is None and EV.spearman([1, 1, 1], [1, 2, 3]) is None
    h = EV.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_inference_side_never_reads_gt():
    src = (BENCH / "scripts" / "run_phase10b5.py").read_text()
    for s in ("ground_truth.jsonl", "gt_labels", "dev_v2_ground_truth", "eval_type"):
        assert s not in src
    ev = (BENCH / "scripts" / "eval_phase10b5.py").read_text()
    assert "test_v2" not in ev and "test_v2" not in src and "sideView" not in src
