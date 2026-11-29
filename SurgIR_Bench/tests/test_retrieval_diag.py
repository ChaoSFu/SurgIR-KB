"""Stage-1 retrieval diagnostics: type aggregation and fusions, R0 = the E3/E4 ranking, global + part fusion, foreground
extraction, evaluation metrics and the test-split guard (offline, synthetic data, no encoder)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from conftest import BENCH
from PIL import Image

from surgir_bench.evaluation.retrieval_diag_eval import gained_lost, gt_rank, summarize, union_recall
from surgir_bench.retrieval import diag
from surgir_bench.retrieval.candidates import rank_types
from surgir_bench.retrieval.foreground import PARAMS, foreground


def _script():
    spec = importlib.util.spec_from_file_location("retrieval_diag", BENCH / "scripts/retrieval_diag.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(rng, n, d=16):
    x = rng.normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_type_max_order_and_ties():
    S = np.array([[0.2, 0.5, 0.9, 0.5]])
    types, T = diag.type_max(S, ["b", "a", "a", "c"])
    assert types == ["a", "b", "c"] and T.tolist() == [[0.9, 0.2, 0.5]]
    assert diag.order(np.array([0.5, 0.5, 0.1]), ["c", "a", "b"]) == ["a", "c", "b"]          # tie -> type id
    assert diag.order(np.array([0.3, -np.inf]), ["x", "y"]) == ["x"]                         # missing types are left out
    assert diag.ranks(np.array([[0.1, 0.9, 0.5]]), ["a", "b", "c"]).tolist() == [[3, 1, 2]]


def test_r0_reproduces_candidates_rank_types_and_view_decoupled_fusions():
    rng = np.random.default_rng(0)
    G = _unit(rng, 30)
    ref_types = [f"type:t{i % 7}" for i in range(30)]
    Qt, Qs = _unit(rng, 5), _unit(rng, 5)
    types, R0 = diag.fuse_views(Qt @ G.T, Qs @ G.T, ref_types, "ref_mean")
    for i in range(5):
        want = [e["type_id"] for e in rank_types(Qt[i], Qs[i], G, ref_types, "mean")["fused"]]
        assert diag.order(R0[i], types) == want
    _, Tm = diag.fuse_views(Qt @ G.T, Qs @ G.T, ref_types, "type_mean")
    _, Tt = diag.type_max(Qt @ G.T, ref_types)
    _, Tsd = diag.type_max(Qs @ G.T, ref_types)
    assert np.allclose(Tm, (Tt + Tsd) / 2)
    assert (Tm >= R0 - 1e-6).all()                      # the mean of two maxima is never below the max of the means
    _, Rr = diag.fuse_views(Qt @ G.T, Qs @ G.T, ref_types, "type_rrf", rrf_k=60)
    assert np.allclose(Rr, 1 / (60 + diag.ranks(Tt, types)) + 1 / (60 + diag.ranks(Tsd, types)))
    with pytest.raises(ValueError):
        diag.fuse_views(Qt @ G.T, Qs @ G.T, ref_types, "max")


def test_part_hybrid_uses_part_scores_only_where_a_type_has_them():
    T_top = np.array([[0.9, 0.5, 0.1, 0.3]])
    T_sg = np.array([[0.2, 0.4, 0.8, 0.6]])
    T_sp = np.array([[0.7, 0.1, -np.inf, -np.inf]])                  # types 0 and 1 have part references
    fused, side = diag.part_hybrid(T_top, T_sg, T_sp)
    z_sg = diag.zrows(T_sg)
    assert np.allclose(side[0, 2:], z_sg[0, 2:])                    # no part reference -> side-view global score
    assert side[0, 0] > side[0, 1]                                  # part channel decides between the covered types
    assert np.allclose(fused, (diag.zrows(T_top) + side) / 2)
    rows = diag.rankings(fused, ["a", "b", "c", "d"], ["s1"])
    assert rows[0]["sample_id"] == "s1" and sorted(rows[0]["ranking"]) == ["a", "b", "c", "d"]


def test_foreground_query_and_reference():
    tray = np.zeros((200, 300, 3), dtype=np.uint8)
    tray[:] = (40, 60, 200)                                          # blue tray
    tray[80:120, 60:240] = (170, 170, 168)                           # steel instrument
    tray[0:3, 10:150] = (170, 170, 168)                              # bright speck along the top edge (border band)
    tray[150:170, 20:60] = (15, 15, 30)                              # dark shadow
    crop, info = foreground(Image.fromarray(tray), "query", "topCam")
    assert info["status"] == "ok"
    x0, y0, x1, y1 = info["box"]
    assert 50 <= x0 <= 60 and 240 <= x1 <= 250 and 70 <= y0 <= 80 and 120 <= y1 <= 130      # the instrument plus a 5% margin
    assert np.asarray(crop)[0, 0].tolist() == [255, 255, 255]       # background painted white
    empty, info = foreground(Image.fromarray(np.full((50, 50, 3), (40, 60, 200), np.uint8)), "query", "sideView")
    assert info["status"] == "no_foreground" and empty.size == (50, 50)
    cat = np.full((100, 100, 3), 255, np.uint8)
    cat[20:80, 45:55] = (90, 90, 95)
    _, info = foreground(Image.fromarray(cat), "reference")
    assert info["status"] == "ok" and info["box"][0] <= 45 and info["box"][2] >= 55
    assert PARAMS["query"]["tau"]["topCam"] > PARAMS["query"]["tau"]["sideView"]


def test_evaluation_metrics():
    assert gt_rank(["a", "b", "c"], "b") == 2 and gt_rank(["a"], "z") is None
    ranks = {"s1": 1, "s2": 4, "s3": None, "s4": 2}
    gtt = {"s1": "kelly", "s2": "kelly", "s3": "mayo", "s4": "senn"}
    fam = {"s1": "Clamps", "s2": "Clamps", "s3": "Scissors", "s4": "Retractors"}
    top1 = {"s1": "kelly", "s2": "type:crile_hemostatic_forceps", "s3": "type:kelly_hemostatic_forceps", "s4": "x"}
    r = summarize(ranks, gtt, fam, top1)
    assert r["recall"]["1"] == 0.25 and r["recall"]["5"] == 0.75 and r["recall"]["20"] == 0.75
    assert r["macro_recall"]["5"] == round((1.0 + 0.0 + 1.0) / 3, 4)              # per GT type, then averaged
    assert r["mrr"] == round((1 + 0.25 + 0 + 0.5) / 4, 4)
    assert r["kelly_crile_wrong_top1"] == 2 and r["per_family"]["Clamps"] == {"n": 2, "R@5": 2, "R@20": 2}
    g, lo = gained_lost({"s1": 1, "s2": 9, "s3": None}, {"s1": 7, "s2": 3, "s3": None}, 5)
    assert g == ["s2"] and lo == ["s1"]
    u = union_recall({"s1": ["a", "b"], "s2": ["c", "d"]}, {"s1": ["b", "e"], "s2": ["x", "y"]}, {"s1": "e", "s2": "z"}, 2)
    assert u == {"k_per_channel": 2, "recall": 0.5, "mean_candidates": 3.5}


def test_script_refuses_test_splits_and_bad_specs(tmp_path):
    mod = _script()
    with pytest.raises(SystemExit):
        mod.refuse_test(Path("benchmark/splits/test_v2_seed42.json"), {"name": "test_v2"})
    mod.refuse_test(Path("benchmark/splits/dev_v2_seed42.json"), {"name": "dev_v2"})
    assert mod.parse_spec("fg=top,fusion=type_mean,side=global") == {"fg": "top", "fusion": "type_mean", "side": "global"}
    assert mod.parse_spec("fg=both,side=part")["fusion"] == "z_hybrid"
    with pytest.raises(SystemExit):
        mod.parse_spec("fg=top,fusion=z_hybrid,side=global")
    src = (BENCH / "scripts/retrieval_diag.py").read_text()
    assert "ground_truth" not in src.replace("ground_truth_read", "")          # the ranking side never opens the GT
