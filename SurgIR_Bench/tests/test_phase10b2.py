"""Phase 10B.2 tests: reference statistics, aggregation, fusion and consensus rules on synthetic data; TopCam-only / GT
isolation; regression checks on the run outputs when they exist."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.local_visual_matching import candidates as CA  # noqa: E402
from surgir_bench.local_visual_matching import conservative_reranking as CR  # noqa: E402
from surgir_bench.local_visual_matching import evidence_fusion as EF  # noqa: E402
from surgir_bench.local_visual_matching import reference_aggregation as RA  # noqa: E402
from surgir_bench.local_visual_matching import reference_statistics as RS  # noqa: E402
from surgir_bench.local_visual_matching import single_view_diagnostics as SD  # noqa: E402
from surgir_bench.retrieval import diag  # noqa: E402

OUT = ROOT / "retrieval" / "phase10b2_dev_v2"


# ---------------------------------------------------------------------------------------------------- reference statistics
def test_product_groups_within_type_only():
    reps = [{"type_id": "a", "product_ids": ["x:1"]}, {"type_id": "a", "product_ids": ["x:2", "x:1"]}, {"type_id": "a", "product_ids": ["x:2"]},
            {"type_id": "b", "product_ids": ["x:1"]}, {"type_id": "a", "product_ids": []}]
    g = RS.product_groups(reps)
    assert g[0] == g[1] == g[2] and g[3] != g[0] and g[4] not in (g[0], g[3])


def test_rotation_max_and_symmetrize():
    M = np.arange(2 * 3 * 4, dtype=float).reshape(2, 12)
    assert RS.rotation_max_matrix(M, 4).tolist() == [[3, 7, 11], [15, 19, 23]]
    A = np.array([[0.0, 1.0], [3.0, 0.0]])
    assert RS.symmetrize(A).tolist() == [[0, 3], [3, 0]]


def _brute_prior(S, types, groups, top):
    n = len(types)
    tset = sorted(set(types))
    B = []
    for r in range(n):
        bd = []
        for d in tset:
            if d == types[r]:
                continue
            vals = [S[rp, r] for rp in range(n) if types[rp] == d and rp != r and groups[rp] != groups[r]]
            if vals:
                bd.append(max(vals))
        bd = sorted(bd, reverse=True)[:top]
        B.append(np.mean(bd))
    return np.array(B)


def test_background_prior_excludes_self_group_and_own_type():
    rng = np.random.default_rng(0)
    types = ["a", "a", "a", "b", "b", "c", "d", "e", "f", "g"]
    groups = np.array([0, 0, 2, 3, 4, 5, 6, 7, 8, 9])            # refs 0 and 1 are one group
    S = RS.symmetrize(rng.random((10, 10)))
    np.fill_diagonal(S, 9.0)                                      # a self match would dominate if it were not excluded
    S[0, 1] = S[1, 0] = 8.0                                       # same group, same type: never background
    B, b, tl = RS.background_prior(S, types, groups, top=5)
    assert np.allclose(B, _brute_prior(S, types, groups, 5))
    assert np.all(B < 8.0)
    assert np.isneginf(b[0, tl.index("a")])


def test_background_prior_leave_one_group_out():
    rng = np.random.default_rng(1)
    types = ["a", "a", "b", "c", "d", "e", "f"]
    groups = np.arange(7)
    S = RS.symmetrize(rng.random((7, 7)))
    S[0, 2] = S[2, 0] = 5.0                                       # ref 0 (type a) dominates ref 2's background
    B_all, _, _ = RS.background_prior(S, types, groups, 3)
    excl = groups == 0
    B_x, _, _ = RS.background_prior(S, types, groups, 3, exclude=excl)
    assert B_all[2] > B_x[2]


def test_hubness_stats():
    X = np.zeros((6, 4))
    X[:, 0] = 1.0                                                 # every query's best reference is ref 0
    h = RS.hubness_stats(X, 4, k=2)
    assert h["distinct_top1"] == 1 and h["top1_share_max"] == 1.0 and h["top5_concentration"] == 1.0 and h["top1_entropy_bits"] == 0.0
    assert RS.gini(np.array([1, 1, 1, 1])) == 0.0 and RS.gini(np.array([0, 0, 0, 4])) > 0.7


# ---------------------------------------------------------------------------------------------------- aggregation
def test_h00_equals_diag_type_max():
    rng = np.random.default_rng(2)
    S = rng.normal(size=(5, 8))
    rt = ["a", "b", "a", "c", "b", "c", "c", "a"]
    assert np.array_equal(RA.type_max(S, rt, ["a", "b", "c"]), diag.type_max(S, rt, ["a", "b", "c"])[1])


def test_top2_independent_groups_and_single_reference_fallback():
    S = np.array([[0.9, 0.8, 0.5, 0.7, 0.3]])
    rt = ["a", "a", "a", "b", "c"]
    groups = np.array([0, 0, 2, 3, 4])                            # refs 0 and 1 are one group: they do not count twice
    out = RA.type_topk_groups(S, rt, ["a", "b", "c"], groups, 2)
    assert np.allclose(out, [[(0.9 + 0.5) / 2, 0.7, 0.3]])        # b and c: single group -> their own score
    S2 = S.copy()
    S2[0, 2] = -np.inf                                            # an excluded group is ignored, not averaged as -inf
    assert np.allclose(RA.type_topk_groups(S2, rt, ["a", "b", "c"], groups, 2)[0, 0], 0.9)


def test_reference_order_invariance():
    rng = np.random.default_rng(3)
    S = rng.normal(size=(4, 9))
    rt = ["a", "b", "a", "c", "b", "c", "a", "b", "c"]
    groups = np.array([0, 1, 0, 3, 4, 5, 6, 7, 8])
    B = rng.random(9)
    perm = rng.permutation(9)
    for m in ("H00", "H01", "H02", "H03"):
        x = RA.aggregate(S, rt, ["a", "b", "c"], groups, m, B, 0.5)
        y = RA.aggregate(S[:, perm], [rt[i] for i in perm], ["a", "b", "c"], groups[perm], m, B[perm], 0.5)
        assert np.allclose(x, y)


def test_correction_is_rotation_consistent():
    S_rot = np.array([[0.2, 0.9, 0.1, 0.3, 0.5, 0.4, 0.6, 0.7]])  # 2 references x 4 angles
    B = np.array([0.3, 0.1])
    a = RS.rotation_max_matrix(S_rot - 0.5 * np.repeat(B, 4)[None, :], 4)
    b = RA.correct(RS.rotation_max_matrix(S_rot, 4), B, 0.5)
    assert np.allclose(a, b)


# ---------------------------------------------------------------------------------------------------- fusion
TYPES = [f"t{i}" for i in range(14)]


def test_three_branch_rrf_by_hand():
    rk = TYPES[:]
    G = {t: 0.0 for t in TYPES}
    L = {t: 0.0 for t in TYPES}
    G["t3"], L["t3"] = 1.0, 1.0                                    # t3 first in both branches
    out = EF.fuse(rk, {"G": G, "L": L}, [("B", 1), ("G", 1), ("L", 1)])
    s3 = 1 / 64 + 1 / 61 + 1 / 61
    s0 = 1 / 61 + 1 / 62 + 1 / 62                                  # t0: base 1, branch rank 2 (ties keep the original order)
    assert (out[0] == "t3") == (s3 > s0) and out[10:] == rk[10:]


def test_weighted_controls_and_ties():
    rk = TYPES[:]
    G = {t: 1.0 for t in TYPES}                                   # all tied: original order must survive
    out = EF.fuse(rk, {"G": G}, [("B", 1), ("G", 2)])
    assert out == rk


def test_hierarchical_rrf_by_hand():
    rk = TYPES[:]
    G = {t: -i for i, t in enumerate(TYPES)}
    L = {t: -i for i, t in enumerate(TYPES)}
    G["t9"], L["t9"] = 10.0, 10.0
    gl = EF.roi_group_rank(rk[:10], G, L)
    assert gl["t9"] == 1
    out = EF.hierarchical(rk, G, L)
    s = {t: 1 / (60 + i + 1) + 1 / (60 + gl[t]) for i, t in enumerate(rk[:10])}
    assert out[:10] == sorted(rk[:10], key=lambda t: (-s[t], rk.index(t))) and out[10:] == rk[10:]


def test_f02_equals_frozen_rrf_topk():
    rng = np.random.default_rng(4)
    for _ in range(30):
        rk = list(rng.permutation(TYPES))
        L = {t: float(rng.normal()) for t in TYPES}
        assert EF.fuse(rk, {"L": L}, [("B", 1), ("L", 1)]) == CA.rrf_topk(rk, L, 10, 60)


def test_candidate_set_tail_and_r10_invariance():
    rng = np.random.default_rng(5)
    tax = {"eval_type": {"t1": "m", "t2": "m"}}
    for _ in range(50):
        rk = list(rng.permutation(TYPES))
        G = {t: float(rng.normal()) for t in TYPES}
        L = {t: float(rng.normal()) for t in TYPES}
        for new in (EF.fuse(rk, {"G": G, "L": L}, [("B", 1), ("G", 1), ("L", 1)]), EF.hierarchical(rk, G, L), CR.e04(rk, G, L)[0], CR.e03(rk, G, L)[0]):
            assert set(new[:10]) == set(rk[:10]) and new[10:] == rk[10:]
            assert set(U.as_eval_types(new, tax)[:10]) == set(U.as_eval_types(rk, tax)[:10])


# ---------------------------------------------------------------------------------------------------- consensus
def test_e03_consensus_and_fallback():
    rk = TYPES[:]
    G = {t: 0.0 for t in TYPES}
    L = {t: 0.0 for t in TYPES}
    G["t4"], L["t4"] = 1.0, 1.0
    out, iv = CR.e03(rk, G, L)
    assert iv and out[0] == "t4" and out[1:] == [t for t in rk if t != "t4"]
    L["t4"], L["t5"] = 0.0, 1.0                                   # branches disagree -> F-T02 unchanged
    out, iv = CR.e03(rk, G, L)
    assert not iv and out == rk


def test_e04_pairwise_consensus():
    rk = TYPES[:]
    G = {t: 0.0 for t in TYPES}
    L = {t: 0.0 for t in TYPES}
    G["t2"], L["t2"] = 1.0, 1.0
    G["t0"], L["t0"] = -1.0, -1.0                                 # b ranks last in both ROI branches, so F04 proposes t2
    out, iv = CR.e04(rk, G, L)
    assert iv and out[0] == "t2"
    G["t0"] = 5.0                                                 # F04 still proposes t2, but G prefers b over t2 -> no change
    assert EF.hierarchical(rk, G, L)[0] == "t2"
    out, iv = CR.e04(rk, G, L)
    assert not iv and out == rk


def test_e05_family_condition():
    rk = TYPES[:]
    G = {t: 0.0 for t in TYPES}
    L = {t: 0.0 for t in TYPES}
    G["t2"], L["t2"] = 1.0, 1.0
    G["t0"], L["t0"] = -1.0, -1.0
    fam = {t: "X" for t in TYPES}
    fam["t2"] = "Y"
    out, iv = CR.e05(rk, G, L, fam)
    assert iv and out[0] == "t2"                                   # g = l = t2, family Y supported by both branches
    G["t3"] = 2.0                                                  # G's top-1 is now t3 (family X): cross-family switch refused
    out5, iv5 = CR.e05(rk, G, L, fam)
    out4, iv4 = CR.e04(rk, G, L)
    if iv4 and out4[0] == "t2":
        assert not iv5


# ---------------------------------------------------------------------------------------------------- diagnostics
def test_interventions_and_oracle_breakdown():
    ids = ["a", "b", "c", "d"]
    base = {"a": True, "b": False, "c": False, "d": True}
    new = {"a": False, "b": True, "c": False, "d": True}
    iv = {"a": True, "b": True, "c": True, "d": False}
    x = SD.interventions(base, new, iv, ids)
    assert (x["correct_intervention"], x["harmful_intervention"], x["wrong_to_wrong"], x["unchanged_correct"]) == (1, 1, 1, 1)
    o = SD.oracle_breakdown({"a": True, "b": False}, {"a": False, "b": True}, {"a": False, "b": True}, ["a", "b"])
    assert o["only_B"] == 1 and o["G_and_L_while_B_wrong"] == 1


# ---------------------------------------------------------------------------------------------------- isolation
def _code(path: Path) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return "\n".join(line.split("#")[0] for line in ast.unparse(tree).splitlines())


def test_runner_is_topcam_only_and_gt_free():
    code = _code(ROOT / "scripts" / "run_phase10b2.py")
    assert "sideView" not in code and "siglip2_q_sideView" not in code and "side_rows" not in code
    assert "ground_truth" not in code.replace("ground_truth_read", "") and "test_v2" not in code
    for mod in ("reference_statistics.py", "reference_aggregation.py", "evidence_fusion.py", "conservative_reranking.py"):
        c = _code(ROOT / "src" / "surgir_bench" / "local_visual_matching" / mod)
        assert "ground_truth" not in c and "gtl" not in c and "sideView" not in c


def _need(p: Path):
    if not p.exists():
        pytest.skip(f"{p} not produced on this machine")
    from surgir_bench.common import read_json
    return read_json(p)


def test_baseline_regression_f_t02_mgv1_r03():
    m = _need(OUT / "baselines" / "rank_manifest.json")
    assert all(m["checks"].values()) and m["kb_v1_hash"]["unchanged"] and not m["ground_truth_read"] and not m["sideview_read"]
    for k in ("B04_equals_10B1_B-FT02__top", "B05_equals_10B1_B-MGv1__top", "B07_equals_10B1_Q-R03-L__top", "B09_equals_10B1_G2-R03__top",
              "B06_scores_equal_10B1", "B07_scores_equal_10B1"):
        assert m["checks"][k]


def test_rank_checks_and_cache_compatibility():
    m = _need(OUT / "ranking" / "rank_manifest.json")
    assert not [k for k, v in m["checks"].items() if v is False]
    r = _need(OUT / "refsim" / "manifest.json")
    assert r["kb_v1_hash"]["unchanged"] and not r["ground_truth_read"] and not r["queries_read"]
