"""Phase 10A+ (docs/phase10aplus_protocol.md): preprocessing geometry, foreground weights, matching variants, mutual /
geometry correspondence, candidate contrast, view aggregation, candidate control, cache isolation, GT isolation.

Synthetic tokens / masks / images only (no model weights, no benchmark image); they check formulas and edge cases and
do not stand in for the real experiment."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from surgir_bench.local_visual_matching import candidate_contrast as CC
from surgir_bench.local_visual_matching import candidates as CA
from surgir_bench.local_visual_matching import foreground_patches as FP
from surgir_bench.local_visual_matching import foreground_weighting as FW
from surgir_bench.local_visual_matching import geometry_matching as GM
from surgir_bench.local_visual_matching import matching_v2 as MV
from surgir_bench.local_visual_matching import mutual_matching as MM
from surgir_bench.local_visual_matching import preprocessing as PP
from surgir_bench.local_visual_matching import spatial_coordinates as SC
from surgir_bench.local_visual_matching import view_aggregation as VA
from surgir_bench.local_visual_matching.matching import match_block, symmetric
from surgir_bench.local_visual_matching.patch_cache import cache_key
from surgir_bench.local_visual_matching.patch_encoder import l2n_rows
from surgir_bench.retrieval import diag
from surgir_bench.retrieval.views import mean_views

BENCH = Path(__file__).resolve().parents[1]
ENGINE = BENCH / "scripts" / "phase10aplus_engine.py"
STAGE0 = BENCH / "scripts" / "phase10aplus_stage0.py"
EVAL = BENCH / "scripts" / "phase10aplus_eval.py"
ROI = {"margin": 0.15, "min_area": 0.02, "max_area": 0.90, "query_holder": False}
FG = {"tau": 0.25, "reliability": {"min_pixel_share": 0.005, "max_pixel_share": 0.90, "min_patch_mass": 3.0}, "soft_epsilon": 0.1,
      "bg_lambda": 0.1, "dilation": 1}


class _Proc:
    """Stand-in for the SigLIP2 image processor: resize (PIL bilinear) + (x - 0.5) / 0.5."""
    image_mean, image_std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

    def __call__(self, images, return_tensors="pt", size=None):
        h, w = (size["height"], size["width"]) if size else (384, 384)
        arr = np.stack([(np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0 - 0.5) / 0.5 for im in images])
        return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2)}


def _img(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray((rng.random((h, w, 3)) * 255).astype(np.uint8))


def _mask(h, w, box):
    m = np.zeros((h, w), bool)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = True
    return m


# ---------------------------------------------------------------------------------------------------- preprocessing
def test_p01_square_equals_p00():
    im = _img(500, 500)
    m = _mask(500, 500, (100, 100, 300, 200))
    p0, p1 = PP.plan(im, "P00", m, "query", ROI), PP.plan(im, "P01", m, "query", ROI)
    assert p1["resize"] == [384, 384] and p1["offset"] == [0, 0] and not p1["pad"]
    ip = _Proc()
    assert torch.equal(PP.pixel_values(ip, im, p0), PP.pixel_values(ip, im, p1))
    assert np.array_equal(PP.patch_fractions(p0, m, 24, 16)[1], PP.patch_fractions(p1, m, 24, 16)[1])


def test_aspect_ratio_preservation_and_padding():
    im = _img(1000, 250)
    pl = PP.plan(im, "P01", np.zeros((250, 1000), bool), "reference", ROI)
    assert pl["resize"] == [96, 384] and pl["offset"] == [144, 0] and pl["pad"]
    assert pl["aspect_distortion"] == 1.0 and abs(pl["source_aspect"] - 4.0) < 1e-12
    x = PP.pixel_values(_Proc(), im, pl)
    assert tuple(x.shape) == (3, 384, 384)
    fill = torch.tensor((PP.border_median(im) - 0.5) / 0.5, dtype=x.dtype)
    assert torch.allclose(x[:, 0, 0], fill) and torch.allclose(x[:, 383, 200], fill)       # padding rows
    p0 = PP.plan(im, "P00", np.zeros((250, 1000), bool), "reference", ROI)
    assert abs(p0["aspect_distortion"] - 4.0) < 1e-12


def test_affine_coordinate_mapping():
    im = _img(800, 200)
    pl = PP.plan(im, "P01", np.zeros((200, 800), bool), "reference", ROI)
    corners = np.array([[0.0, 0.0], [800.0, 200.0]])
    mc = PP.to_model(pl, corners)
    (oy, ox), (h2, w2) = pl["offset"], pl["resize"]
    assert np.allclose(mc[0], [ox, oy]) and np.allclose(mc[1], [ox + w2, oy + h2])
    vm = PP.valid_pixel_mask(pl)
    assert vm.sum() == h2 * w2 and vm[oy, ox] and not vm[oy - 1, ox]


def test_padding_exclusion_valid_shares():
    im = _img(1000, 250)
    pl = PP.plan(im, "P01", np.zeros((250, 1000), bool), "reference", ROI)
    v, f = PP.patch_fractions(pl, np.ones((250, 1000), bool), 24, 16)
    vv = v.reshape(24, 24)
    assert abs(v.sum() * 256 - 96 * 384) < 1e-6                     # valid area is exact
    assert (vv[:9] == 0).all() and (vv[15:] == 0).all() and (vv[9:15] == 1).all()   # rows 144..240 = patch rows 9..14
    assert np.allclose(f, v)                                        # an all-foreground source fills exactly the valid area
    im2 = _img(1000, 300)
    pl2 = PP.plan(im2, "P01", np.zeros((300, 1000), bool), "reference", ROI)
    v2, _ = PP.patch_fractions(pl2, np.ones((300, 1000), bool), 24, 16)
    assert ((v2 > 0) & (v2 < 1)).any()                              # partially valid border patches get fractional weights


def test_p00_patch_fractions_equal_phase10a_ratio():
    rng = np.random.default_rng(3)
    m = rng.random((137, 211)) > 0.6
    pl = PP.plan(_img(211, 137), "P00", m, "reference", ROI)
    v, f = PP.patch_fractions(pl, m, 24, 16)
    assert (v == 1).all()
    assert np.abs(f - FP.patch_ratio(m, 24)).max() < 1e-12


def test_crop_fractions_bruteforce():
    rng = np.random.default_rng(5)
    m = rng.random((300, 400)) > 0.5
    pl = PP.plan(_img(400, 300), "P00", m, "reference", ROI)
    pl = {**pl, "box": [37, 21, 337, 281]}                            # a crop resized to 384 x 384
    _, f = PP.patch_fractions(pl, m, 24, 16)
    assert np.abs(f - FP.patch_ratio_bruteforce(m[21:281, 37:337], 24)).max() < 1e-12


def test_safe_crop_and_fallback():
    im = _img(600, 600)
    m = _mask(600, 600, (200, 250, 400, 300))
    pl = PP.plan(im, "P02", m, "query", ROI)
    assert pl["crop_status"] == "ok"
    x0, y0, x1, y1 = pl["box"]
    assert x0 <= 200 and y0 <= 250 and x1 >= 400 and y1 >= 300      # the whole mask box plus margin is kept
    assert x0 == 200 - 30 and x1 == 400 + 30                          # margin 0.15 x longer side (200)
    empty = PP.plan(im, "P02", np.zeros((600, 600), bool), "query", ROI)
    assert empty["crop_status"].startswith("fallback_full_image") and empty["box"] == [0, 0, 600, 600]
    huge = PP.plan(im, "P02", _mask(600, 600, (5, 5, 595, 595)), "query", ROI)
    assert huge["crop_status"].startswith("fallback_full_image")
    p3 = PP.plan(im, "P03", m, "query", ROI)
    assert p3["box"] == pl["box"] and p3["pad"] and p3["aspect_distortion"] == 1.0


# ---------------------------------------------------------------------------------------------------- foreground weights
def test_soft_weight_normalisation_and_padding():
    v = np.array([1.0, 1.0, 0.5, 0.0])
    f = np.array([1.0, 0.0, 0.25, 0.0])
    w = FW.soft_weights(f, v, 0.1)
    assert np.allclose(w, [1.0, 0.1, 0.05 + 0.225, 0.0])
    assert np.allclose(FW.bg_share(f, v), [0.0, 1.0, 0.5, 0.0])


def test_empty_mask_handling():
    v = np.ones(576)
    f = np.zeros(576)
    W = FW.image_weights(f, v, False, FG, 24)
    assert not W["fg_reliable"] and W["fg_reason"] == "empty_mask"
    assert W["keep_hard"].all() and W["hard_status"].startswith("fallback")
    assert np.allclose(W["w_soft"], v) and W["keep_dilated"].all() and (W["bg"] == 0).all()
    small = np.zeros(576)
    small[:2] = 1.0                                                   # mass 2 < 3 -> unreliable
    assert FW.reliability(small, v, True, FG["reliability"]) == (False, "foreground_too_small") or \
        FW.reliability(small, v, True, FG["reliability"])[1] == "patch_mass_too_small"


def test_dilation_one_step():
    keep = np.zeros(576, bool)
    keep[12 * 24 + 12] = True
    d = FW.dilate(keep, np.ones(576), 24, 1).reshape(24, 24)
    assert d.sum() == 9 and d[11:14, 11:14].all()


# ---------------------------------------------------------------------------------------------------- matching variants
def _info(n, m, rng, geo=True):
    f = rng.random((n, m))
    v = np.ones((n, m))
    return {"v": v.astype(np.float32), "keep_hard": f >= 0.25, "keep_dilated": f >= 0.1, "w_soft": (0.1 + 0.9 * f).astype(np.float32),
            "bg": (1 - f).astype(np.float32), "u": rng.random((n, m)).astype(np.float32), "geo": np.full(n, geo), "core": f >= 0.25}


def _toks(n, m, d, rng):
    return l2n_rows(rng.normal(size=(n, m, d))).astype(np.float32)


def test_uniform_and_hard_equal_phase10a_block():
    rng = np.random.default_rng(0)
    Q, P = _toks(3, 16, 8, rng), _toks(5, 16, 8, rng)
    qi, pi = _info(3, 16, rng), _info(5, 16, rng)
    o = match_block(torch, torch.from_numpy(Q), torch.from_numpy(P), torch.from_numpy(qi["keep_hard"]), torch.from_numpy(pi["keep_hard"]))
    r = MV.match_variants(torch, "cpu", Q, P, qi, pi, ["S00", "M01"], 0.1, 0.1, True, 2, 2, diag=False)
    assert np.allclose(r["S00"], symmetric(o["qr_u"].numpy(), o["rq_u"].numpy()), atol=1e-6)
    assert np.allclose(r["M01"], symmetric(o["qr_f"].numpy(), o["rq_f"].numpy()), atol=1e-6)


def test_soft_all_foreground_equals_uniform_and_chunk_invariance():
    rng = np.random.default_rng(1)
    Q, P = _toks(4, 9, 6, rng), _toks(7, 9, 6, rng)
    qi, pi = _info(4, 9, rng), _info(7, 9, rng)
    for d in (qi, pi):
        d["w_soft"] = np.ones_like(d["w_soft"])
        d["bg"] = np.zeros_like(d["bg"])
    r1 = MV.match_variants(torch, "cpu", Q, P, qi, pi, ["S00", "M03", "M04", "S01", "S02"], 0.1, 0.1, True, 1, 3, diag=True)
    r2 = MV.match_variants(torch, "cpu", Q, P, qi, pi, ["S00", "M03", "M04", "S01", "S02"], 0.1, 0.1, True, 4, 7, diag=True)
    assert np.allclose(r1["M03"], r1["S00"], atol=1e-6) and np.allclose(r1["M04"], r1["S00"], atol=1e-6)
    for k in r1:
        assert np.allclose(r1[k], r2[k], atol=1e-6, equal_nan=True), k


def test_mutual_correspondence_matches_numpy_reference():
    rng = np.random.default_rng(2)
    Q, P = _toks(2, 12, 5, rng), _toks(3, 10, 5, rng)
    qi, pi = _info(2, 12, rng), _info(3, 10, rng)
    r = MV.match_variants(torch, "cpu", Q, P, qi, pi, ["S01"], 0.1, 0.1, False, 2, 3, diag=True)
    for a in range(2):
        for b in range(3):
            A = Q[a] @ P[b].T
            ref = MM.mutual_score(A, A, qi["v"][a], qi["v"][a] > 0, pi["v"][b], pi["v"][b] > 0)
            assert abs(r["S01"][a, b] - ref["score"]) < 1e-5
            assert abs(r["S01.coverage"][a, b] - ref["coverage"]) < 1e-6
            assert r["S01.mutual_count"][a, b] == ref["mutual_count"]
            assert len({j for _, j in ref["pairs"]}) == len(ref["pairs"])      # one-to-one


def test_coverage_adjusted_identity_and_low_coverage():
    rng = np.random.default_rng(4)
    T = _toks(1, 10, 6, rng)
    qi, pi = _info(1, 10, rng), _info(1, 10, rng)
    r = MV.match_variants(torch, "cpu", T, T.copy(), qi, pi, ["S01"], 0.1, 0.1, False, 1, 1, diag=True)
    assert abs(r["S01"][0, 0] - 1.0) < 1e-5 and abs(r["S01.coverage"][0, 0] - 1.0) < 1e-6
    # a reference made of one repeated patch: only one mutual pair, so coverage is low and the score cannot be high
    P = np.repeat(T[:, :1], 10, axis=1)
    r2 = MV.match_variants(torch, "cpu", T, P, qi, pi, ["S00", "S01"], 0.1, 0.1, False, 1, 1, diag=True)
    assert r2["S01.mutual_count"][0, 0] == 1 and r2["S01"][0, 0] < 0.25 and r2["S01.mutual_only_mean"][0, 0] > 0.99


def test_geometry_direction_ambiguity_and_numpy_reference():
    rng = np.random.default_rng(6)
    Q, P = _toks(1, 12, 5, rng), _toks(1, 12, 5, rng)
    qi, pi = _info(1, 12, rng), _info(1, 12, rng)
    r = MV.match_variants(torch, "cpu", Q, P, qi, pi, ["S02"], 0.1, 0.5, True, 1, 1, diag=True)
    flipped = {**pi, "u": (1.0 - pi["u"]).astype(np.float32)}
    r2 = MV.match_variants(torch, "cpu", Q, P, qi, flipped, ["S02"], 0.1, 0.5, True, 1, 1, diag=True)
    assert abs(r["S02"][0, 0] - r2["S02"][0, 0]) < 1e-6
    assert {r["S02.direction"][0, 0], r2["S02.direction"][0, 0]} <= {0.0, 1.0}
    A = Q[0] @ P[0].T
    ref = GM.geo_score(A, qi["u"][0], pi["u"][0], 0.5, True, qi["v"][0], qi["v"][0] > 0, pi["v"][0], pi["v"][0] > 0)
    assert abs(r["S02"][0, 0] - ref["score"]) < 1e-5 and r["S02.direction"][0, 0] == ref["direction"]


def test_geometry_fallback():
    rng = np.random.default_rng(7)
    Q, P = _toks(2, 8, 5, rng), _toks(3, 8, 5, rng)
    qi, pi = _info(2, 8, rng), _info(3, 8, rng, geo=False)
    r = MV.match_variants(torch, "cpu", Q, P, qi, pi, ["S00", "S02"], 0.1, 0.5, True, 2, 3, diag=True)
    assert np.allclose(r["S02"], r["S00"]) and (r["S02.direction"] == -1).all()
    qi2, pi2 = _info(2, 8, rng), _info(3, 8, rng)
    r2 = MV.match_variants(torch, "cpu", Q, P, qi2, pi2, ["S00", "S02"], 0.1, 0.5, False, 2, 3, diag=True)   # sideView block
    assert np.allclose(r2["S02"], r2["S00"])


def test_axis_estimation_and_reliability():
    f = np.zeros((24, 24))
    f[11:13, 2:22] = 1.0                                              # horizontal bar
    ax = SC.axis(f.reshape(-1), True, 24, 16, 0.25, 0.5, 16)
    assert ax["reliable"] and abs(abs(ax["e1"][0]) - 1.0) < 1e-6
    u = ax["u"].reshape(24, 24)
    row = u[11, 2:22]
    assert np.all(np.diff(row) > 0) or np.all(np.diff(row) < 0)
    disk = np.zeros((24, 24))
    yy, xx = np.mgrid[:24, :24]
    disk[(yy - 12) ** 2 + (xx - 12) ** 2 < 36] = 1.0
    assert SC.axis(disk.reshape(-1), True, 24, 16, 0.25, 0.5, 16)["reason"] == "low_anisotropy"
    assert SC.axis(f.reshape(-1), False, 24, 16, 0.25, 0.5, 16)["reason"] == "foreground_unreliable"


def test_distinct_target_share():
    rng = np.random.default_rng(8)
    T = _toks(1, 10, 6, rng)
    qi, pi = _info(1, 10, rng), _info(1, 10, rng)
    r = MV.match_variants(torch, "cpu", T, T.copy(), qi, pi, ["S00"], 0.1, 0.1, False, 1, 1, diag=True)
    assert abs(r["S00.nn_distinct_share"][0, 0] - 1.0) < 1e-6
    Tp = l2n_rows(np.abs(rng.normal(size=(1, 10, 6)))).astype(np.float32)        # all pairwise cosines > 0
    hub = l2n_rows(Tp[0].mean(axis=0, keepdims=True))
    P = np.concatenate([hub[None], -Tp[:, :9]], axis=1).astype(np.float32)       # one hub patch, nine anti-aligned ones
    r2 = MV.match_variants(torch, "cpu", Tp, P, qi, pi, ["S00"], 0.1, 0.1, False, 1, 1, diag=True)
    assert abs(r2["S00.nn_distinct_share"][0, 0] - 0.1) < 1e-6                  # ten-to-one


def test_patch_supports_equal_row_max():
    rng = np.random.default_rng(9)
    Q, P = _toks(1, 7, 4, rng), _toks(3, 6, 4, rng)
    qi, pi = _info(1, 7, rng), _info(3, 6, rng)
    sup, sc = MV.patch_supports(torch, "cpu", Q[0], P, qi, pi, "S00", 0.1, 0.1, False)
    for b in range(3):
        assert np.allclose(sup[b], (Q[0] @ P[b].T).max(axis=1), atol=1e-6)


# ---------------------------------------------------------------------------------------------------- candidate contrast
def test_contrast_antisymmetry_and_neutral():
    rng = np.random.default_rng(10)
    S = rng.random((5, 30))
    w = rng.random(30)
    for mode in ("uniform", "contrast"):
        D, N, _ = CC.view_contrast(S, w, mode, 4)
        assert np.array_equal(D, -D.T)
        assert np.array_equal(N, N.T)
    S2 = np.vstack([S[0], S[0], S[1]])
    D2, N2, _ = CC.view_contrast(S2, w, "contrast", 4)
    assert N2[0, 1] and D2[0, 1] == 0.0                               # identical supports -> neutral, no forced winner
    d = np.zeros((2, 30))
    d[0, 0] = 1.0
    D3, N3, ne = CC.view_contrast(d, np.ones(30), "contrast", 16)     # one differing patch: n_eff = 1 < 16
    assert N3[0, 1] and D3[0, 1] == 0.0 and ne[0, 1] == pytest.approx(1.0)


def test_candidate_order_invariance():
    rng = np.random.default_rng(11)
    S = rng.random((6, 20))
    w = np.ones(20)
    D, N, _ = CC.view_contrast(S, w, "contrast", 4)
    perm = rng.permutation(6)
    Dp, _, _ = CC.view_contrast(S[perm], w, "contrast", 4)
    assert np.allclose(Dp, D[np.ix_(perm, perm)])
    assert np.allclose(CC.candidate_scores(Dp), CC.candidate_scores(D)[perm])


def test_d00_equals_mean_support_ranking():
    rng = np.random.default_rng(12)
    S = rng.random((10, 40))
    w = np.ones(40)
    D, _, _ = CC.view_contrast(S, w, "uniform", 4)
    head = [f"t{i}" for i in range(10)]
    assert CC.local_order(head, CC.candidate_scores(D)) == [head[i] for i in np.argsort(-S.mean(axis=1), kind="stable")]


def test_reference_count_control_fixed_denominator():
    D = np.zeros((4, 4))
    N = np.ones((4, 4), bool)
    D[0, 1], D[1, 0] = 0.3, -0.3
    N[0, 1] = N[1, 0] = False
    sc = CC.candidate_scores(D)
    assert sc[0] == pytest.approx(0.1) and sc[2] == 0.0               # one valid win counts 0.3 / 3, not 0.3
    Dr, Nr = CC.record_contrast([(D, N), (np.zeros((4, 4)), np.ones((4, 4), bool))])
    assert Dr[0, 1] == pytest.approx(0.15) and not Nr[0, 1] and Nr[2, 3]
    t = CC.tournament(Dr, Nr)
    assert t["wins"][0] == 1 and t["losses"][1] == 1 and t["cycles"] == 0


def test_tournament_cycle_count():
    D = np.zeros((3, 3))
    D[0, 1], D[1, 2], D[2, 0] = 0.1, 0.1, 0.1
    D = D - D.T
    assert CC.tournament(D, np.eye(3, dtype=bool))["cycles"] == 1


# ---------------------------------------------------------------------------------------------------- candidate control
def _engine():
    import importlib.util
    spec = importlib.util.spec_from_file_location("phase10aplus_engine", ENGINE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_top10_containment_and_r10_invariance():
    E = _engine()
    ranking = [f"t{i}" for i in range(20)]
    order = list(reversed(ranking[:10]))
    for fuse in (False, True):
        new = E.rerank_with_order(ranking, order, fuse)
        assert set(new[:10]) == set(ranking[:10]) and new[10:] == ranking[10:]
    assert E.rerank_with_order(ranking, order, False)[:10] == order
    br = [{t: i + 1 for i, t in enumerate(ranking[:10])}, {t: 10 - i for i, t in enumerate(ranking[:10])}]
    new = E.multi_rrf(ranking, br)
    assert set(new[:10]) == set(ranking[:10]) and new[10:] == ranking[10:]
    with pytest.raises(SystemExit):
        E.rerank_with_order(ranking, ranking[1:11], False)


def test_multi_rrf_duplicate_branch_and_head_rank():
    E = _engine()
    ranking = ["a", "b", "c", "x"]
    r_i2i = E.head_rank(["c", "b", "a"], ranking[:3])
    assert r_i2i == {"c": 1, "b": 2, "a": 3}
    new = E.multi_rrf(ranking, [r_i2i, r_i2i, {"a": 1, "b": 2, "c": 3}], k=3)
    assert new[:3] == ["c", "b", "a"] and new[3] == "x"


def test_view_aggregation_rules():
    types = ["a", "b", "c"]
    T = np.array([[3.0, 2.0, 1.0]])
    S = np.array([[1.0, 3.0, 2.0]])
    assert np.array_equal(VA.v00(T, S), mean_views([T, S]))
    assert diag.order(VA.v01(T, S, types)[0], types) == ["b", "a", "c"]     # mean ranks a 2, b 1.5, c 2.5
    T2, S2 = np.array([[3.0, 1.0, 2.0]]), np.array([[1.0, 3.0, 2.0]])      # a, b mean rank 2 (min 1), c 2 (min 2)
    assert diag.order(VA.v01(T2, S2, types)[0], types) == ["a", "b", "c"]
    assert np.allclose(VA.v03(np.array([[1.0, 1.0, 1.0]]), S)[0], 0.5 * VA.zrow(S)[0])     # zero variance -> zeros
    top_ref = np.array([[0.9, 0.1, 0.5]])
    side_ref = np.array([[0.1, 0.9, 0.5]])
    v4 = VA.v04(top_ref, side_ref, ["a", "a", "b"], ["a", "b"])
    assert np.allclose(v4, [[0.5, 0.5]])


def test_cache_isolation():
    fp = {"phase10a": {"v": 1}, "plus": {"prep": PP.PREP_VERSION}}
    keys = {cache_key(fp, "plus_prep", prep=p, images=[("topCam", "x")]) for p in PP.PREP_IDS}
    assert len(keys) == 4
    assert cache_key(fp, "plus_prep", prep="P01", images=[("topCam", "x")]) == cache_key(fp, "plus_prep", prep="P01", images=[("topCam", "x")])


def test_frozen_kb_protection_and_gt_independent_inference():
    for p in (ENGINE, STAGE0):
        src = p.read_text()
        assert "ground_truth" not in re.sub(r'"ground_truth_read": False', "", src)
        assert "dev_v2_ground_truth" not in src
    eng = ENGINE.read_text()
    assert "kb_hash()" in eng and "KB v1 hash changed" in eng
    assert "phase10a_dir" in eng and "write_json(c.p10" not in eng and "np.save(c.p10" not in eng      # Phase 10A caches read only
    ev = EVAL.read_text()
    assert "dev_v2_ground_truth" in ev and '"ground_truth.jsonl"' not in ev


def test_deterministic_contrast_ranking():
    rng = np.random.default_rng(13)
    S = rng.random((10, 50))
    w = rng.random(50)
    head = [f"t{i}" for i in range(10)]
    a = CC.local_order(head, CC.candidate_scores(CC.view_contrast(S, w, "contrast", 16)[0]))
    b = CC.local_order(head, CC.candidate_scores(CC.view_contrast(S.copy(), w.copy(), "contrast", 16)[0]))
    assert a == b


def test_baseline_rrf_unchanged():
    ranking = ["a", "b", "c", "d"]
    assert CA.rrf_topk(ranking, {"a": 0.0, "b": 1.0, "c": 0.5}, k=3) == ["b", "a", "c", "d"]   # b: 1/62 + 1/61 > a: 1/61 + 1/63
    assert CA.rerank_topk(ranking, {"a": 0.0, "b": 1.0, "c": 0.5}, k=3) == ["b", "c", "a", "d"]
