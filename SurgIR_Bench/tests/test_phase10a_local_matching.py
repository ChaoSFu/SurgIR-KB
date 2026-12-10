"""Phase 10A local patch matching: grid, foreground, matching, aggregation, candidates, fusion, cache keys, GT isolation.

No model weights and no real images are needed (a fake vision tower stands in for SigLIP2)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from surgir_bench.local_visual_matching import aggregation as AG
from surgir_bench.local_visual_matching import candidates as CA
from surgir_bench.local_visual_matching import evaluation as LE
from surgir_bench.local_visual_matching import foreground_patches as FP
from surgir_bench.local_visual_matching import inputs as IN
from surgir_bench.local_visual_matching.matching import correspondences, match_all, match_block, symmetric
from surgir_bench.local_visual_matching.patch_cache import cache_key
from surgir_bench.local_visual_matching.patch_encoder import PatchEncoder, l2n_rows
from surgir_bench.retrieval import diag

BENCH = Path(__file__).resolve().parents[1]
RANK_SCRIPT = BENCH / "scripts" / "phase10a_local_matching.py"
EVAL_SCRIPT = BENCH / "scripts" / "phase10a_eval.py"


# ---------------------------------------------------------------------------------------------------- fake encoder
class _Proc:
    def __init__(self, size):
        self.size = {"height": size, "width": size}
        self.resample, self.rescale_factor, self.image_mean, self.image_std = 2, 1 / 255, (0.5,) * 3, (0.5,) * 3

    def __call__(self, images, return_tensors="pt", size=None):
        s = (size or self.size)["height"]
        arr = np.stack([np.asarray(im.convert("RGB").resize((s, s), Image.BILINEAR), dtype=np.float32) / 255.0 for im in images])
        return {"pixel_values": torch.from_numpy(arr).permute(0, 3, 1, 2)}


class _Vision:
    """Patch tokens = mean colour of each 16 px patch, projected to 8 dims (+ extra tokens when asked)."""

    def __init__(self, patch=16, extra=0):
        self.patch, self.extra = patch, extra
        g = torch.Generator().manual_seed(0)
        self.W = torch.randn(3, 8, generator=g)

    def __call__(self, pixel_values, interpolate_pos_encoding=False):
        b, _, h, w = pixel_values.shape
        p = self.patch
        x = pixel_values.unfold(2, p, p).unfold(3, p, p).mean(dim=(-1, -2))       # [b, 3, gh, gw]
        tok = x.permute(0, 2, 3, 1).reshape(b, -1, 3) @ self.W + 0.1                 # row-major
        if self.extra:
            tok = torch.cat([tok, torch.ones(b, self.extra, 8)], dim=1)
        return SimpleNamespace(last_hidden_state=tok, pooler_output=tok.mean(dim=1))


def fake_encoder(size=64, extra=0):
    model = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(patch_size=16, hidden_size=8)), vision_model=_Vision(16, extra))
    enc = SimpleNamespace(processor=SimpleNamespace(image_processor=_Proc(size)), model=model, torch=torch, dev="cpu",
                          cfg={"model_id": "fake", "model_revision": "0"})
    enc.load = lambda: enc
    return enc


def _img(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


# ---------------------------------------------------------------------------------------------------- grid and tokens
def test_spatial_grid_and_row_major_tokens():
    pe = PatchEncoder(fake_encoder(64), None)
    assert (pe.grid, pe.patch, pe.size) == (4, 16, 64) and not pe.interpolate
    im = np.zeros((64, 64, 3), dtype=np.uint8)
    im[16:32, 48:64] = 255                                   # patch (1, 3)
    o = pe.encode([Image.fromarray(im)])
    assert o["tokens"].shape == (1, 16, 8)
    d = np.abs(o["tokens"][0] - o["tokens"][0, 0]).max(axis=1)
    assert np.nonzero(d > 1e-6)[0].tolist() == [1 * 4 + 3]


def test_high_resolution_grid_uses_interpolation():
    pe = PatchEncoder(fake_encoder(64), 128)
    assert pe.interpolate and pe.grid == 8
    assert pe.encode([_img(50, 90)])["tokens"].shape == (1, 64, 8)
    with pytest.raises(ValueError):
        PatchEncoder(fake_encoder(64), 100)


def test_special_or_padding_tokens_are_refused():
    pe = PatchEncoder(fake_encoder(64, extra=1), None)
    with pytest.raises(RuntimeError):
        pe.encode([_img(64, 64)])


def test_patch_tokens_are_l2_normalised():
    o = PatchEncoder(fake_encoder(64), None).encode([_img(70, 40, 1), _img(64, 64, 2)])
    assert np.allclose(np.linalg.norm(o["tokens"], axis=-1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(o["pooled"], axis=-1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(l2n_rows(np.zeros((2, 3))), axis=-1), 0.0)


# ---------------------------------------------------------------------------------------------------- foreground
@pytest.mark.parametrize("h,w,grid", [(100, 100, 24), (358, 52, 24), (113, 714, 24), (1000, 1000, 48), (37, 61, 7)])
def test_foreground_ratio_matches_exact_area_weights(h, w, grid):
    rng = np.random.default_rng(h * w)
    mask = rng.random((h, w)) < 0.3
    mask[h // 3:h // 2, :] = True
    assert np.allclose(FP.patch_ratio(mask, grid), FP.patch_ratio_bruteforce(mask, grid), atol=1e-5)


def test_foreground_mask_aligned_with_token_order():
    mask = np.zeros((96, 96), dtype=bool)
    mask[24:48, 72:96] = True                               # patch (1, 3) of a 4 x 4 grid (24 px source patches)
    r = FP.patch_ratio(mask, 4)
    assert np.nonzero(r > 0.99)[0].tolist() == [7] and r.sum() == pytest.approx(1.0)


def test_empty_foreground_falls_back_to_all_patches():
    keep, status = FP.keep_patches(np.zeros(16))
    assert keep.all() and status.startswith("fallback")
    blank = Image.new("RGB", (80, 80), (255, 255, 255))
    m = FP.image_patch_mask(blank, "reference", 4)
    assert m["keep"].all() and m["status"] == "fallback_uniform_empty_mask" and m["kept"] == 16
    keep, status = FP.keep_patches(np.array([0.1, 0.3, 0.25]))
    assert keep.tolist() == [False, True, True] and status == "ok"


def test_line_drawing_silhouette_is_filled():
    im = np.full((120, 120, 3), 255, dtype=np.uint8)
    im[20:100, 20] = im[20:100, 99] = 0
    im[20, 20:100] = im[99, 20:100] = 0                      # a drawn outline only
    m = FP.reference_mask(Image.fromarray(im), "illustration")
    assert m[60, 60] and m[20, 50] and not m[5, 5]                 # thin outline kept, interior filled
    assert not FP.reference_mask(Image.fromarray(im), "photo").any()   # fg_v1 opening (photos) removes 1 px lines


# ---------------------------------------------------------------------------------------------------- matching
def _rand(n, m, d=8, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, m, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_symmetric_score_matches_bruteforce():
    Q, P = _rand(3, 5, seed=1), _rand(4, 6, seed=2)
    rng = np.random.default_rng(3)
    qk, pk = rng.random((3, 5)) < 0.6, rng.random((4, 6)) < 0.5
    qk[:, 0] = pk[:, 0] = True
    r = match_all(torch, "cpu", Q, P, qk, pk, q_chunk=2, p_chunk=3)
    for i in range(3):
        for j in range(4):
            A = Q[i] @ P[j].T
            assert r["qr_u"][i, j] == pytest.approx(A.max(1).mean(), abs=1e-5)
            assert r["rq_u"][i, j] == pytest.approx(A.max(0).mean(), abs=1e-5)
            Af = A[np.ix_(qk[i], pk[j])]
            assert r["qr_f"][i, j] == pytest.approx(Af.max(1).mean(), abs=1e-5)
            assert r["rq_f"][i, j] == pytest.approx(Af.max(0).mean(), abs=1e-5)
    s = symmetric(r["qr_u"], r["rq_u"])
    assert np.allclose(s, 0.5 * (r["qr_u"] + r["rq_u"]))


def test_chunked_matching_is_numerically_equivalent():
    Q, P = _rand(7, 9, seed=4), _rand(11, 9, seed=5)
    rng = np.random.default_rng(6)
    qk, pk = rng.random((7, 9)) < 0.5, rng.random((11, 9)) < 0.5
    qk[:, 0] = pk[:, 0] = True
    a = match_all(torch, "cpu", Q, P, qk, pk, q_chunk=1, p_chunk=1)
    b = match_all(torch, "cpu", Q, P, qk, pk, q_chunk=7, p_chunk=11)
    c = match_all(torch, "cpu", Q, P, qk, pk, q_chunk=3, p_chunk=4)
    for k in a:
        assert np.allclose(a[k], b[k], atol=1e-6) and np.allclose(a[k], c[k], atol=1e-6)


def test_uniform_equals_foreground_when_all_patches_kept():
    Q, P = _rand(2, 6, seed=7), _rand(3, 6, seed=8)
    o = match_block(torch, torch.from_numpy(Q), torch.from_numpy(P), torch.ones(2, 6, dtype=torch.bool), torch.ones(3, 6, dtype=torch.bool))
    assert torch.allclose(o["qr_u"], o["qr_f"]) and torch.allclose(o["rq_u"], o["rq_f"])


def test_pairs_mask_leaves_unneeded_pairs_nan():
    Q, P = _rand(2, 4, seed=9), _rand(3, 4, seed=10)
    pairs = np.array([[True, False, False], [False, False, True]])
    r = match_all(torch, "cpu", Q, P, np.ones((2, 4), bool), np.ones((3, 4), bool), pairs=pairs, q_chunk=1, p_chunk=1)
    assert np.isnan(r["qr_u"][0, 1]) and np.isfinite(r["qr_u"][1, 2])


def test_correspondences_mutual_nearest_neighbours():
    Q = np.eye(3, 4, dtype=np.float32)
    P = np.eye(3, 4, dtype=np.float32)[[2, 0, 1]]
    c = correspondences(Q, P)
    assert c["nn"].tolist() == [1, 2, 0] and sorted(c["mutual"]) == [(0, 1), (1, 2), (2, 0)]


# ---------------------------------------------------------------------------------------------------- aggregation
def test_rotation_grouping_and_view_protocols():
    angles = [0, 90, 180, 270]
    S = np.array([[0.1, 0.9, 0.2, 0.3, 0.5, 0.4, 0.6, 0.0]])          # 2 references x 4 angles
    assert AG.per_reference(S, 2, angles, "rotated_refs").tolist() == [[0.9, 0.6]]
    assert AG.per_reference(S, 2, angles, "upright_refs").tolist() == [[0.1, 0.5]]


def test_reference_aggregation_max_per_type_and_restricted_sets():
    S_ref = np.array([[0.2, 0.7, 0.4]])
    ts = AG.type_scores(S_ref, ["t:a", "t:b", "t:a"], ["t:a", "t:b"])
    assert ts.tolist() == [[0.4, 0.7]]
    ts2 = AG.type_scores(S_ref, ["t:a", "t:b", "t:a"], ["t:a", "t:b"], keep=np.array([True, False, False]))
    assert ts2[0, 0] == 0.2 and ts2[0, 1] == -np.inf
    assert AG.finite_for_ranking(ts2)[0, 1] == -1e9


def test_record_scores_average_the_two_views():
    angles = [0, 90, 180, 270]
    top = np.array([[0.1, 0.9, 0.2, 0.3]])
    side = np.array([[0.5, np.nan, np.nan, np.nan]])
    r = AG.record_scores(np.vstack([top, side]), np.vstack([top, side]), [0], [1], angles, ["t:a"], ["t:a"])
    assert r["top"][0, 0] == 0.9 and r["side"][0, 0] == 0.5 and r["dual"][0, 0] == pytest.approx(0.7)


# ---------------------------------------------------------------------------------------------------- candidates and fusion
TYPES = [f"t:{c}" for c in "abcdefghijklmn"]


def test_candidate_containment_and_tail():
    rk = TYPES[:]
    score = {t: float(i) for i, t in enumerate(TYPES)}          # reversed preference
    new = CA.rerank_topk(rk, score, 10)
    assert new[:10] == TYPES[:10][::-1] and new[10:] == rk[10:]
    assert set(new[:10]) == set(rk[:10])


def test_top10_recall_is_invariant():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rk = list(rng.permutation(TYPES))
        gt = TYPES[int(rng.integers(len(TYPES)))]
        score = {t: float(rng.random()) for t in TYPES}
        for f in (CA.rerank_topk, CA.rrf_topk):
            new = f(rk, score, 10)
            assert (gt in new[:10]) == (gt in rk[:10])


def test_global_local_fusion_rule():
    rk = TYPES[:]
    score = {t: 0.0 for t in TYPES}
    score["t:c"] = 1.0                                           # local rank 1 for the global rank-3 type
    new = CA.rrf_topk(rk, score, 10)
    # S(a) = 1/61 + 1/62 > S(c) = 1/63 + 1/61 > S(b) = 1/62 + 1/63
    assert new[:3] == ["t:a", "t:c", "t:b"]
    s = {t: 1 / (60 + i + 1) for i, t in enumerate(rk)}
    assert s["t:a"] + 1 / 62 > 1 / 63 + 1 / 61 > 1 / 62 + 1 / 63


def test_deterministic_tie_handling():
    rk = TYPES[:]
    flat = {t: 0.5 for t in TYPES}
    assert CA.rerank_topk(rk, flat, 10) == rk and CA.rrf_topk(rk, flat, 10) == rk
    # symmetric RRF ties (a: global 1 / local 3, c: global 3 / local 1) keep the original order; b: 2 / 2 is lower
    score = {t: 0.0 for t in TYPES}
    score.update({"t:c": 3.0, "t:b": 2.0, "t:a": 1.0})
    assert 1 / 61 + 1 / 63 == 1 / 63 + 1 / 61 > 2 / 62
    assert CA.rrf_topk(rk, score, 10)[:3] == ["t:a", "t:c", "t:b"]
    assert diag.order(np.array([0.3, 0.3, 0.1]), ["t:z", "t:y", "t:x"]) == ["t:y", "t:z", "t:x"]


# ---------------------------------------------------------------------------------------------------- cache keys
def test_cache_fingerprint_separates_configurations():
    fp = {"version": "lvm_v1", "encoder": {"image_size": 384, "feature_layer": "last_hidden_state", "token_dtype": "float32"}, "weights_sha256": "x"}
    k0 = cache_key(fp, "ref_tokens", refs=["img:1"], angles=[0, 90], rot="rot_lossless_v1")
    assert k0 == cache_key(dict(reversed(list(fp.items()))), "ref_tokens", angles=[0, 90], refs=["img:1"], rot="rot_lossless_v1")
    variants = [
        cache_key({**fp, "encoder": {**fp["encoder"], "image_size": 768}}, "ref_tokens", refs=["img:1"], angles=[0, 90], rot="rot_lossless_v1"),
        cache_key({**fp, "encoder": {**fp["encoder"], "feature_layer": "hidden_states[-2]"}}, "ref_tokens", refs=["img:1"], angles=[0, 90], rot="rot_lossless_v1"),
        cache_key({**fp, "weights_sha256": "y"}, "ref_tokens", refs=["img:1"], angles=[0, 90], rot="rot_lossless_v1"),
        cache_key(fp, "ref_tokens", refs=["img:1"], angles=[0], rot="rot_lossless_v1"),
        cache_key(fp, "ref_chunk", refs=["img:1"], angles=[0, 90], rot="rot_lossless_v1"),
        cache_key(fp, "ref_tokens", refs=["img:1"], angles=[0, 90], rot="rot_lossless_v1", tau=0.3),
    ]
    assert len({k0, *variants}) == 7


# ---------------------------------------------------------------------------------------------------- GT isolation, test refusal
def test_inference_never_reads_ground_truth():
    src = RANK_SCRIPT.read_text() + "".join(p.read_text() for p in (BENCH / "src/surgir_bench/local_visual_matching").glob("*.py")
                                             if p.name != "evaluation.py")
    code = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))
    for pat in ("load_ground_truth", "ground_truth.jsonl", "gt_labels", "dev_v2_ground_truth"):
        assert pat not in code


def test_evaluator_is_the_only_gt_reader():
    txt = EVAL_SCRIPT.read_text()
    assert "dev_v2_ground_truth" in txt and '"ground_truth.jsonl"' not in txt and "load_ground_truth" not in txt
    assert re.search(r"ground_truth_read\"?: False", RANK_SCRIPT.read_text())


def test_test_splits_are_refused(tmp_path):
    p = tmp_path / "test_v2_seed42.json"
    p.write_text(json.dumps({"name": "test_v2", "sample_ids": ["x"]}))
    with pytest.raises(SystemExit):
        IN.dev_ids(p)
    q = tmp_path / "other.json"
    q.write_text(json.dumps({"name": "dev30", "sample_ids": ["x"]}))
    with pytest.raises(SystemExit):
        IN.dev_ids(q)


def test_frozen_kb_is_never_a_write_target():
    for script in (RANK_SCRIPT, BENCH / "scripts" / "phase10a_audit.py", EVAL_SCRIPT):
        txt = script.read_text()
        for m in re.finditer(r"(np\.save[z]?|write_json[l]?)\(([^,]+),", txt):
            target = m.group(2).strip()
            assert not target.startswith(("kb", "fkb", "assets")), target
            assert "knowledge" not in target and "data/" not in target, target


# ---------------------------------------------------------------------------------------------------- evaluation helpers
def _ps(correct):
    return {f"s{i}": {"correct": c} for i, c in enumerate(correct)}


def test_corrected_and_corrupted_counts_are_consistent():
    ref = _ps([True, True, False, False, True, False])
    new = _ps([True, False, True, False, True, True])
    ids = list(ref)
    t = LE.transitions(ref, new, ids)
    assert t["both_correct"] + t["both_wrong"] + t["corrected"] + t["corrupted"] == t["n"] == 6
    assert (t["corrected"], t["corrupted"], t["net"]) == (2, 1, 1)
    assert t["correction_rate"] == pytest.approx(2 / 3) and t["corruption_rate"] == pytest.approx(1 / 3)
    acc_ref = np.mean([v["correct"] for v in ref.values()])
    acc_new = np.mean([v["correct"] for v in new.values()])
    assert acc_new - acc_ref == pytest.approx(t["net"] / t["n"])


def test_pairwise_win_rate_and_four_cell():
    types = ["t:a", "t:b", "t:c"]
    tax = {"eval_type": {"t:a": "t:a", "t:b": "t:b", "t:c": "t:b"}}          # b and c merged
    cands = {"s0": ["t:a", "t:b", "t:c"]}
    gtl = {"s0": {"type": "t:b"}}
    glob = np.array([[0.9, 0.5, 0.4]])
    loc = np.array([[0.2, 0.1, 0.6]])
    p = LE.pairwise(cands, {"g": glob, "l": loc}, types, ["s0"], gtl, tax)
    assert p["win"]["g"]["s0"] == 0.0 and p["win"]["l"]["s0"] == 1.0
    assert p["top1_ok"]["g"]["s0"] is False and p["top1_ok"]["l"]["s0"] is True
    fc = LE.four_cell(p["top1_ok"]["g"], p["top1_ok"]["l"])
    assert fc["global_wrong_local_correct"] == 1 and fc["n"] == 1


def test_evidence_levels():
    base = {"dL2": 0.05, "dL2_ci_dup": [0.01, 0.09], "dMRR": 0.02, "dMRR_ci_dup": [0.0, 0.04], "unique_gained": 6, "unique_lost": 1}
    assert LE.evidence(base, holm_p=0.01) == "statistically_supported"
    assert LE.evidence(base, holm_p=0.2) == "consistent_positive_signal"
    neg = {**base, "dL2": -0.05, "dL2_ci_dup": [-0.1, 0.01], "dMRR": -0.01, "unique_gained": 1, "unique_lost": 5}
    assert LE.evidence(neg, holm_p=0.3) == "clearly_negative"
    flat = {**base, "dL2": 0.0, "dL2_ci_dup": [-0.03, 0.03], "dMRR": -0.001, "unique_gained": 2, "unique_lost": 2}
    assert LE.evidence(flat, holm_p=1.0) == "no_substantive_improvement"
    assert LE.decide("statistically_supported", 0.0, 0.0, 0.05) == "SUPPORTED"
    assert LE.decide("no_substantive_improvement", 0.0, -0.01, 0.01) == "INCONCLUSIVE"
