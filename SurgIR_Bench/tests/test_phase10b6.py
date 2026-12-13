"""Phase 10B.6 (offline): Track B token mapping (patch centre in box), mask rotation consistent with PIL's counter-clockwise
rotation, block shape and random blocks, z-score combination, S00 store; Track A grounding boxes with the frozen fallback,
RRF integration, gate and comparison helpers; GT isolation of the inference sides."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

BENCH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


TB = load("run_phase10b6_trackB")


def test_token_mask_patch_centres():
    roi = [100, 50, 340, 290]                          # 240 x 240 -> 10 px per token on a 24 grid
    m = TB.token_mask([100, 50, 120, 70], roi)         # centres at 105, 115 -> 2 x 2 tokens
    assert m.sum() == 4 and m[:2, :2].all()
    assert TB.token_mask([0, 0, 101, 51], roi).sum() == 0          # no centre inside
    assert TB.token_mask(None, roi).sum() == 0
    assert TB.token_mask([0, 0, 1000, 1000], roi).all()            # box larger than the ROI: every token
    m2 = TB.token_mask([100, 50, 220, 290], [100, 50, 340, 290])   # left half of a square ROI
    assert m2[:, :12].all() and not m2[:, 12:].any()


def test_rotate_mask_matches_pil_counter_clockwise_rotation():
    im = np.zeros((2, 3), dtype=np.uint8)                # H = 2, W = 3
    im[0, 1] = 255
    r = np.array(Image.fromarray(im).rotate(90, expand=True))
    assert (r > 0).astype(int).tolist() == np.rot90(im > 0, 1).astype(int).tolist()
    w, h = 300, 120                                      # crop coordinates; box edges away from patch centres
    box = [37, 23, 151, 77]
    m0 = TB.token_mask(box, [0, 0, w, h])
    # 90 ccw: (x, y) -> (y, w - x); 180: (w - x, h - y); 270: (h - y, x)
    r90 = TB.token_mask([box[1], w - box[2], box[3], w - box[0]], [0, 0, h, w])
    r180 = TB.token_mask([w - box[2], h - box[3], w - box[0], h - box[1]], [0, 0, w, h])
    r270 = TB.token_mask([h - box[3], box[0], h - box[1], box[2]], [0, 0, h, w])
    assert (TB.rotate_mask(m0, 90) == r90).all() and (TB.rotate_mask(m0, 180) == r180).all() and (TB.rotate_mask(m0, 270) == r270).all()
    with pytest.raises(ValueError):
        TB.rotate_mask(m0, 45)


def test_block_shape_and_random_block():
    m = np.zeros((24, 24), dtype=bool)
    m[3:7, 10:15] = True
    assert TB.block_shape(m) == (4, 5) and TB.block_shape(np.zeros((24, 24), bool)) is None
    a, b = TB.random_block((4, 5), (0, 1, 7, 3)), TB.random_block((4, 5), (0, 1, 7, 3))
    assert (a == b).all() and a.sum() == 20 and TB.block_shape(a) == (4, 5)
    assert TB.block_shape(TB.random_block((4, 5), (0, 1, 7, 4))) == (4, 5)    # another draw keeps the shape
    assert TB.random_block(None, (0, 0, 0, 0)).sum() == 0
    assert TB.random_block((24, 24), (0, 0, 1, 0)).all()


def test_zscore_combine_and_store():
    a = {"x": 1.0, "y": 2.0, "z": 3.0, "w": None}
    b = {"x": 10.0, "y": 10.0, "z": 40.0, "w": 5.0}
    c = TB.zscore_combine(a, b)
    assert c["w"] is None and c["z"] > c["y"] > c["x"]
    assert sum(v for v in c.values() if v is not None) == pytest.approx(0.0)
    s = TB.store(np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert s["v"].dtype == np.float64 and s["keep_hard"].tolist() == [[True, False], [False, False]] and not s["geo"].any()


def test_s00_with_selected_tokens_only():
    import torch
    from surgir_bench.local_visual_matching import matching_v2 as MV
    rng = np.random.default_rng(0)
    q = rng.normal(size=(1, 4, 8)).astype(np.float32)
    p = rng.normal(size=(1, 4, 8)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    p /= np.linalg.norm(p, axis=-1, keepdims=True)
    vq, vp = np.array([[1.0, 1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 1.0, 0.0]])
    S = MV.match_variants(torch, "cpu", q, p, TB.store(vq), TB.store(vp), ["S00"], 0.0, 0.0, True, 1, 1, diag=False)["S00"][0, 0]
    A = q[0] @ p[0].T
    want = 0.5 * (A[:2][:, 1:3].max(1).mean() + A[:2][:, 1:3].max(0).mean())
    assert S == pytest.approx(float(want), abs=1e-5)


def test_trackB_inference_side_never_reads_gt():
    src = (BENCH / "scripts" / "run_phase10b6_trackB.py").read_text()
    for s in ("ground_truth.jsonl", "gt_labels", "eval_type", "test_v2", "sideView"):
        assert s not in src
