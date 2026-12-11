"""Phase 10B.1 tests: localization engineering on synthetic images (no benchmark image), independence of labels / views /
dataset names, cache separation, single-view isolation, and regression checks on the run outputs when they exist."""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgir_bench.local_visual_matching import aggregation as AG  # noqa: E402
from surgir_bench.local_visual_matching import candidates as CA  # noqa: E402
from surgir_bench.local_visual_matching.localization import base as LB  # noqa: E402
from surgir_bench.local_visual_matching.localization import center_crop as CC  # noqa: E402
from surgir_bench.local_visual_matching.localization import diagnostics as LD  # noqa: E402
from surgir_bench.local_visual_matching.localization import generic_foreground as GF  # noqa: E402
from surgir_bench.local_visual_matching.localization import generic_segmentation as GS  # noqa: E402
from surgir_bench.local_visual_matching.localization import roi_safety as RS  # noqa: E402
from surgir_bench.local_visual_matching.localization import siglip2_saliency as SA  # noqa: E402
from surgir_bench.local_visual_matching.patch_cache import cache_key  # noqa: E402
from surgir_bench.retrieval import stage2  # noqa: E402

OUT = ROOT / "retrieval" / "phase10b1_dev_v2"
LOC_DIR = ROOT / "src" / "surgir_bench" / "local_visual_matching" / "localization"


def instrument_image(W=1000, H=800, bg=(40, 70, 160), width=18, seed=0):
    rng = np.random.default_rng(seed)
    a = np.clip(np.array(bg)[None, None, :] + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    d.line([(250, 650), (760, 220)], fill=(200, 200, 205), width=width)
    d.ellipse([170, 600, 290, 720], outline=(210, 210, 215), width=12)
    return im


# ---------------------------------------------------------------------------------------------------- R01 / AMC
def test_center_crop_correctness():
    assert CC.center_box(1000, 1000) == [100, 100, 900, 900]
    b = CC.center_box(1001, 640)
    assert b == [100, 64, 901, 576]
    r = CC.localize_center("x", (1001, 640))
    assert not r["fallback"] and abs(r["roi_area_ratio"] - (801 * 512) / (1001 * 640)) < 1e-6


def test_area_matched_box_same_size_and_inside():
    for W, H, roi in ((1000, 1000, [10, 600, 410, 990]), (640, 480, [0, 0, 640, 100]), (333, 777, [5, 5, 300, 700])):
        b = CC.area_matched_box(W, H, roi)
        assert (b[2] - b[0], b[3] - b[1]) == (roi[2] - roi[0], roi[3] - roi[1])
        assert 0 <= b[0] and b[2] <= W and 0 <= b[1] and b[3] <= H
        assert abs((b[0] + b[2]) - W) <= 1 and abs((b[1] + b[3]) - H) <= 1
    full = LB.make_result("x", "R03", (100, 80), None, "fallback_full_image:box_too_large")
    assert CC.localize_area_matched("x", (100, 80), full)["fallback"]


# ---------------------------------------------------------------------------------------------------- ROI safety
def test_safe_box_equals_stage2_roi_box_without_holder():
    rng = np.random.default_rng(1)
    for _ in range(200):
        H, W = rng.integers(20, 300, 2)
        m = np.zeros((H, W), dtype=bool)
        y0, x0 = rng.integers(0, H - 2), rng.integers(0, W - 2)
        m[y0:rng.integers(y0 + 1, H + 1), x0:rng.integers(x0 + 1, W + 1)] = True
        ref = stage2.roi_box(m)
        new = RS.safe_box(RS.mask_bbox(m), W, H)
        assert ref == new


def test_rotate_box_matches_pil_rotation():
    W, H = 37, 23
    m = np.zeros((H, W), dtype=np.uint8)
    m[4:11, 6:30] = 255
    box = RS.mask_bbox(m > 0)
    im = Image.fromarray(m)
    for ang in (0, 90, 180, 270):
        rot = np.asarray(stage2.rotate(im, ang)) > 0
        assert RS.mask_bbox(rot) == RS.rotate_box(box, W, H, ang)
        assert rot.shape[::-1] == RS.rotated_size(W, H, ang)


def test_scale_box_rounds_outwards_and_clips():
    assert RS.scale_box([10, 20, 30, 40], 1.953125, 1.953125, 1000, 1000) == [19, 39, 59, 79]
    assert RS.scale_box([0, 0, 512, 512], 1000 / 512, 1000 / 512, 1000, 1000) == [0, 0, 1000, 1000]


# ---------------------------------------------------------------------------------------------------- R03
def test_generic_roi_bounds_contains_instrument():
    im = instrument_image()
    r = GF.localize("a", im)
    x0, y0, x1, y1 = r["bbox_xyxy"]
    assert r["status"] == "ok" and not r["fallback"]
    assert x0 <= 170 and y0 <= 220 and x1 >= 760 and y1 >= 720             # ring handle and tip inside
    assert 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 800


def test_empty_mask_fallback():
    im = Image.new("RGB", (400, 300), (120, 120, 120))
    r = GF.localize("a", im)
    assert r["fallback"] and r["bbox_xyxy"] == [0, 0, 400, 300] and r["status"].startswith("fallback_full_image")


def test_full_image_fallback_for_huge_object():
    im = Image.new("RGB", (400, 400), (40, 70, 160))
    ImageDraw.Draw(im).rectangle([20, 20, 380, 380], fill=(220, 220, 220))
    r = GF.localize("a", im)
    assert r["fallback"]


def test_thin_structure_safety():
    im = Image.new("RGB", (1000, 1000), (40, 70, 160))
    ImageDraw.Draw(im).line([(300, 500), (900, 500)], fill=(230, 230, 230), width=5)   # ~2.5 px at the 512 work scale
    r = GF.localize("a", im)
    assert not r["fallback"]
    core = r["quality_diagnostics"]["core_box"]
    assert core[0] <= 302 and core[2] >= 898                                # both ends of the thin structure kept


# ---------------------------------------------------------------------------------------------------- R04
def test_saliency_affine_coordinate_mapping():
    rng = np.random.default_rng(0)
    bgv = rng.normal(size=768)
    T = np.tile(bgv, (576, 1)) + 0.05 * rng.normal(size=(576, 768))
    fgv = rng.normal(size=768)
    g = np.zeros((24, 24), dtype=bool)
    g[6:10, 8:16] = True                                                    # rows 6-9, cols 8-15
    T[g.reshape(-1)] = fgv + 0.05 * rng.normal(size=(int(g.sum()), 768))
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    W, H = 1200, 600
    r = SA.localize("x", (W, H), T.astype(np.float32))
    assert r["quality_diagnostics"]["grid_box"] == [8, 6, 16, 10]
    # model box [128, 96, 256, 160] -> source x * 1200 / 384, y * 600 / 384
    assert r["quality_diagnostics"]["core_box"] == [400, 150, 800, 250]


# ---------------------------------------------------------------------------------------------------- R05 selection
def test_segmentation_proposal_selection():
    H, W = 200, 300
    bg = np.ones((H, W), dtype=bool)
    bg[50:150, 80:220] = False                                              # background: 77 % ... touches 4 sides
    hug = np.zeros((H, W), dtype=bool)
    hug[:, :40] = True                                                      # touches 3 sides
    speck = np.zeros((H, W), dtype=bool)
    speck[10, 10] = True
    part1 = np.zeros((H, W), dtype=bool)
    part1[60:70, 90:200] = True
    part2 = np.zeros((H, W), dtype=bool)
    part2[100:140, 150:210] = True
    u, info = GS.select([bg, hug, speck, part1, part2])
    assert info["n_background"] == 2 and info["n_speck"] == 1 and info["n_object"] == 2
    assert RS.mask_bbox(u) == [90, 60, 210, 140]
    u2, _ = GS.select([bg, hug, speck])
    assert u2 is None


def test_border_stats():
    m = np.zeros((10, 10), dtype=bool)
    m[0, :] = True
    share, sides = GS.border_stats(m)
    assert sides == 3 and abs(share - 10 / 36) < 1e-9                        # the top row touches left and right sides too


# ---------------------------------------------------------------------------------------------------- independence
FORBIDDEN = re.compile(r"\b(topCam|sideView|holder|tray|UFG|HOSPI|type_id|class_id|eval_type|ground_truth|gt_)\b")


def _code_without_docstrings(path: Path) -> str:
    import ast
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    src = ast.unparse(tree)
    return "\n".join(line.split("#")[0] for line in src.splitlines())


@pytest.mark.parametrize("mod", ["generic_foreground.py", "siglip2_saliency.py", "generic_segmentation.py", "center_crop.py", "roi_safety.py", "base.py"])
def test_localizers_use_no_dataset_view_or_label_names(mod):
    code = _code_without_docstrings(LOC_DIR / mod)
    assert not FORBIDDEN.search(code), FORBIDDEN.search(code)
    assert "stage2" not in code and "foreground_patches" not in code and "fg1" not in code


def test_localizer_signatures_take_no_view_or_label():
    for f in (GF.localize, SA.localize, GS.SamLocalizer.localize, CC.localize_center):
        params = set(inspect.signature(f).parameters)
        assert not params & {"view", "label", "type_id", "class_id", "dataset", "candidates", "gt"}


def test_image_id_does_not_change_the_roi():
    im = instrument_image()
    a, b = GF.localize("topCam:abc", im), GF.localize("sideView:xyz_UFG", im)
    assert a["bbox_xyxy"] == b["bbox_xyxy"]


# ---------------------------------------------------------------------------------------------------- cache / isolation
def test_cache_separation():
    fp = {"encoder": {"model_id": "m"}, "loc_version": "loc_v1"}
    k = {cache_key({**fp, "arm": a, "boxes": b, "loc_config": c}, "p10b1_query", images=[("topCam", "s")])
         for a, b, c in (("R03", "h1", {"x": 1}), ("R04", "h1", {"x": 1}), ("R03", "h2", {"x": 1}), ("R03", "h1", {"x": 2}))}
    assert len(k) == 4


def test_single_view_isolation():
    rng = np.random.default_rng(0)
    refs, types = ["type:a", "type:a", "type:b", "type:c"], ["type:a", "type:b", "type:c"]
    P = rng.normal(size=(4, 16))                                            # 2 topCam + 2 sideView images x 4 refs x 4 angles
    top_rows, side_rows = [0, 1], [2, 3]
    a = AG.record_scores(P, P, top_rows, side_rows, [0, 90, 180, 270], refs, types)
    P2 = P.copy()
    P2[2:] = rng.normal(size=(2, 16))                                       # change only the sideView images
    b = AG.record_scores(P2, P2, top_rows, side_rows, [0, 90, 180, 270], refs, types)
    assert np.array_equal(a["top"], b["top"]) and not np.array_equal(a["side"], b["side"])


def test_candidate_set_and_tail_invariance():
    rng = np.random.default_rng(3)
    types = [f"t{i}" for i in range(30)]
    for _ in range(50):
        rk = list(rng.permutation(types))
        new = CA.rrf_topk(rk, {t: float(rng.normal()) for t in types}, 10, 60)
        assert set(new[:10]) == set(rk[:10]) and new[10:] == rk[10:]


def test_inference_scripts_never_open_gt():
    for f in ("run_phase10b1_localization.py", "run_phase10b1_retrieval.py", "phase10b1_common.py"):
        src = (ROOT / "scripts" / f).read_text()
        assert "ground_truth.jsonl" not in src and "dev_v2_ground_truth" not in src
        assert "test_v2" not in src


def test_dev_only_lists():
    from surgir_bench.local_visual_matching import inputs as IN
    with pytest.raises(SystemExit):
        IN.refuse_test(Path("benchmark/splits/test_v2_seed42.json"), {"name": "test_v2"})


def test_diagnostics_occupancy_and_outside_share():
    m = np.zeros((100, 100), dtype=bool)
    m[10:20, 10:60] = True
    assert LD.mask_outside_share(m, [0, 0, 100, 100]) == 0.0
    assert abs(LD.mask_outside_share(m, [0, 0, 35, 100]) - 0.5) < 1e-9
    assert LD.occupancy(None, [0, 0, 10, 10], (100, 100)) == LD.NA
    assert LD.occupancy(m, [10, 10, 60, 20], (100, 100)) == 1.0
    assert abs(LD.iou([0, 0, 10, 10], [5, 0, 15, 10]) - 50 / 150) < 1e-12


# ---------------------------------------------------------------------------------------------------- regression on run outputs
def _need(p: Path):
    if not p.exists():
        pytest.skip(f"{p} not produced on this machine")
    from surgir_bench.common import read_json
    return read_json(p)


def test_frozen_baselines_regression():
    m = _need(OUT / "baselines" / "rank_manifest.json")
    assert m["checks"] and all(m["checks"].values()) and m["kb_v1_hash"]["unchanged"] and not m["ground_truth_read"]
    for k in ("B-FT02_equals_phase8_F-T02", "B-MGv1_equals_phase10aplus_A05-FT02", "B-P02L_equals_phase10aplus_P02-U", "B-FT02@top_equals_phase10b0_dev_T05__top"):
        assert m["checks"][k]


def test_symmetric_nn_regression():
    m = _need(OUT / "match" / "S00__R00__P00.json")
    assert m["checks"]["equals_phase10aplus_P00_S00_max_abs_diff"] <= 1e-6


def test_rank_checks_and_r10_r20_invariance():
    m = _need(OUT / "ranking" / "rank_manifest.json")
    bad = {k: v for k, v in m["checks"].items() if v is False}
    assert not bad
    assert m["checks"]["candidate_sets_and_tails_unchanged"]
    if "A04-FL@top_equals_SurgIR-MG-v1" in m["checks"]:
        assert m["checks"]["A04-FL@top_equals_SurgIR-MG-v1"] and m["checks"]["A04-FL_equals_SurgIR-MG-v1"]


def test_localization_outputs_valid():
    for f in sorted((OUT / "loc").glob("R0*_queries.json")) if (OUT / "loc").exists() else []:
        from surgir_bench.common import read_json
        L = read_json(f)
        assert L["summary"]["invalid_or_empty_roi"] == 0 and not L["ground_truth_read"]
        for r in L["results"]:
            assert LB.valid_box(r["bbox_xyxy"], *r["size"])
