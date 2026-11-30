"""Stage-2 retrieval diagnostics (offline, synthetic data, mock encoder): lossless rotations and their index, rotation max
without duplicate candidates, safe ROI crops and fallback, hubness calibration, taxonomy-only E1 mapping, fixed-size
rescue pools, cache versioning, evaluation helpers, ground-truth and test-split isolation."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import BENCH
from PIL import Image

from surgir_bench.common import sha256_text, write_json
from surgir_bench.evaluation.retrieval_stage2_eval import crosstab, merged_pool, parse_compare_samples, score_gaps, transitions
from surgir_bench.retrieval import diag, stage2
from surgir_bench.retrieval.part_encoder import MockPartEncoder


def _script(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _img(h=3, w=5):
    a = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    return Image.fromarray(a), a


def test_lossless_rotations_and_original_untouched():
    im, a = _img()
    before = np.asarray(im).copy()
    r90 = np.asarray(stage2.rotate(im, 90))
    assert r90.shape == (5, 3, 3) and np.array_equal(r90, np.rot90(a, 1))          # counter-clockwise
    assert np.array_equal(np.asarray(stage2.rotate(im, 180)), np.rot90(a, 2))
    assert np.array_equal(np.asarray(stage2.rotate(im, 270)), np.rot90(a, 3))
    r0 = stage2.rotate(im, 0)
    assert r0 is not im and np.array_equal(np.asarray(r0), a)
    back = im
    for _ in range(4):
        back = stage2.rotate(back, 90)
    assert np.array_equal(np.asarray(back), a)                                      # pixel permutation only: no blur
    assert np.array_equal(np.asarray(im), before)                                   # the original image is unchanged
    with pytest.raises(ValueError):
        stage2.rotate(im, 45)


def test_rotation_max_and_one_slot_per_reference():
    S_rot = np.array([[[0.1, 0.9, 0.2, 0.3], [0.5, 0.4, 0.6, 0.1]]])              # 1 query, 2 references, 4 angles
    best, idx = stage2.rotation_max(S_rot)
    assert best.tolist() == [[0.9, 0.6]] and idx.tolist() == [[1, 2]]
    _, T = diag.type_max(best, ["type:a", "type:a"], ["type:a", "type:b"])          # one type, several orientations
    order = diag.order(T[0], ["type:a", "type:b"])
    assert order == ["type:a"] and len(order) == len(set(order))                    # never two slots for one reference / type


class _Gal:
    def __init__(self, ims, types):
        self.kind, self.ims, self.types = "fake", ims, types
        self.ids = [f"img:{i}" for i in range(len(ims))]
        self.files = []
        self.boxes = [None] * len(ims)
        self.V = MockPartEncoder.encode(ims)
        self.meta = {"ids_sha256": sha256_text("\n".join(self.ids))}

    def image(self, i):
        return self.ims[i].copy()


def test_rotation_features_index_selfcheck_and_cache_version(tmp_path, monkeypatch):
    mod = _script("retrieval_stage2")
    ims = [Image.fromarray(np.random.default_rng(i).integers(0, 255, (8, 12, 3), dtype=np.uint8)) for i in range(3)]
    for k, im in enumerate(ims):
        im.save(tmp_path / f"r{k}.png")
    gal = _Gal(ims, ["type:a", "type:a", "type:b"])
    gal.files = [tmp_path / f"r{k}.png" for k in range(3)]
    a = SimpleNamespace(out=str(tmp_path / "out"), model_path=None, device="cpu")
    feats = mod.Features(a, tmp_path, {"preprocess_version": "pad_square_bgmedian_v1"})
    feats._enc = MockPartEncoder()
    V, index, info = feats.rotations(gal, [0, 90, 180, 270])
    assert V.shape[0] == 12 and info["n_features"] == 12 and info["selfcheck_0deg_vs_stored"]["min_cosine"] >= 0.995
    assert [r["rotation_angle"] for r in index[:4]] == [0, 90, 180, 270]
    assert {r["original_image_id"] for r in index[:4]} == {"img:0"} and index[8]["instrument_type_id"] == "type:b"
    assert all(r["preprocessing_version"].endswith(stage2.ROT_VERSION) and r["original_image_hash"] for r in index)
    V2, _, _ = feats.rotations(gal, [0, 90, 180, 270])                               # cached
    assert np.array_equal(V, V2) and len(list((tmp_path / "out/_cache").glob("rot_*.npz"))) == 1
    feats.rotations(gal, [0, 180])                                                   # other settings -> another cache file
    assert len(list((tmp_path / "out/_cache").glob("rot_*.npz"))) == 2
    gal.V = gal.V[::-1].copy()                                                       # stored vectors from something else
    feats2 = mod.Features(SimpleNamespace(out=str(tmp_path / "out2"), model_path=None, device="cpu"), tmp_path, {"preprocess_version": "x"})
    feats2._enc = MockPartEncoder()
    with pytest.raises(RuntimeError):
        feats2.rotations(gal, [0, 90])


def test_safe_roi_keeps_original_pixels_and_falls_back():
    a = np.random.default_rng(1).integers(0, 255, (100, 200, 3), dtype=np.uint8)
    im = Image.fromarray(a)
    mask = np.zeros((100, 200), bool)
    mask[40:60, 80:120] = True
    crop, info = stage2.safe_roi(im, mask, margin=0.15, min_area=0.02, max_area=0.9)
    x0, y0, x1, y1 = info["box"]
    assert info["status"] == "ok" and (x0, y0, x1, y1) == (74, 34, 126, 66)        # 15% of the longer side (40 px) = 6 px
    assert np.array_equal(np.asarray(crop), a[y0:y1, x0:x1])                        # every pixel is the original one
    for m, why in ((None, "no_foreground"), (np.zeros((100, 200), bool), "no_foreground")):
        full, info = stage2.safe_roi(im, m)
        assert info == {"status": "fallback_full_image", "reason": why, "box": None} and np.array_equal(np.asarray(full), a)
    tiny = np.zeros((100, 200), bool)
    tiny[50, 50] = True
    assert stage2.safe_roi(im, tiny)[1]["reason"] == "box_too_small"
    big = np.ones((100, 200), bool)
    assert stage2.safe_roi(im, big)[1]["reason"] == "box_too_large"
    # holder rule: a cyan holder split in two by the instrument; the box takes in both pieces when it overlaps them
    h = np.zeros((100, 200, 3), np.uint8)
    h[:] = (30, 40, 150)
    h[5:45, 60:70] = (0, 200, 230)
    h[55:95, 60:70] = (0, 200, 230)
    holder = stage2.holder_mask(Image.fromarray(h), {"hue": [170, 205], "min_sat": 0.55, "min_val": 0.55, "min_area": 0.01})
    assert holder is not None and holder[10, 65] and holder[90, 65] and not holder[50, 65]
    inst = np.zeros((100, 200), bool)
    inst[40:60, 62:150] = True                                         # crosses the holder
    box, _ = stage2.roi_box(inst, margin=0.0, min_area=0.0, max_area=1.0, holder=holder)
    assert box == [60, 5, 150, 95]
    away = np.zeros((100, 200), bool)
    away[40:60, 150:190] = True                                        # does not touch the holder: holder ignored
    assert stage2.roi_box(away, margin=0.0, min_area=0.0, max_area=1.0, holder=holder)[0] == [150, 40, 190, 60]


def test_hubness_is_type_balanced_and_excludes_own_type():
    base = np.eye(8)[:6]                                              # six unrelated references
    hub = base.sum(axis=0)                                            # equally close to all of them
    hub2 = hub + 0.05 * np.eye(8)[6]
    G = np.vstack([base, hub, hub2])
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    types = ["a", "b", "c", "d", "e", "f", "h", "h"]                   # the two hub copies share a type
    h = stage2.hubness(G, types, k=3)
    assert np.argmax(h) in (6, 7) and min(h[6], h[7]) > max(h[:6])     # hub references score highest
    assert np.isclose(h[6], 1 / np.sqrt(6), atol=1e-3)                 # its near-identical copy (same type) is not a neighbour
    assert np.isclose(h[0], (max(G[0] @ G[6], G[0] @ G[7]) + 0 + 0) / 3)   # base: best of the hub type, two unrelated types
    G2 = np.vstack([G, G[0] + 1e-3])                                   # a second reference of type a
    G2 = G2 / np.linalg.norm(G2, axis=1, keepdims=True)
    h2 = stage2.hubness(G2, types + ["a"], k=3)
    assert np.allclose(h2[:8], h, atol=2e-3)                           # extra references of one type do not count twice
    S = np.array([[0.5, 0.5]])
    assert np.allclose(stage2.calibrate(S, np.array([0.2, 0.6]), 0.5), [[0.4, 0.2]])


def test_kb_namer_and_rescue_pools():
    tax = {"name_rewrites": [[r"\bforcep\b", "forceps"]], "family_fallback": [["scissors", "scissors"], ["hemostatic", "hemostatic_forceps"]],
           "types": [{"id": "kelly", "name": "Kelly Hemostatic Forceps", "match": r"\bkelly\b", "require": "forceps|clamp", "aliases": ["Kelly Clamp"]},
                     {"id": "crile", "name": "Crile Hemostatic Forceps", "match": r"\bcrile\b"},
                     {"id": "mayo", "name": "Mayo Scissors", "match": r"\bmayo\b", "require": "scissors"},
                     {"id": "not_in_gallery", "name": "Other", "match": "other"}]}
    descs = {"type:kelly": {"family": "hemostatic_forceps"}, "type:crile": {"family": "hemostatic_forceps"}, "type:mayo": {"family": "scissors"}}
    n = stage2.KBNamer(tax, descs, {"type:kelly", "type:crile", "type:mayo"})
    assert n.type_of("Kelly clamp") == ("type:kelly", "name") and n.type_of("kelly forcep, curved") == ("type:kelly", "rule")
    assert n.type_of("Kelly or Crile forceps")[1] == "ambiguous" and n.type_of("Hemostat") == (None, "no_match")
    assert n.type_of("Unknown") == (None, "empty") and n.type_of("other thing") == (None, "no_match")   # not in the gallery
    assert n.family_of("Surgical Scissors", "Scissors") == ("scissors", "l2_fallback")
    assert n.family_of("Kelly Clamp", None) == ("hemostatic_forceps", "from_type") and n.family_of("Spatula", "Tool") == (None, "none")
    vis = ["t1", "t2", "t3", "t4", "t5", "t6", "t7"]
    assert [x["type_id"] for x in stage2.rescue_type(vis, None)] == vis[:5]
    assert [x["type_id"] for x in stage2.rescue_type(vis, "t3")] == vis[:5]
    p = stage2.rescue_type(vis, "t9")
    assert [x["type_id"] for x in p] == ["t1", "t2", "t3", "t4", "t9"] and p[-1]["source"] == "e1_type"
    fam = {"t1": "A", "t2": "A", "t3": "B", "t4": "A", "t5": "C", "t6": "C", "t7": "B", "t9": "C"}
    p = stage2.rescue_family_type(vis, "t9", "C", fam)
    assert [(x["type_id"], x["source"]) for x in p] == [("t1", "visual"), ("t2", "visual"), ("t3", "visual"), ("t5", "e1_family"), ("t9", "e1_type")]
    p = stage2.rescue_family_type(vis, "t5", "C", fam)                    # E1 type = family pick -> deduplicated, filled
    assert [x["type_id"] for x in p] == ["t1", "t2", "t3", "t5", "t4"] and len({x["type_id"] for x in p}) == 5
    p = stage2.rescue_family_type(vis, None, None, fam)
    assert [x["type_id"] for x in p] == vis[:5]                            # nothing to add: plain visual top 5, no family filtered


def test_evaluation_helpers():
    assert merged_pool(["a", "b", "c", "d", "e", "f"], ["b", "x", "y"], 3, 2) == ["a", "b", "c", "x", "d"]
    rows = {"s1": {"scores": [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.3]}, "s2": {"scores": [0.5, 0.49, 0.48, 0.47, 0.46, 0.45, 0.44, 0.43]}}
    g = score_gaps(rows, {"s1": 7, "s2": 2})
    assert g["rank5_minus_gt_for_gt_at_6_20"]["n"] == 1 and g["rank5_minus_gt_for_gt_at_6_20"]["median"] == round(0.5 - 0.4, 4)
    assert crosstab({"a": True, "b": False, "c": True}, {"a": True, "b": True, "c": False}) == {"both": 1, "only_a": 1, "only_b": 1, "neither": 0}
    md = "x\n## Per sample\n\n* `s1` GT: A | B | C\n  * E4-global [L1L2] a\n  * E4-cards [L1--] b\n* `s2` GT: A\n  * E4-global [----] c\n"
    per = parse_compare_samples(md)
    assert per["s1"]["E4-global"] == {"L1": True, "L2": True} and per["s1"]["E4-cards"]["L2"] is False and per["s2"]["E4-global"]["L1"] is False
    assert transitions({"s1": False, "s2": True}, {"s1": True, "s2": False}) == {"n": 2, "correction": 1, "regression": 1, "retention": 0,
                                                                              "persistent_failure": 0}


def test_isolation_e1_checks_and_test_split_guard(tmp_path):
    mod = _script("retrieval_stage2")
    with pytest.raises(SystemExit):
        mod.refuse_test(Path("benchmark/splits/test_v2_seed42.json"), {"name": "test_v2"})
    mod.refuse_test(Path("benchmark/splits/dev_v2_seed42.json"), {"name": "dev_v2"})
    src = (BENCH / "scripts/retrieval_stage2.py").read_text() + (BENCH / "src/surgir_bench/retrieval/stage2.py").read_text()
    assert "ground_truth.jsonl" not in src and "evaluated_results" not in src and "gt_class_to_kb_type" not in src
    run = tmp_path / "e1"
    run.mkdir()
    write_json(run / "experiment_metadata.json", {"experiment_id": "E1", "benchmark": {"questions_sha256": "other"}, "input_mode": "dual_view"})
    (run / "predictions.jsonl").write_text('{"sample_id": "s1", "status": "success", "prediction": {"L1": "Scissors", "L2": "Mayo Scissors"}}\n')
    a = SimpleNamespace(e1_run=str(run))
    bm = {"files": {"questions.jsonl": {"sha256": "current"}}}
    with pytest.raises(SystemExit, match="questions_sha256"):
        mod.load_e1(a, ["s1"], bm, None, tmp_path, [])
    assert mod.parse_r10("top_input=roi,rotation=1,gallery=fineg,hub=0")["rescue"] == "none"
    with pytest.raises(SystemExit):
        mod.parse_r10("top_input=crop,rotation=1")
