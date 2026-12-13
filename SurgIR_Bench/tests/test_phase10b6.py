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


TA = load("run_phase10b6_trackA")
EA = load("eval_phase10b6_trackA")


def test_qwen_box_frozen_fallback():
    ok = {"status": "OK", "bbox": [10.2, 5.7, 90.1, 60.0]}
    assert TA.qwen_box(ok, 100, 80) == ([10, 5, 91, 60], None)
    assert TA.qwen_box({"status": "MISSING", "bbox": None}, 100, 80) == ([0, 0, 100, 80], "no_valid_instrument_box")
    assert TA.qwen_box({"status": "COORDINATE_FAILURE", "bbox": None}, 100, 80)[1] == "no_valid_instrument_box"
    assert TA.qwen_box(None, 100, 80) == ([0, 0, 100, 80], "no_instrument_region")
    assert TA.qwen_box({"status": "OK", "bbox": [120, 10, 130, 20]}, 100, 80)[1] == "empty_after_clip"


def test_rot_type_max_ranking_and_rrf():
    M = np.array([[0.1, 0.9, 0.2, 0.3, 0.5, 0.4]])           # 3 references x 2 angles
    S = TA.rot_type_max(M, 2, ["b", "a", "b"], ["a", "b", "c"])
    assert S[0, 0] == 0.3 and S[0, 1] == 0.9 and S[0, 2] == -np.inf
    assert TA.ranking(np.array([0.5, 0.5, 0.9]), ["a", "b", "c"]) == ["c", "a", "b"]
    assert TA.ranking(np.array([0.5, -np.inf, 0.9]), ["a", "b", "c"]) == ["c", "a"]
    # a: 1/61 + 1/63 = c > b: 2/62; the a / c tie is broken by type id
    assert TA.rrf_full(["a", "b", "c"], ["c", "b", "a"], ["a", "b", "c"]) == ["a", "c", "b"]


def test_cluster_bootstrap_counts_gate_and_verdict():
    clusters = {"i1": ["r1", "r2"], "i2": ["r3"], "i3": ["r4"]}
    a = {"r1": 1.0, "r2": 1.0, "r3": 0.0, "r4": 1.0}
    b = {"r1": 0.0, "r2": 0.0, "r3": 0.0, "r4": 1.0}
    c = EA.cluster_bootstrap(a, b, clusters, 500, 0)
    assert c["diff"] == pytest.approx(0.5) and c["ci95"][0] <= 0.5 <= c["ci95"][1]
    assert EA.corr_counts({"x": True, "y": False}, {"x": False, "y": True}, ["x", "y"]) == {"corrected": 1, "corrupted": 1}
    cfg = {"G1": {"min_unique_image_dL2": 0.03, "min_dMRR": 0.0}, "G2": {"min_share": 0.2}}
    assert EA.reference_gate(0.04, 0.01, 0.33, cfg)["pass"] and not EA.reference_gate(0.02, 0.01, 0.33, cfg)["pass"]
    assert not EA.reference_gate(0.05, -0.01, 0.33, cfg)["G1"] and not EA.reference_gate(0.05, 0.0, 0.1, cfg)["G2"]
    assert EA.verdict({"diff": 0.05, "ci95": [0.01, 0.09]}, 0.01).startswith("positive (")
    assert EA.verdict({"diff": 0.05, "ci95": [-0.01, 0.09]}, 0.2).startswith("positive trend")
    assert EA.verdict({"diff": -0.01, "ci95": [-0.05, 0.02]}, 0.9) == "no positive result"


def test_server_flow_mock_pilot_reparse_and_fallback(tmp_path):
    """Offline: the unchanged 10B.4 runner on a 10B.6-style manifest (mock backend), the P2 re-parse, the frozen fallback."""
    import json
    import subprocess
    import sys
    from surgir_bench.common import sha256_file
    ds = tmp_path / "ds"
    ds.mkdir()
    ents = []
    for i in range(2):
        f = ds / f"t{i}.png"
        Image.new("RGB", (1000, 1000), (190 + i, 190, 190)).save(f)
        ents.append({"id": f"T{i:02d}", "kind": "query", "root": "dataset", "rel_path": f.name, "sha256": sha256_file(f), "size": [1000, 1000]})
    man = tmp_path / "query_manifest.json"
    man.write_text(json.dumps({"images": ents}))
    resp = tmp_path / "resp.txt"
    resp.write_text(json.dumps({"instrument": {"bbox_2d": [100, 200, 800, 900], "visibility": "visible"}, "working_end": None}))
    out = tmp_path / "g"

    def run(*x):
        return subprocess.run([sys.executable, str(BENCH / "scripts/run_phase10b4_grounding.py"), *x, "--mock", str(resp), "--out", str(out)],
                              capture_output=True, text=True, cwd=BENCH)
    run("smoke")
    sm = json.loads((out / "smoke.json").read_text())
    sm["summary"]["relative_1000"]["pass"] = True                                   # simulate a passing gate (mock answers cannot pass)
    (out / "smoke.json").write_text(json.dumps(sm))
    r = run("pilot", "--manifest", str(man), "--dataset-root", str(ds))
    assert r.returncode == 0, r.stderr
    pj = json.loads((out / "pilot.json").read_text())
    assert pj["summary"]["images"] == 2 and pj["manifest_sha256"] == sha256_file(man)
    r1 = subprocess.run([sys.executable, str(BENCH / "scripts/phase10b4_reparse.py"), "--pilot", str(out / "pilot.json"),
                         "--out", str(out / "pilot_parsed_a2.json")], capture_output=True, text=True, cwd=BENCH)
    assert r1.returncode != 0 and "re-parsed" in r1.stderr                         # the re-parse refuses mock runs
    pj["mock"] = False                                                              # simulate a real run for the parser chain
    (out / "pilot.json").write_text(json.dumps(pj))
    r2 = subprocess.run([sys.executable, str(BENCH / "scripts/phase10b4_reparse.py"), "--pilot", str(out / "pilot.json"),
                         "--out", str(out / "pilot_parsed_a2.json")], capture_output=True, text=True, cwd=BENCH)
    assert r2.returncode == 0, r2.stderr
    rows = json.loads((out / "pilot_parsed_a2.json").read_text())["rows"]
    assert TA.qwen_box(rows[0]["parsed_p2"]["regions"]["instrument"], 1000, 1000) == ([100, 200, 800, 900], None)
    assert TA.qwen_box(rows[1]["parsed_p2"]["regions"].get("missing_region"), 1000, 1000)[1] == "no_instrument_region"


def test_query_manifest_if_present():
    import json
    p = BENCH / "retrieval/phase10b6_dev_v2/grounding/query_manifest.json"
    if not p.exists():
        pytest.skip("local query manifest not built")
    im = json.loads(p.read_text())["images"]
    assert len(im) == 94 and [x["id"] for x in im] == [f"T{j:02d}" for j in range(94)] and all(x["size"] == [1000, 1000] for x in im)
    assert not any(k in json.dumps(im) for k in ("type_id", "label"))


def test_step3_reference_manifest_sent_ids_and_check(tmp_path):
    from surgir_bench.common import sha256_file
    from surgir_bench.kdver import grounding as GR
    RM = load("phase10b6_reference_manifest")
    (tmp_path / "images").mkdir()
    reps = []
    for i, size in enumerate([(1000, 1000), (223, 328)]):
        f = tmp_path / "images" / f"r{i}.png"
        Image.new("RGB", size, (100 + i, 100, 100)).save(f)
        reps.append({"file": f"images/r{i}.png", "type_id": "x"})
    rows = RM.entries(reps, tmp_path)
    assert [r["id"] for r in rows] == ["F000", "F001"] and rows[1]["size"] == [223, 328] and rows[0]["root"] == "fineg"
    assert RM.sent_id(rows[0]) == rows[0]["sha256"]                                 # 1000 x 1000: the file itself is sent
    assert RM.sent_id(rows[1]) == GR.sha(f"{rows[1]['sha256']}|{GR.NORM_ID}")       # letterboxed id, as the runner
    sha = lambda r: sha256_file(tmp_path / r["file"])  # noqa: E731
    TA.check_reference_manifest(rows, reps, sha)
    with pytest.raises(SystemExit):
        TA.check_reference_manifest(rows[::-1], reps, sha)
    with pytest.raises(SystemExit):
        TA.check_reference_manifest(rows[:1], reps, sha)
    assert "references" in (BENCH / "scripts" / "run_phase10b6_trackA.py").read_text().split("choices=")[1].split("]")[0]


def test_trackA_inference_side_never_reads_gt():
    src = (BENCH / "scripts" / "run_phase10b6_trackA.py").read_text()
    for s in ("ground_truth.jsonl", "gt_labels", "eval_type", "test_v2"):
        assert s not in src
