"""Phase 10B.4 (offline): JSON extraction, coordinate conventions and conversion back to original pixels, box validity,
region parsing, IoU, cache keys, prompts without class names, mock smoke run, annotation validation and pilot metrics,
GT isolation of the grounding / review side."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from surgir_bench.kdver import grounding as GR

BENCH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_extract_json_variants():
    assert GR.extract_json('```json\n{"a": {"b": [1, 2]}}\n```') == {"a": {"b": [1, 2]}}
    assert GR.extract_json('Sure. {"x": "a } b", "y": 1} trailing') == {"x": "a } b", "y": 1}
    assert GR.extract_json("no json here") is None and GR.extract_json(None) is None
    assert GR.extract_json('{"broken": [1, 2} {"ok": 1}') == {"ok": 1}


def test_coordinates_back_to_original_pixels():
    box, why = GR.to_original([100, 200, 500, 700], 2000, 1000, "relative_1000")
    assert why is None and box == [200.0, 200.0, 1000.0, 700.0]
    box, why = GR.to_original([10, 20, 30, 40], 2000, 1000, "absolute_resized", (100, 50))
    assert box == [200.0, 400.0, 600.0, 800.0]
    assert GR.to_original([-20, 0, 1020, 1000], 100, 100)[0] == [0.0, 0.0, 100.0, 100.0]        # <= 5 % outside: clipped
    assert GR.to_original([0, 0, 1100, 500], 100, 100)[1] == "out_of_range"
    assert GR.to_original([500, 0, 400, 100], 100, 100)[1] == "degenerate_or_inverted"
    assert GR.to_original([1, 2, 3], 100, 100)[1] == "not_four_numbers"
    assert GR.to_original(["a", 0, 1, 1], 100, 100)[1] == "not_numeric"
    assert GR.to_original([0, 0, 1, 1], 100, 100)[1] == "too_small"


def test_parse_grounding_regions_and_failures():
    text = json.dumps({"instrument": {"bbox_2d": [0, 0, 1000, 500], "visibility": "visible"}, "fixture": None,
                       "working_end": {"bbox_2d": [900, 10, 1200, 90], "visibility": "partially_visible", "reason": ""},
                       "handle": [0, 0, 100, 100], "joint": {"visibility": "not_applicable", "reason": "no hinge"}})
    p = GR.parse_grounding(text, 400, 200)
    r = p["regions"]
    assert p["status"] == "OK" and r["instrument"]["bbox"] == [0.0, 0.0, 400.0, 100.0]
    assert r["fixture"]["status"] == "MISSING" and r["joint"]["status"] == "MISSING" and r["joint"]["reason"] == "no hinge"
    assert r["working_end"]["status"] == "COORDINATE_FAILURE" and p["coordinate_failures"] == 1
    assert r["handle"]["bbox"] == [0.0, 0.0, 40.0, 20.0]
    assert GR.parse_grounding("I cannot see it", 10, 10)["status"] == "PARSE_FAILURE"


def test_iou_and_cache_keys():
    assert GR.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0 and GR.iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert abs(GR.iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9 and GR.iou(None, [0, 0, 1, 1]) == 0.0
    assert GR.inter_over([0, 0, 10, 10], [5, 0, 15, 10]) == 0.5
    k = GR.cache_key("img", "p", {"m": 1}, {"g": 1})
    assert k == GR.cache_key("img", "p", {"m": 1}, {"g": 1})
    assert len({k, GR.cache_key("img2", "p", {"m": 1}, {"g": 1}), GR.cache_key("img", "p2", {"m": 1}, {"g": 1}),
                GR.cache_key("img", "p", {"m": 2}, {"g": 1}), GR.cache_key("img", "p", {"m": 1}, {"g": 2})}) == 5


def test_prompts_are_generic():
    words = GR.GENERIC_PROMPT.lower() + GR.SMOKE_PROMPT.lower()
    cards = BENCH.parents[0] / "data/knowledge_cards/instrument_type_cards.jsonl"
    if cards.exists():
        for line in cards.read_text().splitlines():
            c = json.loads(line)
            for n in [c["canonical_name"], *c.get("aliases", []), c.get("family_name") or ""]:
                assert not n or n.lower() not in words, n
    for w in ("kelly", "crile", "metzenbaum", "mayo", "forceps", "scissors", "hemostat", "retractor"):
        assert w not in words


def test_smoke_images_deterministic():
    a, b = GR.smoke_images(), GR.smoke_images()
    assert len(a) == 8 and all(x[1] == y[1] and x[0].tobytes() == y[0].tobytes() for x, y in zip(a, b))
    assert len({im.size for im, _ in a}) >= 6                    # several aspect ratios


def test_mock_smoke_run_writes_both_conventions(tmp_path):
    resp = tmp_path / "resp.txt"
    resp.write_text('{"bbox_2d": [120, 300, 480, 420]}')
    out = tmp_path / "g"
    r = subprocess.run([sys.executable, str(BENCH / "scripts/run_phase10b4_grounding.py"), "smoke", "--mock", str(resp), "--out", str(out)],
                       capture_output=True, text=True, cwd=BENCH)
    j = json.loads((out / "smoke.json").read_text())
    assert j["mock"] is True and len(j["rows"]) == 8
    assert j["rows"][0]["relative_1000"]["iou"] > 0.95                  # first synthetic image: exact box under the primary convention
    assert set(j["summary"]) == {"relative_1000", "absolute_resized"} and r.returncode in (0, 1)


def test_annotation_validation_and_metrics():
    ev = load("eval_phase10b4_grounding")
    man = {"sha256": "a" * 64, "images": [{"id": "Q01", "size": [100, 100]}, {"id": "R01", "size": [50, 20]}]}
    good = {"schema": "phase10b4-annotation/v1", "annotator": "x", "pilot_manifest_sha256": "a" * 64,
            "images": {"Q01": {"boxes": {"instrument": [0, 0, 100, 50], "working_end": [0, 0, 20, 50], "handle": [80, 0, 100, 50],
                                         "joint": None, "fixture": [0, 60, 100, 100]},
                               "method_errors": {"G00": ["on_fixture_or_tray"]}, "done": True}}}
    assert ev.validate(good, man) == []
    bad = json.loads(json.dumps(good))
    bad["images"]["Q01"]["boxes"]["handle"] = [90, 0, 80, 50]
    bad["images"]["X99"] = {"boxes": {}}
    bad["pilot_manifest_sha256"] = "b" * 64
    assert len(ev.validate(bad, man)) == 3
    hist = {"Q01": {"G00": {"instrument": [0, 50, 100, 100], "working_end": [80, 0, 100, 50], "handle": None, "joint": None},
                    "G01": {"instrument": [0, 0, 100, 50], "working_end": [0, 0, 20, 50], "handle": [80, 0, 100, 50], "joint": None}}}
    A = good["images"]
    m0 = ev.metrics(["Q01"], A, hist, {}, "G00")
    m1 = ev.metrics(["Q01"], A, hist, {}, "G01")
    assert m0["working_end_handle_confusion"] == 1.0 and m0["fixture_mislocalization"] == 1.0          # swapped ends; flagged fixture
    assert m1["working_end_success_iou50"] == 1.0 and m1["working_end_handle_confusion"] == 0.0 and m1["fixture_mislocalization"] == 0.0
    g = {"Q01": {"parsed": {"regions": {"instrument": {"bbox": [0, 0, 100, 50]}}}}}
    m2 = ev.metrics(["Q01"], A, hist, g, "G02")
    assert m2["instrument_success_iou50"] == 1.0 and "working_end_iou_mean" not in m2


def test_grounding_and_review_side_never_read_gt():
    for f in ("run_phase10b4_grounding.py", "phase10b4_review.py", "phase10b4_pilot_prepare.py"):
        src = (BENCH / "scripts" / f).read_text().replace('"ground_truth_read": False', "")
        assert "ground_truth" not in src and "gtl" not in src and "test_v2" not in src and "eval_type" not in src, f
    tpl = load("phase10b4_review").TEMPLATE
    assert "type_id" not in tpl and "rel_path" not in tpl and "canonical" not in tpl


@pytest.mark.parametrize("conv", ["relative_1000", "absolute_resized"])
def test_parse_smoke(conv):
    box, st = GR.parse_smoke('{"bbox_2d": [10, 10, 60, 60]}', 100, 100, conv, (100, 100))
    assert st == "OK" and box is not None


@pytest.mark.parametrize("size", [(1000, 1000), (714, 200), (300, 900), (1600, 600), (23, 437), (1000, 470)])
def test_amendment1_normalisation_round_trip(size):
    from PIL import Image
    W, H = size
    img = Image.new("RGB", size, (10, 200, 30))
    sent, tf = GR.normalize_1000(img)
    assert sent.size == (1000, 1000) and tf["identity"] == (size == (1000, 1000))
    if tf["identity"]:
        assert sent is img
    else:
        assert sent.getpixel((500, 500))[1] > 150                                   # content centred
        if tf["pad_x"] > 3:
            assert sent.getpixel((0, 500)) == GR.PAD_FILL
        if tf["pad_y"] > 3:
            assert sent.getpixel((500, 0)) == GR.PAD_FILL
    true = [0.1 * W, 0.2 * H, 0.7 * W, 0.9 * H]
    k = 1000.0 / tf["S"]
    on_frame = [(true[0] + tf["pad_x"]) * k, (true[1] + tf["pad_y"]) * k, (true[2] + tf["pad_x"]) * k, (true[3] + tf["pad_y"]) * k]
    box, why = GR.to_original_tf(on_frame, tf)
    assert why is None and max(abs(a - b) for a, b in zip(box, true)) < 0.02 * max(W, H) + 0.01
    p = GR.parse_grounding(json.dumps({"instrument": {"bbox_2d": on_frame}}), W, H, tf=tf)
    assert p["regions"]["instrument"]["bbox"] == box


def test_amendment1_box_inside_padding_is_coordinate_failure():
    from PIL import Image
    _, tf = GR.normalize_1000(Image.new("RGB", (1000, 400)))                       # 300 px of padding above and below
    assert GR.to_original_tf([0, 0, 1000, 250], tf) == (None, "outside_image")
    assert GR.to_original_tf([0, 0, 1000, 1200], tf)[1] == "out_of_range"           # frame rules still apply first
    p = GR.parse_grounding(json.dumps({"fixture": {"bbox_2d": [0, 800, 1000, 1000]}}), 1000, 400, tf=tf)
    assert p["regions"]["fixture"]["status"] == "COORDINATE_FAILURE" and p["coordinate_failures"] == 1


def test_amendment1_pilot_runs_only_after_a_passing_smoke(tmp_path):
    from PIL import Image
    from surgir_bench.common import sha256_file
    ds = tmp_path / "ds"
    ds.mkdir()
    ents = []
    for i, size in enumerate([(1000, 1000), (400, 200)]):
        f = ds / f"im{i}.png"
        Image.new("RGB", size, (200, 200, 200)).save(f)
        ents.append({"id": f"Q0{i + 1}", "kind": "query", "root": "dataset", "rel_path": f.name, "sha256": sha256_file(f), "size": list(size)})
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"images": ents}))
    resp = tmp_path / "resp.txt"
    resp.write_text(json.dumps({"bbox_2d": [120, 300, 480, 420], "instrument": {"bbox_2d": [100, 100, 900, 900], "visibility": "visible"}}))
    out = tmp_path / "g"
    run = lambda *x: subprocess.run([sys.executable, str(BENCH / "scripts/run_phase10b4_grounding.py"), *x, "--mock", str(resp),  # noqa: E731
                                     "--out", str(out)], capture_output=True, text=True, cwd=BENCH)
    pil = ["pilot", "--manifest", str(man), "--dataset-root", str(ds)]
    r = run(*pil)
    assert r.returncode != 0 and "smoke.json" in r.stderr and not (out / "pilot.json").exists()
    run("smoke")
    sm = json.loads((out / "smoke.json").read_text())
    assert sm["amendment"] == "A1" and sm["normalization"] == GR.NORM_ID and (out / "cache").is_dir()
    assert sm["rows"][0]["normalization"]["identity"] and not sm["rows"][2]["normalization"]["identity"]
    assert sm["summary"]["relative_1000"]["pass"] is False                         # one fixed answer cannot fit 8 rectangles
    r = run(*pil)
    assert r.returncode != 0 and "did not pass" in r.stderr and not (out / "pilot.json").exists()
    sm["summary"]["relative_1000"]["pass"] = True                                   # simulate a passing gate
    (out / "smoke.json").write_text(json.dumps(sm))
    r = run(*pil)
    assert r.returncode == 0, r.stderr
    pj = json.loads((out / "pilot.json").read_text())
    assert pj["amendment"] == "A1" and pj["smoke_gate"]["pass"] and pj["convention"] == "relative_1000"
    a, b = pj["rows"]
    assert a["normalization"]["identity"] and a["parsed"]["regions"]["instrument"]["bbox"] == [100.0, 100.0, 900.0, 900.0]
    assert not b["normalization"]["identity"] and b["sent_size"] == [1000, 1000]
    assert b["parsed"]["regions"]["instrument"]["bbox"] == [40.0, 0.0, 360.0, 200.0]   # frame [100, 100, 900, 900] -> 400 x 200 image
    r = run(*pil)
    assert json.loads((out / "pilot.json").read_text())["summary"]["cache_hit_rate"] == 1.0


def test_response_shape_and_review_status_hide_model_text():
    assert GR.response_shape('```json\n[\n {"bbox_2d": [1, 2, 3, 4], "label": "instrument"}\n]\n```') == "labelled_box_list"
    assert GR.response_shape('```json\n{"instrument": {}}\n```') == "object" and GR.response_shape("") == "none"
    assert GR.response_shape('```json\n[{"bbox_2d": [1, 2, 3, 4]}]\n`') == "labelled_box_list"          # unterminated fence
    wrapped = '```json\n[\n {"instrument": {"bbox_2d": [0, 0, 500, 500]}, "fixture": null}\n]\n```'
    assert GR.response_shape(wrapped) == "list_wrapped_object" and GR.parse_grounding(wrapped, 100, 100)["regions"]["instrument"]["status"] == "OK"
    assert GR.response_shape("[1, 2]") == "list_other"
    raw = json.dumps({"instrument": {"bbox_2d": [0, 0, 500, 500], "visibility": "visible", "reason": "looks like tweezers"},
                      "fixture": {"bbox_2d": [None, None, None, None], "visibility": "not_visible", "reason": "no clip seen"},
                      "joint": {"visibility": "not_applicable", "reason": "a hinge-free blade"}})
    st = load("phase10b4_review").qwen_status({"raw": raw, "parsed": GR.parse_grounding(raw, 100, 100)})
    assert "tweezers" not in st and "clip seen" not in st and "blade" not in st
    assert "fixture: COORDINATE_FAILURE/not_visible (not_numeric)" in st and "instrument: OK/visible" in st
    lst = '[{"bbox_2d": [0, 0, 500, 500], "label": "instrument"}]'
    assert "list of labelled boxes" in load("phase10b4_review").qwen_status({"raw": lst, "parsed": GR.parse_grounding(lst, 100, 100)})
