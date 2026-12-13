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
    good = {"schema": "phase10b4-annotation/v2", "annotator": "x", "pilot_manifest_sha256": "a" * 64,
            "images": {"Q01": {"boxes": {"instrument": [0, 0, 100, 50], "working_end": [0, 0, 20, 50], "handle": [80, 0, 100, 50],
                                         "joint": None, "fixture": [0, 60, 100, 100]},
                               "method_errors": {"G00": ["on_fixture_or_tray"]}, "done": True, "predictions_revealed": True,
                               "gt_modified_after_reveal": False}}}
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
                      "fixture": {"bbox_2d": [None, 10, 20, 30], "visibility": "not_visible", "reason": "no clip seen"},
                      "joint": {"visibility": "not_applicable", "reason": "a hinge-free blade"}})
    rv = load("phase10b4_review")
    st = rv.qwen_status(GR.parse_grounding_a2(raw, 100, 100), GR.parse_grounding(raw, 100, 100))
    assert "tweezers" not in st and "clip seen" not in st and "blade" not in st
    assert "fixture: COORDINATE_FAILURE/not_visible (not_numeric)" in st and "instrument: OK/visible" in st
    lst = '[{"bbox_2d": [0, 0, 500, 500], "label": "instrument"}, {"bbox_2d": [0, 0, 9, 9], "label": "forceps tip"}]'
    st = rv.qwen_status(GR.parse_grounding_a2(lst, 100, 100), GR.parse_grounding(lst, 100, 100))
    assert "label failures 1" in st and "forceps" not in st and "frozen parser P0 gives no box for: instrument" in st


# ------------------------------------------------------------------------------- amendment 2: parser P2 regression tests
OBJ = {"instrument": {"bbox_2d": [100, 100, 900, 900], "visibility": "visible", "reason": "whole thing"},
       "fixture": {"bbox_2d": [None, None, None, None], "visibility": "not_visible", "reason": "none"},
       "working_end": {"bbox_2d": [800, 100, 900, 300], "visibility": "visible"},
       "handle": {"bbox_2d": [100, 700, 300, 900], "visibility": "partially_visible"},
       "joint": {"bbox_2d": [None, None, None, None], "visibility": "not_applicable"}}


def test_p2_four_nulls_become_missing_and_keep_visibility():
    raw = "```json\n" + json.dumps(OBJ) + "\n```"
    p0, p2 = GR.parse_grounding(raw, 1000, 1000), GR.parse_grounding_a2(raw, 1000, 1000)
    assert p0["coordinate_failures"] == 2 and p0["regions"]["fixture"]["status"] == "COORDINATE_FAILURE"      # P0 unchanged
    f = p2["regions"]["fixture"]
    assert f["status"] == "MISSING" and f["reason"] == "all_null_box" and f["visibility"] == "not_visible" and f["bbox"] is None
    assert p2["regions"]["joint"]["visibility"] == "not_applicable" and p2["failures"] == 0 and p2["regions_read"] == 5
    for k in ("instrument", "working_end", "handle"):                       # boxes identical to P0: no coordinate changes
        assert p2["regions"][k]["bbox"] == p0["regions"][k]["bbox"] and p2["regions"][k]["visibility"] == p0["regions"][k]["visibility"]
    assert p2["regions"]["instrument"]["reason"] == "" and p2["regions"]["instrument"]["model_reason"] == "whole thing"


def test_p2_partial_nulls_and_invalid_coordinates_still_fail():
    o = dict(OBJ, fixture={"bbox_2d": [None, 1, 2, 3]}, joint={"bbox_2d": [500, 500, 400, 600]}, handle={"bbox_2d": [0, 0, 1200, 900]})
    p2 = GR.parse_grounding_a2(json.dumps(o), 1000, 1000)
    assert [p2["regions"][k]["reason"] for k in ("fixture", "joint", "handle")] == ["not_numeric", "degenerate_or_inverted", "out_of_range"]
    assert p2["coordinate_failures"] == 3 and p2["failures"] == 3
    assert GR.parse_grounding_a2("no json at all", 10, 10)["status"] == "PARSE_FAILURE"
    assert GR.parse_grounding_a2("no json at all", 10, 10)["failures"] == 1


def test_p2_labelled_box_list_explicit_label_map():
    lst = [{"bbox_2d": [100, 100, 900, 900], "label": "instrument", "visibility": "visible", "reason": "x"},
           {"bbox_2d": [800, 100, 900, 300], "label": "Working End", "visibility": "visible"},
           {"bbox_2d": [100, 700, 300, 900], "label": " handle ", "visibility": "visible"},
           {"bbox_2d": [100, 100, 900, 900], "label": "working-end", "visibility": "visible"}]       # conflicts with "Working End"
    raw = "```json\n" + json.dumps(lst) + "\n`"                                               # unterminated fence, as in R25
    assert GR.response_shape(raw) == "labelled_box_list"
    p0, p2 = GR.parse_grounding(raw, 2000, 2000), GR.parse_grounding_a2(raw, 2000, 2000)
    assert all(v["bbox"] is None for v in p0["regions"].values())                                  # P0 reads nothing
    r = p2["regions"]
    assert r["instrument"]["bbox"] == [200.0, 200.0, 1800.0, 1800.0] and r["handle"]["status"] == "OK"
    assert r["working_end"]["status"] == "LABEL_CONFLICT" and r["working_end"]["bbox"] is None and p2["label_conflicts"] == 1
    assert r["joint"]["reason"] == "not_in_list" and r["fixture"]["status"] == "MISSING"
    assert p2["label_failures"] == 1 and p2["failures"] == 1 and p2["regions_read"] == 3


def test_p2_unknown_labels_duplicates_and_bad_boxes_in_lists():
    lst = [{"bbox_2d": [0, 0, 500, 500], "label": "instrument"}, {"bbox_2d": [0, 0, 500, 500], "label": "instrument"},   # identical
           {"bbox_2d": [0, 0, 100, 100], "label": "tip"}, {"bbox_2d": [0, 0, 100, 100]}, {"bbox_2d": [1, 2, 3, 4], "label": 7},
           {"bbox_2d": [10, 10, 5, 50], "label": "joint"}, {"bbox_2d": [None, None, None, None], "label": "fixture", "visibility": "not_visible"}]
    p2 = GR.parse_grounding_a2(json.dumps(lst), 1000, 1000)
    assert p2["regions"]["instrument"]["status"] == "OK" and p2["label_conflicts"] == 0
    assert p2["unknown_labels"] == ["tip", None, 7] and p2["label_failures"] == 3
    assert p2["regions"]["joint"]["status"] == "COORDINATE_FAILURE" and p2["coordinate_failures"] == 1
    assert p2["regions"]["fixture"]["reason"] == "all_null_box" and p2["regions"]["fixture"]["visibility"] == "not_visible"
    assert p2["failures"] == 4
    assert GR.norm_label("  Working-End ") == "working_end" and GR.norm_label("workingend") == "workingend" and GR.norm_label(3) is None
    assert set(GR.LABEL_MAP) == set(GR.REGIONS) and all(k == v for k, v in GR.LABEL_MAP.items())


def test_p2_list_wrapped_object_and_amendment1_frame():
    from PIL import Image
    _, tf = GR.normalize_1000(Image.new("RGB", (1000, 400)))
    raw = "```json\n[" + json.dumps({"instrument": {"bbox_2d": [0, 300, 1000, 700]}, "fixture": None}) + "]\n```"
    assert GR.response_shape(raw) == "list_wrapped_object"
    p0, p2 = GR.parse_grounding(raw, 1000, 400, tf=tf), GR.parse_grounding_a2(raw, 1000, 400, tf=tf)
    assert p2["regions"]["instrument"]["bbox"] == p0["regions"]["instrument"]["bbox"] == [0.0, 0.0, 1000.0, 400.0]
    assert GR.p0_regions_read(raw) == 2 and GR.p0_regions_read('[{"bbox_2d": [1, 2, 3, 4], "label": "instrument"}]') == 0


def test_eval_reports_both_parsers_and_excludes_modified_images(tmp_path):
    ev = load("eval_phase10b4_grounding")
    man = {"sha256": "a" * 64, "images": [{"id": "Q01", "size": [100, 100]}]}
    img = {"boxes": {"instrument": [0, 0, 50, 50], "working_end": None, "handle": None, "joint": None, "fixture": None},
           "not_applicable": {}, "completeness": {}, "key_structure_visible": True, "method_errors": {}, "done": True,
           "predictions_revealed": True, "gt_modified_after_reveal": False}
    ann = {"schema": "phase10b4-annotation/v2", "pilot_manifest_sha256": "a" * 64, "images": {"Q01": img}}
    assert ev.validate(ann, man) == []
    assert any("not a boolean" in b for b in ev.validate({**ann, "images": {"Q01": {**img, "predictions_revealed": None}}}, man))
    assert any("before the annotation was done" in b for b in ev.validate({**ann, "images": {"Q01": {**img, "done": False}}}, man))
    assert "schema" in ev.validate({**ann, "schema": "phase10b4-annotation/v1"}, man)[0]
    hist = {"Q01": {g: {"instrument": [0, 0, 50, 50], "working_end": None, "handle": None, "joint": None} for g in ("G00", "G01")}}
    g0 = {"Q01": {"parsed": {"regions": {}}}}
    g2 = {"Q01": {"parsed": {"regions": {"instrument": {"bbox": [0, 0, 50, 50]}}}}}
    a = {"Q01": {**img, "method_errors": {"G02": ["on_fixture_or_tray"]}}}
    m0, m2 = ev.metrics(["Q01"], a, hist, g0, "G02"), ev.metrics(["Q01"], a, hist, g2, "G02")
    assert m0["instrument_iou_mean"] == 0.0 and m0["effective_coverage"] == 0.0 and m0["fixture_mislocalization"] is None   # no box: label not counted
    assert m2["instrument_iou_mean"] == 1.0 and m2["fixture_mislocalization"] == 1.0
    src = (BENCH / "scripts/eval_phase10b4_grounding.py").read_text()
    assert 'gt_modified_after_reveal' in src and '"P0"' in src and '"P2"' in src


NODE_HARNESS = r"""
const els={}, store={}, rects=[], alerts=[]; let exported=null, confirmAns=true;
const ctx={drawImage(){},setLineDash(){},strokeRect(...a){rects.push([this._c].concat(a));},set strokeStyle(v){this._c=v;},get strokeStyle(){return this._c;},set lineWidth(v){}};
function mk(id){if(!els[id])els[id]={id,style:{},classList:{toggle(){}},checked:false,value:"",textContent:"",_h:"",className:"",
 set innerHTML(h){this._h=h;},get innerHTML(){return this._h;},appendChild(c){if(c.id)els[c.id]=c;},click(){},getBoundingClientRect(){return {left:0,top:0};},getContext(){return ctx;}};return els[id];}
let nt=0;global.document={getElementById:id=>mk(id),createElement:t=>mk("__new"+(nt++)),querySelectorAll:()=>[]};
global.localStorage={getItem:k=>store[k]||null,setItem:(k,v)=>{store[k]=v;}};
global.Image=function(){return {set src(v){this.width=100;this.height=50;this.onload&&this.onload();}};};
global.Blob=function(parts){exported=parts.join("");};global.URL={createObjectURL:()=>"blob:x"};
global.alert=m=>alerts.push(m);global.confirm=()=>confirmAns;global.location={reload(){}};
"""

NODE_ACTIONS = r"""
const out={};const cv=els["c_Q01"];
out.pred_before=preds("Q01");reveal("Q01");out.reveal_before_done=rec("Q01").predictions_revealed;
out.html_before=els["it_Q01"].innerHTML.includes("STATUS_MARKER")||els["it_Q01"].innerHTML.includes("preds");
cv.onmousedown({clientX:10,clientY:10});cv.onmouseup({clientX:60,clientY:40});out.box=rec("Q01").boxes.instrument;
setTool("Q01","fixture");cv.onmousedown({clientX:90,clientY:45});cv.onmouseup({clientX:150,clientY:80});out.clip=rec("Q01").boxes.fixture;
rects.length=0;draw(dd("Q01"));out.rects_before=rects.length;
confirmAns=false;setDone("Q01",true);out.done_refused=rec("Q01").done;confirmAns=true;setDone("Q01",true);out.done=rec("Q01").done;
reveal("Q01");out.revealed=rec("Q01").predictions_revealed;out.locked=locked("Q01");
out.html_after=els["it_Q01"].innerHTML.includes("STATUS_MARKER");
rects.length=0;draw(dd("Q01"));out.rects_after=rects.length;
setTool("Q01","instrument");cv.onmousedown({clientX:0,clientY:0});cv.onmouseup({clientX:80,clientY:40});out.box_locked=rec("Q01").boxes.instrument;
setNA("Q01","joint",true);out.na_locked=rec("Q01").not_applicable.joint;setDone("Q01",false);out.done_locked=rec("Q01").done;
setE("Q01","G03","correct",true);out.err=rec("Q01").method_errors.G03;setE("Q02","G03","correct",true);out.err_hidden=rec("Q02").method_errors.G03;
unlock("Q01");out.modified=rec("Q01").gt_modified_after_reveal;out.locked_after_unlock=locked("Q01");
exportJSON();out.exported=JSON.parse(exported);console.log(JSON.stringify(out));
"""


def test_review_page_is_blind_until_done_locks_after_reveal_and_exports_original_pixels():
    import base64
    import re
    import shutil
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    rv = load("phase10b4_review")
    pred = {"G00": {"instrument": [10, 10, 150, 90], "status": "STATUS_MARKER axis OK"}, "G01": {"status": "x"}, "G02": {"status": "x"},
            "G03": {"instrument": [5, 5, 190, 95], "working_end": [150, 5, 190, 40], "status": "STATUS_MARKER P2 OK"}}
    items = [{"id": i, "kind": "query", "size": [200, 100], "scale": 0.5, "src": "data:image/jpeg;base64,AAAA", "pred": rv.encode(pred)}
             for i in ("Q01", "Q02")]
    html = rv.render(items, "p" * 16, "m" * 64, {"available": True, "parser": "P2", "mock": True})
    assert "STATUS_MARKER" not in html and "150, 90" not in html                       # predictions are not readable in the page
    assert json.loads(base64.b64decode(items[0]["pred"]))["G00"]["status"].startswith("STATUS_MARKER")
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    r = subprocess.run([node, "-e", NODE_HARNESS + script + NODE_ACTIONS], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o["pred_before"] is None and o["reveal_before_done"] is False and o["html_before"] is False
    assert o["box"] == [20, 20, 120, 80] and o["clip"] == [180, 90, 200, 100]           # display scale 0.5 -> original pixels, clipped
    assert o["rects_before"] == 2 and o["done_refused"] is False and o["done"] is True    # only the two human boxes before reveal
    assert o["revealed"] and o["locked"] and o["html_after"] and o["rects_after"] > 2
    assert o["box_locked"] == [20, 20, 120, 80] and o["na_locked"] is False and o["done_locked"] is True
    assert o["err"] == ["correct"] and o["err_hidden"] == []
    assert o["modified"] is True and o["locked_after_unlock"] is False
    ex = o["exported"]
    assert ex["schema"] == "phase10b4-annotation/v2" and set(ex["images"]) == {"Q01", "Q02"} and ex["pilot_manifest_sha256"] == "m" * 64
    q1 = ex["images"]["Q01"]
    assert q1["predictions_revealed"] and q1["gt_modified_after_reveal"] and q1["boxes"]["instrument"] == [20, 20, 120, 80]
    ev = load("eval_phase10b4_grounding")
    assert ev.validate(ex, {"sha256": "m" * 64, "images": [{"id": i, "size": [200, 100]} for i in ("Q01", "Q02")]}) == []
    schema = json.loads((BENCH / "docs/phase10b4_annotation_schema.json").read_text())
    req = set(schema["definitions"]["image"]["required"])
    assert req <= set(q1) and set(q1) <= set(schema["definitions"]["image"]["properties"])


def test_review_canvas_enlarges_small_images_and_keeps_the_scale():
    from PIL import Image
    rv = load("phase10b4_review")
    src, s = rv.b64(Image.new("RGB", (23, 437)), 900, upscale=True)
    assert abs(s - 900 / 437) < 1e-9 and src.startswith("data:image/jpeg;base64,")
    assert rv.b64(Image.new("RGB", (1000, 1000)), 900, upscale=True)[1] == 0.9 and rv.b64(Image.new("RGB", (40, 40)), 160)[1] == 1.0


def test_sensitivity_provenance_edit_direction_and_outcomes():
    sv = load("phase10b4_eval_sensitivity")

    def img(we, handle=(80, 0, 100, 50), joint_na=False):
        return {"boxes": {"instrument": [0, 0, 100, 50], "working_end": None if we is None else list(we), "handle": list(handle),
                          "joint": None, "fixture": None}, "not_applicable": {"joint": joint_na}, "completeness": {"working_end": "complete"},
                "done": True, "predictions_revealed": False, "gt_modified_after_reveal": False}
    draft = {"Q01": img((0, 0, 20, 50)), "Q02": img((0, 0, 20, 50)), "Q03": img(None)}
    final = {"Q01": img((0, 0, 20, 50)), "Q02": img((0, 0, 40, 50)), "Q03": img((70, 0, 100, 50), joint_na=True)}
    final["Q03"]["boxes"]["handle"] = [0, 0, 30, 50]
    g03 = {"Q01": [0, 0, 20, 50], "Q02": [0, 0, 20, 50], "Q03": [0, 0, 30, 50]}
    pred = lambda i, m: {"instrument": [0, 0, 100, 50], "working_end": g03[i], "handle": None, "joint": None, "fixture": None}  # noqa: E731
    pv = sv.provenance(draft, final)
    assert pv["instrument"]["identical"] == 3 and pv["working_end"] == {"identical": 1, "moved": 1, "added": 1, "removed": 0, "both_empty": 0}
    assert pv["changed_not_applicable"] == 1 and pv["images_with_a_box_change"] == ["Q02", "Q03"]
    ed = sv.edit_direction(draft, final, pred)
    assert (ed["n_moved"], ed["n_added"], ed["moved_away_from_g03"], ed["moved_towards_g03"]) == (1, 1, 1, 0)
    rows = {r["id"]: r for r in sv.we_outcomes(final, draft, pred, sorted(final))}
    assert rows["Q01"]["outcome"] == "OK" and rows["Q01"]["provenance"] == "kept_from_draft"
    assert rows["Q02"]["outcome"] == "OK" and rows["Q02"]["provenance"] == "edited_or_added"          # IoU 0.5 exactly
    assert rows["Q03"]["outcome"] == "CONFUSED" and rows["Q03"]["joint"] == "not_applicable"
    t = sv.tally(list(rows.values()), "joint")
    assert t["present"] == {"n": 2, "OK": 2, "CONFUSED": 0, "MISS": 0} and t["not_applicable"]["CONFUSED"] == 1
    assert sv.wilson(14, 30) == [0.302, 0.639] and sv.wilson(0, 0) is None
    ag = sv.agreement(final, pred, sorted(final))
    assert ag["instrument.G03"] == {"n": 3, "median_iou": 1.0, "within_5px": 3}
