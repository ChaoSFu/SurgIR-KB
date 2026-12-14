"""Phase 10B.9 audit helpers (synthetic inputs only; no dataset, KB or model access)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import phase10b9_common as K  # noqa: E402
import phase10b9_matching as M  # noqa: E402
import phase10b9_reference_index as RI  # noqa: E402
import phase10b9_visual_audit_html as VA  # noqa: E402


def test_dhash_rotation_invariance_and_distance():
    from PIL import Image
    rng = np.random.default_rng(0)
    a = Image.fromarray((rng.random((60, 90, 3)) * 255).astype(np.uint8))
    b = a.transpose(Image.Transpose.ROTATE_90)
    ha, hb = K.dhash_rotations(a), K.dhash_rotations(b)
    assert K.min_rot_hamming(ha, hb) == 0                    # b is a rotation of a
    c = Image.fromarray((rng.random((60, 90, 3)) * 255).astype(np.uint8))
    assert K.min_rot_hamming(ha, K.dhash_rotations(c)) > 6
    assert K.hamming(0b1011, 0b0001) == 2


def test_pixel_corr_and_aspect_change_r1():
    from PIL import Image
    rng = np.random.default_rng(2)
    a = Image.fromarray((rng.random((40, 120, 3)) * 255).astype(np.uint8))
    assert K.pixel_corr(a.transpose(Image.Transpose.ROTATE_90), a) == pytest.approx(1.0, abs=1e-6)   # rotated copy
    b = Image.fromarray((rng.random((40, 120, 3)) * 255).astype(np.uint8))
    assert K.pixel_corr(a, b) < 0.5
    assert K.aspect_change((120, 40), (40, 120)) == pytest.approx(1.0)
    assert K.aspect_change((100, 100), (200, 100)) == pytest.approx(2.0)


def test_stretch_and_box_mapping():
    s = K.stretch(800, 100)
    assert s["anisotropy"] == pytest.approx(8.0)
    assert K.stretch(1000, 1000)["anisotropy"] == pytest.approx(1.0)
    region = [100, 200, 500, 300]                            # 400 x 100 crop
    b = [100, 200, 200, 300]                                 # its left quarter, 100 x 100
    plain = K.map_box(b, region, (384, 384))
    assert plain == pytest.approx([0, 0, 96, 384])           # stretched 4x vertically relative to horizontally
    keep = K.map_box(b, region, (384, 384), keep_aspect=True)
    assert keep == pytest.approx([0, 144, 96, 240])          # square stays square, centred with padding
    assert K.map_box([0, 0, 10, 10], region, (384, 384)) is None


def test_tokens_counts():
    t = K.tokens([0, 0, 32, 16])
    assert t["touched"] == 2 and t["full"] == 2
    t = K.tokens([8, 8, 24, 24])
    assert t["touched"] == 4 and t["full"] == 0
    assert K.tokens([0, 0, 384, 384])["touched"] == 576
    assert K.tokens(None)["touched"] == 0


def test_type_winners_match_rot_type_max():
    rng = np.random.default_rng(1)
    n_ang, ref_types, types = 4, ["t:a", "t:a", "t:b", "t:c", "t:c", "t:c"], ["t:a", "t:b", "t:c"]
    Q = rng.normal(size=(5, 8))
    R = rng.normal(size=(len(ref_types) * n_ang, 8))
    Sref, ang = M.ref_scores(Q, R, n_ang)
    sc, win = M.type_winners(Sref, ref_types, types)
    run6 = __import__("run_phase10b6_trackA")
    assert np.allclose(sc, run6.rot_type_max(Q @ R.T, n_ang, ref_types, types))
    for u in range(5):
        for j, t in enumerate(types):
            assert ref_types[win[u, j]] == t and Sref[u, win[u, j]] == pytest.approx(sc[u, j])
    w = int(win[0, 2])
    assert M.second_best(Sref, ref_types, "t:c", 0, w) <= sc[0, 2]
    assert M.second_best(Sref, ref_types, "t:b", 0, int(win[0, 1])) == float("-inf")


RULES = {"include_whole": {"category_validity": ["correct"], "retrieval_usage": ["whole_image"]},
         "include_detail": {"category_validity": ["correct"], "retrieval_usage": ["detail_only"]},
         "hold": {"category_validity": ["suspicious", "uncertain"], "retrieval_usage": ["review_required"]},
         "exclude": {"category_validity": ["incorrect"], "retrieval_usage": ["exclude"]}}


def _ann(cv, use, done=True):
    return {"category_validity": cv, "image_scope": "whole_instrument", "instrument_count": "single", "articulation_state": "closed",
            "viewpoint": "frontal", "image_type": "photo", "key_structure_visibility": "clear", "retrieval_usage": use, "done": done}


def test_reference_index_rules_and_coverage():
    assert RI.decide(_ann("correct", "whole_image"), RULES) == "whole"
    assert RI.decide(_ann("correct", "detail_only"), RULES) == "detail"
    assert RI.decide(_ann("suspicious", "whole_image"), RULES) == "hold"
    assert RI.decide(_ann("correct", "review_required"), RULES) == "hold"
    assert RI.decide(_ann("incorrect", "whole_image"), RULES) == "exclude"
    assert RI.decide(_ann("uncertain", "exclude"), RULES) == "exclude"
    refs = [{"rid": "F000", "type_id": "type:x", "image_id": "i0"}, {"rid": "F001", "type_id": "type:x", "image_id": "i1"},
            {"rid": "F002", "type_id": "type:y", "image_id": "i2"}]
    ann = {"F000": _ann("correct", "whole_image"), "F001": _ann("incorrect", "exclude"), "F002": _ann("correct", "detail_only")}
    res = RI.build(refs, ann, RULES, {"type:y": "merged:y"})
    assert res["per_type"]["type:x"] == {"before": 2, "whole": 1, "detail": 0, "hold": 0, "exclude": 1}
    assert res["types_without_whole_refs"] == ["type:y"] and res["eval_types_without_whole_refs"] == ["merged:y"]
    with pytest.raises(SystemExit):                          # incomplete review -> no index
        RI.build(refs, {**ann, "F002": _ann("correct", "detail_only", done=False)}, RULES, {})
    with pytest.raises(SystemExit):                          # annotation of another reference
        RI.build(refs, {**ann, "F002": {**_ann("correct", "whole_image"), "type_id": "type:z"}}, RULES, {})


def test_visual_audit_selection_and_controls():
    per = {f"s{i}": {"gt": "g", "image": i, "pred": {"C07": "c" if i % 2 else "g", "C05": "g", "C10": "g"}} for i in range(10)}
    per.update({f"k{i}": {"gt": "c", "image": 100 + i, "pred": {"C07": "c", "C05": "c", "C10": "c"}} for i in range(5)})
    per["s3b"] = {"gt": "g", "image": 3, "pred": {"C07": "c", "C05": "c", "C10": "c"}}         # second record of image 3
    ids = [f"s{i}" for i in range(10)] + ["s3b"] + [f"k{i}" for i in range(5)]
    sel = VA.select(per, ids, {"gt": "g", "confuser": "c"}, 4, 0, "dev")
    gt_side = [s for s, k in sel if k == "gt"]
    assert gt_side == ["s1", "s3", "s5", "s7"]               # first four unique images with a confuser prediction, record order
    ctrl = [s for s, k in sel if k == "control"]
    assert len(ctrl) == 4 and all(per[s]["gt"] == "c" for s in ctrl)
    assert sel == VA.select(per, ids, {"gt": "g", "confuser": "c"}, 4, 0, "dev")      # deterministic


def test_review_page_hides_heuristics():
    import phase10b9_reference_html as RH
    assert "kb_image_role" not in RH.TEMPLATE and "flags" not in RH.TEMPLATE
    rows = [{"type_id": "type:b", "family": "F", "index": 1}, {"type_id": "type:a", "family": "Z", "index": 0},
            {"type_id": "type:p", "family": "Z", "index": 2}]
    assert [r["type_id"] for r in RH.order(rows, ["type:p"])] == ["type:p", "type:b", "type:a"]
