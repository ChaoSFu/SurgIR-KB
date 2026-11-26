"""Pairing, audit, ground-truth join and frozen-benchmark verification."""
from __future__ import annotations

import json

from surgir_bench.common import read_jsonl
from surgir_bench.dataset.benchmark import derive, verify_benchmark
from surgir_bench.dataset.pairing import pair_folder, sample_id_for, scan_tray

KELLY = ("major_tray_images_fgvc12", "CLAMP KELLY 6")


def test_normal_pairing_is_exact_prefix_match(tiny):
    scans = {fs.folder: fs for fs in scan_tray(tiny.root, "minor_tray_images_fgvc12")}
    pairs, issues = pair_folder(scans["SCISSORS METZ CURVED 7"])
    assert [p.pair_id for p in pairs] == ["00", "01", "09"] and not issues
    p = pairs[2]
    assert p.images == [{"view": "topCam", "path": "minor_tray_images_fgvc12/SCISSORS METZ CURVED 7/topCam/09_topCam.png"},
                        {"view": "sideView", "path": "minor_tray_images_fgvc12/SCISSORS METZ CURVED 7/sideView/09_sideView.png"}]


def test_missing_view_duplicate_prefix_and_unexpected_files(tiny):
    fs = {f.folder: f for f in scan_tray(tiny.root, KELLY[0])}[KELLY[1]]
    pairs, issues = pair_folder(fs)
    assert [p.pair_id for p in pairs] == ["00"]
    kinds = {(i["pair_id"], i["issue"]) for i in issues}
    assert ("01", "missing_view") in kinds and ("09", "duplicate_prefix") in kinds
    assert any("notes.txt" in u["path"] for u in fs.unexpected)


def test_same_pair_number_in_different_classes_gets_distinct_stable_ids(tiny):
    a = sample_id_for("minor_tray_images_fgvc12", "SCISSORS METZ CURVED 7", "09")
    b = sample_id_for("minor_tray_images_fgvc12", "RETRACTOR ARMY NAVY", "09")
    c = sample_id_for("major_tray_images_fgvc12", "SCISSORS METZ CURVED 7", "09")
    assert len({a, b, c}) == 3 and a == sample_id_for("minor_tray_images_fgvc12", "SCISSORS METZ CURVED 7", "09")
    d = derive(tiny.root, tiny.ann_json, tiny.ann_csv, tiny.trays, workers=2)
    ids = [r["sample_id"] for r in d["records"]]
    assert len(ids) == len(set(ids))


def test_corrupt_missing_gt_and_duplicates(tiny):
    d = derive(tiny.root, tiny.ann_json, tiny.ann_csv, tiny.trays, workers=2)
    reasons = {(e["folder"], e.get("pair_id"), e["reason"]) for e in d["excluded"]}
    assert ("RETRACTOR ARMY NAVY", "01", "corrupt_image") in reasons
    assert {e["reason"] for e in d["excluded"] if e["folder"] == "UNMAPPED THING"} == {"missing_ground_truth"}
    assert d["folders_without_mapping"] == ["minor_tray_images_fgvc12/UNMAPPED THING"]
    # Metz images are byte-identical in major and minor -> reported, kept, grouped
    metz = [r for r in d["records"] if r["folder"] == "SCISSORS METZ CURVED 7"]
    assert len(metz) == 6 and all(r["duplicate_group"] for r in metz)
    assert len({r["duplicate_group"] for r in metz}) == 3
    assert d["duplicates"]["exact_duplicate_groups_cross_folder"]


def test_build_split_and_isolation(built):
    q = read_jsonl(built.benchmark / "questions.jsonl")
    gt = read_jsonl(built.benchmark / "ground_truth.jsonl")
    assert [x["sample_id"] for x in q] == [x["sample_id"] for x in gt]
    for x in q:
        assert set(x) == {"sample_id", "images", "question"}
        assert [im["view"] for im in x["images"]] == ["topCam", "sideView"]
        assert "answer" not in json.dumps(x).lower()
    assert all({"L1", "L2", "L3", "variant_status", "review_status", "original_label", "tray"} <= set(g) for g in gt)
    nr = next(g for g in gt if g["original_label"] == "SCISSORS METZ CURVED 9 14")
    assert nr["L3"] == "Curved, 9.25 inch" and nr["review_status"] == "needs_review" and not nr["l3_evaluable"]
    army = next(g for g in gt if g["original_label"] == "RETRACTOR ARMY NAVY")
    assert army["L3"] is None and not army["l3_evaluable"]


def test_rebuild_is_byte_identical_and_verify_detects_changes(built):
    d2 = derive(built.root, built.ann_json, built.ann_csv, built.trays, workers=2)
    rep = verify_benchmark(d2, built.benchmark)
    assert rep["ok"], rep
    img = built.root / "minor_tray_images_fgvc12/SCISSORS METZ CURVED 7/topCam/00_topCam.png"
    img.write_bytes(img.read_bytes() + b"tamper")
    d3 = derive(built.root, built.ann_json, built.ann_csv, built.trays, workers=2)
    rep = verify_benchmark(d3, built.benchmark)
    assert not rep["ok"] and not rep["images_digest_matches"]
    assert rep["diffs"]["changed"]
