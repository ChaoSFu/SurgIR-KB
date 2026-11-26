"""Shared fixtures: a synthetic miniature UFG-SIC tree (no real images needed) + its answer mapping."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))

TRAYS = ("major_tray_images_fgvc12", "minor_tray_images_fgvc12")

# folder -> (class_id, answer, variant_status, review_status)
CLASSES = {
    "major_tray_images_fgvc12/SCISSORS METZ CURVED 7": ("ufg_074", {"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved, 7 inch"}, "specified", "draft_normalized"),
    "minor_tray_images_fgvc12/SCISSORS METZ CURVED 7": ("ufg_074", {"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved, 7 inch"}, "specified", "draft_normalized"),
    "major_tray_images_fgvc12/CLAMP KELLY 6": ("ufg_053", {"L1": "Clamps", "L2": "Kelly Clamp", "L3": "6 inch"}, "specified", "draft_normalized"),
    "minor_tray_images_fgvc12/RETRACTOR ARMY NAVY": ("ufg_084", {"L1": "Retractors", "L2": "Army-Navy Retractor", "L3": None}, "not_specified", "draft_normalized"),
    "minor_tray_images_fgvc12/SCISSORS METZ CURVED 9 14": ("ufg_075", {"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved, 9.25 inch"}, "needs_review", "needs_review"),
}
NO_GT_FOLDER = "minor_tray_images_fgvc12/UNMAPPED THING"


def _png(path: Path, seed: int, size: int = 32) -> None:
    from PIL import Image
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


@pytest.fixture
def tiny(tmp_path: Path) -> SimpleNamespace:
    root = tmp_path / "UFG"
    seed = 0
    for folder in list(CLASSES) + [NO_GT_FOLDER]:
        for pid in ("00", "01", "09"):
            for view in ("topCam", "sideView"):
                seed += 1
                _png(root / folder / view / f"{pid}_{view}.png", seed)
    # identical images in both trays for the Metz class (as in the real data)
    for pid in ("00", "01", "09"):
        for view in ("topCam", "sideView"):
            src = root / "major_tray_images_fgvc12/SCISSORS METZ CURVED 7" / view / f"{pid}_{view}.png"
            (root / "minor_tray_images_fgvc12/SCISSORS METZ CURVED 7" / view / f"{pid}_{view}.png").write_bytes(src.read_bytes())
    k = root / "major_tray_images_fgvc12/CLAMP KELLY 6"
    (k / "sideView/01_sideView.png").unlink()                                   # missing view
    _png(k / "topCam/09_topCam.jpg", 999)                                        # duplicate prefix 09 (png + jpg)
    (k / "topCam/notes.txt").write_text("x")                                     # unexpected file
    r = root / "minor_tray_images_fgvc12/RETRACTOR ARMY NAVY"
    (r / "topCam/01_topCam.png").write_bytes(b"\x89PNG\r\n\x1a\n corrupt")      # corrupt image
    ann = tmp_path / "ann"
    ann.mkdir()
    mapping = [{"folder": f, "view_folders": ["topCam", "sideView"], "class_id": c, "original_label": f.split("/")[1], "answer": a,
                "variant_status": v, "review_status": s, "notes": ""} for f, (c, a, v, s) in CLASSES.items()]
    classes = {}
    for m in mapping:
        classes.setdefault(m["class_id"], {"class_id": m["class_id"], "original_label": m["original_label"], "answer": m["answer"],
                                           "variant_status": m["variant_status"], "review_status": m["review_status"], "notes": "", "folders": []})
        classes[m["class_id"]]["folders"].append(m["folder"])
    (ann / "answers.json").write_text(json.dumps({"dataset": "UFG-SIC", "version": "test", "label_policy": "test",
                                                  "classes": list(classes.values()), "folder_mapping": mapping}))
    with open(ann / "answers.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "class_id", "original_label", "L1", "L2", "L3", "variant_status", "review_status", "notes"])
        for m in mapping:
            a = m["answer"]
            w.writerow([m["folder"], m["class_id"], m["original_label"], a["L1"], a["L2"], a["L3"] or "", m["variant_status"], m["review_status"], ""])
    return SimpleNamespace(root=root, ann_json=ann / "answers.json", ann_csv=ann / "answers.csv", tmp=tmp_path, trays=list(TRAYS))


@pytest.fixture
def built(tiny) -> SimpleNamespace:
    from surgir_bench.dataset.benchmark import derive, write_benchmark
    d = derive(tiny.root, tiny.ann_json, tiny.ann_csv, tiny.trays, workers=2)
    out = tiny.tmp / "benchmark"
    write_benchmark(d, out, "test", tiny.root)
    tiny.derived, tiny.benchmark = d, out
    return tiny


def make_args(**kw) -> SimpleNamespace:
    base = dict(sample_id=None, tray=None, class_name=None, limit=None, seed=None, sample_list=None, smoke=False,
                resume=False, run_id=None, new_run=False, yes=False, no_eval=False)
    base.update(kw)
    return SimpleNamespace(**base)


def mock_cfg(built, out: Path, responses=None, fail_first: int = 0, **model) -> dict:
    from surgir_bench.runner import DEFAULTS, deep_merge
    cfg = deep_merge(DEFAULTS, {
        "dataset": {"root": str(built.root), "benchmark_root": str(built.benchmark)},
        "model": {"backend": "mock", "name": "mock-test", "mode": "constant", "fail_first_calls": fail_first,
                  "responses": responses or ['{"L1": "Scissors", "L2": "Metzenbaum Scissors", "L3": "Curved, 7 inch"}'], **model},
        "generation": {"batch_size": 1, "seed": 42},
        "output": {"root": str(out)},
        "evaluation": {"aliases": str(BENCH / "configs/answer_aliases.json")}})
    cfg["experiment"]["prompt"] = str(BENCH / "prompts/zero_shot_v1.txt")
    cfg["_config_file"] = "test"
    return cfg
