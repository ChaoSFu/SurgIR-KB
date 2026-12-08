"""Dev-only ground truth for Next Generation phase 6 (evaluation side only; inference never loads it).

`make_dev_gt` extracts the dev_v2 rows of the frozen benchmark ground truth into a separate file once (the full file is
streamed and every non-dev line is dropped unparsed beyond its sample id), with a manifest of hashes. Phase-6 evaluators
load only this file (`load_dev_gt` checks its hash and the split) and score predictions with the standard per-sample
scorer (`scoring.score_sample`, the function `evaluate_run` uses). The class table used for the predicted-class mapping
is built from the dev rows; it does not enter L1 / L2 / L3 / HEM correctness.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..common import read_json, read_jsonl, sha256_file, utc_now, write_json
from .normalization import load_aliases
from .scoring import class_signature, score_sample

DEV_GT_VERSION = "dev_gt_v1"


def make_dev_gt(benchmark_root: Path, sample_list: Path, out: Path) -> dict:
    sl = read_json(sample_list)
    name = str(sl.get("name", ""))
    if not name.startswith("dev"):
        raise SystemExit(f"{sample_list} is not a dev split: a dev-only ground truth is made from dev splits only")
    want = set(sl["sample_ids"])
    src = Path(benchmark_root) / "ground_truth.jsonl"
    bm = read_json(Path(benchmark_root) / "benchmark_manifest.json")
    if sha256_file(src) != bm["files"]["ground_truth.jsonl"]["sha256"]:
        raise SystemExit("ground_truth.jsonl does not match the benchmark manifest")
    rows = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sid = json.loads(line)["sample_id"]
            if sid in want:
                rows.append(line if line.endswith("\n") else line + "\n")
    if len(rows) != len(want):
        raise SystemExit(f"found {len(rows)} of {len(want)} dev rows")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(sorted(rows, key=lambda x: json.loads(x)["sample_id"])), encoding="utf-8")
    man = {"version": DEV_GT_VERSION, "created_at": utc_now(), "split": name, "n": len(rows), "sample_list_sha256": sha256_file(sample_list),
           "source_ground_truth_sha256": sha256_file(src), "benchmark_content_hash": bm.get("content_hash"), "sha256": sha256_file(out)}
    write_json(out.with_suffix(".manifest.json"), man)
    return man


def load_dev_gt(path: Path, sample_ids: list[str] | None = None) -> tuple[dict[str, dict], dict]:
    path = Path(path)
    man = read_json(path.with_suffix(".manifest.json"))
    if sha256_file(path) != man["sha256"] or not str(man.get("split", "")).startswith("dev"):
        raise SystemExit(f"{path} does not match its manifest or is not a dev ground truth")
    gt = {r["sample_id"]: r for r in read_jsonl(path)}
    if sample_ids is not None and set(sample_ids) != set(gt):
        raise SystemExit("the dev ground truth does not cover exactly the requested samples")
    return gt, man


def score_run(run_dir: Path, gt: dict[str, dict], aliases_path: Path) -> dict[str, dict]:
    """sample_id -> standard scored row, for the dev samples of a run (latest prediction per sample)."""
    al = load_aliases(aliases_path)
    classes = class_signature(list(gt.values()))
    preds = {}
    for r in read_jsonl(Path(run_dir) / "predictions.jsonl", tolerant=True):
        if r["sample_id"] in gt:
            preds[r["sample_id"]] = r
    return {s: score_sample(gt[s], preds.get(s), al, classes) for s in sorted(gt)}


def score_record(gt_row: dict, rec: dict, aliases_path: Path, gt: dict[str, dict]) -> dict:
    return score_sample(gt_row, rec, load_aliases(aliases_path), class_signature(list(gt.values())))
