"""Evaluation-side ground-truth access (never imported by the inference path)."""
from __future__ import annotations

from pathlib import Path

from ..common import read_json, read_jsonl, sha256_file


def load_ground_truth(benchmark_root: Path) -> tuple[dict[str, dict], dict]:
    manifest = read_json(benchmark_root / "benchmark_manifest.json")
    path = benchmark_root / "ground_truth.jsonl"
    got = sha256_file(path)
    want = manifest["files"]["ground_truth.jsonl"]["sha256"]
    if got != want:
        raise RuntimeError(f"ground_truth.jsonl sha256 {got[:12]} != manifest {want[:12]} - refusing to evaluate")
    gt = {r["sample_id"]: r for r in read_jsonl(path)}
    return gt, manifest
