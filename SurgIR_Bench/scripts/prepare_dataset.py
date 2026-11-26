#!/usr/bin/env python3
"""Build (first time) or verify (default when frozen) the UFG-SIC dual-view QA benchmark.

  python scripts/prepare_dataset.py --dataset-root FGVC12_CVPR2025_Datasets --out benchmark
  python scripts/prepare_dataset.py --dataset-root /data/UFG-SIC --out benchmark            # verify on a server
  python scripts/prepare_dataset.py ... --overwrite --version 1.1                            # explicit rebuild

If <out>/benchmark_manifest.json exists, the benchmark is frozen: the dataset is re-scanned and
re-derived in memory, compared with the frozen files, and a difference report is written to
reports/benchmark_verification.json. Nothing in <out> is modified unless --overwrite is given.
Exit code 0 = built / verified OK, 2 = verification failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.dataset.benchmark import derive, verify_benchmark, write_benchmark  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"),
                    help="UFG-SIC root holding the *_tray_images_fgvc12 folders (relative to SurgIR_Bench/ or absolute)")
    ap.add_argument("--out", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"), help="benchmark directory")
    ap.add_argument("--annotations", default="annotations/UFG_SIC_hierarchical_answers.json")
    ap.add_argument("--annotations-csv", default="annotations/UFG_SIC_folder_answers.csv")
    ap.add_argument("--trays", nargs="*", default=None, help="tray dirs (default: eye/major/minor *_tray_images_fgvc12)")
    ap.add_argument("--version", default="1.0", help="benchmark version written on build")
    ap.add_argument("--overwrite", action="store_true", help="rebuild and overwrite an existing frozen benchmark")
    ap.add_argument("--near-dup-threshold", type=int, default=200, help="dHash Hamming threshold (of 4096 bits)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    root, out = resolve_path(a.dataset_root), resolve_path(a.out)
    ann_json, ann_csv = resolve_path(a.annotations), resolve_path(a.annotations_csv)
    if not root.is_dir():
        print(f"ERROR: dataset root not found: {root}", file=sys.stderr)
        return 1
    if not ann_json.is_file():
        print(f"ERROR: answer mapping not found: {ann_json}", file=sys.stderr)
        return 1
    frozen = (out / "benchmark_manifest.json").exists()
    if frozen and not a.overwrite:
        print(f"[verify] frozen benchmark found in {rel_to_bench(out)} - re-deriving from {root.name} (decode + hash check)")
        d = derive(root, ann_json, ann_csv if ann_csv.exists() else None, a.trays, decode=True,
                   near_threshold=a.near_dup_threshold, workers=a.workers)
        rep = verify_benchmark(d, out)
        rep_path = resolve_path("reports/benchmark_verification.json")
        write_json(rep_path, rep)
        print(json.dumps({k: rep[k] for k in ("ok", "benchmark_version", "files", "images_digest_matches")}, indent=1))
        if not rep["ok"]:
            print(f"VERIFICATION FAILED - do not run formal experiments. Differences: {rel_to_bench(rep_path)}", file=sys.stderr)
            return 2
        print(f"OK: {len(d['records'])} samples identical to the frozen benchmark")
        return 0

    print(f"[build] scanning {root} ...")
    d = derive(root, ann_json, ann_csv if ann_csv.exists() else None, a.trays, decode=True,
               near_threshold=a.near_dup_threshold, workers=a.workers)
    m = write_benchmark(d, out, a.version, root)
    print(json.dumps({"benchmark_version": m["benchmark_version"], "counts": m["counts"],
                      "files": {k: v["records"] for k, v in m["files"].items()}}, indent=1))
    print(f"written to {rel_to_bench(out)} (audit: dataset_audit.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
