#!/usr/bin/env python3
"""Next Generation phase 4: freeze the candidate generators of the end-to-end runs (dev_v2; never reads GT).

  python scripts/ng4_freeze_candidates.py                   # B0 (R14, = P0's candidates) and H2
  python scripts/ng4_freeze_candidates.py --with H3 H4      # only for priors whose retrieval rule passed

Writes retrieval/candidates_ng4_dev_v2/{manifest.json, <generator>/candidates.jsonl} in the layout the candidate_rec
method reads (scripts/run_experiment.py, method candidate_rec). B0 is copied byte for byte from the phase-2 candidates.
A generator is the full 94-type ranking of a phase 3A / 4 variant; the method takes its top 5. An H3 / H4 generator is
refused unless reports/ng4_retrieval_dev_v2.json records that its recognition-run rule passed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json, write_jsonl  # noqa: E402

RULES = {"H2": "R14 top 20 + SigLIP2 image-to-family-text prior, equal-weight RRF k=60 (phase 3A)",
         "H3": "R14 top 20 + family visual prototype prior (reviewed KB whole images), slot-preserving, RRF k=60 (phase 4)",
         "H4": "R14 top 20 + RRF of the H2 and H3 family orders, RRF k=60 (phase 4)"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with", dest="extra", nargs="*", default=[], choices=["H3", "H4"])
    ap.add_argument("--p2", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--ng3", default="retrieval/ng3_dev_v2")
    ap.add_argument("--ng4", default="retrieval/ng4_dev_v2")
    ap.add_argument("--retrieval-report", default="reports/ng4_retrieval_dev_v2.json")
    ap.add_argument("--out", default="retrieval/candidates_ng4_dev_v2")
    a = ap.parse_args()
    p2 = resolve_path(a.p2)
    man2 = read_json(p2 / "manifest.json")
    if not str(man2["sample_list"].get("name", "")).startswith("dev"):
        raise SystemExit("Next Generation phase 4 runs on dev_v2 only")
    if sha256_file(p2 / "B0" / "candidates.jsonl") != man2["generators"]["B0"]["output"]["sha256"]:
        raise SystemExit("the frozen R14 candidates do not match their manifest")
    out = resolve_path(a.out)
    (out / "B0").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p2 / "B0" / "candidates.jsonl", out / "B0" / "candidates.jsonl")
    gens = {"B0": dict(man2["generators"]["B0"], output={"path": rel_to_bench(out / "B0" / "candidates.jsonl"),
                                                         "sha256": sha256_file(out / "B0" / "candidates.jsonl"), "copied_from": man2["generators"]["B0"]["output"]})}
    sources = {"H2": resolve_path(a.ng3)} | {k: resolve_path(a.ng4) for k in a.extra}
    if a.extra:
        rep = read_json(resolve_path(a.retrieval_report))
        for k in a.extra:
            if not ((rep.get("decision") or {}).get(f"{k}_recognition_run") or {}).get("pass"):
                raise SystemExit(f"{k}: its recognition-run rule did not pass in {a.retrieval_report}; not frozen")
    for k, root in sources.items():
        man = read_json(root / "manifest.json")
        src = root / k / "rankings.jsonl"
        if sha256_file(src) != man["outputs"][k]["sha256"]:
            raise SystemExit(f"{k} rankings do not match their manifest")
        rows = [{"sample_id": r["sample_id"], "generator": k, "ranking": r["ranking"]} for r in read_jsonl(src)]
        p = out / k / "candidates.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(p, rows)
        gens[k] = {"name": f"R14+{k}", "origin": "Next Generation phase 3A" if k == "H2" else "Next Generation phase 4", "exploratory": True,
                   "rule": RULES[k], "inputs": {"rankings": {"path": rel_to_bench(src), "sha256": man["outputs"][k]["sha256"]},
                                                "manifest_sha256": sha256_file(root / "manifest.json")},
                   "rrf_k": 60, "output": {"path": rel_to_bench(p), "sha256": sha256_file(p)}}
    manifest = {k: man2[k] for k in ("sample_list", "n_samples", "kb_v1_hash", "shared")} | {
        "what": "Next Generation phase 4 candidate generators (frozen; full 94-type rankings)", "created_at": utc_now(),
        "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read": False, "encoders_run": False,
        "top_k_kept": man2.get("top_k_kept"), "generators": gens}
    write_json(out / "manifest.json", manifest)
    print(f"written: {rel_to_bench(out)} ({', '.join(gens)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
