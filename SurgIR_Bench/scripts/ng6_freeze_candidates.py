#!/usr/bin/env python3
"""Next Generation phase 6: freeze the candidate generators of phases 6A-6C (dev_v2; never reads GT).

  python scripts/ng6_freeze_candidates.py           # -> retrieval/candidates_ng6_dev_v2/{manifest.json, <generator>/candidates.jsonl}

Generators (full 94-type rankings, copied, never recomputed or re-optimised):
  R2    the historical DINOv2 dual-view baseline of retrieval stage 1 (retrieval/diag_dev_v2/R2: view-decoupled - per
        view the best FineG representative per type, then the mean of the two views' type scores; no foreground crop)
  R12b  SigLIP2 image-to-image with rotation-aware references (stage 3), one input of R14
  R13   SigLIP2 image-to-text over the KB type texts (stage 3), the other input of R14
  B0    R14 = RRF(R12b, R13), byte copy of the phase-2 frozen candidates (P0's candidates)
  H4    the phase-4 hierarchical reranking, byte copy of retrieval/candidates_ng4_dev_v2/H4
Each source is checked against the hash recorded where it was frozen; layout as read by the candidate_rec method.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json, write_jsonl  # noqa: E402

DIAG = {"R2": ("DINOv2 dual-view (stage-1 R2)", "retrieval stage 1 (frozen DINOv2 baseline)",
               "DINOv2-base, FineG 373 representatives, view-decoupled: per view max per type, then mean of the two views"),
        "R12b": ("SigLIP2 image-to-image (R12b)", "retrieval stage 3 (input of R14)", "SigLIP2 image-to-image, rotation-aware references, R2 fusion"),
        "R13": ("SigLIP2 image-to-text (R13)", "retrieval stage 3 (input of R14)", "SigLIP2 image-to-text over the KB type texts (type_text_v1), views averaged")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag", default="retrieval/diag_dev_v2")
    ap.add_argument("--p2", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--ng4", default="retrieval/candidates_ng4_dev_v2")
    ap.add_argument("--out", default="retrieval/candidates_ng6_dev_v2")
    a = ap.parse_args()
    p2, ng4 = resolve_path(a.p2), resolve_path(a.ng4)
    man2, man4 = read_json(p2 / "manifest.json"), read_json(ng4 / "manifest.json")
    if not str(man2["sample_list"].get("name", "")).startswith("dev"):
        raise SystemExit("Next Generation phase 6 runs on dev_v2 only")
    ids = None
    out = resolve_path(a.out)
    gens = {}
    for g, src, man in (("B0", p2 / "B0" / "candidates.jsonl", man2), ("H4", ng4 / "H4" / "candidates.jsonl", man4)):
        if sha256_file(src) != man["generators"][g]["output"]["sha256"]:
            raise SystemExit(f"{rel_to_bench(src)} does not match its manifest")
        (out / g).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / g / "candidates.jsonl")
        gens[g] = dict(man["generators"][g], output={"path": rel_to_bench(out / g / "candidates.jsonl"), "sha256": sha256_file(out / g / "candidates.jsonl"),
                                                     "copied_from": man["generators"][g]["output"]})
        ids = ids or {r["sample_id"] for r in read_jsonl(out / g / "candidates.jsonl")}
    b0_inputs = man2["generators"]["B0"]["inputs"]
    for g, (name, origin, rule) in DIAG.items():
        src = resolve_path(a.diag) / g / "rankings.jsonl"
        want = {"R12b": b0_inputs["visual"]["sha256"], "R13": b0_inputs["text"]["sha256"]}.get(g)
        sha = sha256_file(src)
        if want and sha != want:
            raise SystemExit(f"{rel_to_bench(src)} differs from the ranking R14 was built from")
        rows = read_jsonl(src)
        if {r["sample_id"] for r in rows} != ids or any(len(r["ranking"]) != 94 or len(set(r["ranking"])) != 94 for r in rows):
            raise SystemExit(f"{g}: rankings do not cover the dev split with all 94 types")
        p = out / g / "candidates.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(p, [{"sample_id": r["sample_id"], "generator": g, "ranking": r["ranking"]} for r in sorted(rows, key=lambda r: r["sample_id"])])
        cfg = read_json(resolve_path(a.diag) / g / "config.json") if (resolve_path(a.diag) / g / "config.json").exists() else {}
        gens[g] = {"name": name, "origin": origin, "exploratory": False, "rule": rule,
                   "inputs": {"rankings": {"path": rel_to_bench(src), "sha256": sha, "recorded_spec": cfg.get("spec"),
                                           "commit": (cfg.get("git") or {}).get("commit_sha")}},
                   "output": {"path": rel_to_bench(p), "sha256": sha256_file(p)}}
    manifest = {k: man2[k] for k in ("sample_list", "n_samples", "kb_v1_hash", "shared")} | {
        "what": "Next Generation phase 6 candidate generators (frozen; full 94-type rankings, copied)", "created_at": utc_now(),
        "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read": False, "encoders_run": False,
        "top_k_kept": 94, "generators": gens}
    write_json(out / "manifest.json", manifest)
    print(f"written: {rel_to_bench(out)} ({', '.join(gens)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
