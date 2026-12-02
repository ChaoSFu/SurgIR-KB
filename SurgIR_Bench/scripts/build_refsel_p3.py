#!/usr/bin/env python3
"""Phase 3, D1: freeze the query-conditioned reference image per (sample, KB type) on the DEV split (no GT, no encoding).

  python scripts/build_refsel_p3.py --sample-list benchmark/splits/dev_v2_seed42.json   # -> retrieval/refsel_p3_dev_v2/

Reads the stage-3 SigLIP2 feature cache (query top / side views, the 373 FineG representatives x 4 rotations; read-only),
first re-derives R12b from it and requires an exact match with the stored R12b rankings (so the features are R12b's),
then selects per sample and type the representative with the best mean of its rotation-aware top-view similarity and its
side-view similarity (retrieval/refsel.py). Every gallery type is covered, so any generator's candidates can use it.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file,  # noqa: E402
                                 sha256_text, stable_hash, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag, refsel, stage2  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True, help="the DEV split (test splits are refused)")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--encoder-config", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--stage3-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--out", default="retrieval/refsel_p3_dev_v2")
    a = ap.parse_args()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("dev split only")
    ids = list(sl["sample_ids"])
    qsha = read_json(resolve_path(a.benchmark_root) / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    s3 = resolve_path(a.stage3_dir)
    cfg = load_yaml(resolve_path(a.encoder_config))
    sig = cfg["encoders"]["siglip2"]
    if sig.get("model_path"):
        raise SystemExit("a local SigLIP2 snapshot changes the cache keys; run with the Hub revision of stage 3")
    angles = list(cfg["rotation"]["angles"])
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    refs = fkb.reps
    ref_ids = [r["image_id"] for r in refs]
    ref_types = [r["type_id"] for r in refs]
    types = sorted(set(ref_types))
    enc_key = {"encoder": "siglip2", "cfg": sig}
    cache = s3 / "_cache" / "stage3"

    def load(name, key_obj):
        p = cache / f"{name}_{stable_hash(key_obj)[:16]}.npz"
        if not p.exists():
            raise SystemExit(f"stage-3 feature cache missing: {rel_to_bench(p)} (run scripts/retrieval_stage3.py first)")
        return np.load(p)["V"], p

    Qt, pq1 = load("siglip2_q_topCam", {**enc_key, "ids": ids, "q": qsha, "view": "topCam"})
    Qs, pq2 = load("siglip2_q_sideView", {**enc_key, "ids": ids, "q": qsha, "view": "sideView"})
    R, pr = load("siglip2_refs", {**enc_key, "refs": sha256_text("\n".join(ref_ids)), "angles": angles, "v": stage2.ROT_VERSION})
    n_ang = len(angles)
    S_rot = (Qt @ R.T).reshape(len(ids), len(refs), n_ang)
    S_side = Qs @ R.reshape(len(refs), n_ang, -1)[:, angles.index(0)].T

    # the features must be R12b's: re-derive R12b and compare with the stored rankings
    S_top, _ = stage2.rotation_max(S_rot)
    _, T_top = diag.type_max(S_top, ref_types, types)
    _, T_side = diag.type_max(S_side, ref_types, types)
    rows = diag.rankings((T_top + T_side) / 2.0, types, ids)
    stored = {r["sample_id"]: r for r in read_jsonl(s3 / "R12b" / "rankings.jsonl")}
    mism = [r["sample_id"] for r in rows if r["ranking"] != stored[r["sample_id"]]["ranking"]]
    if mism:
        raise SystemExit(f"re-derived R12b differs from the stored rankings for {len(mism)} samples: not the R12b features")
    max_dev = max(abs(x - y) for r in rows for x, y in zip(r["scores"], stored[r["sample_id"]]["scores"]))

    sc = refsel.reference_scores(S_rot, S_side, angles)
    sel = refsel.select_all(sc, refs, types)
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "refsel.jsonl", [{"sample_id": s, "references": sel[i]} for i, s in enumerate(ids)])
    multi = [t for t in types if sum(1 for x in ref_types if x == t) > 1]
    differs = [sel[i][t]["differs_from_fixed"] for i in range(len(ids)) for t in multi]
    man = {"what": "query-conditioned reference image per (dev sample, KB type) for E4-New D1", "version": refsel.REFSEL_VERSION,
           "created_at": utc_now(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "ground_truth_read": False,
           "sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name"), "n": len(ids), "sha256": sha256_file(sl_path)},
           "rule": "argmax over the type's FineG representatives of mean(rotation-max top-view cosine, side-view cosine) of the same reference; "
                   "ties: lower rank_in_type, then image id",
           "features": {"model": sig.get("model_id"), "revision": sig.get("model_revision"), "angles": angles, "rotation_version": stage2.ROT_VERSION,
                        "files": {rel_to_bench(p): sha256_file(p) for p in (pq1, pq2, pr)}},
           "r12b_rederived": {"matches_stored_rankings": True, "max_score_difference": round(max_dev, 8)},
           "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"], "n_references": len(refs), "n_types": len(types)},
           "stats": {"types_with_one_reference": len(types) - len(multi), "share_differs_from_fixed_multi_reference_types": round(float(np.mean(differs)), 4)},
           "files": {"refsel.jsonl": sha256_file(out / "refsel.jsonl")}}
    write_json(out / "manifest.json", man)
    print(man["r12b_rederived"], man["stats"])
    print(f"written: {rel_to_bench(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
