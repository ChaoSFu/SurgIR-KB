#!/usr/bin/env python3
"""Freeze the R14 Top-20 candidate sets for ADR (inference side: no ground truth, no VLM).

  python scripts/adr_freeze_candidates.py --sample-list benchmark/splits/dev_v2_seed42.json

Reads the R14 rankings and their two inputs (R12b, R13), checks that the input files are the ones R14 recorded and that
re-fusing them reproduces R14 exactly, and writes, per sample, the top-K types with their R14 / R12b / R13 ranks, plus a
manifest with the full R14 provenance (encoders, text preprocessing, rotation, fusion, caches). Every ADR variant reads
this one file; ADR only reorders inside it.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag  # noqa: E402


def refuse_test(path: Path, sl: dict) -> None:
    name = str(sl.get("name") or path.stem)
    if "test" in name.lower() or "test" in path.name.lower():
        raise SystemExit(f"refusing to run on '{name}': ADR development uses the dev split only")


def pair_key(q: dict) -> str:
    """Identity of a sample's image pair from the image hashes only (byte-identical pairs share it)."""
    v = {i["view"]: i["sha256"] for i in q["images"]}
    return hashlib.sha256(f"{v['topCam']}|{v['sideView']}".encode()).hexdigest()


def rrf(rank_a: list[str], rank_b: list[str], types: list[str], k: int) -> np.ndarray:      # as scripts/retrieval_stage3.py
    pa = {t: i + 1 for i, t in enumerate(rank_a)}
    pb = {t: i + 1 for i, t in enumerate(rank_b)}
    big = len(types) + 1
    return np.array([1.0 / (k + pa.get(t, big)) + 1.0 / (k + pb.get(t, big)) for t in types])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/adr_v1.yaml")
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--benchmark-root", default=__import__("os").environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(a.config))
    cc = cfg["candidates"]
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"])
    src = resolve_path(cc["source_dir"])
    r14_cfg = read_json(src / cc["variant"] / "config.json")
    if r14_cfg.get("status") != "ok" or r14_cfg["spec"].get("task") != "fusion":
        raise SystemExit("R14 is not a finished fusion run")
    rows = {v: {r["sample_id"]: r for r in read_jsonl(src / v / "rankings.jsonl")} for v in [cc["variant"], *cc["inputs"]]}
    checks = {}
    for v in cc["inputs"]:
        h = sha256_file(src / v / "rankings.jsonl")
        checks[f"{v}_rankings_sha256_matches_R14_record"] = h == r14_cfg["inputs"]["fused"][v]
    types = sorted(rows[cc["variant"]][ids[0]]["ranking"])
    k = int(r14_cfg["settings"]["r14"]["k"])
    vis, txt = r14_cfg["spec"]["visual"], r14_cfg["spec"]["text"]
    redo = diag.rankings(np.stack([rrf(rows[vis][s]["ranking"], rows[txt][s]["ranking"], types, k) for s in ids]), types, ids)
    checks["recomputed_rankings_identical"] = all(r["ranking"] == rows[cc["variant"]][r["sample_id"]]["ranking"] for r in redo)
    checks["all_samples_present"] = all(s in rows[cc["variant"]] for s in ids)
    checks["type_space"] = len(types)
    if not all(v for kk, v in checks.items() if kk != "type_space"):
        raise SystemExit(f"R14 provenance check failed: {checks}")
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl")}
    K = int(cc["top_k"])
    out_rows = []
    for s in ids:
        r = rows[cc["variant"]][s]
        pos = {v: {t: i + 1 for i, t in enumerate(rows[v][s]["ranking"])} for v in cc["inputs"]}
        out_rows.append({"sample_id": s, "image_pair": pair_key(qs[s]), "candidates": [
            {"rank": i + 1, "type_id": t, "r14_score": r["scores"][i], **{f"{v}_rank": pos[v][t] for v in cc["inputs"]}}
            for i, t in enumerate(r["ranking"][:K])]})
    out = resolve_path(cc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"candidates_r14_top{K}.jsonl"
    write_jsonl(f, out_rows)
    enc = {v: read_json(src / v / "config.json").get("encoder") for v in cc["inputs"]}
    write_json(out / "manifest.json", {
        "what": f"R14 top-{K} candidate types per dev sample (frozen ADR candidate pool)", "created_at": utc_now(), "git": git_info(),
        "sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name"), "n": len(ids), "sha256": sha256_file(sl_path)},
        "n_unique_image_pairs": len({r["image_pair"] for r in out_rows}),
        "r14": {"config": r14_cfg, "rankings_sha256": sha256_file(src / cc["variant"] / "rankings.jsonl")},
        "inputs": {v: {"rankings_sha256": sha256_file(src / v / "rankings.jsonl"), "encoder": enc[v],
                       "text_knowledge": read_json(src / v / "config.json").get("text_knowledge"),
                       "reference_features": read_json(src / v / "config.json").get("reference_features")} for v in cc["inputs"]},
        "checks": checks, "ground_truth_read": False, "vlm_calls": 0,
        "file": {"path": rel_to_bench(f), "sha256": sha256_file(f)}})
    print(f"{len(out_rows)} samples, {len({r['image_pair'] for r in out_rows})} unique image pairs -> {rel_to_bench(f)}; checks {checks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
