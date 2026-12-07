#!/usr/bin/env python3
"""Next Generation phase 3A, ranking side: family priors over the frozen R14 top 20 (dev_v2 only; never reads GT).

  python scripts/ng3_hierarchy.py --dataset-root <UFG-SIC root>
  python scripts/eval_ng3_hierarchy.py                 # evaluation side (reads GT)

  H0  the frozen R14 ranking (retrieval/candidates_p2_dev_v2/B0), unchanged
  H1  R14 + family prior from R14 itself: families ordered by their best-ranked type in the top 20; auxiliary ranking
      = top-20 types by (family order, R14 rank); equal-weight RRF (k = 60) with the R14 top 20
  H2  R14 + independent family prior: SigLIP2 image-to-family-text score (mean of the top-view and side-view cosines,
      the R13 view fusion) against one fixed sentence per taxonomy family (retrieval/hierarchy.py); auxiliary ranking
      and RRF as in H1
Ranks 21-94 are never touched, so R@20 equals R14's. Query features are the cached stage-3 SigLIP2 query vectors
(checked by re-encoding two samples); family texts are encoded here. Refuses test splits.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import hierarchy as hz  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder  # noqa: E402

CHECK_MIN_COS = 0.999


def refuse_test(sl_path: Path, sl: dict) -> None:
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("Next Generation phase 3 runs on dev_v2 only: test splits are never read")


def load_query_cache(cache_dir: Path, ids: list[str]) -> tuple[dict, dict]:
    out, info = {}, {}
    for view in ("topCam", "sideView"):
        files = sorted(cache_dir.glob(f"siglip2_q_{view}_*.npz"))
        if len(files) != 1:
            raise SystemExit(f"expected one cached SigLIP2 query file for {view} in {rel_to_bench(cache_dir)}, found {len(files)}")
        V = np.load(files[0])["V"]
        if V.shape[0] != len(ids):
            raise SystemExit(f"cached {view} vectors cover {V.shape[0]} samples, the split has {len(ids)}")
        out[view] = V / np.linalg.norm(V, axis=1, keepdims=True)
        info[view] = {"file": rel_to_bench(files[0]), "sha256": sha256_file(files[0])}
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--candidates", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--query-cache", default="retrieval/diag_dev_v2/_cache/stage3")
    ap.add_argument("--encoders", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--out", default="retrieval/ng3_dev_v2")
    a = ap.parse_args()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"])
    croot = resolve_path(a.candidates)
    cman = read_json(croot / "manifest.json")
    cand_sha = sha256_file(croot / "B0" / "candidates.jsonl")
    if cand_sha != cman["generators"]["B0"]["output"]["sha256"]:
        raise SystemExit("the frozen R14 candidates do not match their manifest")
    ranking = {r["sample_id"]: r["ranking"] for r in read_jsonl(croot / "B0" / "candidates.jsonl")}
    if set(ids) - set(ranking):
        raise SystemExit("the frozen R14 candidates do not cover the split")
    types = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    family_of = {t: r["family"] for t, r in types.items()}
    tax = load_yaml(resolve_path(a.kb_root) / "configs/taxonomy.yaml")
    fams = sorted({r["family"] for r in types.values()})
    texts = hz.family_texts({f: tax["families"][f]["name"] for f in fams})

    enc_cfg = load_yaml(resolve_path(a.encoders))["encoders"]["siglip2"]
    enc = make_encoder("siglip2", enc_cfg).load()
    Q, qinfo = load_query_cache(resolve_path(a.query_cache), ids)
    # self-check: re-encode the first and the last sample's two views
    from PIL import Image
    allq = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in set(ids)}
    root = resolve_path(a.dataset_root)
    check = {}
    for i in (0, len(ids) - 1):
        for view in ("topCam", "sideView"):
            meta = next(m for m in allq[ids[i]]["images"] if m["view"] == view)
            with Image.open(root / meta["path"]) as im:
                v = enc.encode_images([im.convert("RGB")])[0]
            check[f"{ids[i]}:{view}"] = round(float(v @ Q[view][i]), 6)
    if min(check.values()) < CHECK_MIN_COS:
        raise SystemExit(f"cached query vectors do not reproduce: {check}")
    fam_ids = list(texts)
    T = enc.encode_texts([texts[f] for f in fam_ids])
    S = (Q["topCam"] @ T.T + Q["sideView"] @ T.T) / 2.0                     # [samples, families]

    out = resolve_path(a.out)
    rows = {"H0": [], "H1": [], "H2": []}
    for i, s in enumerate(ids):
        r = ranking[s]
        top = r[:hz.TOP_K]
        o1 = hz.h1_family_order(top, family_of)
        fs = {f: float(S[i, j]) for j, f in enumerate(fam_ids)}
        o2 = hz.score_family_order(fs)
        rows["H0"].append({"sample_id": s, "ranking": r})
        rows["H1"].append({"sample_id": s, "ranking": hz.rrf_rerank(r, hz.aux_ranking(top, family_of, o1)), "family_order": o1})
        rows["H2"].append({"sample_id": s, "ranking": hz.rrf_rerank(r, hz.aux_ranking(top, family_of, o2)), "family_order": o2,
                           "family_scores": {f: round(v, 6) for f, v in fs.items()}})
    manifest = {"phase": "Next Generation phase 3A (ranking side)", "created_at": utc_now(), "split": sl.get("name"), "n": len(ids),
                "hierarchy_version": hz.HIER_VERSION, "top_k": hz.TOP_K, "rrf_k": hz.RRF_K, "candidates_sha256": cand_sha,
                "family_template": hz.FAMILY_TEMPLATE, "family_texts": texts, "family_texts_sha256": sha256_text("\n".join(f"{f}\t{texts[f]}" for f in fam_ids)),
                "taxonomy_sha256": sha256_file(resolve_path(a.kb_root) / "configs/taxonomy.yaml"), "query_cache": qinfo, "query_cache_check": check,
                "siglip2": enc.identity(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "outputs": {}}
    for k, v in rows.items():
        for row in v:
            assert row["ranking"][:hz.TOP_K] and sorted(row["ranking"][:hz.TOP_K]) == sorted(ranking[row["sample_id"]][:hz.TOP_K])
            assert row["ranking"][hz.TOP_K:] == ranking[row["sample_id"]][hz.TOP_K:]
        p = out / k / "rankings.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(p, v)
        manifest["outputs"][k] = {"path": rel_to_bench(p), "sha256": sha256_file(p)}
    write_json(out / "manifest.json", manifest)
    print(f"written: {rel_to_bench(out)} (H0, H1, H2; cache check {check})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
