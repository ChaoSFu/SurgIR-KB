#!/usr/bin/env python3
"""Next Generation phase 4, ranking side: family visual prototypes over the frozen R14 top 20 (dev_v2; never reads GT).

  python scripts/ng4_prototypes.py --dataset-root <UFG-SIC root>          # H3 + prototype coverage report
  python scripts/ng4_prototypes.py --dataset-root <UFG-SIC root> --h4     # H4 as well (only when the H3 rule passed)

Reference images (fixed): the SurgIR-KB global images reviewed `whole` in docs/ng2_kb_image_review.csv, from product
groups with no image reviewed `mismatch` (the phase-2 identity rule). Unreviewed images are never used; nothing is
picked by dev results. Frozen SigLIP2 (the R14 encoder), each image padded to a square (border-median colour) and
L2-normalised. Type prototype = normalised mean of its images; family prototype = normalised mean of its type
prototypes, types weighted equally (retrieval/hierarchy.py).

  H3  family order = covered families by cosine(query top view, family prototype), with the cached stage-3 SigLIP2
      query top-view vector (checked by re-encoding two samples). Auxiliary ranking = the top-20 types of covered
      families reordered among their own slots by (family order, R14 rank); types of families without a prototype keep
      their slots. Equal-weight RRF (k = 60) with the R14 top 20, as H2.
  H4  family order = equal-weight RRF of the H2 family order (phase 3A) and the H3 order (a family without a prototype
      takes its H2 rank in the H3 term); auxiliary ranking and RRF as H2.
Ranks 21-94 never move. Refuses test splits.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import hierarchy as hz  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder, pad_to_square  # noqa: E402
from surgir_bench.retrieval.ng2_kb import Inventory  # noqa: E402

PROTO_VERSION = "family_prototype_v1"
CHECK_MIN_COS = 0.999


def refuse_test(sl_path: Path, sl: dict) -> None:
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("Next Generation phase 4 runs on dev_v2 only: test splits are never read")


def reference_images(inv: Inventory, review: dict) -> list[str]:
    bad = {g for g, v in inv.groups.items() if any((review.get(i) or {}).get("review_view") == "mismatch" for i in v["global"] + v["part"])}
    return sorted({i for g, v in inv.groups.items() if g not in bad for i in v["global"] if (review.get(i) or {}).get("review_view") == "whole"})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h4", action="store_true")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--candidates", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--review", default="docs/ng2_kb_image_review.csv")
    ap.add_argument("--h2", default="retrieval/ng3_dev_v2")
    ap.add_argument("--query-cache", default="retrieval/diag_dev_v2/_cache/stage3")
    ap.add_argument("--encoders", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--out", default="retrieval/ng4_dev_v2")
    ap.add_argument("--report", default="reports/ng4_prototypes.md")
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
    types = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    family_of = {t: r["family"] for t, r in types.items()}
    families = sorted(set(family_of.values()))
    inv = Inventory(resolve_path(a.kb_root), types)
    with open(resolve_path(a.review), newline="", encoding="utf-8") as f:
        review = {r["image_id"]: r for r in csv.DictReader(f)}
    refs = reference_images(inv, review)

    out = resolve_path(a.out)
    enc_cfg = load_yaml(resolve_path(a.encoders))["encoders"]["siglip2"]
    enc = make_encoder("siglip2", enc_cfg).load()
    cache = out / "_cache" / f"siglip2_refs_{sha256_text(json.dumps([refs, enc_cfg.get('model_revision'), 'pad_square_bgmedian']))[:16]}.npz"
    if cache.exists():
        X = np.load(cache)["X"]
    else:
        from PIL import Image
        ims = []
        for i in refs:
            with Image.open(inv.path(i)) as im:
                ims.append(pad_to_square(im.convert("RGB")))
        X = enc.encode_images(ims)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X)
    by_type = defaultdict(list)
    for i, x in zip(refs, X):
        by_type[inv.global_rows[i]["type_ids"][0]].append(x)
    type_proto, fam_proto = hz.family_prototypes(by_type, family_of)
    covered = set(fam_proto)

    # query top-view vectors: the cached stage-3 SigLIP2 features, checked by re-encoding two samples
    files = sorted(resolve_path(a.query_cache).glob("siglip2_q_topCam_*.npz"))
    if len(files) != 1:
        raise SystemExit("expected one cached SigLIP2 top-view query file")
    Q = np.load(files[0])["V"]
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    if Q.shape[0] != len(ids):
        raise SystemExit("the cached query vectors do not cover the split")
    from PIL import Image
    allq = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in set(ids)}
    check = {}
    for i in (0, len(ids) - 1):
        meta = next(m for m in allq[ids[i]]["images"] if m["view"] == "topCam")
        with Image.open(resolve_path(a.dataset_root) / meta["path"]) as im:
            check[ids[i]] = round(float(enc.encode_images([im.convert("RGB")])[0] @ Q[i]), 6)
    if min(check.values()) < CHECK_MIN_COS:
        raise SystemExit(f"cached query vectors do not reproduce: {check}")
    fam_ids = sorted(covered)
    P = np.stack([fam_proto[f] for f in fam_ids])
    S = Q @ P.T

    h2 = {r["sample_id"]: r for r in read_jsonl(resolve_path(a.h2) / "H2" / "rankings.jsonl")} if a.h4 else {}
    rows = {"H3": []} | ({"H4": []} if a.h4 else {})
    for i, s in enumerate(ids):
        r = ranking[s]
        top = r[:hz.TOP_K]
        fs = {f: float(S[i, j]) for j, f in enumerate(fam_ids)}
        o3 = hz.score_family_order(fs)
        rows["H3"].append({"sample_id": s, "ranking": hz.rrf_rerank(r, hz.aux_ranking_slots(top, family_of, o3, covered)),
                           "family_order": o3, "family_scores": {f: round(v, 6) for f, v in fs.items()}})
        if a.h4:
            o4 = hz.fuse_family_orders(h2[s]["family_order"], o3)
            rows["H4"].append({"sample_id": s, "ranking": hz.rrf_rerank(r, hz.aux_ranking(top, family_of, o4)), "family_order": o4})
    for k, v in rows.items():
        for row in v:
            if sorted(row["ranking"][:hz.TOP_K]) != sorted(ranking[row["sample_id"]][:hz.TOP_K]) or row["ranking"][hz.TOP_K:] != ranking[row["sample_id"]][hz.TOP_K:]:
                raise SystemExit(f"{k} changed the top-20 set or the tail")
        p = out / k / "rankings.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(p, v)
    cov = {"reference_images": len(refs), "reference_ids_sha256": sha256_text("\n".join(refs)), "types": len(type_proto), "type_space": len(types),
           "families": len(fam_proto), "family_space": len(families), "families_without_prototype": sorted(set(families) - covered),
           "per_family": {f: {"types_with_prototype": sum(family_of[t] == f for t in type_proto), "types": sum(family_of[t] == f for t in types),
                              "images": sum(len(by_type[t]) for t in type_proto if family_of[t] == f),
                              "modality": dict(Counter(inv.modality(i) for i in refs if family_of[inv.global_rows[i]["type_ids"][0]] == f))}
                          for f in families},
           "images_per_type": dict(sorted(Counter(min(len(v), 10) for v in by_type.values()).items())),
           "modality": dict(Counter(inv.modality(i) for i in refs)),
           "brands": dict(Counter(inv.images[i]["product_id"].split(":")[0] for i in refs))}
    man = {"phase": "Next Generation phase 4 (ranking side)", "created_at": utc_now(), "split": sl.get("name"), "n": len(ids),
           "prototype_version": PROTO_VERSION, "hierarchy_version": hz.HIER_VERSION, "rrf_k": hz.RRF_K, "candidates_sha256": cand_sha,
           "review_sha256": sha256_file(resolve_path(a.review)), "kb_sources": inv.sources, "coverage": cov,
           "reference_cache": {"file": rel_to_bench(cache), "sha256": sha256_file(cache)},
           "query_cache": {"file": rel_to_bench(files[0]), "sha256": sha256_file(files[0])}, "query_cache_check": check,
           "family_prototypes_sha256": sha256_text(json.dumps({f: [round(float(x), 6) for x in fam_proto[f]] for f in fam_ids})),
           "h2_rankings_sha256": sha256_file(resolve_path(a.h2) / "H2" / "rankings.jsonl") if a.h4 else None,
           "siglip2": enc.identity(), "git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "outputs": {k: {"path": rel_to_bench(out / k / "rankings.jsonl"), "sha256": sha256_file(out / k / "rankings.jsonl")} for k in rows}}
    write_json(out / "manifest.json", man)
    rep = resolve_path(a.report)
    write_json(rep.with_suffix(".json"), man)
    L = ["# Next Generation phase 4: family visual prototypes - coverage (no GT)", "",
         f"* {cov['reference_images']} reviewed whole images ({cov['modality']}; {cov['brands']}); {cov['types']}/{cov['type_space']} types; "
         f"{cov['families']}/{cov['family_space']} families; without a prototype: {cov['families_without_prototype']}",
         f"* images per type (capped at 10): {cov['images_per_type']}", "", "| family | types with prototype / types | images | modality |", "|---|---|---|---|"]
    L += [f"| {f} | {x['types_with_prototype']}/{x['types']} | {x['images']} | {x['modality']} |" for f, x in cov["per_family"].items()]
    rep.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"written: {rel_to_bench(out)} ({', '.join(rows)}); query check {check}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
