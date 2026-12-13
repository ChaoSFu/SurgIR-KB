#!/usr/bin/env python3
"""Phase 10B.6 cache audit (GT-free; no Qwen call; no SideView pixel) -> reports/phase10b6_cache_audit.json (local)

  python scripts/phase10b6_cache_audit.py

1. frozen SigLIP2 feature caches: shapes, angle layout, and whether the historical raw / R03 features equal a fresh
   PatchEncoder pass with the protocol's preprocessing (box crop, plain 384 x 384 resize) on a few images;
2. Qwen grounding cache: which of the 94 dev_v2 TopCam query images already have a cached amendment-1 response
   (cache key = sent-image id, prompt sha256, model fingerprint, decoding, exactly as run_phase10b4_grounding.py);
3. the 94-query grounding manifest for the server run (opaque ids T00..T93, paths and sha256 only);
4. GT-free reference-expansion condition: share of the 30 pilot references whose Qwen instrument box covers < 90 % of the image.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from surgir_bench.common import read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402

OUT = "retrieval/phase10b6_dev_v2"


def main() -> int:
    R3 = __import__("run_phase10b3")
    RG = __import__("run_phase10b4_grounding")
    a = type("A", (), {"benchmark_root": "benchmark", "dataset_root": "FGVC12_CVPR2025_Datasets", "kb_root": ".."})()
    c = R3.Ctx(a)
    res = {"created_at": utc_now(), "ground_truth_read": False, "qwen_called": False}
    # ---- 1. feature caches
    Rref = c.assets["R"]
    p10a = resolve_path("retrieval/phase10a_dev_v2")
    Ppool = np.load(p10a / "native" / "pairs.npz")["ref_pooled"]
    b1 = resolve_path("retrieval/phase10b1_dev_v2")
    rR03p = np.load(b1 / "ref_R03" / "ref_pooled.npy", mmap_mode="r")
    rR03t = np.load(b1 / "ref_R03" / "ref_tokens.npy", mmap_mode="r")
    qR03p = np.load(b1 / "q_R03" / "query_pooled.npy", mmap_mode="r")
    qR03t = np.load(b1 / "q_R03" / "query_tokens.npy", mmap_mode="r")
    ptok_files = sorted(f for f in (p10a / "native" / "ref_tokens").glob("tokens_*.npy") if not f.name.endswith(".pooled.npy"))
    res["features"] = {"angles": c.angles, "n_refs": c.n_ref, "R12b_refs": list(Rref.shape), "P00_ref_pooled": list(Ppool.shape),
                       "P00_ref_token_files": len(ptok_files), "ref_R03_pooled": list(rR03p.shape), "ref_R03_tokens": list(rR03t.shape),
                       "q_R03_pooled": list(qR03p.shape), "q_R03_tokens": list(qR03t.shape),
                       "R12b_vs_P00_ref_pooled_max_abs_diff": float(np.abs(np.asarray(Rref) - np.asarray(Ppool)).max()) if Rref.shape == Ppool.shape else None}
    # fresh PatchEncoder pass with the protocol preprocessing on 3 queries / 3 references
    from surgir_bench.local_visual_matching import inputs as IN
    e, pe = c.encoder()
    rq = {r["image_id"]: r for r in read_json(b1 / "loc" / "R03_queries.json")["results"]}
    rr = {r["image_id"]: r for r in read_json(b1 / "ref_R03" / "info.json")["results"]}
    from surgir_bench.retrieval import frozen_r14 as F
    cache = F.FeatureCache(None, [resolve_path("retrieval/diag_dev_v2/_cache/stage3")])
    qsha = read_json(c.bench / "benchmark_manifest.json")["files"]["questions.jsonl"]["sha256"]
    Qg = cache.get("siglip2_q_topCam", {"encoder": "siglip2", "cfg": c.assets["siglip2_cfg"], "ids": c.ids, "q": qsha, "view": "topCam"})[0]
    chk = {"raw_query_vs_stage3": [], "r03_query_pooled": [], "r03_query_tokens": [], "raw_ref_vs_R12b_angles": [], "r03_ref_pooled": []}
    for j in (0, 1, 2):
        meta = c.timgs[j]
        im = IN.load_query_image(c.data_root, meta)
        rec = int(np.flatnonzero(c.rec2t == j)[0])
        out = pe.encode([im])
        chk["raw_query_vs_stage3"].append(float(np.abs(out["pooled"][0] - Qg[rec]).max()))
        b = rq[meta["image_id"] if "image_id" in meta else f"topCam:{meta['sha256'][:16]}"]["bbox_xyxy"]
        o2 = pe.encode([im.crop(tuple(b))])
        row = c.cache_rows[j]
        chk["r03_query_pooled"].append(float(np.abs(o2["pooled"][0] - qR03p[row]).max()))
        chk["r03_query_tokens"].append(float(np.abs(o2["tokens"][0] - np.asarray(qR03t[row], dtype=np.float32)).max()))
    for i in (0, 1, 2):
        r = c.reps[i]
        im = IN.load_reference(c.assets["fkb"], r).convert("RGB")
        o = pe.encode([im.rotate(ang, expand=True) if ang else im for ang in c.angles])["pooled"]
        chk["raw_ref_vs_R12b_angles"].append(float(np.abs(o - np.asarray(Rref[i * len(c.angles):(i + 1) * len(c.angles)])).max()))
        b = rr[r["image_id"]]["bbox_xyxy"]
        cr = im.crop(tuple(b))
        o3 = pe.encode([cr.rotate(ang, expand=True) if ang else cr for ang in c.angles])["pooled"]
        chk["r03_ref_pooled"].append(float(np.abs(o3 - np.asarray(rR03p[i * len(c.angles):(i + 1) * len(c.angles)])).max()))
    res["preprocessing_check_max_abs_diff"] = {k: [round(x, 6) for x in v] for k, v in chk.items()}
    res["encoder"] = pe.identity()
    # ---- 2. Qwen grounding cache for the 94 TopCam queries
    P = read_json(resolve_path("retrieval/phase10b4_dev_v2/grounding_a1/pilot.json"))
    fp = P["fingerprint"]
    cdir = resolve_path(RG.SHARED_CACHE)
    pilot_q = {e["sha256"]: e["id"] for e in read_json(resolve_path("retrieval/phase10b4_dev_v2/pilot/manifest.json"))["images"] if e["kind"] == "query"}
    images, sizes, hits = [], {}, []
    for j, meta in enumerate(c.timgs):
        p = c.data_root / meta["path"]
        with Image.open(p) as im:
            W, H = im.size
        sizes[f"{W}x{H}"] = sizes.get(f"{W}x{H}", 0) + 1
        sid = meta["sha256"] if (W, H) == (GR.NORM_SIDE, GR.NORM_SIDE) else GR.sha(f"{meta['sha256']}|{GR.NORM_ID}")
        key = GR.cache_key(sid, GR.GENERIC_PROMPT, fp, RG.FROZEN_GEN)
        hit = (cdir / key[:2] / f"{key}.json").exists()
        hits.append(hit)
        images.append({"id": f"T{j:02d}", "kind": "query", "root": "dataset", "rel_path": meta["path"], "sha256": meta["sha256"], "size": [W, H],
                       "topcam_index": j, "pilot_id": pilot_q.get(meta["sha256"]), "cached_a1_response": hit})
    res["grounding_cache"] = {"cache_dir": RG.SHARED_CACHE, "fingerprint_from": "grounding_a1/pilot.json", "image_sizes": sizes,
                              "queries": len(images), "cached": int(sum(hits)), "to_infer": len(images) - int(sum(hits)),
                              "pilot_queries_cached": sum(1 for x in images if x["pilot_id"] and x["cached_a1_response"]),
                              "non_pilot_cached": sum(1 for x in images if not x["pilot_id"] and x["cached_a1_response"])}
    d = resolve_path(OUT) / "grounding"
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "query_manifest.json", {"created_at": utc_now(), "sample": "all 94 dev_v2 TopCam query images (opaque ids T00..T93, TopCam order)",
                                           "images": [{k: x[k] for k in ("id", "kind", "root", "rel_path", "sha256", "size")} for x in images],
                                           "ground_truth_read": False})
    write_json(d / "query_index.json", {"images": images})
    res["grounding_cache"]["manifest_sha256"] = sha256_file(d / "query_manifest.json")
    # ---- 4. GT-free reference-expansion condition (Qwen instrument box area share on the 30 pilot references, parser P2)
    A2 = read_json(resolve_path("retrieval/phase10b4_dev_v2/grounding_a1/pilot_parsed_a2.json"))
    shares = []
    for r in A2["rows"]:
        if r["kind"] != "reference":
            continue
        W, H = r["size"]
        b = (r["parsed_p2"]["regions"].get("instrument") or {}).get("bbox")
        shares.append(None if b is None else (b[2] - b[0]) * (b[3] - b[1]) / (W * H))
    v = [s for s in shares if s is not None]
    res["reference_instrument_area_share"] = {"n": len(shares), "missing": len(shares) - len(v), "median": round(float(np.median(v)), 4),
                                              "share_below_0.90": round(float(np.mean([s < 0.90 for s in v])), 4),
                                              "count_below_0.90": int(sum(s < 0.90 for s in v)), "q25": round(float(np.percentile(v, 25)), 4)}
    rf = [x for x in read_json(b1 / "ref_R03" / "info.json")["results"]]
    res["reference_r03"] = {"n": len(rf), "fallback_full_image": sum(bool(x.get("fallback")) for x in rf)}
    write_json(resolve_path("reports/phase10b6_cache_audit.json"), res)
    print({k: res[k] for k in ("features", "preprocessing_check_max_abs_diff", "grounding_cache", "reference_instrument_area_share", "reference_r03")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
