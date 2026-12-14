#!/usr/bin/env python3
"""Phase 10B.7 Stage 0 integrity audit (GT-free: no label, no ground-truth file, no method output on test_v2; no Qwen call).

  python scripts/phase10b7_audit.py      # -> reports/phase10b7_integrity_audit.json (local)
                                         #    retrieval/phase10b7_test_v2/grounding/{query_manifest.json, query_index.json}

1. test_v2 / dev_v2 lists: sha256 against the frozen registrations (Phase 10B.0 config, splits manifest), sizes, record / image-pair /
   unique TopCam image counts and the records-per-image relation (questions.jsonl metadata only).
2. dev / test leakage: shared sample ids, shared image sha256 (TopCam and SideView), and TopCam near-duplicates (the dataset audit's
   4096-bit dHash, Hamming <= 200) between dev and test; near-duplicate groups inside test (GT-free cluster unit for sensitivity).
3. reference grounding cache: manifest vs KB files, the same model fingerprint / prompt / decoding / normalization in the 10B.4 A1, 10B.6
   query and 10B.6 reference runs; 373 Qwen reference boxes and their fallbacks; reference identity order.
4. test_v2 query grounding: manifest of the unique TopCam images (opaque ids X000..), cached A1 responses, new calls, time estimate.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from surgir_bench.common import load_yaml, read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.dataset.audit import dhash  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

CONFIG = "configs/phase10b7.yaml"


def load_split(s: dict) -> list[str]:
    """Only the registered lists (name, size and, for test_v2, sha256)."""
    p = resolve_path(s["path"])
    sl = read_json(p)
    if sl.get("name") != s["name"]:
        raise SystemExit(f"{p} is not the registered {s['name']} list")
    if s.get("sha256") and sha256_file(p) != s["sha256"]:
        raise SystemExit(f"{p} differs from the frozen {s['name']} list (sha256)")
    ids = list(sl["sample_ids"])
    if len(ids) != s["n"] or len(set(ids)) != len(ids):
        raise SystemExit(f"{s['name']}: {len(ids)} ids, expected {s['n']} distinct")
    return ids


def topcam(bench: Path, ids: list[str]) -> dict:
    q = IN.query_index(bench / "questions.jsonl", ids)
    imgs = q["images"]
    top = [imgs[r] for r in q["top_rows"]]
    side = [imgs[r] for r in q["side_rows"]]
    rec_per = Counter(m["sha256"] for m in top)
    uniq = list({m["sha256"]: m for m in top}.values())
    return {"records": len(ids), "pairs": len({(a["sha256"], b["sha256"]) for a, b in zip(top, side)}), "top": top, "side": side,
            "unique_top": uniq, "records_per_topcam_image": dict(Counter(rec_per.values()))}


def bits(h: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))


def near_groups(hashes: list[str], thr: int) -> tuple[list[list[int]], int]:
    """Union-find over Hamming <= thr pairs; -> groups with > 1 member and the number of pairs."""
    B = np.stack([bits(h) for h in hashes]).astype(np.int16)
    D = (B[:, None, :] != B[None, :, :]).sum(-1)
    par = list(range(len(hashes)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    pairs = 0
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if D[i, j] <= thr:
                pairs += 1
                par[f(i)] = f(j)
    g: dict[int, list[int]] = {}
    for i in range(len(hashes)):
        g.setdefault(f(i), []).append(i)
    return [v for v in g.values() if len(v) > 1], pairs


def main() -> int:
    cfg = load_yaml(resolve_path(CONFIG))
    bench = resolve_path("benchmark")
    data_root = resolve_path("FGVC12_CVPR2025_Datasets")
    res = {"stage": "p10b7_stage0_audit", "created_at": utc_now(), "ground_truth_read": False, "qwen_called": False, "test_method_outputs_read": False}
    # ---- 1. lists
    S = cfg["splits"]
    dev_ids, test_ids = load_split(S["dev"]), load_split(S["test"])
    sm = read_json(resolve_path("benchmark/splits/splits_v2_seed42_manifest.json"))
    p0 = load_yaml(resolve_path("configs/phase10b0_frozen_test.yaml"))["splits"]["test"]["sha256"]
    tsha = sha256_file(resolve_path(S["test"]["path"]))
    res["lists"] = {"test_sha256": tsha, "equals_phase10b0_registration": tsha == p0,
                    "splits_manifest_mentions_test_sha": tsha in str(sm), "dev_n": len(dev_ids), "test_n": len(test_ids)}
    D, T = topcam(bench, dev_ids), topcam(bench, test_ids)
    res["counts"] = {k: {"records": X["records"], "image_pairs": X["pairs"], "unique_topcam_images": len(X["unique_top"]),
                         "records_per_topcam_image": X["records_per_topcam_image"]} for k, X in (("dev", D), ("test", T))}
    # ---- 2. leakage
    dsha_t = {m["sha256"] for m in D["top"]}
    dsha_s = {m["sha256"] for m in D["side"]}
    res["leakage"] = {"shared_sample_ids": len(set(dev_ids) & set(test_ids)),
                      "shared_topcam_sha256": len(dsha_t & {m["sha256"] for m in T["top"]}),
                      "shared_sideview_sha256": len(dsha_s & {m["sha256"] for m in T["side"]}),
                      "shared_any_view_sha256": len((dsha_t | dsha_s) & ({m["sha256"] for m in T["top"]} | {m["sha256"] for m in T["side"]}))}
    thr = int(read_json(bench / "dataset_audit.json")["duplicates"]["near_duplicate_threshold"])
    hd, ht = [], []
    for X, out in ((D, hd), (T, ht)):
        for m in X["unique_top"]:
            with Image.open(data_root / m["path"]) as im:
                out.append(dhash(im))
    Bd = np.stack([bits(h) for h in hd]).astype(np.int16)
    Bt = np.stack([bits(h) for h in ht]).astype(np.int16)
    Dd = (Bt[:, None, :] != Bd[None, :, :]).sum(-1)
    res["leakage"].update({"near_duplicate_threshold": thr, "dhash_bits": int(Bd.shape[1]),
                           "dev_test_topcam_near_duplicate_pairs": int((Dd <= thr).sum()),
                           "dev_test_min_hamming": int(Dd.min()), "dev_test_hamming_p01": float(np.percentile(Dd, 1))})
    groups, npairs = near_groups(ht, thr)
    res["test_near_duplicate_groups"] = {"pairs": npairs, "groups": len(groups), "images_in_groups": sum(len(g) for g in groups),
                                         "group_sizes": dict(Counter(len(g) for g in groups))}
    res["instrument_instances"] = ("not annotated: the v2 split assigns image pairs (duplicate groups kept together) inside every class, so the same "
                                   "physical instrument can appear in dev and test; Stage 3 adds class- and duplicate-group-clustered sensitivity")
    # ---- 3. reference grounding cache
    from surgir_bench.retrieval import frozen_r14 as F
    fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
    rm = read_json(resolve_path("retrieval/phase10b6_dev_v2/grounding_refs/reference_manifest.json"))["images"]
    runs = {"10B.4_A1_pilot": "retrieval/phase10b4_dev_v2/grounding_a1/pilot.json", "10B.6_queries": "retrieval/phase10b6_dev_v2/grounding/pilot.json",
            "10B.6_references": "retrieval/phase10b6_dev_v2/grounding_refs/pilot.json"}
    P = {k: read_json(resolve_path(v)) for k, v in runs.items()}
    fps = {k: v["fingerprint"] for k, v in P.items()}
    refm = read_json(resolve_path("retrieval/phase10b6_dev_v2/trackA/references_manifest.json"))
    res["reference_grounding"] = {
        "manifest_matches_kb": len(rm) == len(fkb.reps) and all(e["rel_path"] == r["file"] and e["sha256"] == sha256_file(fkb.root / r["file"])
                                                                for e, r in zip(rm, fkb.reps)),
        "same_fingerprint": len({str(v) for v in fps.values()}) == 1, "same_prompt_sha256": len({v["prompt_sha256"] for v in P.values()}) == 1,
        "same_generation": len({str(v["generation"]) for v in P.values()}) == 1, "same_normalization": len({v["normalization"] for v in P.values()}) == 1,
        "prompt_sha256": P["10B.6_references"]["prompt_sha256"], "references": len(rm), "reference_fallback": len(refm["fallback"]),
        "pilot_manifest_sha256_matches": P["10B.6_references"]["manifest_sha256"] == sha256_file(resolve_path("retrieval/phase10b6_dev_v2/grounding_refs/reference_manifest.json"))}
    # ---- 4. test query grounding manifest and cache
    RG = __import__("run_phase10b4_grounding")
    fp = P["10B.6_queries"]["fingerprint"]
    cdir = resolve_path(RG.SHARED_CACHE)
    rows, idx = [], []
    for n, m in enumerate(T["unique_top"]):
        with Image.open(data_root / m["path"]) as im:
            W, H = im.size
        e = {"id": f"X{n:03d}", "kind": "query", "root": "dataset", "rel_path": m["path"], "sha256": m["sha256"], "size": [W, H]}
        sid = e["sha256"] if [W, H] == [GR.NORM_SIDE, GR.NORM_SIDE] else GR.sha(f"{e['sha256']}|{GR.NORM_ID}")
        key = GR.cache_key(sid, GR.GENERIC_PROMPT, fp, RG.FROZEN_GEN)
        rows.append(e)
        idx.append({**e, "cached_a1_response": (cdir / key[:2] / f"{key}.json").exists()})
    d = resolve_path(cfg["out_dir"]) / "grounding"
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "query_manifest.json", {"sample": "unique test_v2 TopCam query images (by sha256; opaque ids X000.., questions order)",
                                           "images": rows, "ground_truth_read": False})
    write_json(d / "query_index.json", {"images": idx})
    cached = sum(x["cached_a1_response"] for x in idx)
    lat = [r["latency_ms"] for r in P["10B.6_queries"]["rows"] if not r["cache_hit"] and r["latency_ms"]]
    med = float(np.median(lat))
    res["test_grounding"] = {"unique_topcam_images": len(rows), "sizes": dict(Counter(f"{e['size'][0]}x{e['size'][1]}" for e in rows)),
                             "cached": cached, "new_qwen_calls": len(rows) - cached, "smoke_calls_cached": 8,
                             "latency_ms_median_10B6_queries": round(med, 1),
                             "estimated_wall_min": round((len(rows) - cached) * med / 60000, 1),
                             "estimated_input_tokens": int((len(rows) - cached) * np.median([r["input_tokens"] for r in P["10B.6_queries"]["rows"] if not r["cache_hit"]])),
                             "gpu_peak_mb_10B6": P["10B.6_queries"]["summary"]["gpu_peak_mb"],
                             "manifest_sha256": sha256_file(d / "query_manifest.json")}
    write_json(resolve_path("reports/phase10b7_integrity_audit.json"), res)
    print({k: res[k] for k in ("lists", "counts", "leakage", "test_near_duplicate_groups", "reference_grounding", "test_grounding")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
