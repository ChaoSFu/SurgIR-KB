#!/usr/bin/env python3
"""Stage-1 retrieval diagnostics on the DEV split: full KB-type rankings for R0-R4, no VLM call, no ground truth.

  python scripts/retrieval_diag.py --sample-list benchmark/splits/dev_v2_seed42.json --dataset-root <UFG-SIC root>
  python scripts/retrieval_diag.py --sample-list ... --variants R0 R2 R2-rrf R3          # no encoding needed
  python scripts/retrieval_diag.py --sample-list ... --dataset-root ... --r4 fg=top,fusion=type_mean,side=global
  python scripts/eval_retrieval_diag.py --diag-dir retrieval/diag_dev_v2               # evaluation side (reads GT)

Variants (same frozen DINOv2-base, same 373 FineG representative images, read-only KBs):
  R0      original: cached query vectors, per-reference mean of the two views, max per type (the E3 / E4 ranking)
  R1      foreground: query views and references cropped to the instrument (retrieval/foreground.py), white
          background; R0's scoring and fusion unchanged.        R1-top: foreground on the top view only
  R2      view-decoupled: max per type in each view, then the mean of the two type scores.  R2-rrf: rank fusion
  R3      global + part: top view vs whole-instrument references, side view vs the official part close-ups of the
          E4 package where the type has them (else its side-view global score); per-query z-scores averaged.
          The two channel rankings are stored too (independent channels and their union are scored by the evaluator).
  R4      a combination given with --r4 (fg=none|top|both; side=global with fusion=ref_mean|type_mean|type_rrf, or side=part),
          chosen after R1-R3 from mechanisms with a clear gain.
Every variant directory holds rankings.jsonl (every type, best first), config.json (spec, inputs and their hashes,
encoder, foreground version, git commit, self-checks, timings). Refuses test splits.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, stable_hash, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag  # noqa: E402
from surgir_bench.retrieval.candidates import load_query_vectors, rank_types  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

VARIANTS = {
    "R0": {"fg": "none", "fusion": "ref_mean", "side": "global"},
    "R1": {"fg": "both", "fusion": "ref_mean", "side": "global"},
    "R1-top": {"fg": "top", "fusion": "ref_mean", "side": "global"},
    "R2": {"fg": "none", "fusion": "type_mean", "side": "global"},
    "R2-rrf": {"fg": "none", "fusion": "type_rrf", "side": "global"},
    "R3": {"fg": "none", "fusion": "z_hybrid", "side": "part"},
}
BASIC = ["R0", "R1", "R1-top", "R2", "R2-rrf", "R3"]


def parse_spec(text: str) -> dict:
    spec = dict(kv.split("=", 1) for kv in text.split(","))
    if spec.get("side") == "part":
        spec.setdefault("fusion", "z_hybrid")
    ok_fusion = spec.get("fusion") == "z_hybrid" if spec.get("side") == "part" else spec.get("fusion") in diag.FUSIONS
    if spec.get("fg") not in ("none", "top", "both") or spec.get("side") not in ("global", "part") or not ok_fusion:
        raise SystemExit("--r4 needs fg=none|top|both and side=global with fusion=ref_mean|type_mean|type_rrf, or side=part (z_hybrid fusion)")
    return spec


def refuse_test(sl_path: Path, sl: dict) -> None:
    name = str(sl.get("name", "")) if isinstance(sl, dict) else ""
    if name.startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit(f"{rel_to_bench(sl_path)} is a test split: stage-1 retrieval diagnostics run on the dev split only")


def load_images(questions: list[dict], dataset_root: Path, view: str):
    from PIL import Image
    out = []
    for q in questions:
        im_meta = next(i for i in q["images"] if i["view"] == view)
        path = dataset_root / im_meta["path"]
        if im_meta.get("sha256") and sha256_file(path) != im_meta["sha256"]:
            raise SystemExit(f"image does not match the benchmark: {im_meta['path']}")
        with Image.open(path) as im:
            im.load()
            out.append(im.copy())
    return out


class Encoded:
    """Foreground vectors for the query views and the FineG references, cached under <out>/_cache."""

    def __init__(self, a, questions, fkb, qv, idx, kb_root):
        self.a, self.questions, self.fkb, self.qv, self.idx, self.kb_root = a, questions, fkb, qv, idx, kb_root
        self.vec, self.info, self.timing, self.selfcheck = None, None, {}, None

    def get(self):
        if self.vec is not None:
            return self.vec
        from surgir_bench.retrieval.foreground import FG_VERSION, PARAMS, foreground
        key = stable_hash({"fg": FG_VERSION, "params": PARAMS, "enc": self.fkb.manifest["encoder"], "kb": self.fkb.manifest["content_hash"],
                           "ids": [q["sample_id"] for q in self.questions]})[:16]
        cache = Path(self.a.out) / "_cache" / f"fg_{FG_VERSION}_{key}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            self.vec = {k: z[k] for k in ("topCam", "sideView", "refs")}
            self.info = read_json(cache.with_suffix(".json"))
            self.timing, self.selfcheck = self.info["timing"], self.info["selfcheck"]
            return self.vec
        if not self.a.dataset_root:
            raise SystemExit("foreground variants need --dataset-root (the UFG-SIC images)")
        from PIL import Image
        from surgir_bench.retrieval.part_encoder import KBPartEncoder
        enc = KBPartEncoder(self.kb_root, self.fkb.manifest["encoder"], self.a.model_path, self.a.device).load()
        root = resolve_path(self.a.dataset_root)
        crops_dir = cache.parent / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        vec, info = {}, {"queries": {}, "refs": {}}
        # self-check: the same encoder path must reproduce the validated caches on original images
        orig = load_images(self.questions[:4], root, "topCam")
        v = enc.encode(orig)
        q_cos = [float(x @ self.qv["topCam"][self.idx[q["sample_id"]]]) for x, q in zip(v, self.questions[:4])]
        ref_ims = []
        for r in self.fkb.reps[:3]:
            with Image.open(self.fkb.root / r["file"]) as im:
                im.load()
                ref_ims.append(im.copy())
        r_cos = [float(x @ y) for x, y in zip(enc.encode(ref_ims), self.fkb.vectors[:3])]
        self.selfcheck = {"query_min_cosine": round(min(q_cos), 6), "reference_min_cosine": round(min(r_cos), 6), "required": 0.995}
        if min(q_cos + r_cos) < 0.995:
            raise RuntimeError(f"encoder self-check failed: {self.selfcheck}")
        for view in ("topCam", "sideView"):
            t0 = time.perf_counter()
            ims = load_images(self.questions, root, view)
            crops = []
            for q, im in zip(self.questions, ims):
                c, ci = foreground(im, "query", view)
                info["queries"][f"{q['sample_id']}|{view}"] = ci
                crops.append(c)
                th = c.copy()
                th.thumbnail((256, 256))
                th.save(crops_dir / f"{q['sample_id']}__{view}.jpg", quality=85)
            vec[view] = enc.encode(crops)
            self.timing[f"encode_{view}_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        crops = []
        for r in self.fkb.reps:
            with Image.open(self.fkb.root / r["file"]) as im:
                im.load()
                c, ci = foreground(im.copy(), "reference")
            info["refs"][r["image_id"]] = ci
            crops.append(c)
        vec["refs"] = enc.encode(crops)
        self.timing["encode_refs_s"] = round(time.perf_counter() - t0, 2)
        self.timing["n_query_images"], self.timing["n_reference_images"] = 2 * len(self.questions), len(self.fkb.reps)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **vec)
        st = Counter(v["status"] for v in info["queries"].values())
        info.update(fg_version=FG_VERSION, params=PARAMS, encoder=enc.identity(), selfcheck=self.selfcheck, timing=self.timing,
                    query_status=dict(st), ref_status=dict(Counter(v["status"] for v in info["refs"].values())))
        write_json(cache.with_suffix(".json"), info)
        self.vec, self.info = vec, info
        return vec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True, help="the DEV split (test splits are refused)")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]), help="UFG-SIC root (foreground variants)")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--query-vectors", default="retrieval/fineg_kb_v1__mean/query_vectors.npz")
    ap.add_argument("--e4-kb", default="knowledge/e4_kb_v1")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB root (encoder)")
    ap.add_argument("--model-path", help="local DINOv2 snapshot (default: Hugging Face cache, local files only)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--variants", nargs="+", default=BASIC, choices=list(VARIANTS))
    ap.add_argument("--r4", help="R4 spec, e.g. fg=top,fusion=type_mean,side=part")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--out", default="retrieval/diag_dev_v2")
    a = ap.parse_args()

    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    bench = resolve_path(a.benchmark_root)
    bm = read_json(bench / "benchmark_manifest.json")
    allq = {q["sample_id"]: q for q in read_jsonl(bench / "questions.jsonl")}          # questions only, never the ground truth
    missing = [s for s in ids if s not in allq]
    if missing:
        raise SystemExit(f"unknown sample ids: {missing[:5]}")
    questions = [allq[s] for s in ids]
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    qv, idx, qv_meta = load_query_vectors(resolve_path(a.query_vectors), fkb.manifest, bm["files"]["questions.jsonl"]["sha256"])
    kb_root = resolve_path(a.kb_root)
    ref_types = [r["type_id"] for r in fkb.reps]
    types = sorted(set(ref_types))
    Q = {v: np.stack([qv[v][idx[s]] for s in ids]) for v in ("topCam", "sideView")}
    G = fkb.vectors
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = Encoded(a, questions, fkb, qv, idx, kb_root)
    e4 = None
    specs = {v: VARIANTS[v] for v in a.variants}
    if a.r4:
        specs["R4"] = parse_spec(a.r4)
    git = {k: v for k, v in git_info().items() if k != "dirty_files"}
    base_inputs = {"sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name") if isinstance(sl, dict) else None,
                                   "n": len(ids), "sha256": sha256_file(sl_path)},
                   "questions_sha256": bm["files"]["questions.jsonl"]["sha256"], "benchmark_content_hash": bm.get("content_hash"),
                   "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"], "n_references": len(fkb.reps),
                                "n_types": len(types)},
                   "query_vectors": qv_meta, "encoder": fkb.manifest["encoder"]}

    for name, spec in specs.items():
        t_start = time.perf_counter()
        cfg = {"stage": "retrieval_diag_stage1", "variant": name, "spec": spec, "created_at": utc_now(), "git": git,
               "inputs": dict(base_inputs), "ground_truth_read": False, "vlm_calls": 0}
        if spec["fg"] != "none":
            vec = enc.get()
            q_top, g_top = vec["topCam"], vec["refs"]
            q_side, g_side = (vec["sideView"], vec["refs"]) if spec["fg"] == "both" else (Q["sideView"], G)
            cfg["foreground"] = {k: enc.info[k] for k in ("fg_version", "params", "query_status", "ref_status")}
            cfg["selfcheck"], cfg["encode_timing"] = enc.selfcheck, enc.timing
        else:
            q_top, g_top, q_side, g_side = Q["topCam"], G, Q["sideView"], G
        t0 = time.perf_counter()
        S_top, S_side = q_top @ g_top.T, q_side @ g_side.T
        channels = None
        if spec["side"] == "part":
            if e4 is None:
                from surgir_bench.knowledge.e4_kb import load_e4_kb
                e4 = load_e4_kb(resolve_path(a.e4_kb))
                write_json(out / "part_audit.json", part_audit(e4, types))
            part_types = [r["type_id"] for r in e4.part_refs]
            _, T_top = diag.type_max(S_top, ref_types, types)
            _, T_sg = diag.type_max(S_side, ref_types, types)
            _, T_sp = diag.type_max(q_side @ e4.part_vectors.T, part_types, types)
            scores, _ = diag.part_hybrid(T_top, T_sg, T_sp)
            channels = {"top_global": T_top, "side_part": T_sp, "side_global": T_sg}
            cfg["inputs"]["e4_kb"] = {"id": e4.manifest["e4_kb_id"], "content_hash": e4.manifest["content_hash"],
                                      "n_part_references": len(e4.part_refs)}
            cfg["fusion_note"] = "per-query z-scores of the top-view global channel and the side channel (part where covered, else global), averaged"
        else:
            _, scores = diag.fuse_views(S_top, S_side, ref_types, spec["fusion"], a.rrf_k, types)
        rows = diag.rankings(scores, types, ids)
        if channels:
            for i, r in enumerate(rows):
                r["channels"] = {k: diag.order(v[i], types) for k, v in channels.items()}
        rank_s = time.perf_counter() - t0
        if name == "R0":                                  # R0 must reproduce the ranking E3 / E4 use
            ref = [[e["type_id"] for e in rank_types(Q["topCam"][i], Q["sideView"][i], G, ref_types, "mean")["fused"]] for i in range(len(ids))]
            same = sum(r["ranking"] == o for r, o in zip(rows, ref))
            cfg["reproduces_candidates_rank_types_mean"] = f"{same}/{len(ids)}"
            if same != len(ids):
                raise RuntimeError(f"R0 does not reproduce retrieval/candidates.rank_types: {same}/{len(ids)}")
        cfg["timing"] = {"ranking_s": round(rank_s, 4), "ranking_ms_per_sample": round(1000 * rank_s / len(ids), 3),
                         "total_s": round(time.perf_counter() - t_start, 2)}
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(d / "rankings.jsonl", rows)
        write_json(d / "config.json", cfg)
        print(f"{name}: {len(rows)} rankings over {len(types)} types -> {rel_to_bench(d)}  ({cfg['timing']['ranking_ms_per_sample']} ms/sample)")
    return 0


def part_audit(e4, gallery_types: list[str]) -> dict:
    """KB side only: what the part references are, which types they belong to and how they overlap the gallery."""
    refs = e4.part_refs
    by_type = Counter(r["type_id"] for r in refs)
    gal = set(gallery_types)
    names = Counter(n for r in refs for n in (r.get("part_names") or ["(none)"]))
    return {"n_part_references": len(refs), "n_types": len(by_type), "types_in_gallery": len(set(by_type) & gal),
            "types_not_in_gallery": sorted(set(by_type) - gal), "gallery_types_without_part_reference": len(gal - set(by_type)),
            "refs_per_type": {"min": min(by_type.values()), "median": float(np.median(list(by_type.values()))), "max": max(by_type.values())},
            "part_names": dict(names.most_common()), "modality": dict(Counter(r.get("modality") for r in refs)),
            "link_verified": sum(bool(r.get("link_verified")) for r in refs),
            "with_documented_attributes": sum(bool(r.get("documents_attributes")) for r in refs),
            "image_roles": dict(Counter(r.get("image_role") for r in refs))}


if __name__ == "__main__":
    sys.exit(main())
