#!/usr/bin/env python3
"""Stage-2 retrieval diagnostics on the DEV split: candidate recall without new VLM calls and without ground truth.

  python scripts/retrieval_stage2.py --sample-list benchmark/splits/dev_v2_seed42.json --dataset-root <UFG-SIC root> \
         --e1-run results/E1/local/Qwen3.5-9B/<run_id>
  python scripts/retrieval_stage2.py ... --variants R7 R8                       # no encoding needed
  python scripts/retrieval_stage2.py ... --r10 top_input=roi,rotation=1,gallery=fineg,hub=0
  python scripts/eval_retrieval_stage2.py                                       # evaluation side (reads GT)

All variants build on R2 (per view max per type, then the mean of the two type scores) over the full 94-type space:
  R2-prov  R2 again, with the reference that produced every type score (must equal stage-1 R2; R2 itself is untouched)
  R2-top / R5-top / R6-top   top view only: original / rotation-aware references / safe ROI of the query
  R5   rotation-aware references on the top-view channel (best of 0/90/180/270 per original reference)
  R6   safe ROI crop of the query top view (original pixels; fg_v1 mask + tray holder only place the box)
  R7   the full 901-image SurgIR-KB gallery instead of the 373 FineG representatives (stored vectors, same encoder)
  R8   gallery-based, type-balanced hubness calibration of every reference score (k, lambda fixed in the config)
  R9a  fixed pool of 5: R2's top 4 + E1's answer mapped to a KB type (R2's top 5 if unmapped or already inside)
  R9b  fixed pool of 5: R2's top 3 + best R2 candidate of E1's family + E1's type, deduplicated, filled in R2 order
  R10  a combination given with --r10 (top_input=orig|roi, rotation=0|1, gallery=fineg|full901, hub=0|1, rescue=none|a|b)
Settings come from configs/retrieval_stage2.yaml. Derived images and features are written under <out>/_cache only; the
knowledge bases are read-only. Each variant directory holds rankings.jsonl (every type, best first, plus the reference /
angle that produced each type's score) or pools.jsonl, and config.json (spec, settings, input hashes, encoder,
versions, git commit, self-checks, timings, index size). Refuses test splits; never opens the ground truth.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, stable_hash, utc_now, write_json, write_jsonl)
from surgir_bench.retrieval import diag, stage2  # noqa: E402
from surgir_bench.retrieval.candidates import load_query_vectors  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

VARIANTS = {
    "R2-prov": {"views": "both", "top_input": "orig", "rotation": 0, "gallery": "fineg", "hub": 0},
    "R2-top": {"views": "top", "top_input": "orig", "rotation": 0, "gallery": "fineg", "hub": 0},
    "R5-top": {"views": "top", "top_input": "orig", "rotation": 1, "gallery": "fineg", "hub": 0},
    "R5": {"views": "both", "top_input": "orig", "rotation": 1, "gallery": "fineg", "hub": 0},
    "R6-top": {"views": "top", "top_input": "roi", "rotation": 0, "gallery": "fineg", "hub": 0},
    "R6": {"views": "both", "top_input": "roi", "rotation": 0, "gallery": "fineg", "hub": 0},
    "R7": {"views": "both", "top_input": "orig", "rotation": 0, "gallery": "full901", "hub": 0},
    "R8": {"views": "both", "top_input": "orig", "rotation": 0, "gallery": "fineg", "hub": 1},
    "R9a": {"rescue": "a", "base": "R2"},
    "R9b": {"rescue": "b", "base": "R2"},
}
ORDER = ["R2-prov", "R2-top", "R5-top", "R5", "R6-top", "R6", "R7", "R8", "R9a", "R9b"]


def refuse_test(sl_path: Path, sl) -> None:
    name = str(sl.get("name", "")) if isinstance(sl, dict) else ""
    if name.startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit(f"{rel_to_bench(sl_path)} is a test split: stage-2 retrieval diagnostics run on the dev split only")


def parse_r10(text: str) -> dict:
    kv = dict(x.split("=", 1) for x in text.split(","))
    spec = {"views": "both", "top_input": kv.get("top_input", "orig"), "rotation": int(kv.get("rotation", 0)),
            "gallery": kv.get("gallery", "fineg"), "hub": int(kv.get("hub", 0)), "rescue": kv.get("rescue", "none")}
    if spec["top_input"] not in ("orig", "roi") or spec["gallery"] not in ("fineg", "full901") or spec["rescue"] not in ("none", "a", "b") \
            or spec["rotation"] not in (0, 1) or spec["hub"] not in (0, 1):
        raise SystemExit("--r10 needs top_input=orig|roi,rotation=0|1,gallery=fineg|full901,hub=0|1[,rescue=none|a|b]")
    return spec


class Gallery:
    """References of one gallery: ids, types, stored vectors, and how to open each image exactly as it was encoded."""

    def __init__(self, kind: str, fkb, kb_root: Path):
        self.kind = kind
        if kind == "fineg":
            self.ids = [r["image_id"] for r in fkb.reps]
            self.types = [r["type_id"] for r in fkb.reps]
            self.V = fkb.vectors
            self.files = [fkb.root / r["file"] for r in fkb.reps]
            self.boxes = [None] * len(self.ids)
            self.modality = [r.get("modality") for r in fkb.reps]
            self.meta = {"gallery": "fineg_kb_v1 representatives", "content_hash": fkb.manifest["content_hash"]}
        else:
            vis = kb_root / "data/processed/vision"
            meta = read_json(vis / "meta.json")
            for k in ("model_id", "revision", "image_size", "preprocess_version", "feature"):
                if meta.get(k) != fkb.manifest["encoder"].get(k):
                    raise SystemExit(f"SurgIR-KB global vectors were made with another {k}: {meta.get(k)} != {fkb.manifest['encoder'].get(k)}")
            rows = read_jsonl(vis / "global_rows.jsonl")
            V = np.load(vis / "global_vectors.npy").astype(np.float32)
            keep = [i for i, r in enumerate(rows) if len(r.get("type_ids") or []) == 1]
            self.ids = [rows[i]["image_id"] for i in keep]
            self.types = [rows[i]["type_ids"][0] for i in keep]
            self.V = V[keep]
            self.files = [kb_root / rows[i]["local_path"] for i in keep]
            self.boxes = [rows[i].get("bbox_xyxy") for i in keep]
            self.modality = [rows[i].get("modality") for i in keep]
            pos = {x: i for i, x in enumerate(self.ids)}
            sub = [pos.get(r["image_id"]) for r in fkb.reps]
            if None in sub or float(np.abs(self.V[sub] - fkb.vectors).max()) > 1e-6:
                raise SystemExit("the FineG representatives are not an exact subset of the SurgIR-KB global vectors - not the same feature space")
            self.meta = {"gallery": "SurgIR-KB global views with one type (full)", "global_vectors_sha256": sha256_file(vis / "global_vectors.npy"),
                         "global_rows_sha256": sha256_file(vis / "global_rows.jsonl"), "fineg_subset_check": "exact (max abs diff <= 1e-6)"}
        self.meta.update(n_references=len(self.ids), n_types=len(set(self.types)), ids_sha256=sha256_text("\n".join(self.ids)))

    def image(self, i: int):
        from PIL import Image
        with Image.open(self.files[i]) as im:
            im.load()
            im = im.copy()
        b = self.boxes[i]
        return im.crop(tuple(int(round(x)) for x in b)) if b else im


class Features:
    """Derived features (rotations, ROI crops) encoded once with the frozen KB encoder and cached under <out>/_cache."""

    def __init__(self, a, kb_root: Path, encoder_manifest: dict):
        self.a, self.kb_root, self.enc_manifest = a, kb_root, encoder_manifest
        self.cache = resolve_path(a.out) / "_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self._enc = None

    def encoder(self):
        if self._enc is None:
            from surgir_bench.retrieval.part_encoder import KBPartEncoder
            self._enc = KBPartEncoder(self.kb_root, self.enc_manifest, self.a.model_path, self.a.device).load()
        return self._enc

    def rotations(self, gal: Gallery, angles: list[int]) -> tuple[np.ndarray, list[dict], dict]:
        key = stable_hash({"v": stage2.ROT_VERSION, "angles": angles, "ids": gal.meta["ids_sha256"], "enc": self.enc_manifest})[:16]
        npz, idx_path, info_path = (self.cache / f"rot_{gal.kind}_{key}{ext}" for ext in (".npz", "_index.jsonl", ".json"))
        if npz.exists():
            return np.load(npz)["V"], read_jsonl(idx_path), read_json(info_path)
        t0 = time.perf_counter()
        enc, vecs, index = self.encoder(), [], []
        batch = []
        for i in range(len(gal.ids)):
            im = gal.image(i)
            h = sha256_file(gal.files[i])
            for a_ in angles:
                batch.append(stage2.rotate(im, a_))
                index.append({"feature_id": len(index), "original_image_id": gal.ids[i], "instrument_type_id": gal.types[i],
                              "rotation_angle": a_, "original_image_hash": h, "crop_box": gal.boxes[i],
                              "preprocessing_version": f"{self.enc_manifest['preprocess_version']}+{stage2.ROT_VERSION}"})
            if len(batch) >= 64:
                vecs.append(enc.encode(batch))
                batch = []
        if batch:
            vecs.append(enc.encode(batch))
        V = np.concatenate(vecs).astype(np.float32)
        zero = V[[k for k, r in enumerate(index) if r["rotation_angle"] == 0]]
        cos0 = np.sum(zero * gal.V, axis=1)
        info = {"version": stage2.ROT_VERSION, "angles": angles, "n_features": len(index), "n_references": len(gal.ids),
                "encode_s": round(time.perf_counter() - t0, 2), "index_bytes": int(V.nbytes), "encoder": self.encoder().identity(),
                "selfcheck_0deg_vs_stored": {"min_cosine": round(float(cos0.min()), 6), "mean_cosine": round(float(cos0.mean()), 6)}}
        if cos0.min() < 0.995:
            raise RuntimeError(f"0-degree re-encoding does not reproduce the stored gallery vectors: {info['selfcheck_0deg_vs_stored']}")
        np.savez(npz, V=V)
        write_jsonl(idx_path, index)
        write_json(info_path, info)
        return V, index, info

    def roi(self, questions: list[dict], dataset_root: Path, settings: dict, qv_top: np.ndarray) -> tuple[np.ndarray, dict]:
        from PIL import Image
        from surgir_bench.retrieval.foreground import FG_VERSION, query_mask
        ids = [q["sample_id"] for q in questions]
        key = stable_hash({"v": stage2.ROI_VERSION, "fg": FG_VERSION, "s": settings, "ids": ids, "enc": self.enc_manifest})[:16]
        npz, info_path = self.cache / f"roi_{key}.npz", self.cache / f"roi_{key}.json"
        if npz.exists():
            return np.load(npz)["V"], read_json(info_path)
        crops_dir = self.cache / "roi_crops"
        crops_dir.mkdir(exist_ok=True)
        t0 = time.perf_counter()
        crops, boxes = [], {}
        for q in questions:
            meta = next(i for i in q["images"] if i["view"] == "topCam")
            path = dataset_root / meta["path"]
            if meta.get("sha256") and sha256_file(path) != meta["sha256"]:
                raise SystemExit(f"image does not match the benchmark: {meta['path']}")
            with Image.open(path) as im:
                im.load()
                im = im.convert("RGB")
            hp = {k: settings[k] for k in ("margin", "min_area", "max_area")}
            crop, info = stage2.safe_roi(im, query_mask(im, "topCam"), holder=stage2.holder_mask(im, settings.get("holder")), **hp)
            boxes[q["sample_id"]] = info
            crops.append(crop)
            th = crop.copy()
            th.thumbnail((320, 320))
            th.save(crops_dir / f"{q['sample_id']}__topCam.jpg", quality=85)
        V = self.encoder().encode(crops).astype(np.float32)
        info = {"version": stage2.ROI_VERSION, "fg_mask": FG_VERSION, "settings": settings, "boxes": boxes,
                "status": {s: sum(1 for b in boxes.values() if b["status"] == s) for s in ("ok", "fallback_full_image")},
                "encode_s": round(time.perf_counter() - t0, 2), "index_bytes": int(V.nbytes), "encoder": self.encoder().identity()}
        fb = [i for i, q in enumerate(questions) if boxes[q["sample_id"]]["status"] != "ok"]
        if fb:                                         # a fallback crop is the full image: it must reproduce the cached vector
            info["fallback_selfcheck_min_cosine"] = round(float(min(V[i] @ qv_top[i] for i in fb)), 6)
        np.savez(npz, V=V)
        write_json(info_path, info)
        return V, info


def visual_scores(spec: dict, ctx: dict) -> tuple[np.ndarray, dict, dict]:
    """-> (scores [queries, types], per-variant detail arrays for the top-20 provenance, extra config)."""
    gal: Gallery = ctx["galleries"][spec["gallery"]]
    types = ctx["types"]
    q_top = ctx["roi"](spec) if spec["top_input"] == "roi" else ctx["Q"]["topCam"]
    q_side = ctx["Q"]["sideView"]
    extra, build_s, index_bytes = {}, 0.0, int(gal.V.nbytes)
    h = None
    if spec["hub"]:
        hp = ctx["settings"]["hubness"]
        t0 = time.perf_counter()
        h = stage2.hubness(gal.V, gal.types, int(hp["k"]))
        build_s += time.perf_counter() - t0
        extra["hubness"] = {"k": hp["k"], "lambda": hp["lambda"], "h_mean": round(float(h.mean()), 4), "h_max": round(float(h.max()), 4)}
    angle = None
    if spec["rotation"]:
        Vr, index, rinfo = ctx["rotations"](gal)          # cached or encoded here, before the ranking is timed
    t0 = time.perf_counter()
    if spec["rotation"]:
        n_ang = len(ctx["settings"]["rotation"]["angles"])
        S_rot = (q_top @ Vr.T).reshape(len(q_top), len(gal.ids), n_ang)
        S_top, a_idx = stage2.rotation_max(S_rot)
        angle = np.array(ctx["settings"]["rotation"]["angles"])[a_idx]
        S_top0 = S_rot[:, :, ctx["settings"]["rotation"]["angles"].index(0)]
        extra["rotation"] = {k: rinfo[k] for k in ("version", "angles", "n_features", "n_references", "selfcheck_0deg_vs_stored")}
        build_s += rinfo["encode_s"]
        index_bytes += rinfo["index_bytes"]
    else:
        S_top = q_top @ gal.V.T
        S_top0 = None
    S_side = q_side @ gal.V.T
    if h is not None:
        lam = float(ctx["settings"]["hubness"]["lambda"])
        S_top, S_side = stage2.calibrate(S_top, h, lam), stage2.calibrate(S_side, h, lam)
        if S_top0 is not None:
            S_top0 = stage2.calibrate(S_top0, h, lam)
    _, T_top = diag.type_max(S_top, gal.types, types)
    if spec["views"] == "top":
        scores = T_top
    else:
        _, T_side = diag.type_max(S_side, gal.types, types)
        scores = (T_top + T_side) / 2.0
    rank_s = time.perf_counter() - t0
    det = {"gal": gal, "S_top": S_top, "S_side": S_side, "angle": angle, "S_top0": S_top0}
    if spec["top_input"] == "roi":
        extra["roi"] = {k: ctx["roi_info"][k] for k in ("version", "fg_mask", "settings", "status")}
        build_s += ctx["roi_info"]["encode_s"]
    return scores, det, {"extra": extra, "feature_build_s": round(build_s, 2), "index_bytes": index_bytes, "ranking_s": rank_s}


def provenance(det: dict, i: int, t: str) -> dict:
    gal = det["gal"]
    r = [k for k, x in enumerate(gal.types) if x == t]
    kt = r[int(np.argmax(det["S_top"][i, r]))]
    ks = r[int(np.argmax(det["S_side"][i, r]))]
    out = {"top_ref": gal.ids[kt], "top_score": round(float(det["S_top"][i, kt]), 6), "side_ref": gal.ids[ks],
           "side_score": round(float(det["S_side"][i, ks]), 6)}
    if det["angle"] is not None:
        out["top_angle"] = int(det["angle"][i, kt])
        k0 = r[int(np.argmax(det["S_top0"][i, r]))]
        out["top_ref_0deg"], out["top_score_0deg"] = gal.ids[k0], round(float(det["S_top0"][i, k0]), 6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True, help="the DEV split (test splits are refused)")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]), help="UFG-SIC root (ROI variants)")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--query-vectors", default="retrieval/fineg_kb_v1__mean/query_vectors.npz")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB root")
    ap.add_argument("--e1-run", help="finished E1 run directory (R9 reads its predictions.jsonl only)")
    ap.add_argument("--config", default="configs/retrieval_stage2.yaml")
    ap.add_argument("--model-path", help="local DINOv2 snapshot (default: Hugging Face cache, local files only)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--variants", nargs="*", default=ORDER, choices=list(VARIANTS))
    ap.add_argument("--r10", help="R10 spec, e.g. top_input=roi,rotation=1,gallery=fineg,hub=0,rescue=none")
    ap.add_argument("--r10-name", default="R10")
    ap.add_argument("--out", default="retrieval/diag_dev_v2")
    a = ap.parse_args()

    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    bench = resolve_path(a.benchmark_root)
    bm = read_json(bench / "benchmark_manifest.json")
    allq = {q["sample_id"]: q for q in read_jsonl(bench / "questions.jsonl")}       # questions only, never the ground truth
    questions = [allq[s] for s in ids]
    cfg_path = resolve_path(a.config)
    settings = load_yaml(cfg_path)
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    qv, idx, qv_meta = load_query_vectors(resolve_path(a.query_vectors), fkb.manifest, bm["files"]["questions.jsonl"]["sha256"])
    kb_root = resolve_path(a.kb_root)
    types = sorted({r["type_id"] for r in fkb.reps})
    out = resolve_path(a.out)
    feats = Features(a, kb_root, fkb.manifest["encoder"])
    rot_cache: dict[str, tuple] = {}
    roi_state: dict = {}

    class Lazy(dict):
        def __missing__(self, k):
            self[k] = Gallery(k, fkb, kb_root)
            return self[k]
    galleries = Lazy()

    def rotations(gal):
        if gal.kind not in rot_cache:
            rot_cache[gal.kind] = feats.rotations(gal, list(settings["rotation"]["angles"]))
        return rot_cache[gal.kind]

    def roi(spec):
        if "V" not in roi_state:
            if not a.dataset_root:
                raise SystemExit("ROI variants need --dataset-root")
            roi_state["V"], roi_state["info"] = feats.roi(questions, resolve_path(a.dataset_root), dict(settings["roi"]),
                                                          np.stack([qv["topCam"][idx[s]] for s in ids]))
            ctx["roi_info"] = roi_state["info"]
        return roi_state["V"]

    ctx = {"galleries": galleries, "types": types, "settings": settings, "rotations": rotations, "roi": roi,
           "Q": {v: np.stack([qv[v][idx[s]] for s in ids]) for v in ("topCam", "sideView")}}
    git = {k: v for k, v in git_info().items() if k != "dirty_files"}
    base_inputs = {"sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name") if isinstance(sl, dict) else None,
                                   "n": len(ids), "sha256": sha256_file(sl_path)},
                   "questions_sha256": bm["files"]["questions.jsonl"]["sha256"], "query_vectors": qv_meta, "encoder": fkb.manifest["encoder"],
                   "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"]},
                   "settings_file": {"path": rel_to_bench(cfg_path), "sha256": sha256_file(cfg_path)}}
    specs = {v: VARIANTS[v] for v in a.variants}
    if a.r10:
        specs[a.r10_name] = parse_r10(a.r10)

    namer, e1 = None, None
    for name, spec in specs.items():
        t_start = time.perf_counter()
        cfg = {"stage": "retrieval_diag_stage2", "variant": name, "spec": spec, "settings": settings, "created_at": utc_now(), "git": git,
               "inputs": dict(base_inputs), "ground_truth_read": False, "vlm_calls": 0, "type_space": len(types)}
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        visual_spec = spec if "views" in spec else None
        if spec.get("rescue", "none") != "none":
            if visual_spec is None:                    # R9a / R9b: on top of a stored visual ranking
                base_rows = {r["sample_id"]: r["ranking"] for r in read_jsonl(out / spec["base"] / "rankings.jsonl")}
                visual = [base_rows[s] for s in ids]
                cfg["inputs"]["visual_base"] = {"variant": spec["base"], "sha256": sha256_file(out / spec["base"] / "rankings.jsonl")}
            if namer is None:
                namer, e1 = load_e1(a, ids, bm, fkb, kb_root, types)
            cfg["inputs"]["e1"] = e1["meta"]
        if visual_spec is not None:
            scores, det, run = visual_scores(visual_spec, ctx)
            cfg["inputs"]["gallery"] = det["gal"].meta
            cfg.update(run.pop("extra"))
            rows = diag.rankings(scores, types, ids)
            for i, r in enumerate(rows):
                r["provenance"] = {t: provenance(det, i, t) for t in r["ranking"]}
            visual = [r["ranking"] for r in rows]
            write_jsonl(d / "rankings.jsonl", rows)
            cfg["timing"] = {"ranking_ms_per_sample": round(1000 * run["ranking_s"] / len(ids), 3), "feature_build_s": run["feature_build_s"]}
            cfg["index_bytes"] = run["index_bytes"]
        if spec.get("rescue", "none") != "none":
            fam_of = {t: (fkb.descriptions.get(t) or {}).get("family") for t in types}
            pools = []
            pool_cfg = settings["rescue"]
            for i, s in enumerate(ids):
                p = e1["by_id"][s]
                if spec["rescue"] == "a":
                    pool = stage2.rescue_type(visual[i], p["type"], int(pool_cfg["pool_size"]))
                else:
                    pool = stage2.rescue_family_type(visual[i], p["type"], p["family"], fam_of, int(pool_cfg["pool_size"]),
                                                     int(pool_cfg["visual_slots_family_type"]))
                pools.append({"sample_id": s, "pool": pool, "e1": p})
            write_jsonl(d / "pools.jsonl", pools)
            cfg["pool_only"] = visual_spec is None
            cfg["e1_mapping"] = e1["summary"]
        cfg.setdefault("timing", {})["total_s"] = round(time.perf_counter() - t_start, 2)
        write_json(d / "config.json", cfg)
        print(f"{name}: {len(ids)} samples -> {rel_to_bench(d)}  {cfg['timing']}")
    return 0


def load_e1(a, ids, bm, fkb, kb_root: Path, types):
    """E1's cached answers (predictions.jsonl only - no evaluated results) mapped with the SurgIR-KB taxonomy."""
    if not a.e1_run:
        raise SystemExit("R9 needs --e1-run (a finished E1 run); no model is called")
    run = resolve_path(a.e1_run)
    meta = read_json(run / "experiment_metadata.json")
    problems = []
    if meta.get("experiment_id") != "E1":
        problems.append("not an E1 run")
    if (meta.get("benchmark") or {}).get("questions_sha256") != bm["files"]["questions.jsonl"]["sha256"]:
        problems.append("questions_sha256 differs from the current benchmark")
    if meta.get("input_mode") != "dual_view":
        problems.append(f"input_mode {meta.get('input_mode')}")
    preds = {r["sample_id"]: r for r in read_jsonl(run / "predictions.jsonl", tolerant=True)}
    missing = [s for s in ids if s not in preds or preds[s].get("status") != "success"]
    if missing:
        problems.append(f"{len(missing)} dev samples without a successful answer")
    if problems:
        raise SystemExit("E1 cache not usable for R9: " + "; ".join(problems))
    namer = stage2.KBNamer(load_yaml(kb_root / "configs/taxonomy.yaml"), fkb.descriptions, set(types))
    by_id, how_t, how_f = {}, {}, {}
    for s in ids:
        pr = preds[s].get("prediction") or {}
        t, ht = namer.type_of(pr.get("L2"))
        f, hf = namer.family_of(pr.get("L2"), pr.get("L1"))
        by_id[s] = {"L1": pr.get("L1"), "L2": pr.get("L2"), "type": t, "type_how": ht, "family": f, "family_how": hf}
        how_t[ht] = how_t.get(ht, 0) + 1
        how_f[hf] = how_f.get(hf, 0) + 1
    m = meta.get("model") or {}
    e1_meta = {"run": rel_to_bench(run), "run_id": meta.get("run_id"), "model": m.get("name"), "thinking": (m.get("thinking") or {}).get("effective"),
               "do_sample": (meta.get("generation") or {}).get("do_sample"), "prompt_version": (meta.get("prompt") or {}).get("version"),
               "transformers": ((meta.get("runtime") or {}).get("packages") or {}).get("transformers"),
               "predictions_sha256": sha256_file(run / "predictions.jsonl"), "mapping": "SurgIR-KB configs/taxonomy.yaml + KB names/aliases",
               "taxonomy_sha256": sha256_file(kb_root / "configs/taxonomy.yaml")}
    summary = {"type_mapping": how_t, "family_mapping": how_f, "n": len(ids),
               "type_mapped": sum(1 for v in by_id.values() if v["type"]), "family_mapped": sum(1 for v in by_id.values() if v["family"])}
    return namer, {"by_id": by_id, "meta": e1_meta, "summary": summary}


if __name__ == "__main__":
    sys.exit(main())
