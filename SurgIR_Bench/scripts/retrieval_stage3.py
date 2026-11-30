#!/usr/bin/env python3
"""Stage-3 retrieval diagnostics on the DEV split: other frozen encoders and image-to-text retrieval (no GT, no VLM).

  python scripts/retrieval_stage3.py --sample-list benchmark/splits/dev_v2_seed42.json --dataset-root <UFG-SIC root>
  python scripts/retrieval_stage3.py ... --variants R12a R13 --dinov3-path <local DINOv3 snapshot>
  python scripts/retrieval_stage3.py ... --variants --r14-visual R6          # conditional R14: visual + text RRF
  python scripts/eval_retrieval_stage3.py                                     # evaluation side (reads GT)

  R11a / R11b  DINOv3 ViT-B/16, R2 view-decoupled fusion / + R5 rotation-aware references on the top view
  R12a / R12b  SigLIP2 Base (patch16-384) image-to-image, same two settings
  R13          SigLIP2 image-to-text: top view and side view against one text embedding per KB type, built from the
               SurgIR-KB type cards and verified aliases by fixed templates (retrieval/type_text.py), fused like R2
  R14          equal-weight reciprocal-rank fusion of one visual ranking (--r14-visual) and R13 (only when R13 recovers
               types the visual ranking misses; decided on the evaluation side)
The gallery is the 373 FineG representatives over all 94 types. Encoders load local files only; a variant whose
weights are missing is recorded as blocked (config.json, no rankings) and nothing is downloaded. Features are cached
under <out>/_cache/stage3. Refuses test splits; never opens the ground truth.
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
from surgir_bench.retrieval import diag, stage2, type_text  # noqa: E402
from surgir_bench.retrieval.encoders import l2n, make_encoder  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

VARIANTS = {
    "R11a": {"encoder": "dinov3", "task": "image", "rotation": 0},
    "R11b": {"encoder": "dinov3", "task": "image", "rotation": 1},
    "R12a": {"encoder": "siglip2", "task": "image", "rotation": 0},
    "R12b": {"encoder": "siglip2", "task": "image", "rotation": 1},
    "R13": {"encoder": "siglip2", "task": "text"},
}
ORDER = list(VARIANTS)


def refuse_test(sl_path: Path, sl) -> None:
    name = str(sl.get("name", "")) if isinstance(sl, dict) else ""
    if name.startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit(f"{rel_to_bench(sl_path)} is a test split: stage-3 retrieval diagnostics run on the dev split only")


class Cache:
    def __init__(self, out: Path):
        self.dir = out / "_cache" / "stage3"
        self.dir.mkdir(parents=True, exist_ok=True)

    def get(self, name: str, key_obj, build):
        key = stable_hash(key_obj)[:16]
        npz, info = self.dir / f"{name}_{key}.npz", self.dir / f"{name}_{key}.json"
        if npz.exists():
            return np.load(npz)["V"], read_json(info)
        t0 = time.perf_counter()
        V, meta = build()
        meta = {**meta, "encode_s": round(time.perf_counter() - t0, 2), "index_bytes": int(V.nbytes), "shape": list(V.shape)}
        np.savez(npz, V=V)
        write_json(info, meta)
        return V, meta


def rrf(rank_a: list[str], rank_b: list[str], types: list[str], k: int) -> np.ndarray:
    pa = {t: i + 1 for i, t in enumerate(rank_a)}
    pb = {t: i + 1 for i, t in enumerate(rank_b)}
    big = len(types) + 1
    return np.array([1.0 / (k + pa.get(t, big)) + 1.0 / (k + pb.get(t, big)) for t in types])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", required=True, help="the DEV split (test splits are refused)")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."), help="SurgIR-KB root (type cards)")
    ap.add_argument("--config", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--dinov3-path", help="local DINOv3 snapshot (overrides the config)")
    ap.add_argument("--siglip2-path", help="local SigLIP2 snapshot (overrides the config)")
    ap.add_argument("--variants", nargs="*", default=ORDER, choices=ORDER)
    ap.add_argument("--r14-visual", help="visual variant directory fused with R13 into R14 (e.g. R6)")
    ap.add_argument("--out", default="retrieval/diag_dev_v2")
    a = ap.parse_args()

    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    bench = resolve_path(a.benchmark_root)
    bm = read_json(bench / "benchmark_manifest.json")
    allq = {q["sample_id"]: q for q in read_jsonl(bench / "questions.jsonl")}          # questions only, never the ground truth
    questions = [allq[s] for s in ids]
    settings = load_yaml(resolve_path(a.config))
    if a.dinov3_path:
        settings["encoders"]["dinov3"]["model_path"] = a.dinov3_path
    if a.siglip2_path:
        settings["encoders"]["siglip2"]["model_path"] = a.siglip2_path
    fkb = load_fineg_kb(resolve_path(a.fineg_kb))
    kb_root = resolve_path(a.kb_root)
    ref_ids = [r["image_id"] for r in fkb.reps]
    ref_types = [r["type_id"] for r in fkb.reps]
    types = sorted(set(ref_types))
    out = resolve_path(a.out)
    cache = Cache(out)
    git = {k: v for k, v in git_info().items() if k != "dirty_files"}
    base_inputs = {"sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name") if isinstance(sl, dict) else None,
                                   "n": len(ids), "sha256": sha256_file(sl_path)},
                   "questions_sha256": bm["files"]["questions.jsonl"]["sha256"],
                   "fineg_kb": {"id": fkb.manifest["fineg_kb_id"], "content_hash": fkb.manifest["content_hash"], "n_references": len(ref_ids),
                                "n_types": len(types)},
                   "settings_file": {"path": rel_to_bench(resolve_path(a.config)), "sha256": sha256_file(resolve_path(a.config))}}
    encoders, blocked = {}, {}

    def encoder(name):
        if name in blocked:
            raise FileNotFoundError(blocked[name])
        if name not in encoders:
            e = make_encoder(name, settings["encoders"][name])
            try:
                e.load()
            except (FileNotFoundError, OSError, ValueError) as ex:
                blocked[name] = f"{type(ex).__name__}: {ex}"
                raise FileNotFoundError(blocked[name]) from ex
            encoders[name] = e
        return encoders[name]

    def images(view):
        from PIL import Image
        root = resolve_path(a.dataset_root) if a.dataset_root else None
        if root is None:
            raise SystemExit("--dataset-root is needed to encode the query images")
        out_ims = []
        for q in questions:
            meta = next(i for i in q["images"] if i["view"] == view)
            if meta.get("sha256") and sha256_file(root / meta["path"]) != meta["sha256"]:
                raise SystemExit(f"image does not match the benchmark: {meta['path']}")
            with Image.open(root / meta["path"]) as im:
                im.load()
                out_ims.append(im.convert("RGB"))
        return out_ims

    def ref_images(angles):
        from PIL import Image
        ims = []
        for r in fkb.reps:
            with Image.open(fkb.root / r["file"]) as im:
                im.load()
                im = im.copy()
            ims += [stage2.rotate(im, ang) for ang in angles]
        return ims

    def enc_key(name):                                # what determines the features: encoder settings, not run state
        w = getattr(encoder(name), "weights_sha256", None)  # a local snapshot: its weights, not only its path
        return {"encoder": name, "cfg": settings["encoders"][name], **({"weights_sha256": w} if w else {})}

    def query_vecs(name):
        e = encoder(name)
        out_v, info = {}, {}
        for view in ("topCam", "sideView"):
            V, meta = cache.get(f"{name}_q_{view}", {**enc_key(name), "ids": ids, "q": base_inputs["questions_sha256"], "view": view},
                                lambda: (e.encode_images(images(view)), {"what": f"query {view}", "n": len(ids)}))
            out_v[view], info[view] = V, meta
        return out_v, info

    def ref_vecs(name, angles):
        e = encoder(name)
        return cache.get(f"{name}_refs", {**enc_key(name), "refs": sha256_text("\n".join(ref_ids)), "angles": angles, "v": stage2.ROT_VERSION},
                         lambda: (e.encode_images(ref_images(angles)), {"what": "FineG references x angles", "angles": angles,
                                                                         "n_references": len(ref_ids), "rotation_version": stage2.ROT_VERSION}))

    specs = {v: VARIANTS[v] for v in a.variants}
    if a.r14_visual:
        specs["R14"] = {"encoder": None, "task": "fusion", "visual": a.r14_visual, "text": "R13"}
    for name, spec in specs.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        cfg = {"stage": "retrieval_diag_stage3", "variant": name, "spec": spec, "settings": settings, "created_at": utc_now(), "git": git,
               "inputs": dict(base_inputs), "ground_truth_read": False, "vlm_calls": 0, "type_space": len(types)}
        t_all = time.perf_counter()
        try:
            if spec["task"] == "fusion":
                rv = {r["sample_id"]: r["ranking"] for r in read_jsonl(out / spec["visual"] / "rankings.jsonl")}
                rt = {r["sample_id"]: r["ranking"] for r in read_jsonl(out / spec["text"] / "rankings.jsonl")}
                t0 = time.perf_counter()
                scores = np.stack([rrf(rv[s], rt[s], types, int(settings["r14"]["k"])) for s in ids])
                rows = diag.rankings(scores, types, ids)
                cfg["inputs"]["fused"] = {v: sha256_file(out / v / "rankings.jsonl") for v in (spec["visual"], spec["text"])}
                cfg["timing"] = {"ranking_ms_per_sample": round(1000 * (time.perf_counter() - t0) / len(ids), 3)}
            else:
                e = encoder(spec["encoder"])
                Q, qinfo = query_vecs(spec["encoder"])
                cfg["encoder"] = e.identity()
                build_s = sum(x["encode_s"] for x in qinfo.values())
                index_bytes = 0
                if spec["task"] == "image":
                    angles = list(settings["rotation"]["angles"])
                    R, rinfo = ref_vecs(spec["encoder"], angles)
                    build_s += rinfo["encode_s"]
                    index_bytes = rinfo["index_bytes"]
                    n_ang = len(angles)
                    t0 = time.perf_counter()
                    S_rot = (Q["topCam"] @ R.T).reshape(len(ids), len(ref_ids), n_ang)
                    S_side = Q["sideView"] @ R.reshape(len(ref_ids), n_ang, -1)[:, angles.index(0)].T
                    if spec["rotation"]:
                        S_top, a_idx = stage2.rotation_max(S_rot)
                        angle = np.array(angles)[a_idx]
                    else:
                        S_top, angle = S_rot[:, :, angles.index(0)], None
                    _, T_top = diag.type_max(S_top, ref_types, types)
                    _, T_side = diag.type_max(S_side, ref_types, types)
                    scores = (T_top + T_side) / 2.0
                    rows = diag.rankings(scores, types, ids)
                    rank_s = time.perf_counter() - t0
                    for i, r in enumerate(rows):
                        prov = {}
                        for t in r["ranking"]:
                            cols = [k for k, x in enumerate(ref_types) if x == t]
                            kt = cols[int(np.argmax(S_top[i, cols]))]
                            ks = cols[int(np.argmax(S_side[i, cols]))]
                            p = {"top_ref": ref_ids[kt], "top_score": round(float(S_top[i, kt]), 6), "side_ref": ref_ids[ks],
                                 "side_score": round(float(S_side[i, ks]), 6)}
                            if angle is not None:
                                p["top_angle"] = int(angle[i, kt])
                            prov[t] = p
                        r["provenance"] = prov
                    cfg["reference_features"] = {k: rinfo[k] for k in ("angles", "n_references", "rotation_version", "shape")}
                else:
                    cards = read_jsonl(kb_root / "data/knowledge_cards/instrument_type_cards.jsonl")
                    names = read_jsonl(kb_root / "data/text_knowledge/name_dictionary.jsonl")
                    texts, cov = type_text.build(cards, names, types)
                    flat = [(t, x["text"]) for t in types for x in texts.get(t, [])]
                    E, tinfo = cache.get("siglip2_texts", {**enc_key("siglip2"), "texts": sha256_text("\n".join(f"{t}\t{s}" for t, s in flat)),
                                                           "v": type_text.TEXT_VERSION, "text_preprocess": e.TEXT_PREPROCESS},
                                         lambda: (e.encode_texts([s for _, s in flat]), {"what": "type texts", "n": len(flat)}))
                    build_s += tinfo["encode_s"]
                    index_bytes = tinfo["index_bytes"]
                    t0 = time.perf_counter()
                    T = np.full((len(types), E.shape[1]), np.nan, dtype=np.float32)
                    for j, t in enumerate(types):
                        rows_t = [k for k, (tt, _) in enumerate(flat) if tt == t]
                        if rows_t:
                            T[j] = l2n(E[rows_t].mean(axis=0))
                    ok = ~np.isnan(T[:, 0])
                    S_top = np.where(ok[None, :], Q["topCam"] @ np.nan_to_num(T).T, -np.inf)
                    S_side = np.where(ok[None, :], Q["sideView"] @ np.nan_to_num(T).T, -np.inf)
                    scores = (S_top + S_side) / 2.0
                    rows = diag.rankings(scores, types, ids)
                    rank_s = time.perf_counter() - t0
                    for i, r in enumerate(rows):
                        r["channels"] = {"top_text": diag.order(S_top[i], types), "side_text": diag.order(S_side[i], types)}
                    write_json(d / "type_texts.json", {"coverage": cov, "texts": texts})
                    cfg["text_knowledge"] = {"coverage": cov, "texts_sha256": sha256_text("\n".join(f"{t}\t{s}" for t, s in flat)),
                                             "type_cards_sha256": sha256_file(kb_root / "data/knowledge_cards/instrument_type_cards.jsonl"),
                                             "name_dictionary_sha256": sha256_file(kb_root / "data/text_knowledge/name_dictionary.jsonl"),
                                             "texts_truncated": e.identity().get("texts_truncated"),
                                             "encoded_as": f"{e.TEXT_PREPROCESS} (type_texts.json keeps the template casing)"}
                cfg["timing"] = {"ranking_ms_per_sample": round(1000 * rank_s / len(ids), 3), "feature_build_s": round(build_s, 2)}
                cfg["index_bytes"] = int(index_bytes)
            write_jsonl(d / "rankings.jsonl", rows)
            cfg["status"] = "ok"
        except FileNotFoundError as ex:
            cfg["status"] = "blocked"
            cfg["blocked_reason"] = str(ex)[:500]
            stale = d / "rankings.jsonl"
            if stale.exists():
                stale.unlink()
        cfg.setdefault("timing", {})["total_s"] = round(time.perf_counter() - t_all, 2)
        write_json(d / "config.json", cfg)
        print(f"{name}: {cfg['status']} -> {rel_to_bench(d)}  {cfg.get('timing')}" + (f"  ({cfg.get('blocked_reason', '')[:120]})" if cfg["status"] != "ok" else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
