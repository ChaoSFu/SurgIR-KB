#!/usr/bin/env python3
"""Benchmark phase 1, amendment 2: B16 RAR (Adapted) and B17 G2D (Adapted) on UFG-SIC (inference side, GPU server).

  python scripts/run_bp1_rar_g2d.py --method B16 --split smoke --run-config configs/e4new_qwen35_9b_local.server.yaml
  python scripts/run_bp1_rar_g2d.py --method B17 --split smoke --run-config configs/e4new_qwen35_9b_local.server.yaml
  python scripts/run_bp1_rar_g2d.py --method B16 --split test  --run-config configs/e4new_qwen35_9b_local.server.yaml
  python scripts/run_bp1_rar_g2d.py --method B17 --split test  --run-config configs/e4new_qwen35_9b_local.server.yaml
  (amendment 3, exploratory: --method B16S / B17S = the same methods with R14's SigLIP2 in place of CLIP)

* Frozen settings: configs/benchmark_phase1/amendment_2_rar_g2d.yaml, rar.yaml, g2d.yaml, the two prompts; their sha256
  are recorded and the evaluator accepts only runs made with the committed files.
* The run config is the SurgIR (TV2A) server config: dataset root, the frozen Qwen3.5-9B (bf16, thinking off), the image
  setting (original resolution) and decoding. B16 keeps its generation block (greedy, 512 tokens, batch 1); B17 uses the
  official max_new_tokens 30 for the verifier and beam 5 / 50 tokens for the trie re-generation.
* CLIP ViT-B/16 features (the B05 weights) are computed once per split and cached (results/BP1/_clip_vitb16_features),
  so B16 and B17 read identical embeddings; they are checked against B05's own predictions when a B05 run exists.
* VLM responses use a new input-hash cache (results/_vlm_input_cache_bp1_rar_g2d): byte-identical duplicate pairs are
  sent once; a re-run only calls what failed.
* smoke = the first 3 unique image pairs of dev_v2 (engineering checks only; accuracy is not looked at). B17 smoke also
  runs the verifier and the trie re-generation on every smoke pair (diagnostic, not the prediction) and checks the trie
  of all 94 names under the real tokenizer. A second pass must be served entirely from the cache.
* Amendment 3 (B16S / B17S, configs/benchmark_phase1/amendment_3_siglip2_encoder.yaml): every B16 / B17 setting is kept
  (base_config); only the discriminative encoder is R14's SigLIP2 (pinned revision, R14 / B06 settings), with its own
  feature cache, VLM cache and agreement check against B06. G2D's softmax uses SigLIP2's own logits (scale * cosine + bias;
  the bias cancels). The metadata block "clip" then holds the SigLIP2 features (kind recorded).
No ground truth is read here. Outputs: results/BP1/BP1B16|BP1B17|BP1B16S|BP1B17S/<smoke|test>/<run>/ (metadata.json,
predictions.jsonl).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import clip_features as CF  # noqa: E402
from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import zeroshot as Z  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, package_versions, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.methods import g2d as G  # noqa: E402
from surgir_bench.methods import rar as R  # noqa: E402

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"
AMENDMENT = "configs/benchmark_phase1/amendment_2_rar_g2d.yaml"
AMENDMENT_3 = "configs/benchmark_phase1/amendment_3_siglip2_encoder.yaml"
PROMPTS = {"B16": "prompts/bp1_rar_rank_icl_v1.yaml", "B17": "prompts/bp1_g2d_verifier_v1.yaml"}
BASE = {"B16": "B16", "B17": "B17", "B16S": "B16", "B17S": "B17"}      # the algorithm each method id runs


# ----------------------------------------------------------------------------------------------- inputs
def smoke_ids(dev_ids: list[str], questions: dict[str, dict], n: int = 3) -> list[str]:
    """The first n unique image pairs (topCam and sideView sha256) in the dev list order (no ground truth needed)."""
    seen, out = set(), []
    for s in dev_ids:
        v = {im["view"]: im["sha256"] for im in questions[s]["images"]}
        key = (v["topCam"], v["sideView"])
        if key not in seen:
            seen.add(key)
            out.append(s)
            if len(out) == n:
                break
    return out


def frozen_files(method: str) -> dict:
    if method in ("B16", "B17"):
        amend = load_yaml(resolve_path(AMENDMENT))
        mcfg_path = amend["rar_g2d"]["method_configs"][method]
        return {"protocol": {"path": PROTOCOL, "sha256": sha256_file(resolve_path(PROTOCOL))},
                "amendment": {"path": AMENDMENT, "sha256": sha256_file(resolve_path(AMENDMENT)), "version": amend["version"]},
                "method_config": {"path": mcfg_path, "sha256": sha256_file(resolve_path(mcfg_path))},
                "prompt": {"path": PROMPTS[method], "sha256": sha256_file(resolve_path(PROMPTS[method]))}}
    amend = load_yaml(resolve_path(AMENDMENT_3))                          # B16S / B17S: base config + encoder change
    mcfg_path = amend["encoder_ablation"]["method_configs"][method]
    base_path = load_yaml(resolve_path(mcfg_path))["base_config"]
    return {"protocol": {"path": PROTOCOL, "sha256": sha256_file(resolve_path(PROTOCOL))},
            "amendment": {"path": AMENDMENT_3, "sha256": sha256_file(resolve_path(AMENDMENT_3)), "version": amend["version"]},
            "method_config": {"path": mcfg_path, "sha256": sha256_file(resolve_path(mcfg_path))},
            "base_config": {"path": base_path, "sha256": sha256_file(resolve_path(base_path))},
            "prompt": {"path": PROMPTS[BASE[method]], "sha256": sha256_file(resolve_path(PROMPTS[BASE[method]]))}}


def query_images(q: dict, dataset_root: Path, image_cfg: dict, png: bool) -> list:
    """The two query views exactly as SurgIR sends them (ZeroShotMethod.build_images: anonymised pixel copies)."""
    from surgir_bench.models.base import prepare_image
    by_view = {im["view"]: im for im in q["images"]}
    return [prepare_image(dataset_root / by_view[v]["path"], max_side=image_cfg.get("max_side"), max_pixels=image_cfg.get("max_pixels"),
                          encode_png=png) for v in ("topCam", "sideView")]


# ----------------------------------------------------------------------------------------------- cached model calls
def cached_call(client, cache, parts: list, meta: dict):
    """One free generation through the input-hash cache (key: model + generation fingerprint + every part)."""
    from surgir_bench.methods.candidate_rec import input_key
    from surgir_bench.models.base import VLMResult
    key = input_key(client, parts)
    with cache.locked([key]):
        hit = cache.get(key)
        if hit is not None:
            return VLMResult(**hit["result"]), {"key": key, "hit": True, "source_run": hit.get("run_id"), "source_sample": hit.get("sample_id")}
        res = client.predict_parts_batch([parts])[0]
        cache.put(key, res, meta)
        return res, {"key": key, "hit": False}


def cached_trie(decoder, cache, parts: list, names: list[str], meta: dict):
    """One trie-constrained re-generation through the same cache (key also covers the trie labels and beam settings)."""
    from surgir_bench.methods.candidate_rec import input_key
    from surgir_bench.models.base import VLMResult
    spec = json.dumps({"adapter": decoder.describe(), "labels": names}, sort_keys=True, default=str)
    key = hashlib.sha256(("g2d_trie|" + spec + "|" + input_key(decoder.client, parts)).encode()).hexdigest()
    with cache.locked([key]):
        hit = cache.get(key)
        if hit is not None:
            r = hit["result"]
            return r["raw_response"], {**(r.get("extra") or {}), "cache": {"key": key, "hit": True, "source_run": hit.get("run_id")}}
        text, info = decoder.generate(parts, names)
        cache.put(key, VLMResult(raw_response=text, status="success" if text is not None else "inference_error",
                                 latency_ms=info.get("latency_ms"), extra=info), meta)
        return text, {**info, "cache": {"key": key, "hit": False}}


def vlm_fields(res, info: dict) -> dict:
    return {"status": res.status, "error": res.error, "latency_ms": res.latency_ms, "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens, "finish_reason": (res.extra or {}).get("finish_reason"),
            "thinking_effective": (res.extra or {}).get("thinking_effective"), "cache": info, "vlm_call": not info["hit"]}


# ----------------------------------------------------------------------------------------------- B16 RAR
def run_rar(ids, questions, feats, memory, names, name_to_type, tpl, client, cache, image_png, dataset_root, image_cfg, run_meta, k=5):
    rows = []
    for i, s in enumerate(ids):
        t0 = time.perf_counter()
        scores = R.reference_scores(feats["q_top"][i], feats["q_side"][i], memory["vectors"])
        order = R.instance_order(scores)
        ranking = R.distinct_types(order, memory["types"])
        cands = ranking[:k]
        t_ret = (time.perf_counter() - t0) * 1000.0
        prompt = R.build_prompt(tpl["template"], [names[t] for t in cands])
        parts = [*query_images(questions[s], dataset_root, image_cfg, image_png), prompt]
        res, info = cached_call(client, cache, parts, {**run_meta, "sample_id": s})
        row = {"sample_id": s, "retrieval": {"top1": cands[0], "candidates": cands, "type_ranking": ranking,
                                             "official_instance_top5": R.official_instance_topk(order, memory["types"], 5),
                                             "instance_top20": [[memory["entries"][int(j)]["ref_image_id"], memory["types"][int(j)],
                                                                 round(float(scores[int(j)]), 6)] for j in order[:20]],
                                             "retrieval_ms": round(t_ret, 3)},
               "prompt_sha256": sha256_text(prompt), "raw_response": res.raw_response, "vlm": vlm_fields(res, info)}
        if res.status != "success":
            row.update(pred_type=None, pred_source="inference_error", parse=None)
        else:
            parsed = R.parse_ranking(res.raw_response, name_to_type, cands)
            pred, src = R.decide(parsed, cands[0])
            row.update(pred_type=pred, pred_source=src, parse=parsed)
        row["vlm_calls"] = int(row["vlm"]["vlm_call"])
        rows.append(row)
        print(f"  [{i + 1}/{len(ids)}] {s}: {row['pred_source']}{' (cache)' if info['hit'] else ''}", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------- B17 G2D
def g2d_clip(i: int, feats: dict, type_ids: list[str], cfg: dict) -> dict:
    """CLIP probabilities, entropy, adaptive K and the route of one sample (no model call)."""
    t0 = time.perf_counter()
    logits, probs = G.dual_view_probs(feats["q_top"][i], feats["q_side"][i], feats["text_g2d"], float(feats["logit_scale"]))
    rk = G.ranked(probs, type_ids)
    ak, th = cfg["adaptive_k"], cfg["dispatch"]["theta_high"]
    k = G.adaptive_k(probs, ak["k_min"], ak["k_max"], ak["entropy_low"], ak["entropy_high"])
    top10 = [p for _, p in rk[:10]]
    k_code = G.adaptive_k(top10, ak["k_min"], ak["k_max"], ak["entropy_low"], ak["entropy_high"])
    return {"top1": rk[0][0], "top1_prob": rk[0][1], "prob_sum": float(np.sum(probs)), "entropy": G.compute_clip_entropy(probs),
            "entropy_top10_official_code": G.compute_clip_entropy(top10), "K": k, "K_official_code_top10": k_code,
            "route": G.route(rk[0][1], th), "candidates": [[t, p] for t, p in rk[:k]], "top10": [[t, round(p, 6)] for t, p in rk[:10]],
            "ranking": [t for t, _ in rk], "clip_ms": round((time.perf_counter() - t0) * 1000.0, 3)}


def g2d_verify(q, parts, cands, names, name_to_type, tpl, client, decoder, cache, meta) -> dict:
    """Route B: the candidate-aware verifier and the three-stage projection onto the candidates."""
    cnames = [names[t] for t, _ in cands]
    prompt = G.build_prompt(tpl, [(names[t], p) for t, p in cands])
    full = [*parts, prompt]
    res, info = cached_call(client, cache, full, meta)
    out = {"prompt_sha256": sha256_text(prompt), "raw_response": res.raw_response, "vlm": vlm_fields(res, info), "trie_call": False}
    if res.status != "success":
        out.update(projection=None, label=None)
        return out
    trie_info = {}

    def trie():
        text, ti = cached_trie(decoder, cache, full, cnames, {**meta, "stage": "trie"})
        trie_info.update(ti)
        return text, ti
    pr = G.project(res.raw_response, cnames, trie)
    out.update(projection=pr, label=pr["label"], trie_call=bool(trie_info) and not trie_info.get("cache", {}).get("hit", True))
    out["pred_type"] = name_to_type[pr["label"]] if pr["label"] else None
    return out


def run_g2d(ids, questions, feats, type_ids, names, name_to_type, tpl, cfg, client, decoder, cache, image_png, dataset_root, image_cfg,
            run_meta, smoke=False):
    rows = []
    for i, s in enumerate(ids):
        c = g2d_clip(i, feats, type_ids, cfg)
        row = {"sample_id": s, "route": c["route"], "clip": c}
        parts = None
        if c["route"] == G.ROUTE_A:
            row.update(pred_type=c["top1"], pred_source="route_A_clip_top1", verifier=None, vlm_calls=0)
        else:
            parts = query_images(questions[s], dataset_root, image_cfg, image_png)
            v = g2d_verify(questions[s], parts, c["candidates"], names, name_to_type, tpl, client, decoder, cache, {**run_meta, "sample_id": s})
            row.update(pred_type=v.get("pred_type"), pred_source=f"route_B_{(v['projection'] or {}).get('stage') or 'inference_error'}",
                       verifier=v, vlm_calls=int(v["vlm"]["vlm_call"]) + int(v["trie_call"]))
        if smoke:                                           # diagnostic only: never the prediction
            parts = parts or query_images(questions[s], dataset_root, image_cfg, image_png)
            cn = [names[t] for t, _ in c["candidates"]]
            prompt = G.build_prompt(tpl, [(names[t], p) for t, p in c["candidates"]])
            forced_v = row["verifier"] or g2d_verify(questions[s], parts, c["candidates"], names, name_to_type, tpl, client, decoder, cache,
                                                     {**run_meta, "sample_id": s, "smoke": "forced_verifier"})
            text, ti = cached_trie(decoder, cache, [*parts, prompt], cn, {**run_meta, "sample_id": s, "smoke": "forced_trie"})
            row["smoke_diagnostics"] = {"forced_verifier_label": forced_v.get("label"), "forced_verifier_stage": (forced_v.get("projection") or {}).get("stage"),
                                        "forced_trie_text": text, "forced_trie_in_candidates": text in cn, "forced_trie_info": ti}
        rows.append(row)
        print(f"  [{i + 1}/{len(ids)}] {s}: {row['pred_source']} K={c['K']} p1={c['top1_prob']:.3f}", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------- B05 agreement
def b05_agreement(ids: list[str], feats: dict, type_ids: list[str], split: str, bp1_root: Path, baseline: str = "BP1B05") -> dict:
    """The cached image features against the zero-shot baseline of the same encoder (B05 for CLIP, B06 for SigLIP2: same
    weights and preprocessing, their shared template "a photo of a surgical instrument called {name}.")."""
    pred = {s: type_ids[int(np.argmax((feats["q_top"][i] @ feats["text_b05"].T + feats["q_side"][i] @ feats["text_b05"].T) / 2))]
            for i, s in enumerate(ids)}
    runs = sorted(p.parent for p in (bp1_root / baseline / ("test" if split == "test" else "smoke")).glob("*/metadata.json")
                  if read_json(p).get("status") == "completed")
    if not runs:
        return {"status": f"no {baseline} run on this machine", "compared": 0}
    b05 = {r["sample_id"]: r["pred_type"] for r in read_jsonl(runs[-1] / "predictions.jsonl")}
    common = [s for s in ids if s in b05]
    return {"status": "compared", "baseline": baseline, "run": rel_to_bench(runs[-1]), "compared": len(common), "agree": sum(pred[s] == b05[s] for s in common),
            "disagree_ids": [s for s in common if pred[s] != b05[s]][:20]}


# ----------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["B16", "B17", "B16S", "B17S"])
    ap.add_argument("--split", required=True, choices=["smoke", "test"])
    ap.add_argument("--run-config", required=True, help="the SurgIR (TV2A) server config: dataset root, model, image, generation")
    ap.add_argument("--dataset-root")
    ap.add_argument("--model-path")
    ap.add_argument("--clip-device", default="auto")
    ap.add_argument("--allow-clip-download", action="store_true", help="default: the local CLIP snapshot only (the one B05 used)")
    ap.add_argument("--out-root", default=None)
    a = ap.parse_args()

    files = frozen_files(a.method)
    base = BASE[a.method]
    variant = a.method != base                                           # amendment 3: the SigLIP2 encoder ablation
    proto = load_yaml(resolve_path(PROTOCOL))
    amend = load_yaml(resolve_path(AMENDMENT_3 if variant else AMENDMENT))
    rg = amend["encoder_ablation"] if variant else amend["rar_g2d"]
    mcfg = load_yaml(resolve_path(files["base_config" if variant else "method_config"]["path"]))   # algorithm settings (B16 / B17)
    tpl = load_yaml(resolve_path(files["prompt"]["path"]))
    m = amend["methods"][a.method]
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    type_ids = [t["type_id"] for t in tax["types"]]
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    name_to_type = {v: k for k, v in names.items()}
    if len(type_ids) != 94 or len(name_to_type) != 94:
        raise SystemExit("the frozen vocabulary must be the 94 canonical types with distinct names")
    d = proto["data"]
    key = "dev" if a.split == "smoke" else "test"
    if sha256_file(resolve_path(d[key]["sample_list"])) != d[key]["sha256"]:
        raise SystemExit(f"{d[key]['sample_list']} differs from the frozen split")

    from surgir_bench.runner import load_config
    cfg = load_config(resolve_path(a.run_config), {k: v for k, v in (("dataset_root", a.dataset_root), ("model_path", a.model_path)) if v})
    root = resolve_path(cfg["dataset"]["root"])
    from surgir_bench.dataset.questions import load_questions
    qlist, bman = load_questions(resolve_path(cfg["dataset"].get("benchmark_root", "benchmark")))
    questions = {q["sample_id"]: q for q in qlist}
    split_ids = read_json(resolve_path(d[key]["sample_list"]))["sample_ids"]
    ids = smoke_ids(split_ids, questions) if a.split == "smoke" else split_ids
    qsha = bman["files"]["questions.jsonl"]["sha256"]
    from surgir_bench.dataset.questions import verify_images
    vi = verify_images([questions[s] for s in ids], root)               # every query view exists and matches its sha256
    if not vi["ok"]:
        raise SystemExit(f"query images do not match the benchmark: {vi['missing'][:3]} {vi['hash_mismatch'][:3]}")

    # ---- CLIP features (shared by B16 / B17)
    from surgir_bench.retrieval.visual import load_fineg_kb
    fkb = load_fineg_kb(resolve_path(rg["reference_set"]))             # read by both methods: one shared feature cache
    reps = fkb.reps
    if len(reps) != 373 or len({r["type_id"] for r in reps}) != 94:
        raise SystemExit("the FineG reference set must be the frozen 373 images of 94 types")
    if variant:
        cc = rg["encoder"]
        ident = {**CF.snapshot_identity(cc["hf_model_id"], cc.get("revision")), "dtype": cc["dtype"], "kind": cc["kind"]}
        enc = Z.make_encoder(cc["kind"], {"model_id": cc["hf_model_id"], "model_revision": cc.get("revision"), "device": a.clip_device,
                                          "dtype": cc["dtype"], "local_files_only": True, "batch_size": cc["batch_size"],
                                          "text_max_length": cc["text_max_length"]})
    else:
        cc = rg["clip"]
        ident = {**CF.snapshot_identity(cc["hf_model_id"], cc.get("revision")), "dtype": cc["dtype"]}
        enc = Z.CLIPEncoder({"model_id": cc["hf_model_id"], "model_revision": cc.get("revision"), "device": a.clip_device, "dtype": cc["dtype"],
                             "local_files_only": not a.allow_clip_download, "batch_size": cc["batch_size"]})
    ck = CF.cache_key(ident, ids, qsha, [r["image_id"] for r in reps], [names[t] for t in type_ids])

    def build():
        arrays, timing = CF.compute(enc, [questions[s] for s in ids], root, CF.reference_images(fkb.root, reps), [names[t] for t in type_ids], G.TEMPLATE)
        return arrays, {"identity": {**ident, **enc.identity(), "n_params": sum(x.numel() for x in enc.model.parameters())}, "timing": timing,
                        "ids_sha256": sha256_text("\n".join(ids)), "n_ids": len(ids), "device": getattr(enc, "dev", None)}
    feature_cache = rg["feature_cache"] if variant else rg["clip_cache"]
    feats, fmeta = CF.get(resolve_path(feature_cache), ck, build)
    if enc.model is not None:                                # free the GPU for the VLM
        import torch
        enc.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    bp1_root = resolve_path(rg["results_root"])
    agree = b05_agreement(ids, feats, type_ids, a.split, bp1_root, cc.get("agreement_baseline", "BP1B05"))

    # ---- VLM
    from surgir_bench.methods.candidate_rec import InferenceCache
    from surgir_bench.models.factory import make_client
    gen = dict(cfg["generation"])
    if base == "B17":
        gen.update({k: v for k, v in mcfg["verifier"]["generation"].items()})
    if cfg["model"].get("backend") != "local":
        raise SystemExit("B16 / B17 run on the local frozen Qwen3.5-9B backend (the SurgIR model)")
    if cfg["model"].get("enable_thinking"):
        raise SystemExit("thinking must be off (SurgIR / G2D direct-label setting)")
    client = make_client(cfg["model"], gen)
    cache = InferenceCache(resolve_path(rg["inference_cache"]))
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{a.method.lower()}"
    out = resolve_path(a.out_root or rg["results_root"]) / m["experiment_id"] / a.split / run_id
    out.mkdir(parents=True, exist_ok=False)
    meta = {"status": "running", "started_at": utc_now(), "method": a.method, "name": m["name"], "experiment_id": m["experiment_id"],
            "split": a.split, "n_samples": len(ids), "sample_ids_sha256": sha256_text("\n".join(ids)), "image_check": vi,
            "protocol": {"is_protocol_run": True, "path": PROTOCOL, "sha256": files["protocol"]["sha256"], "version": proto["version"]},
            "frozen_files": files, "taxonomy_sha256": tax["sha256"], "questions_sha256": qsha,
            "upstream": R.UPSTREAM if base == "B16" else G.UPSTREAM, "method_version": R.VERSION if base == "B16" else G.VERSION,
            "base_method": base, "encoder_variant": cc.get("kind", "clip") if variant else "clip",
            "run_config": {"path": rel_to_bench(resolve_path(a.run_config)), "sha256": sha256_file(resolve_path(a.run_config)),
                           "model": {k: cfg["model"].get(k) for k in ("name", "torch_dtype", "enable_thinking", "device_map", "processor_min_pixels",
                                                                      "processor_max_pixels")},
                           "image": cfg["image"], "generation": gen},
            "clip": {"kind": cc.get("kind", "clip") if variant else "clip", "cache": rel_to_bench(resolve_path(feature_cache)), "key": ck,
                     "cache_hit": fmeta.get("cache_hit"), "logit_bias": float(feats["logit_bias"]) if "logit_bias" in feats else None,
                     "identity": fmeta.get("identity"), "timing": fmeta.get("timing"), "logit_scale": float(feats["logit_scale"]),
                     "embedding_dim": int(feats["q_top"].shape[1]), "normalisation": "L2 per embedding", "b05_agreement": agree},
            "inference_cache": rel_to_bench(resolve_path(rg["inference_cache"])), "packages": package_versions(["torch", "transformers", "numpy", "pillow"]),
            "git": git_info()}
    write_json(out / "metadata.json", meta)
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load = time.time()
    client.load()
    t_load = time.time() - t_load
    meta["model"] = client.describe()
    meta["model_params"] = sum(x.numel() for x in client.model.parameters())
    run_meta = {"run_id": run_id, "experiment_id": m["experiment_id"]}
    png = client.needs_png_bytes()
    t0 = time.time()
    checks = {}
    if base == "B16":
        memory = R.build_memory(reps, feats["refs"], tax)
        meta["memory"] = {"n_references": len(memory["entries"]), "n_types": len(set(memory["types"])), "source": rg["reference_set"],
                          "fineg_kb_content_hash": fkb.manifest.get("content_hash"),
                          "reference_ids_sha256": sha256_text("\n".join(e["ref_image_id"] for e in memory["entries"]))}
        rows = run_rar(ids, questions, feats, memory, names, name_to_type, tpl, client, cache, png, root, cfg["image"], run_meta,
                       k=int(mcfg["retrieval"]["candidates"]))
        if a.split == "smoke":
            again = run_rar(ids, questions, feats, memory, names, name_to_type, tpl, client, cache, png, root, cfg["image"], run_meta,
                            k=int(mcfg["retrieval"]["candidates"]))
            checks = {"memory_373_refs_94_types": meta["memory"]["n_references"] == 373 and meta["memory"]["n_types"] == 94,
                      "five_distinct_candidates": all(len(set(r["retrieval"]["candidates"])) == 5 for r in rows),
                      "vlm_success": all(r["vlm"]["status"] == "success" for r in rows),
                      "parse_status": [(r["parse"] or {}).get("status") for r in rows],
                      "predictions_in_vocabulary": all(r["pred_type"] in names for r in rows),
                      "second_pass_all_cache_hits": all(r["vlm"]["cache"]["hit"] for r in again),
                      "second_pass_identical": [r["pred_type"] for r in again] == [r["pred_type"] for r in rows]}
    else:
        from surgir_bench.models.constrained_qwen import TrieConstrainedDecoder
        tc = mcfg["projection"]["trie"]
        decoder = TrieConstrainedDecoder(client, num_beams=tc["num_beams"], max_new_tokens=tc["max_new_tokens"])
        meta["trie_decoder"] = decoder.describe()
        meta["trie_vocabulary_check"] = G.trie_report([names[t] for t in type_ids], decoder.encode, decoder.decode, tc["max_new_tokens"])
        rows = run_g2d(ids, questions, feats, type_ids, names, name_to_type, tpl, mcfg, client, decoder, cache, png, root, cfg["image"],
                       run_meta, smoke=a.split == "smoke")
        if a.split == "smoke":
            again = run_g2d(ids, questions, feats, type_ids, names, name_to_type, tpl, mcfg, client, decoder, cache, png, root, cfg["image"],
                            run_meta, smoke=True)
            checks = {"probabilities_sum_to_1": all(abs(r["clip"]["prob_sum"] - 1) < 1e-6 for r in rows),
                      "logit_scale": float(feats["logit_scale"]), "K_in_range": all(3 <= r["clip"]["K"] <= 10 for r in rows),
                      "routes": [r["route"] for r in rows], "trie_vocabulary_ok": meta["trie_vocabulary_check"]["ok"],
                      "forced_trie_in_candidates": all(r["smoke_diagnostics"]["forced_trie_in_candidates"] for r in rows),
                      "forced_verifier_labels_in_candidates": all(r["smoke_diagnostics"]["forced_verifier_label"] in
                                                                  [names[t] for t, _ in r["clip"]["candidates"]] for r in rows),
                      "route_A_no_vlm_call": all(r["vlm_calls"] == 0 for r in rows if r["route"] == G.ROUTE_A),
                      "predictions_in_candidates": all(r["pred_type"] in [t for t, _ in r["clip"]["candidates"]] for r in rows),
                      "second_pass_no_new_calls": all(r["vlm_calls"] == 0 for r in again) and all(
                          (r2["smoke_diagnostics"]["forced_trie_info"].get("cache") or {}).get("hit") for r2 in again),
                      "second_pass_identical": [r["pred_type"] for r in again] == [r["pred_type"] for r in rows]}
    if checks:
        checks["clip_device"] = (fmeta.get("device") or "cached")
        checks["b05_agreement"] = agree
        meta["smoke_checks"] = checks
        print(json.dumps(checks, indent=1, default=str))
    write_jsonl(out / "predictions.jsonl", [{**r, "split": key} for r in rows])
    calls = sum(r["vlm_calls"] for r in rows)
    meta.update(status="completed", ended_at=utc_now(), timing={"model_load_seconds": round(t_load, 1), "inference_seconds": round(time.time() - t0, 1),
                "vlm_calls": calls, "records": len(rows)},
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                peak_gpu_memory_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None)
    write_json(out / "metadata.json", meta)
    print(f"{a.method} {a.split}: {len(rows)} records, {calls} VLM calls -> {rel_to_bench(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
