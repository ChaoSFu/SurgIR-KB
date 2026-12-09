#!/usr/bin/env python3
"""HOSPI phase 3: single-view runs of the discriminative zero-shot classifiers (B05, B06) and of RAR / G2D (B16, B17),
on HOSPI G1 and on the matched UFG-SIC TopCam subset, plus the B08 API request plan (no call is made).

  python scripts/run_hospi_g1_benchmark.py zeroshot --method B05|B06 --target hospi|ufg_topcam [--smoke] [--run-config <UFG server yaml>]
  python scripts/run_hospi_g1_benchmark.py rar-g2d  --method B16|B17 --target hospi|ufg_topcam --run-config <TV2A server yaml> [--smoke]
  python scripts/run_hospi_g1_benchmark.py b08-plan

* Frozen methods, one image instead of two: B05 / B06 run bp1/zeroshot.classify on [image] (the mean over one view is
  the view's own cosine); RAR / G2D run the B16 / B17 code (scripts/run_bp1_rar_g2d.py) with the image's CLIP feature in
  place of both views (mean of two identical cosines / logits = the single-view value, exactly), one query image in the
  VLM request, and the single-image prompt wording (RAR: "the input image"; G2D: the official code text).
* HOSPI inputs are the label-free question set and alias directory of scripts/hospi_phase3_prepare.py; the image path
  never contains a class name. Ground truth is never read.
Outputs: results/HOSPI3_<B>/<target>/<run>/ (predictions.jsonl, metadata.json).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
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
from surgir_bench.dataset.questions import load_questions, verify_images  # noqa: E402

PHASE3 = "configs/hospi_external/benchmark_phase3/phase3.yaml"
BP1 = "configs/benchmark_phase1/protocol.yaml"
RAR_DUAL = "the input images (Image 1: top view; Image 2: side view of the same instrument)"


def bp1_script():
    spec = importlib.util.spec_from_file_location("run_bp1_rar_g2d", Path(__file__).resolve().parent / "run_bp1_rar_g2d.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_target(cfg3: dict, target: str, smoke: bool, run_config: str | None) -> dict:
    """Questions, sample ids, image root and the query view of one target (HOSPI G1 or UFG-SIC TopCam shared)."""
    t = cfg3["targets"][target]
    sl_path = resolve_path(t["smoke" if smoke else "sample_list"])
    sl = read_json(sl_path)
    if target == "hospi":
        bench, root, view = resolve_path(cfg3["inputs"]["root"]) / "benchmark_g1", resolve_path(cfg3["inputs"]["alias_dir"]), "image"
    else:
        if not run_config:
            raise SystemExit("--run-config (the UFG-SIC server config) is needed for the ufg_topcam target")
        from surgir_bench.runner import load_config
        rc = load_config(resolve_path(run_config), {})
        bench, root, view = resolve_path(rc["dataset"].get("benchmark_root", "benchmark")), resolve_path(rc["dataset"]["root"]), "topCam"
    qlist, bman = load_questions(bench)
    qs = {q["sample_id"]: q for q in qlist}
    ids = list(sl["sample_ids"])
    vi = verify_images([qs[s] for s in ids], root, tuple(bman.get("views") or ("topCam", "sideView")))
    if not vi["ok"]:
        raise SystemExit(f"query images do not match the benchmark: {vi['missing'][:3]} {vi['hash_mismatch'][:3]}")
    return {"questions": qs, "ids": ids, "root": root, "view": view, "bench_manifest": bman, "image_check": vi,
            "sample_list": {"path": rel_to_bench(sl_path), "name": sl["name"], "sha256": sha256_file(sl_path), "n": len(ids)}}


def view_path(q: dict, view: str) -> str:
    return next(im["path"] for im in q["images"] if im["view"] == view)


def load_image(q: dict, root: Path, view: str):
    from PIL import Image
    with Image.open(Path(root) / view_path(q, view)) as im:
        im.load()
        return im.convert("RGB")


def out_dir(cfg3: dict, method: str, target: str, smoke: bool, tag: str) -> Path:
    d = resolve_path("results") / cfg3["methods"][method]["run"] / (target + ("_smoke" if smoke else "")) / f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def common_meta(a, cfg3: dict, tgt: dict, tax: dict) -> dict:
    return {"status": "running", "started_at": utc_now(), "method": a.method, "name": cfg3["methods"][a.method]["name"], "target": a.target,
            "smoke": a.smoke, "phase3_config": {"path": PHASE3, "sha256": sha256_file(resolve_path(PHASE3))}, "sample_list": tgt["sample_list"],
            "view": tgt["view"], "query_views": 1, "questions_sha256": tgt["bench_manifest"]["files"]["questions.jsonl"]["sha256"],
            "image_check": tgt["image_check"], "taxonomy_sha256": tax["sha256"], "ground_truth_read": False,
            "packages": package_versions(["torch", "transformers", "numpy", "pillow"]), "git": {k: v for k, v in git_info().items() if k != "dirty_files"}}


# ----------------------------------------------------------------------------------------------- B05 / B06
def zeroshot(a, cfg3: dict) -> int:
    proto = load_yaml(resolve_path(BP1))
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    tgt = load_target(cfg3, a.target, a.smoke, a.run_config)
    w = proto["methods"][a.method]["weights"]
    enc_cfg = {"model_id": w["hf_model_id"], "model_revision": w.get("revision"), "device": a.device,
               "local_files_only": True if a.method == "B06" else not a.allow_download}
    if a.model_path:
        enc_cfg["model_path"] = a.model_path
    enc = Z.make_encoder(proto["methods"][a.method]["encoder"], enc_cfg)
    out = out_dir(cfg3, a.method, a.target, a.smoke, proto["methods"][a.method]["encoder"])
    meta = {**common_meta(a, cfg3, tgt, tax), "template": Z.TEMPLATE, "bp1_method": {"protocol": BP1, "weights": w},
            "vocabulary": {"types": len(tax["types"]), "names_only": True, "seen_types": len(tax["dev_seen_types"])},
            "rule": "bp1/zeroshot.classify on one image (mean over one view = that view's cosine)"}
    write_json(out / "metadata.json", meta)
    t0 = time.time()
    enc.load()
    t_load = time.time() - t0
    pairs = [{"sample_id": s, "images": [load_image(tgt["questions"][s], tgt["root"], tgt["view"])]} for s in tgt["ids"]]
    preds, timing = Z.classify(enc, pairs, tax["types"], tax["dev_seen_types"])
    write_jsonl(out / "predictions.jsonl", [{**p, "target": a.target} for p in preds])
    import torch
    meta.update(status="completed", ended_at=utc_now(), encoder={**enc.identity(), "n_params": sum(x.numel() for x in enc.model.parameters())},
                timing={**timing, "model_load_seconds": round(t_load, 2)}, device=getattr(enc, "dev", None),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                checks={"vocabulary_94": len(tax["types"]) == 94, "predictions_in_vocabulary": all(p["pred_type"] in tax["type_l1"] for p in preds),
                        "seen_prediction_in_seen": all(p["pred_type_seen"] in set(tax["dev_seen_types"]) for p in preds)})
    write_json(out / "metadata.json", meta)
    print(f"{a.method} {a.target}: {len(preds)} images -> {rel_to_bench(out)} {meta['checks']}")
    return 0


# ----------------------------------------------------------------------------------------------- B16 / B17
def single_view_features(enc, tgt: dict, ref_images: list, names: list[str], g2d_template: str) -> tuple[dict, dict]:
    """CF.compute for one view: the image feature stands in for both views (exact single-view arithmetic downstream)."""
    t0 = time.perf_counter()
    enc.load()
    ims = [load_image(tgt["questions"][s], tgt["root"], tgt["view"]) for s in tgt["ids"]]
    t1 = time.perf_counter()
    q = enc.encode_images(ims)
    t2 = time.perf_counter()
    refs = enc.encode_images(ref_images)
    text_g2d = enc.encode_texts([g2d_template.format(classname=n) for n in names])
    text_b05 = enc.encode_texts([CF.B05_TEMPLATE.format(name=n) for n in names])
    arrays = {"q_top": q, "q_side": q.copy(), "refs": refs, "text_g2d": text_g2d, "text_b05": text_b05,
              "logit_scale": np.array(float(enc.model.logit_scale.exp().item()))}
    return arrays, {"query_encode_ms_per_image": round(1000 * (t2 - t1) / max(1, len(ims)), 3), "model_load_and_read_seconds": round(t1 - t0, 2),
                    "single_view": True}


def single_view_prompt(method: str, tpl: dict) -> dict:
    t = copy.deepcopy(tpl)
    if method == "B16":
        if t["template"].count(RAR_DUAL) != 1:
            raise SystemExit("the B16 prompt no longer has the dual-view phrase to adapt")
        t["template"] = t["template"].replace(RAR_DUAL, "the input image")
    else:
        t["template"] = t["code_text"]                       # the official single-image G2D verifier text (same domain hint)
    t["version"] = f"{tpl['version']}__single_view_v1"
    return t


def rar_g2d(a, cfg3: dict) -> int:
    mod = bp1_script()
    from surgir_bench.methods import g2d as G
    from surgir_bench.methods import rar as R
    from surgir_bench.models.base import prepare_image
    proto = load_yaml(resolve_path(mod.PROTOCOL))
    amend = load_yaml(resolve_path(mod.AMENDMENT))
    rg, m = amend["rar_g2d"], amend["methods"][a.method]
    files = mod.frozen_files(a.method)
    mcfg = load_yaml(resolve_path(files["method_config"]["path"]))
    tpl = single_view_prompt(a.method, load_yaml(resolve_path(files["prompt"]["path"])))
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    type_ids = [t["type_id"] for t in tax["types"]]
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    name_to_type = {v: k for k, v in names.items()}
    tgt = load_target(cfg3, a.target, a.smoke, a.run_config if a.target == "ufg_topcam" else None)
    from surgir_bench.runner import load_config
    cfg = load_config(resolve_path(a.run_config), {k: v for k, v in (("model_path", a.model_path),) if v})
    view = tgt["view"]
    mod.query_images = lambda q, root, image_cfg, png: [prepare_image(Path(root) / view_path(q, view), max_side=image_cfg.get("max_side"),
                                                                      max_pixels=image_cfg.get("max_pixels"), encode_png=png)]
    from surgir_bench.retrieval.visual import load_fineg_kb
    fkb = load_fineg_kb(resolve_path(rg["reference_set"]))
    reps = fkb.reps
    cc = rg["clip"]
    ident = {**CF.snapshot_identity(cc["hf_model_id"], cc.get("revision")), "dtype": cc["dtype"]}
    enc = Z.CLIPEncoder({"model_id": cc["hf_model_id"], "model_revision": cc.get("revision"), "device": a.clip_device, "dtype": cc["dtype"],
                         "local_files_only": not a.allow_download, "batch_size": cc["batch_size"]})
    ids = tgt["ids"]
    qsha = tgt["bench_manifest"]["files"]["questions.jsonl"]["sha256"]
    ck = sha256_text("single_view|" + view + "|" + CF.cache_key(ident, ids, qsha, [r["image_id"] for r in reps], [names[t] for t in type_ids]))

    def build():
        arrays, timing = single_view_features(enc, tgt, CF.reference_images(fkb.root, reps), [names[t] for t in type_ids], G.TEMPLATE)
        return arrays, {"identity": {**ident, **enc.identity()}, "timing": timing, "ids_sha256": sha256_text("\n".join(ids)), "n_ids": len(ids),
                        "device": getattr(enc, "dev", None)}
    feats, fmeta = CF.get(resolve_path("results/_clip_features_hospi3"), ck, build)
    if enc.model is not None:
        import torch
        enc.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not np.array_equal(feats["q_top"], feats["q_side"]):
        raise SystemExit("single-view features must be identical for both view slots")
    from surgir_bench.methods.candidate_rec import InferenceCache
    from surgir_bench.models.factory import make_client
    gen = dict(cfg["generation"])
    if a.method == "B17":
        gen.update(dict(mcfg["verifier"]["generation"]))
    if cfg["model"].get("backend") != "local" or cfg["model"].get("enable_thinking"):
        raise SystemExit("B16 / B17 run on the local frozen Qwen3.5-9B with thinking off")
    client = make_client(cfg["model"], gen)
    cache = InferenceCache(resolve_path("results/_vlm_input_cache_hospi3"))
    out = out_dir(cfg3, a.method, a.target, a.smoke, a.method.lower())
    meta = {**common_meta(a, cfg3, tgt, tax), "bp1_frozen_files": files, "single_view_prompt": {"version": tpl["version"], "template_sha256": sha256_text(tpl["template"])},
            "upstream": R.UPSTREAM if a.method == "B16" else G.UPSTREAM, "method_version": R.VERSION if a.method == "B16" else G.VERSION,
            "run_config": {"path": rel_to_bench(resolve_path(a.run_config)), "sha256": sha256_file(resolve_path(a.run_config)),
                           "model": {k: cfg["model"].get(k) for k in ("name", "torch_dtype", "enable_thinking")}, "image": cfg["image"], "generation": gen},
            "clip": {"key": ck, "cache_hit": fmeta.get("cache_hit"), "identity": fmeta.get("identity"), "timing": fmeta.get("timing"),
                     "logit_scale": float(feats["logit_scale"])}}
    write_json(out / "metadata.json", meta)
    t_load = time.time()
    client.load()
    meta["model"] = client.describe()
    t_load = time.time() - t_load
    run_meta = {"run_id": out.name, "experiment_id": cfg3["methods"][a.method]["run"]}
    png, t0 = client.needs_png_bytes(), time.time()
    if a.method == "B16":
        memory = R.build_memory(reps, feats["refs"], tax)
        rows = mod.run_rar(ids, tgt["questions"], feats, memory, names, name_to_type, tpl, client, cache, png, tgt["root"], cfg["image"], run_meta,
                           k=int(mcfg["retrieval"]["candidates"]))
    else:
        from surgir_bench.models.constrained_qwen import TrieConstrainedDecoder
        tc = mcfg["projection"]["trie"]
        decoder = TrieConstrainedDecoder(client, num_beams=tc["num_beams"], max_new_tokens=tc["max_new_tokens"])
        meta["trie_vocabulary_check"] = G.trie_report([names[t] for t in type_ids], decoder.encode, decoder.decode, tc["max_new_tokens"])
        rows = mod.run_g2d(ids, tgt["questions"], feats, type_ids, names, name_to_type, tpl, mcfg, client, decoder, cache, png, tgt["root"],
                           cfg["image"], run_meta)
    b05 = feats["q_top"] @ feats["text_b05"].T
    for i, r in enumerate(rows):
        r["clip_b05_top1"] = type_ids[int(np.argmax(b05[i]))]          # diagnostic (B05 rule from the same features)
        r["target"] = a.target
    write_jsonl(out / "predictions.jsonl", rows)
    meta.update(status="completed", ended_at=utc_now(), timing={"model_load_seconds": round(t_load, 1), "inference_seconds": round(time.time() - t0, 1),
                "vlm_calls": sum(r["vlm_calls"] for r in rows), "records": len(rows)})
    write_json(out / "metadata.json", meta)
    print(f"{a.method} {a.target}: {len(rows)} images, {meta['timing']['vlm_calls']} VLM calls -> {rel_to_bench(out)}")
    return 0


# ----------------------------------------------------------------------------------------------- B08 plan (no call)
def b08_plan(a, cfg3: dict) -> int:
    hist = sorted(resolve_path("results/BP1B08/api/qwen4-max").glob("*/predictions.jsonl"))
    tok_in, tok_out = [], []
    for p in hist:
        for r in read_jsonl(p, tolerant=True):
            if r.get("input_tokens"):
                tok_in.append(r["input_tokens"])
                tok_out.append(r.get("output_tokens") or 0)
    api = load_yaml(resolve_path(cfg3["methods"]["B08"]["base_config"])) if resolve_path(cfg3["methods"]["B08"]["base_config"]).exists() else {}
    price = ((api.get("model") or {}).get("pricing")) or {}
    plan = {"created_at": utc_now(), "no_api_call_made": True, "targets": {},
            "api_settings": {k: (api.get("model") or {}).get(k) for k in ("name", "backend", "provider", "api_key_env", "image_detail")},
            "overlay": cfg3["methods"]["B08"]["overlays"], "cache_dir": "results/_vlm_input_cache_hospi3_api",
            "data_note": "HOSPI images would be sent to the API provider: the user checks the HOSPI licence (Zenodo 5895068) first"}
    for target in ("hospi", "ufg_topcam"):
        sl = read_json(resolve_path(cfg3["targets"][target]["sample_list"]))
        n = len(sl["sample_ids"])
        if target == "ufg_topcam":
            qs = {q["sample_id"]: q for q in load_questions(resolve_path("benchmark"))[0]}
            uniq = len({next(im["sha256"] for im in qs[s]["images"] if im["view"] == "topCam") for s in sl["sample_ids"]})
        else:
            qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(cfg3["inputs"]["root"]) / "benchmark_g1" / "questions.jsonl")}
            uniq = len({qs[s]["images"][0]["sha256"] for s in sl["sample_ids"]})
        plan["targets"][target] = {"requests": n, "unique_images (input-hash cache)": uniq}
    if tok_in:
        mi, mo = float(np.mean(tok_in)), float(np.mean(tok_out))
        calls = sum(v["unique_images (input-hash cache)"] for v in plan["targets"].values())
        plan["historical_dual_view_tokens"] = {"source": [rel_to_bench(p) for p in hist], "mean_input": round(mi, 1), "mean_output": round(mo, 1)}
        plan["estimate"] = {"calls": calls, "upper_bound_input_tokens": round(calls * mi), "output_tokens": round(calls * mo),
                            "note": "upper bound: dual-view input tokens per request; one image needs fewer"}
        if price:
            plan["estimate"]["upper_bound_cost_usd"] = round(calls * (mi * price["input_per_1m_tokens"] + mo * price["output_per_1m_tokens"]) / 1e6, 2)
            plan["estimate"]["pricing"] = {**price, "source": cfg3["b08_plan"]["pricing_source"], "verified_by_user": False}
    plan["commands"] = {t: (f"../.venv/bin/python scripts/run_experiment.py --config {cfg3['methods']['B08']['base_config']} "
                            f"--overlay {cfg3['methods']['B08']['overlays'][0]} --overlay configs/hospi_external/benchmark_phase3/b08_{'hospi' if t == 'hospi' else 'ufg'}.yaml "
                            f"--sample-list {cfg3['targets'][t]['sample_list']}"
                            + (" --dataset-root data/hospi/phase3/aliases_g1 --benchmark-root data/hospi/phase3/benchmark_g1" if t == "hospi" else "")
                            + " --yes") for t in ("hospi", "ufg_topcam")}
    write_json(resolve_path("reports/hospi_phase3_b08_api_plan.json"), plan)
    print(json.dumps(plan, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["zeroshot", "rar-g2d", "b08-plan"])
    ap.add_argument("--method", choices=["B05", "B06", "B16", "B17"])
    ap.add_argument("--target", choices=["hospi", "ufg_topcam"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run-config", help="UFG-SIC server config (dataset / benchmark root; for B16 / B17 also the model)")
    ap.add_argument("--model-path")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--clip-device", default="auto")
    ap.add_argument("--allow-download", action="store_true", help="CLIP: allow a download (default: local snapshot only)")
    ap.add_argument("--config", default=PHASE3)
    a = ap.parse_args()
    cfg3 = load_yaml(resolve_path(a.config))
    if a.mode == "b08-plan":
        return b08_plan(a, cfg3)
    if not a.method or not a.target:
        raise SystemExit("--method and --target are required")
    if a.mode == "zeroshot" and a.method not in ("B05", "B06") or a.mode == "rar-g2d" and a.method not in ("B16", "B17"):
        raise SystemExit(f"{a.method} does not belong to mode {a.mode}")
    if a.mode == "rar-g2d" and not a.run_config:
        raise SystemExit("--run-config (the TV2A server config) is required for B16 / B17")
    return zeroshot(a, cfg3) if a.mode == "zeroshot" else rar_g2d(a, cfg3)


if __name__ == "__main__":
    sys.exit(main())
