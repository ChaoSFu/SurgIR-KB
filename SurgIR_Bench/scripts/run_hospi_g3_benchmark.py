#!/usr/bin/env python3
"""HOSPI G3 benchmark (docs/hospi_g3_benchmark_protocol.md): server runs of the frozen phase-3 methods on the G3 test set.

  python scripts/run_hospi_g3_benchmark.py supervised --method B01|B02|B03|B04 [--smoke]
  python scripts/run_hospi_g3_benchmark.py zeroshot   --method B05|B06 [--smoke]
  python scripts/run_hospi_g3_benchmark.py rar-g2d    --method B16|B17 --run-config <TV2A server yaml> [--smoke]
  python scripts/run_hospi_g3_benchmark.py b08-plan

Inputs: data/hospi/g3 (scripts/hospi_g3_prepare.py build + aliases), knowledge/fineg_kb_v1_g3. Same code, checkpoints,
templates, prompts and settings as phase 3 (scripts/run_hospi_g1_benchmark.py, scripts/train_ufg_single_view_supervised.py);
only the query set, the vocabulary and the memory change:
* B01-B04: the phase-3 final checkpoints (3 seeds each) predict the G3 images - no retraining, no selection, no adaptation;
  the output space stays the 24 dev-seen types (L1 only is scored).
* B05 / B06: bp1/zeroshot.classify over 125 names (94 base + 31 G3 canonical names), template unchanged; every class score
  is stored (topk = 125) so Protocol B (112 indexed types) is a restriction of the same scores.
* B16: RAR memory = the CLIP features of the 430 FineG KB v1 + G3 references; B17: G2D over the 125 names. CLIP features,
  verification, prompts, decoding and the single-view adaptation are those of phase 3.
Ground truth is never read. Outputs: results/HOSPI_G3_<B>/<target>/<run>/ and results/HOSPI_G3_supervised/.
"""
from __future__ import annotations

import argparse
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

CONFIG = "configs/hospi_external/benchmark_g3/g3.yaml"
BP1 = "configs/benchmark_phase1/protocol.yaml"
CHUNK = 256                                                   # images held in memory at once (results do not depend on it)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def g1_runner():
    return _load("run_hospi_g1_benchmark", "run_hospi_g1_benchmark.py")


def inputs_check(cfg: dict) -> dict:
    """data/hospi/g3 must be the build recorded in g3_inputs.json (every file hash)."""
    root = resolve_path(cfg["inputs"]["root"])
    man = read_json(root / "g3_inputs.json")
    bad = [n for n, h in man["files"].items() if sha256_file(root / n) != h]
    if bad:
        raise SystemExit(f"data/hospi/g3 differs from its g3_inputs.json: {bad[:5]}")
    return {"path": rel_to_bench(root / "g3_inputs.json"), "sha256": sha256_file(root / "g3_inputs.json"), "knowledge": man["knowledge"]}


def load_target(cfg: dict, smoke: bool) -> dict:
    name = "smoke" if smoke else "hospi_g3"
    t = cfg["targets"][name]
    sl_path = resolve_path(t["sample_list"])
    sl = read_json(sl_path)
    bench, root = resolve_path(cfg["inputs"]["root"]) / t["benchmark"], resolve_path(t["alias_dir"])
    qlist, bman = load_questions(bench)
    qs = {q["sample_id"]: q for q in qlist}
    ids = list(sl["sample_ids"])
    if not smoke and len(ids) != int(cfg["inputs"]["expected"]):
        raise SystemExit(f"G3 sample list has {len(ids)} images, frozen {cfg['inputs']['expected']}")
    vi = verify_images([qs[s] for s in ids], root, tuple(bman.get("views") or ("image",)))
    if not vi["ok"]:
        raise SystemExit(f"query images do not match the question set (run hospi_g3_prepare.py aliases): {vi['missing'][:3]} {vi['hash_mismatch'][:3]}")
    return {"name": name, "questions": qs, "ids": ids, "root": root, "view": "image", "bench_manifest": bman, "image_check": vi,
            "sample_list": {"path": rel_to_bench(sl_path), "name": sl["name"], "sha256": sha256_file(sl_path), "n": len(ids)}}


def vocabulary(cfg: dict) -> dict:
    """125 names: the frozen 94-type taxonomy (unchanged order) + the 31 G3 types (canonical names only)."""
    proto = load_yaml(resolve_path(BP1))
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    vp = resolve_path(cfg["knowledge"]["vocabulary"])
    voc = read_json(vp)
    types = [{"type_id": t["type_id"], "canonical_name": t["canonical_name"]} for t in tax["types"]]
    types += [{"type_id": t["type_id"], "canonical_name": t["canonical_name"]} for t in voc["types"]]
    names = [t["canonical_name"].strip().lower() for t in types]
    if len(types) != 125 or len(set(names)) != len(names) or len({t["type_id"] for t in types}) != 125:
        raise SystemExit("the G3 vocabulary must hold 125 distinct type ids and names")
    indexed = [t["type_id"] for t in tax["types"]] + [t["type_id"] for t in voc["types"] if t["indexed"]]
    return {"tax": tax, "types": types, "type_ids": [t["type_id"] for t in types], "indexed": indexed,
            "file": {"path": rel_to_bench(vp), "sha256": sha256_file(vp)}}


def out_dir(cfg: dict, method: str, tgt: dict, tag: str) -> Path:
    d = resolve_path("results") / cfg["methods"][method]["run"] / tgt["name"] / f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def common_meta(a, cfg: dict, tgt: dict, V: dict, inp: dict) -> dict:
    return {"status": "running", "started_at": utc_now(), "method": a.method, "run": cfg["methods"][a.method]["run"], "target": tgt["name"],
            "smoke": a.smoke, "g3_config": {"path": CONFIG, "sha256": sha256_file(resolve_path(CONFIG))},
            "protocol": {"path": cfg["protocol"], "sha256": sha256_file(resolve_path(cfg["protocol"].replace("SurgIR_Bench/", "", 1)))},
            "g3_inputs": inp, "sample_list": tgt["sample_list"], "view": tgt["view"], "query_views": 1,
            "questions_sha256": tgt["bench_manifest"]["files"]["questions.jsonl"]["sha256"], "image_check": tgt["image_check"],
            "taxonomy_sha256": V["tax"]["sha256"], "vocabulary": {**V["file"], "n_types": len(V["types"]), "n_indexed": len(V["indexed"])},
            "ground_truth_read": False, "packages": package_versions(["torch", "transformers", "numpy", "pillow"]),
            "git": {k: v for k, v in git_info().items() if k != "dirty_files"}}


# ----------------------------------------------------------------------------------------------- B05 / B06
def zeroshot(a, cfg: dict) -> int:
    G1 = g1_runner()
    proto = load_yaml(resolve_path(BP1))
    inp, V = inputs_check(cfg), vocabulary(cfg)
    tgt = load_target(cfg, a.smoke)
    w = proto["methods"][a.method]["weights"]
    enc_cfg = {"model_id": w["hf_model_id"], "model_revision": w.get("revision"), "device": a.device,
               "local_files_only": True if a.method == "B06" else not a.allow_download}
    if a.model_path:
        enc_cfg["model_path"] = a.model_path
    enc = Z.make_encoder(proto["methods"][a.method]["encoder"], enc_cfg)
    out = out_dir(cfg, a.method, tgt, proto["methods"][a.method]["encoder"])
    meta = {**common_meta(a, cfg, tgt, V, inp), "template": Z.TEMPLATE, "bp1_method": {"protocol": BP1, "weights": w},
            "rule": "bp1/zeroshot.classify on one image over 125 names; every class score stored (Protocol B = restriction to the 112 indexed types)"}
    write_json(out / "metadata.json", meta)
    t0 = time.time()
    enc.load()
    t_load = time.time() - t0
    preds, timing = [], {"text_encoding_seconds": 0.0, "image_seconds": 0.0}
    for i in range(0, len(tgt["ids"]), CHUNK):
        pairs = [{"sample_id": s, "images": [G1.load_image(tgt["questions"][s], tgt["root"], tgt["view"])]} for s in tgt["ids"][i:i + CHUNK]]
        p, t = Z.classify(enc, pairs, V["types"], V["tax"]["dev_seen_types"], topk=len(V["types"]))
        preds += p
        for k in ("text_encoding_seconds", "image_seconds"):
            timing[k] += t[k]
    timing["latency_ms_per_image"] = round(1000 * timing["image_seconds"] / max(1, len(preds)), 3)
    write_jsonl(out / "predictions.jsonl", [{**p, "target": tgt["name"]} for p in preds])
    import torch
    ids = set(V["type_ids"])
    meta.update(status="completed", ended_at=utc_now(), encoder={**enc.identity(), "n_params": sum(x.numel() for x in enc.model.parameters())},
                timing={**timing, "model_load_seconds": round(t_load, 2)}, device=getattr(enc, "dev", None),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                checks={"vocabulary_125": len(V["types"]) == 125, "predictions_in_vocabulary": all(p["pred_type"] in ids for p in preds),
                        "all_scores_stored": all(len(p["topk"]) == 125 for p in preds), "records": len(preds) == len(tgt["ids"])})
    write_json(out / "metadata.json", meta)
    print(f"{a.method} {tgt['name']}: {len(preds)} images -> {rel_to_bench(out)} {meta['checks']}")
    return 0


# ----------------------------------------------------------------------------------------------- B16 / B17
def rar_g2d(a, cfg: dict) -> int:
    G1 = g1_runner()
    mod = G1.bp1_script()
    from surgir_bench.methods import g2d as G
    from surgir_bench.methods import rar as R
    from surgir_bench.models.base import prepare_image
    from surgir_bench.retrieval.visual import load_fineg_kb
    from surgir_bench.runner import load_config
    amend = load_yaml(resolve_path(mod.AMENDMENT))
    rg = amend["rar_g2d"]
    files = mod.frozen_files(a.method)
    mcfg = load_yaml(resolve_path(files["method_config"]["path"]))
    tpl = G1.single_view_prompt(a.method, load_yaml(resolve_path(files["prompt"]["path"])))
    inp, V = inputs_check(cfg), vocabulary(cfg)
    type_ids = V["type_ids"]
    names = {t["type_id"]: t["canonical_name"] for t in V["types"]}
    name_to_type = {v: k for k, v in names.items()}
    tgt = load_target(cfg, a.smoke)
    rcfg = load_config(resolve_path(a.run_config), {k: v for k, v in (("model_path", a.model_path),) if v})
    view = tgt["view"]
    mod.query_images = lambda q, root, image_cfg, png: [prepare_image(Path(root) / G1.view_path(q, view), max_side=image_cfg.get("max_side"),
                                                                      max_pixels=image_cfg.get("max_pixels"), encode_png=png)]
    kb_path = resolve_path(cfg["knowledge"]["fineg_kb"])
    fkb = load_fineg_kb(kb_path)
    if fkb.manifest["content_hash"] != inp["knowledge"]["fineg_kb_v1_g3"]:
        raise SystemExit("knowledge/fineg_kb_v1_g3 is not the one recorded by hospi_g3_prepare.py build")
    reps = fkb.reps
    cc = rg["clip"]
    ident = {**CF.snapshot_identity(cc["hf_model_id"], cc.get("revision")), "dtype": cc["dtype"]}
    enc = Z.CLIPEncoder({"model_id": cc["hf_model_id"], "model_revision": cc.get("revision"), "device": a.clip_device, "dtype": cc["dtype"],
                         "local_files_only": not a.allow_download, "batch_size": cc["batch_size"]})
    ids = tgt["ids"]
    qsha = tgt["bench_manifest"]["files"]["questions.jsonl"]["sha256"]
    ck = sha256_text("single_view|" + view + "|" + CF.cache_key(ident, ids, qsha, [r["image_id"] for r in reps], [names[t] for t in type_ids]))

    def build():
        arrays, timing = G1.single_view_features(enc, tgt, CF.reference_images(fkb.root, reps), [names[t] for t in type_ids], G.TEMPLATE)
        return arrays, {"identity": {**ident, **enc.identity()}, "timing": timing, "ids_sha256": sha256_text("\n".join(ids)), "n_ids": len(ids),
                        "device": getattr(enc, "dev", None)}
    feats, fmeta = CF.get(resolve_path("results/_clip_features_hospi_g3"), ck, build)
    if enc.model is not None:
        import torch
        enc.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not np.array_equal(feats["q_top"], feats["q_side"]):
        raise SystemExit("single-view features must be identical for both view slots")
    from surgir_bench.methods.candidate_rec import InferenceCache
    from surgir_bench.models.factory import make_client
    gen = dict(rcfg["generation"])
    if a.method == "B17":
        gen.update(dict(mcfg["verifier"]["generation"]))
    if rcfg["model"].get("backend") != "local" or rcfg["model"].get("enable_thinking"):
        raise SystemExit("B16 / B17 run on the local frozen Qwen3.5-9B with thinking off")
    client = make_client(rcfg["model"], gen)
    cache = InferenceCache(resolve_path("results/_vlm_input_cache_hospi_g3"))
    out = out_dir(cfg, a.method, tgt, a.method.lower())
    meta = {**common_meta(a, cfg, tgt, V, inp), "bp1_frozen_files": files,
            "single_view_prompt": {"version": tpl["version"], "template_sha256": sha256_text(tpl["template"])},
            "upstream": R.UPSTREAM if a.method == "B16" else G.UPSTREAM, "method_version": R.VERSION if a.method == "B16" else G.VERSION,
            "fineg_kb": {"path": rel_to_bench(kb_path), "content_hash": fkb.manifest["content_hash"], "n_references": len(reps)},
            "run_config": {"path": rel_to_bench(resolve_path(a.run_config)), "sha256": sha256_file(resolve_path(a.run_config)),
                           "model": {k: rcfg["model"].get(k) for k in ("name", "torch_dtype", "enable_thinking")}, "image": rcfg["image"], "generation": gen},
            "clip": {"key": ck, "cache_hit": fmeta.get("cache_hit"), "identity": fmeta.get("identity"), "timing": fmeta.get("timing"),
                     "logit_scale": float(feats["logit_scale"])}}
    write_json(out / "metadata.json", meta)
    t_load = time.time()
    client.load()
    meta["model"] = client.describe()
    t_load = time.time() - t_load
    run_meta = {"run_id": out.name, "experiment_id": cfg["methods"][a.method]["run"]}
    png, t0 = client.needs_png_bytes(), time.time()
    if a.method == "B16":
        memory = R.build_memory(reps, feats["refs"], {"types": V["types"]})
        meta["memory"] = {"n_references": len(memory["entries"]), "n_types": len(set(memory["types"])),
                          "reference_ids_sha256": sha256_text("\n".join(e["ref_image_id"] for e in memory["entries"]))}
        rows = mod.run_rar(ids, tgt["questions"], feats, memory, names, name_to_type, tpl, client, cache, png, tgt["root"], rcfg["image"], run_meta,
                           k=int(mcfg["retrieval"]["candidates"]))
    else:
        from surgir_bench.models.constrained_qwen import TrieConstrainedDecoder
        tc = mcfg["projection"]["trie"]
        decoder = TrieConstrainedDecoder(client, num_beams=tc["num_beams"], max_new_tokens=tc["max_new_tokens"])
        meta["trie_vocabulary_check"] = G.trie_report([names[t] for t in type_ids], decoder.encode, decoder.decode, tc["max_new_tokens"])
        rows = mod.run_g2d(ids, tgt["questions"], feats, type_ids, names, name_to_type, tpl, mcfg, client, decoder, cache, png, tgt["root"],
                           rcfg["image"], run_meta)
    b05 = feats["q_top"] @ feats["text_b05"].T
    for i, r in enumerate(rows):
        r["clip_b05_top1"] = type_ids[int(np.argmax(b05[i]))]          # diagnostic (B05 rule from the same features)
        r["target"] = tgt["name"]
    write_jsonl(out / "predictions.jsonl", rows)
    meta.update(status="completed", ended_at=utc_now(), timing={"model_load_seconds": round(t_load, 1), "inference_seconds": round(time.time() - t0, 1),
                "vlm_calls": sum(r["vlm_calls"] for r in rows), "records": len(rows)})
    write_json(out / "metadata.json", meta)
    print(f"{a.method} {tgt['name']}: {len(rows)} images, {meta['timing']['vlm_calls']} VLM calls -> {rel_to_bench(out)}")
    return 0


# ----------------------------------------------------------------------------------------------- B01-B04 (predict only)
def supervised(a, cfg: dict) -> int:
    import torch
    from surgir_bench.bp1 import supervised as S
    from surgir_bench.hospi import single_view_supervised as SV
    proto = load_yaml(resolve_path(BP1))
    m = proto["methods"][a.method]
    scfg = {**proto["supervised"], "lr": proto["supervised"]["lr"][m["backbone"]]}
    size = int(scfg["image_size"])
    if not (a.device.startswith("cuda") and torch.cuda.is_available()):
        raise SystemExit("B01-B04 predict on CUDA, as in phase 3")
    inp, V = inputs_check(cfg), vocabulary(cfg)
    tgt = load_target(cfg, a.smoke)
    ck_root = resolve_path(cfg["supervised"]["checkpoints_root"]) / cfg["methods"][a.method]["phase3_run"] / "final"
    cks = sorted(ck_root.glob("*/checkpoint.pt"))
    seeds = [read_json(c.parent / "metadata.json") for c in cks]
    if len(cks) != len(scfg["seeds"]) or any(s.get("status") != "completed" or not s.get("is_protocol_run") for s in seeds):
        raise SystemExit(f"expected {len(scfg['seeds'])} completed phase-3 protocol final runs under {ck_root}, found {len(cks)}")
    run = cfg["methods"][a.method]["run"]
    for ck, sm in zip(cks, seeds):
        d = resolve_path(cfg["supervised"]["out_root"]) / run / tgt["name"] / f"{time.strftime('%Y%m%d-%H%M%S')}_seed{sm['seed']}"
        d.mkdir(parents=True, exist_ok=False)
        st = torch.load(ck, map_location="cpu", weights_only=False)
        classes = st["classes"]
        if classes != V["tax"]["dev_seen_types"] and sorted(classes) != sorted(V["tax"]["dev_seen_types"]):
            raise SystemExit("checkpoint classes differ from the frozen dev-seen types")
        meta = {**common_meta(a, cfg, tgt, V, inp), "name": m["name"] + " (phase-3 TopCam-only checkpoint, G3 prediction only)",
                "seed": sm["seed"], "epochs": sm.get("epochs"), "backbone": m["backbone"], "mode": m["mode"], "classes": classes,
                "checkpoint": {"path": rel_to_bench(ck), "sha256": sha256_file(ck), "recorded_sha256": (sm.get("checkpoint") or {}).get("sha256"),
                               "phase3_run": rel_to_bench(ck.parent)},
                "retraining": False, "hospi_used_for_training_or_selection": False, "config": scfg, "device": a.device,
                "gpu": torch.cuda.get_device_name(0)}
        if meta["checkpoint"]["sha256"] != meta["checkpoint"]["recorded_sha256"]:
            raise SystemExit(f"{ck} does not match the hash recorded by its phase-3 run")
        write_json(d / "metadata.json", meta)
        model, info = SV.new_model(m["backbone"], len(classes), size, st["part"] == "head")   # head-only: frozen ImageNet backbone, as trained
        (model.head if st["part"] == "head" else model).load_state_dict(st["state_dict"])
        model = model.to(a.device).eval()
        rows, t0 = [], time.time()
        for i in range(0, len(tgt["ids"]), CHUNK):
            items = [{"sample_id": s, "image": tgt["questions"][s]["images"][0]["path"], "label": None} for s in tgt["ids"][i:i + CHUNK]]
            preds = S.predict(model, SV.load_single(items, tgt["root"], size), scfg, a.device, m["mode"], timing=True)
            rows += [{"sample_id": p["sample_id"], "target": tgt["name"], "pred_type": classes[p["pred"]],
                      "topk": [[classes[j], v] for j, v in p["topk"]], "latency_ms": p.get("latency_ms")} for p in preds]
        write_jsonl(d / "predictions.jsonl", rows)
        meta.update(status="completed", ended_at=utc_now(), backbone_info=info,
                    inference={"images": len(rows), "seconds": round(time.time() - t0, 2), "batch_size": 1, "precision": scfg.get("precision"),
                               "eval_mode": True, "tta": False, "batchnorm_adaptation": False})
        write_json(d / "metadata.json", meta)
        print(f"{a.method} seed {sm['seed']}: {len(rows)} images -> {rel_to_bench(d)}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------- B08 plan (no call)
def b08_plan(a, cfg: dict) -> int:
    """Request plan and cost estimate from the phase-3 HOSPI G1 B08 run (single image, same API settings); no call is made."""
    hist = sorted(Path(resolve_path(a.b08_history)).rglob("predictions.jsonl"))
    tok_in, tok_out, cost = [], [], []
    for p in hist:
        for r in read_jsonl(p, tolerant=True):
            if r.get("input_tokens"):
                tok_in.append(r["input_tokens"])
                tok_out.append(r.get("output_tokens") or 0)
                if r.get("cost_usd") is not None:
                    cost.append(float(r["cost_usd"]))
    g3 = read_json(resolve_path(cfg["targets"]["hospi_g3"]["sample_list"]))
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(cfg["inputs"]["root"]) / "benchmark_g3" / "questions.jsonl")}
    plan = {"created_at": utc_now(), "no_api_call_made": True, "requests": len(g3["sample_ids"]),
            "unique_images (input-hash cache)": len({qs[s]["images"][0]["sha256"] for s in g3["sample_ids"]}),
            "overlay": cfg["methods"]["B08"]["overlay"], "cache_dir": "results/_vlm_input_cache_hospi_g3_api",
            "data_note": "HOSPI images are sent to the API provider: the owner confirms the HOSPI licence (Zenodo 5895068) and the budget first"}
    if tok_in:
        mi, mo = float(np.mean(tok_in)), float(np.mean(tok_out))
        plan["phase3_g1_tokens"] = {"source": [rel_to_bench(p) for p in hist], "requests": len(tok_in), "mean_input": round(mi, 1), "mean_output": round(mo, 1)}
        n = plan["unique_images (input-hash cache)"]
        plan["estimate"] = {"input_tokens": round(n * mi), "output_tokens": round(n * mo),
                            "basis": "mean tokens per single-image request of the phase-3 HOSPI G1 B08 run (same prompt, API settings)"}
        if cost:
            plan["phase3_g1_tokens"]["cost_usd_recorded"] = round(sum(cost), 4)
            plan["estimate"]["cost_usd"] = round(n * sum(cost) / len(cost), 2)
            plan["estimate"]["cost_note"] = "phase-3 cost per request (price table of the API config at that time) x G3 requests; the owner checks current prices"
    else:
        plan["phase3_g1_tokens"] = None
    plan["command"] = ("../.venv/bin/python scripts/run_experiment.py --config <phase-3 B08 API config> "
                       f"--overlay configs/ng5_decoding_main.yaml --overlay {cfg['methods']['B08']['overlay']} "
                       f"--sample-list {cfg['targets']['hospi_g3']['sample_list']} --dataset-root {cfg['targets']['hospi_g3']['alias_dir']} "
                       f"--benchmark-root {cfg['inputs']['root']}/benchmark_g3 --yes")
    out = resolve_path("results/HOSPI_G3_B08_plan.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, plan)
    print(json.dumps(plan, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["supervised", "zeroshot", "rar-g2d", "b08-plan"])
    ap.add_argument("--method", choices=["B01", "B02", "B03", "B04", "B05", "B06", "B16", "B17"])
    ap.add_argument("--smoke", action="store_true", help="8 G3 reference images (never a test image)")
    ap.add_argument("--run-config", help="TV2A server config (B16 / B17: the local Qwen3.5-9B)")
    ap.add_argument("--model-path")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--clip-device", default="auto")
    ap.add_argument("--allow-download", action="store_true", help="CLIP: allow a download (default: local snapshot only)")
    ap.add_argument("--b08-history", default="results/HOSPI3_B08", help="b08-plan: folder of the phase-3 HOSPI G1 B08 run (token counts)")
    ap.add_argument("--config", default=CONFIG)
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(a.config))
    if a.mode == "b08-plan":
        return b08_plan(a, cfg)
    allowed = {"supervised": ("B01", "B02", "B03", "B04"), "zeroshot": ("B05", "B06"), "rar-g2d": ("B16", "B17")}[a.mode]
    if a.method not in allowed:
        raise SystemExit(f"--method must be one of {allowed} for {a.mode}")
    if a.mode == "rar-g2d" and not a.run_config:
        raise SystemExit("--run-config (the TV2A server config) is required for B16 / B17")
    if a.mode == "supervised" and a.device == "auto":
        a.device = "cuda"
    return {"supervised": supervised, "zeroshot": zeroshot, "rar-g2d": rar_g2d}[a.mode](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
