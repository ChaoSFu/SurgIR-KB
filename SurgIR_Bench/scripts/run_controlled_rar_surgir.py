#!/usr/bin/env python3
"""Controlled comparison of retrieval and recognition mechanisms: the two new conditions C2 / C3 (inference side, server).

  python scripts/run_controlled_rar_surgir.py --condition C2 --split smoke --run-config configs/e4new_qwen35_9b_local.server.yaml
  python scripts/run_controlled_rar_surgir.py --condition C3 --split smoke --run-config configs/e4new_qwen35_9b_local.server.yaml
  python scripts/run_controlled_rar_surgir.py --condition C2 --split test  --run-config configs/e4new_qwen35_9b_local.server.yaml
  python scripts/run_controlled_rar_surgir.py --condition C3 --split test  --run-config configs/e4new_qwen35_9b_local.server.yaml

* C2 = B16's RAR ranking with the frozen R14 top 5 that SurgIR showed (names only); C3 = C2 plus SurgIR's condition-A
  candidate lines (name, family, verified aliases), rebuilt with SurgIR's own renderer and checked per sample against the
  input-hash key recorded in the SurgIR run (TV2A on test, P3A on the dev smoke pairs). Frozen settings:
  configs/benchmark_phase1/controlled_rar_surgir.yaml, rar_r14.yaml, rar_r14_compact.yaml, the two prompts.
* The B16 code path is reused, not re-implemented: query images, cached model calls, the official RAR parser and fallback
  (scripts/run_bp1_rar_g2d.py, methods/rar.py). Decoding is the run config's (B16 = B11: greedy, 512 tokens, batch 1).
* Writes input_audit.jsonl next to the predictions (query image hashes, candidate ids / order / names / aliases / family,
  rendered-knowledge and prompt hashes, checkpoint and decoding hashes). No ground truth is read here.
* smoke = the first 3 unique dev_v2 pairs; a second pass must be served entirely from the cache.
Outputs: results/BP1/BP1C2|BP1C3/<smoke|test>/<run>/ (metadata.json, predictions.jsonl, input_audit.jsonl).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import controlled as C  # noqa: E402
from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, package_versions, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, sha256_text, utc_now, write_json, write_jsonl)
from surgir_bench.methods import rar as R  # noqa: E402

PROTOCOL = "configs/benchmark_phase1/protocol.yaml"
CONTROLLED = "configs/benchmark_phase1/controlled_rar_surgir.yaml"
RAR_PROMPT = "prompts/bp1_rar_rank_icl_v1.yaml"


def _b16():
    """scripts/run_bp1_rar_g2d.py (B16) as a module: its query images, cached calls and record fields are reused as they are."""
    spec = importlib.util.spec_from_file_location("run_bp1_rar_g2d", Path(__file__).resolve().parent / "run_bp1_rar_g2d.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B16 = _b16()


def frozen_files(condition: str) -> dict:
    ctl = load_yaml(resolve_path(CONTROLLED))
    cfg_path = ctl["conditions"][condition]["config"]
    cfg = load_yaml(resolve_path(cfg_path))
    out = {"protocol": PROTOCOL, "controlled": CONTROLLED, "condition_config": cfg_path, "base_config": cfg["base_config"], "prompt": cfg["prompt"]}
    if condition == "C3":
        out["rar_prompt"] = RAR_PROMPT
    return {k: {"path": p, "sha256": sha256_file(resolve_path(p))} for k, p in out.items()}


def build_inputs(condition: str, ids: list[str], questions: dict, top5: dict, names: dict, rar_tpl: dict, compact_tpl: dict | None,
                 surgir=None) -> dict[str, dict]:
    """Per sample: the 5 candidates (R14 order), the knowledge lines (C3) and the prompt. surgir = (method, recorded keys)."""
    out = {}
    for s in ids:
        cands = list(top5[s])
        row = {"candidates": cands, "names": [names[t] for t in cands]}
        if surgir is not None:
            method, keys = surgir
            k = C.compact_knowledge(method, questions[s])
            if k["types"] != cands:
                raise SystemExit(f"{s}: SurgIR's shown candidates {k['types']} differ from the frozen R14 top 5 {cands}")
            if k["names"] != row["names"]:
                raise SystemExit(f"{s}: candidate names differ between the KB package and the taxonomy")
            row.update(lines=k["lines"], families=k["families"], aliases=k["aliases"], rendered_sha256=k["rendered_sha256"],
                       surgir_key=k["surgir_key"], surgir_key_matches=(k["surgir_key"] == keys.get(s)))
        row["prompt"] = C.c3_prompt(rar_tpl, compact_tpl, row["names"], row["lines"]) if condition == "C3" else C.c2_prompt(rar_tpl, row["names"])
        out[s] = row
    return out


def rank_all(ids, inputs, questions, name_to_type, client, cache, png, dataset_root, image_cfg, run_meta) -> list[dict]:
    rows = []
    for i, s in enumerate(ids):
        x = inputs[s]
        parts = [*B16.query_images(questions[s], dataset_root, image_cfg, png), x["prompt"]]
        res, info = B16.cached_call(client, cache, parts, {**run_meta, "sample_id": s})
        row = {"sample_id": s, "retrieval": {"source": "R14", "top1": x["candidates"][0], "candidates": x["candidates"]},
               "prompt_sha256": sha256_text(x["prompt"]), "raw_response": res.raw_response, "vlm": B16.vlm_fields(res, info)}
        if res.status != "success":
            row.update(pred_type=None, pred_source="inference_error", parse=None)
        else:
            parsed = R.parse_ranking(res.raw_response, name_to_type, x["candidates"])
            pred, src = R.decide(parsed, x["candidates"][0])
            row.update(pred_type=pred, pred_source=src, parse=parsed)
        row["vlm_calls"] = int(row["vlm"]["vlm_call"])
        rows.append(row)
        print(f"  [{i + 1}/{len(ids)}] {s}: {row['pred_source']}{' (cache)' if info['hit'] else ''}", flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=["C2", "C3"])
    ap.add_argument("--split", required=True, choices=["smoke", "test"])
    ap.add_argument("--run-config", required=True, help="the SurgIR / B16 server config: dataset root, model, image, generation")
    ap.add_argument("--dataset-root")
    ap.add_argument("--model-path")
    ap.add_argument("--out-root", default=None)
    a = ap.parse_args()

    files = frozen_files(a.condition)
    proto, ctl = load_yaml(resolve_path(PROTOCOL)), load_yaml(resolve_path(CONTROLLED))
    ccfg = load_yaml(resolve_path(files["condition_config"]["path"]))
    rar_tpl = load_yaml(resolve_path(RAR_PROMPT))
    compact_tpl = load_yaml(resolve_path(ccfg["prompt"])) if a.condition == "C3" else None
    if compact_tpl is not None and compact_tpl["base_prompt"] != RAR_PROMPT:
        raise SystemExit("the C3 prompt must build on the B16 prompt")
    tax = T.load(resolve_path(proto["taxonomy"]["path"]), proto["taxonomy"]["sha256"])
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}
    name_to_type = {v: k for k, v in names.items()}
    d = proto["data"]
    key = "dev" if a.split == "smoke" else "test"
    if sha256_file(resolve_path(d[key]["sample_list"])) != d[key]["sha256"]:
        raise SystemExit(f"{d[key]['sample_list']} differs from the frozen split")

    from surgir_bench.runner import load_config
    cfg = load_config(resolve_path(a.run_config), {k: v for k, v in (("dataset_root", a.dataset_root), ("model_path", a.model_path)) if v})
    root = resolve_path(cfg["dataset"]["root"])
    from surgir_bench.dataset.questions import load_questions, verify_images
    qlist, bman = load_questions(resolve_path(cfg["dataset"].get("benchmark_root", "benchmark")))
    questions = {q["sample_id"]: q for q in qlist}
    split_ids = read_json(resolve_path(d[key]["sample_list"]))["sample_ids"]
    ids = B16.smoke_ids(split_ids, questions) if a.split == "smoke" else split_ids
    vi = verify_images([questions[s] for s in ids], root)
    if not vi["ok"]:
        raise SystemExit(f"query images do not match the benchmark: {vi['missing'][:3]} {vi['hash_mismatch'][:3]}")

    # ---- frozen R14 top 5 (the candidates SurgIR showed) and, for C3, SurgIR's own knowledge lines
    src = ctl["sources"]["r14_candidates"]["test" if a.split == "test" else "smoke"]
    ranks, cinfo = C.load_frozen_candidates(resolve_path(src["root"]), src["generator"])
    if src.get("sha256") and cinfo["sha256"] != src["sha256"]:
        raise SystemExit("the R14 candidate file differs from the frozen one")
    top5 = {s: ranks[s][:5] for s in ids}
    surgir_run = resolve_path(ctl["sources"]["surgir_run"]["test" if a.split == "test" else "smoke"])
    surgir_rows = {r["sample_id"]: r for r in read_jsonl(surgir_run / "predictions.jsonl")}
    for s in ids:                                            # SurgIR's recorded shown candidates (no labels in this file)
        if (surgir_rows[s].get("candidates") or {}).get("types") != top5[s]:
            raise SystemExit(f"{s}: the frozen R14 top 5 differs from what the SurgIR run showed")
    surgir = None
    if a.condition == "C3":
        method, fp = C.surgir_condition_a(surgir_run, ranks, root, resolve_path(ctl["sources"]["candidate_kb"]),
                                          resolve_path(ctl["sources"]["fineg_kb"]))
        surgir = (method, {s: surgir_rows[s]["inference_cache"]["key"] for s in ids})
    inputs = build_inputs(a.condition, ids, questions, top5, names, rar_tpl, compact_tpl, surgir)
    if a.condition == "C3" and not all(x["surgir_key_matches"] for x in inputs.values()):
        bad = [s for s, x in inputs.items() if not x["surgir_key_matches"]]
        raise SystemExit(f"{len(bad)} rebuilt SurgIR requests differ from the recorded ones (e.g. {bad[:3]}): C3 would not match C4")

    # ---- VLM (the SurgIR / B16 model and decoding)
    from surgir_bench.methods.candidate_rec import InferenceCache
    from surgir_bench.models.factory import make_client
    if cfg["model"].get("backend") != "local" or cfg["model"].get("enable_thinking"):
        raise SystemExit("C2 / C3 run on the local frozen Qwen3.5-9B with thinking off")
    client = make_client(cfg["model"], dict(cfg["generation"]))
    cache = InferenceCache(resolve_path(ctl["run"]["inference_cache"]))
    exp = ctl["conditions"][a.condition]["run"]
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{a.condition.lower()}"
    out = resolve_path(a.out_root or ctl["run"]["results_root"]) / exp / a.split / run_id
    out.mkdir(parents=True, exist_ok=False)
    meta = {"status": "running", "started_at": utc_now(), "condition": a.condition, "name": ctl["conditions"][a.condition]["name"],
            "experiment_id": exp, "split": a.split, "n_samples": len(ids), "sample_ids_sha256": sha256_text("\n".join(ids)), "image_check": vi,
            "protocol": {"path": PROTOCOL, "sha256": files["protocol"]["sha256"], "controlled_version": ctl["version"]},
            "frozen_files": files, "taxonomy_sha256": tax["sha256"], "questions_sha256": bman["files"]["questions.jsonl"]["sha256"],
            "candidates": {**cinfo, "top_k": 5, "surgir_run": rel_to_bench(surgir_run)},
            "run_config": {"path": rel_to_bench(resolve_path(a.run_config)), "sha256": sha256_file(resolve_path(a.run_config)),
                           "image": cfg["image"], "generation": cfg["generation"]},
            "inference_cache": rel_to_bench(resolve_path(ctl["run"]["inference_cache"])), "method_version": C.VERSION, "rar_parser": R.PARSER_VERSION,
            "packages": package_versions(["torch", "transformers", "numpy", "pillow"]), "git": git_info()}
    if a.condition == "C3":
        meta["surgir_reconstruction"] = {"keys_matching": sum(x["surgir_key_matches"] for x in inputs.values()), "of": len(ids),
                                         "surgir_fingerprint": fp["model"], "kb_content_hash": fp["method_params"]["candidate_kb"]}
    write_json(out / "metadata.json", meta)
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load = time.time()
    client.load()
    t_load = time.time() - t_load
    meta["model"] = client.describe()
    ckpt = {k: client.ckpt.get(k) for k in ("config_sha256", "weights_index_sha256", "hf_snapshot_commit")}
    dec = client.effective_generation_config()
    audit = [{"sample_id": s, "pair_key": C.pair_key(questions[s]), "query_image_sha256": {im["view"]: im["sha256"] for im in questions[s]["images"]},
              "candidate_source": f"R14 {cinfo['generator']} top 5", "candidate_ids": x["candidates"], "candidate_names": x["names"],
              "aliases": x.get("aliases"), "family": x.get("families"), "rendered_candidate_sha256": x.get("rendered_sha256") or sha256_text(str(x["names"])),
              "surgir_key_matches": x.get("surgir_key_matches"), "prompt_sha256": sha256_text(x["prompt"]),
              "model_checkpoint": ckpt, "decoding_config_sha256": C.decoding_hash(dec)} for s, x in inputs.items()]
    write_jsonl(out / "input_audit.jsonl", audit)
    run_meta = {"run_id": run_id, "experiment_id": exp}
    t0 = time.time()
    rows = rank_all(ids, inputs, questions, name_to_type, client, cache, client.needs_png_bytes(), root, cfg["image"], run_meta)
    if a.split == "smoke":
        again = rank_all(ids, inputs, questions, name_to_type, client, cache, client.needs_png_bytes(), root, cfg["image"], run_meta)
        meta["smoke_checks"] = {"candidates_equal_surgir_shown": True, "vlm_success": all(r["vlm"]["status"] == "success" for r in rows),
                                "parse_status": [(r["parse"] or {}).get("status") for r in rows],
                                "predictions_in_vocabulary": all(r["pred_type"] in names for r in rows),
                                "surgir_keys_matching": (meta.get("surgir_reconstruction") or {}).get("keys_matching"),
                                "second_pass_all_cache_hits": all(r["vlm"]["cache"]["hit"] for r in again),
                                "second_pass_identical": [r["pred_type"] for r in again] == [r["pred_type"] for r in rows]}
        print(json.dumps(meta["smoke_checks"], indent=1))
    write_jsonl(out / "predictions.jsonl", [{**r, "split": key} for r in rows])
    calls = sum(r["vlm_calls"] for r in rows)
    meta.update(status="completed", ended_at=utc_now(), model_checkpoint=ckpt, decoding=dec, decoding_sha256=C.decoding_hash(dec),
                model_params=sum(x.numel() for x in client.model.parameters()),
                timing={"model_load_seconds": round(t_load, 1), "inference_seconds": round(time.time() - t0, 1), "vlm_calls": calls, "records": len(rows)},
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                peak_gpu_memory_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None)
    write_json(out / "metadata.json", meta)
    print(f"{a.condition} {a.split}: {len(rows)} records, {calls} VLM calls -> {rel_to_bench(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
