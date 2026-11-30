#!/usr/bin/env python3
"""ADR Steps 3-4: VLM attribute observation and evidence-based reranking of the frozen R14 Top-20 (inference side).

  python scripts/adr_run.py --config configs/adr_qwen35_9b_local.server.yaml --sample-list retrieval/adr_dev_v2/pilot_20pairs.json
  python scripts/adr_run.py --config configs/adr_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev_v2_seed42.json

Per sample and variant (A1, A2, A3): the plan is rebuilt from the candidates and the index (and checked against the
Mac-built plans when present), one observation call is made with the anonymised query images and the plan's references,
the answer is parsed strictly and the 20 candidates are reranked. Calls with identical inputs (same text, same pixels,
same model) are made once and reused: across variants with the same plan and across byte-identical image pairs. A0 is
R14 itself. Never reads ground truth; never asks the model for an instrument name; refuses test splits. Resumable:
successful calls already in calls.jsonl are reused, failed ones are repeated.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.adr import observe, rerank  # noqa: E402
from surgir_bench.adr import plan as adr_plan  # noqa: E402
from surgir_bench.common import (append_jsonl, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, runtime_info,  # noqa: E402
                                 sha256_file, utc_now, write_json, write_jsonl)
from surgir_bench.dataset.questions import load_questions, verify_images  # noqa: E402
from surgir_bench.models.base import prepare_image  # noqa: E402
from surgir_bench.models.factory import make_client  # noqa: E402


def refuse_test(path: Path, sl: dict) -> None:
    name = str(sl.get("name") or path.stem)
    if "test" in name.lower() or "test" in path.name.lower():
        raise SystemExit(f"refusing to run on '{name}': ADR development uses the dev split only")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="model / dataset config (configs/adr_*.yaml)")
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--variants", nargs="+", default=list(adr_plan.STRATEGIES))
    ap.add_argument("--run-dir", help="existing run directory to resume (default: a new one under output.root)")
    ap.add_argument("--adr-config", help="ADR settings (configs/adr_v*.yaml); overrides experiment.adr_config of --config")
    ap.add_argument("--plans-dir", help="Mac-built plans to check against (default: plans_dir of the ADR settings; skipped if absent)")
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(a.config))
    adr_cfg_path = resolve_path(a.adr_config or cfg["experiment"]["adr_config"])
    acfg = load_yaml(adr_cfg_path)
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    for v in a.variants:
        if v not in adr_plan.STRATEGIES:
            raise SystemExit(f"unknown variant {v} (A1 | A2 | A3; A0 is R14 itself)")
    cand_file = resolve_path(acfg["candidates"]["out_dir"]) / f"candidates_r14_top{acfg['candidates']['top_k']}.jsonl"
    cands = {r["sample_id"]: r for r in read_jsonl(cand_file)}
    idx_dir = resolve_path(acfg["index"]["out_dir"])
    index = {r["index_id"]: r for r in read_jsonl(idx_dir / "evidence_index.jsonl")}
    vocab = read_json(idx_dir / "vocab.json")
    rules = {}
    for r in index.values():
        rules.setdefault(r["attribute_name"], r["required_observation"])
    tpl_path = resolve_path(acfg["observation"]["prompt"])
    tpl = load_yaml(tpl_path)
    ids = [s for s in sl["sample_ids"]]
    missing = [s for s in ids if s not in cands]
    if missing:
        raise SystemExit(f"{len(missing)} samples have no frozen candidates (e.g. {missing[:3]})")
    bench = resolve_path(cfg["dataset"]["benchmark_root"])
    data_root = resolve_path(cfg["dataset"]["root"])
    questions, manifest = load_questions(bench)
    qs = {q["sample_id"]: q for q in questions}
    if cfg["dataset"].get("verify_images", True):
        vr = verify_images([qs[s] for s in ids], data_root)
        if not vr["ok"]:
            raise SystemExit(f"image verification failed: missing {len(vr['missing'])}, hash mismatch {len(vr['hash_mismatch'])}")

    # plans: rebuilt here, compared with the Mac-built ones
    plans = {v: {s: adr_plan.make_plan(cands[s], v, index, acfg) for s in ids} for v in a.variants}
    plan_check = {}
    pdir = resolve_path(a.plans_dir or acfg.get("plans_dir", "results/ADR/dev_v2/plans"))
    for v in a.variants:
        f = pdir / f"plans_{v}.jsonl"
        if f.exists():
            ref = {p["sample_id"]: p["plan_hash"] for p in read_jsonl(f)}
            plan_check[v] = all(ref.get(s) == plans[v][s]["plan_hash"] for s in ids)
        else:
            plan_check[v] = None
    if any(x is False for x in plan_check.values()):
        raise SystemExit(f"plans differ from {rel_to_bench(pdir)}: {plan_check} (different index, candidates or settings)")

    gen = dict(cfg["generation"])
    client = make_client(cfg["model"], gen)
    if a.run_dir:
        run_dir = resolve_path(a.run_dir)
    else:
        run_dir = (resolve_path(cfg["output"]["root"]) / "dev_v2" / acfg["version"] / f"{client.backend}_{client.name}".replace("/", "_")
                   / time.strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    calls_path = run_dir / "calls.jsonl"
    done = {c["call_key"]: c for c in (read_jsonl(calls_path) if calls_path.exists() else []) if c["status"] == "success"}
    knowledge_root = resolve_path(cfg["experiment"].get("knowledge_root", "knowledge"))
    ref_cache: dict[str, object] = {}

    def load_ref(file: str):
        if file not in ref_cache:
            ref_cache[file] = prepare_image(knowledge_root / file, max_side=acfg["evidence"]["reference_max_side"],
                                            encode_png=client.needs_png_bytes())
        return ref_cache[file]

    client.load()
    fp = client.fingerprint()
    manifest_out = {"what": "ADR observation + reranking run (dev only)", "created_at": utc_now(), "git": git_info(), "runtime": runtime_info(),
                    "config": cfg, "adr_config": {"path": rel_to_bench(adr_cfg_path), "sha256": sha256_file(adr_cfg_path), "settings": acfg},
                    "prompt": {"path": rel_to_bench(tpl_path), "sha256": sha256_file(tpl_path), "version": tpl.get("version")},
                    "model": client.describe(), "model_fingerprint": fp,
                    "sample_list": {"path": rel_to_bench(sl_path), "name": sl.get("name"), "n": len(ids), "sha256": sha256_file(sl_path)},
                    "candidates": {"path": rel_to_bench(cand_file), "sha256": sha256_file(cand_file)},
                    "index": read_json(idx_dir / "manifest.json")["content_hash"], "plan_check_against_mac": plan_check,
                    "benchmark": {"questions_sha256": manifest["files"]["questions.jsonl"]["sha256"]}, "variants": ["A0", *a.variants],
                    "ground_truth_read": False}
    write_json(run_dir / "run_manifest.json", {**manifest_out, "status": "running"})
    q_cache: dict[str, list] = {}
    stats = {"calls_made": 0, "calls_reused": 0, "no_plan": 0, "errors": 0}
    consecutive = 0
    out_rows = {v: [] for v in a.variants}
    a0 = []
    for n, s in enumerate(ids, 1):
        q = qs[s]
        a0.append({"sample_id": s, "ranking": [c["type_id"] for c in cands[s]["candidates"]], "changed": False})
        for v in a.variants:
            p = plans[v][s]
            rec = {"sample_id": s, "image_pair": p["image_pair"], "variant": v, "plan_hash": p["plan_hash"],
                   "selected": [x["attribute"] for x in p["selected"]]}
            if not p["selected"]:
                stats["no_plan"] += 1
                res = rerank.rerank(p["candidates"], p, [], index, acfg)
                out_rows[v].append({**rec, "call_key": None, "observations": [], "parse_status": "no_plan", **res})
                continue
            if s not in q_cache:
                q_cache[s] = [prepare_image(data_root / im["path"], max_side=acfg["observation"].get("query_max_side"),
                                            encode_png=client.needs_png_bytes()) for im in q["images"]]
            parts, shown = observe.build_parts(p, q_cache[s], load_ref, tpl, acfg, vocab, rules)
            key = observe.call_key(parts, fp)
            if key in done:
                c = done[key]
                stats["calls_reused"] += 1
                reused = True
            else:
                r = client.predict_parts(parts)
                c = {"call_key": key, "first_sample_id": s, "first_variant": v, "status": r.status, "raw_response": r.raw_response,
                     "error": r.error, "latency_ms": r.latency_ms, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                     "model_input_resolution": r.model_input_resolution, "n_images": shown["n_images"], "created_at": utc_now()}
                append_jsonl(calls_path, c)
                stats["calls_made"] += 1
                reused = False
                if r.status == "success":
                    done[key] = c
                    consecutive = 0
                else:
                    stats["errors"] += 1
                    consecutive += 1
                    if consecutive >= int((cfg.get("run") or {}).get("abort_after_consecutive_errors", 10)):
                        write_json(run_dir / "run_manifest.json", {**manifest_out, "status": "aborted", "stats": stats})
                        raise SystemExit(f"aborted after {consecutive} consecutive errors: {r.error}")
            na = (observe.not_applicable(acfg) or {}).get("value")
            obs, pstatus = observe.parse(c.get("raw_response"), p, vocab, na) if c["status"] == "success" else ([], "inference_error")
            res = rerank.rerank(p["candidates"], p, obs, index, acfg)
            out_rows[v].append({**rec, "call_key": key, "reused_call": reused, "shown": shown, "observations": obs, "parse_status": pstatus, **res})
        if n % 5 == 0 or n == len(ids):
            print(f"[{n}/{len(ids)}] calls made {stats['calls_made']}, reused {stats['calls_reused']}, errors {stats['errors']}", flush=True)
    write_jsonl(run_dir / "rankings_A0.jsonl", a0)
    for v in a.variants:
        write_jsonl(run_dir / f"rankings_{v}.jsonl", out_rows[v])
    calls = read_jsonl(calls_path)
    stats["input_tokens"] = sum(c.get("input_tokens") or 0 for c in calls if c["status"] == "success")
    stats["output_tokens"] = sum(c.get("output_tokens") or 0 for c in calls if c["status"] == "success")
    stats["latency_s"] = round(sum(c.get("latency_ms") or 0 for c in calls if c["status"] == "success") / 1000, 1)
    write_json(run_dir / "run_manifest.json", {**manifest_out, "status": "finished", "finished_at": utc_now(), "stats": stats,
                                               "files": {f.name: sha256_file(f) for f in sorted(run_dir.glob("*.jsonl"))}})
    print(f"run: {rel_to_bench(run_dir)}  {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
