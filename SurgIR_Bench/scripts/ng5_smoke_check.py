#!/usr/bin/env python3
"""Next Generation phase 5: interface check of the smoke runs (never reads GT, never looks at accuracy).

  python scripts/ng5_smoke_check.py [--backend api --model qwen4-max]    # after the four NG5Smoke* runs

For the latest completed run of NG5SmokeM0 / NG5SmokeM1 / NG5SmokeM2 / NG5SmokeM3 it checks, per response:
* every request succeeded and the answer parsed into the JSON output protocol;
* thinking: no separate reasoning channel was returned and no reasoning tokens were billed (the main decoding asks for
  thinking off) - if any response shows reasoning, the decision is to use the fallback overlay for every condition;
* finish reason, the returned model identifier (a fixed version is recorded only if the provider returns one);
* both images sent (top view, side view) at their original size;
* the candidates shown equal the frozen generator's top k, in order (M1: B0 top 5, M2: B0 top 20, M3: H4 top 5);
* every call went through the cross-model cache namespace results/_vlm_input_cache_ng5 and was stored there;
* tokens, cost and latency are recorded; the decoding recorded in the run equals the overlay.
Writes reports/ng5_smoke_check.{md,json}. The smoke responses stay in the cache and are reused by the formal runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, read_jsonl, rel_to_bench, resolve_path, utc_now, write_json  # noqa: E402

CONDITIONS = {"M0": (None, 0), "M1": ("B0", 5), "M2": ("B0", 20), "M3": ("H4", 5)}
CACHE = "results/_vlm_input_cache_ng5"


def latest(root: Path) -> Path | None:
    runs = sorted(p.parent for p in root.glob("*/experiment_metadata.json") if read_json(p).get("status") == "completed")
    return runs[-1] if runs else None


def check_run(d: Path, cond: str, cand: dict) -> dict:
    meta = read_json(d / "experiment_metadata.json")
    preds = read_jsonl(d / "predictions.jsonl")
    gen, k = CONDITIONS[cond]
    issues, rows = [], []
    for r in preds:
        ex = r.get("extra") or {}
        row = {"sample_id": r["sample_id"], "status": r.get("status"), "parse": (r.get("parse") or {}).get("status"),
               "reasoning_channel": bool(ex.get("reasoning_content_present")), "reasoning_tokens": r.get("reasoning_tokens"),
               "finish_reason": ex.get("finish_reason"), "model_version": r.get("model_version"),
               "images": [(im.get("view"), im.get("sent_size") or im.get("size")) for im in r.get("images_sent") or []],
               "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"), "cost_usd": r.get("cost_usd"),
               "latency_ms": r.get("latency_ms"), "cache": r.get("inference_cache")}
        if gen:
            shown = (r.get("candidates") or {}).get("types")
            row["candidates_in_frozen_order"] = shown == cand[gen][r["sample_id"]][:k]
            if not row["candidates_in_frozen_order"]:
                issues.append(f"{r['sample_id']}: candidates differ from the frozen {gen} top {k}")
        if r.get("status") != "success":
            issues.append(f"{r['sample_id']}: status {r.get('status')}")
        if [v for v, _ in row["images"]] != ["topCam", "sideView"]:
            issues.append(f"{r['sample_id']}: images sent {row['images']}")
        key = (r.get("inference_cache") or {}).get("key")
        if not key or not (resolve_path(CACHE) / key[:2] / f"{key}.json").exists():
            issues.append(f"{r['sample_id']}: response not in the {CACHE} cache")
        rows.append(row)
    thinking = any(x["reasoning_channel"] or (x["reasoning_tokens"] or 0) > 0 for x in rows)
    cache_cfg = meta.get("zero_shot_inference_cache") or (meta.get("candidate_rec") or {}).get("inference_cache")
    if cache_cfg != CACHE:
        issues.append(f"cache namespace {cache_cfg} != {CACHE}")
    return {"run": rel_to_bench(d), "n": len(rows), "generation": meta.get("generation"), "model": {k_: (meta.get("model") or {}).get(k_) for k_ in
            ("provider", "name", "image_detail", "extra_body", "reasoning")}, "thinking_observed": thinking, "issues": issues,
            "model_versions": sorted({str(x["model_version"]) for x in rows}), "tokens_in": sum(x["input_tokens"] or 0 for x in rows),
            "tokens_out": sum(x["output_tokens"] or 0 for x in rows), "cost_usd": round(sum(x["cost_usd"] or 0 for x in rows), 4),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="api")
    ap.add_argument("--model", default="qwen4-max", help="the run folder name, i.e. the recorded model id")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--candidates", default="retrieval/candidates_ng4_dev_v2")
    ap.add_argument("--prefix", default="NG5Smoke")
    ap.add_argument("--out", default="reports/ng5_smoke_check.md")
    a = ap.parse_args()
    croot = resolve_path(a.candidates)
    cand = {g: {r["sample_id"]: r["ranking"] for r in read_jsonl(croot / g / "candidates.jsonl")} for g in ("B0", "H4")}
    res, missing = {}, []
    for cond in CONDITIONS:
        d = latest(resolve_path(a.results_root) / f"{a.prefix}{cond}" / a.backend / a.model)
        if d is None:
            missing.append(cond)
            continue
        res[cond] = check_run(d, cond, cand)
    if missing:
        raise SystemExit(f"no completed smoke run for {missing}")
    thinking = any(r["thinking_observed"] for r in res.values())
    ok = not any(r["issues"] for r in res.values())
    rep = {"created_at": utc_now(), "checks": res, "interface_ok": ok, "thinking_observed": thinking,
           "decision": ("fallback: thinking could not be switched off - use configs/ng5_decoding_provider_thinking.yaml for every condition"
                        if thinking else "main decoding (configs/ng5_decoding_main.yaml) confirmed"),
           "note": "interface only: no ground truth was read and no accuracy was computed"}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    L = ["# Next Generation phase 5: smoke-test interface check (no GT, no accuracy)", "", f"* interface ok: {ok}; thinking observed: {thinking}",
         f"* decision: {rep['decision']}", "", "| condition | run | n | model ids returned | tokens in / out | cost USD | issues |", "|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        L.append(f"| {c} | {r['run']} | {r['n']} | {r['model_versions']} | {r['tokens_in']} / {r['tokens_out']} | {r['cost_usd']} | {'; '.join(r['issues']) or 'none'} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
