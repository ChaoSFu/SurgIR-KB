#!/usr/bin/env python3
"""Next Generation phase 6B/6C: smoke-test interface check (never reads GT, never looks at accuracy).

  python scripts/ng6_smoke_check.py [--backend api --model qwen4-max]   # after NG6SmokeT0-T3 (and T4 / T5 if authorised)

For the latest completed run of each NG6SmokeT* (the three phase-5 pairs, replicate-1 cache and seed) it checks:
  1. every request of thinking off and thinking on was accepted (status success, no inference error);
  2. thinking off: no reasoning channel and no reasoning tokens in any response;
  3. thinking on: every response shows reasoning (a reasoning channel or reasoning tokens);
  4. off / on pairs (T0/T1, T2/T3, T4/T5) differ only in model.extra_body.enable_thinking (decoding, image detail,
     seed, knowledge, generator, top k and every other request field equal);
  5. every final answer parsed into the JSON protocol;
  6. nothing was cut by the output limit (finish reason "stop", output tokens below max_output_tokens);
  7. the candidates shown equal the frozen generator's top 5, in order;
plus: the seed was sent (generation.seed 1001, model.send_seed) and the request accepted with it - whether the server
uses it cannot be observed; the cache namespace is replicate 1. Decision: "controlled thinking verified" only if all
checks pass, otherwise "blocked" with the reasons; 6B / 6C must then stop.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, read_jsonl, rel_to_bench, resolve_path, utc_now, write_json  # noqa: E402

PAIRS = (("T0", "T1"), ("T2", "T3"), ("T4", "T5"))
THINK = {"T0": False, "T1": True, "T2": False, "T3": True, "T4": False, "T5": True}
GEN = {"T0": "B0", "T1": "B0", "T2": "H4", "T3": "H4", "T4": "B0", "T5": "B0"}
CACHE_R1, SEED_R1 = "results/_vlm_input_cache_ng6_r1", 1001


def latest(root: Path, backend: str = "*", model: str = "*") -> Path | None:
    runs = sorted(p.parent for p in root.glob(f"{backend}/{model}/*/experiment_metadata.json") if read_json(p).get("status") == "completed")
    return runs[-1] if runs else None


def request_view(meta: dict) -> dict:
    """Everything that is sent besides the thinking switch."""
    m = copy.deepcopy(meta.get("model") or {})
    (m.get("extra_body") or {}).pop("enable_thinking", None)
    cr = meta.get("method_params") or {}
    return {"model": {k: m.get(k) for k in ("provider", "name", "base_url", "image_detail", "extra_body", "reasoning", "send_seed", "max_tokens_param")},
            "generation": meta.get("generation"), "prompt": (meta.get("prompt") or {}).get("sha256"),
            "knowledge": cr.get("knowledge"), "top_k": cr.get("top_k")}


def check(cond: str, d: Path, cand: dict) -> dict:
    meta = read_json(d / "experiment_metadata.json")
    rows = read_jsonl(d / "predictions.jsonl")
    issues = []
    reasoning = [bool((r.get("extra") or {}).get("reasoning_content_present")) or (r.get("reasoning_tokens") or 0) > 0 for r in rows]
    if any(r.get("status") != "success" for r in rows):
        issues.append("not every request succeeded")
    if THINK[cond] and not all(reasoning):
        issues.append("thinking on, but some responses show no reasoning")
    if not THINK[cond] and any(reasoning):
        issues.append("thinking off, but reasoning was returned")
    if any((r.get("parse") or {}).get("status") not in ("ok",) for r in rows):
        issues.append("an answer did not parse")
    limit = int((meta.get("generation") or {}).get("max_output_tokens") or 0)
    if any((r.get("extra") or {}).get("finish_reason") != "stop" or (limit and (r.get("output_tokens") or 0) >= limit) for r in rows):
        issues.append("a response was cut by the output limit")
    for r in rows:
        if (r.get("candidates") or {}).get("types") != cand[GEN[cond]][r["sample_id"]][:5]:
            issues.append(f"{r['sample_id']}: candidates differ from the frozen {GEN[cond]} top 5")
    g = meta.get("generation") or {}
    if g.get("seed") != SEED_R1 or not (meta.get("model") or {}).get("send_seed"):
        issues.append("seed 1001 not sent")
    if (meta.get("candidate_rec") or {}).get("inference_cache") != CACHE_R1:
        issues.append(f"cache namespace is not {CACHE_R1}")
    if bool(((meta.get("model") or {}).get("extra_body") or {}).get("enable_thinking")) != THINK[cond]:
        issues.append("enable_thinking does not match the condition")
    return {"run": rel_to_bench(d), "n": len(rows), "reasoning_responses": sum(reasoning), "issues": issues, "request": request_view(meta),
            "model_versions": sorted({str(r.get("model_version")) for r in rows}),
            "tokens": {"input": sum(r.get("input_tokens") or 0 for r in rows), "output": sum(r.get("output_tokens") or 0 for r in rows),
                       "reasoning": sum(r.get("reasoning_tokens") or 0 for r in rows)}, "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="api")
    ap.add_argument("--model", default="qwen4-max")
    ap.add_argument("--prefix", default="NG6Smoke")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--candidates", default="retrieval/candidates_ng6_dev_v2")
    ap.add_argument("--out", default="reports/ng6_smoke_check.md")
    a = ap.parse_args()
    croot = resolve_path(a.candidates)
    cand = {g: {r["sample_id"]: r["ranking"] for r in read_jsonl(croot / g / "candidates.jsonl")} for g in ("B0", "H4")}
    res = {}
    for c in THINK:
        d = latest(resolve_path(a.results_root) / f"{a.prefix}{c}", a.backend, a.model)
        if d is not None:
            res[c] = check(c, d, cand)
    missing = [c for c in ("T0", "T1", "T2", "T3") if c not in res]
    if missing:
        raise SystemExit(f"no completed smoke run for {missing}")
    pair_issues = []
    for off, on in PAIRS:
        if off in res and on in res and res[off]["request"] != res[on]["request"]:
            pair_issues.append(f"{off} / {on}: request fields other than enable_thinking differ")
        if (off in res) != (on in res):
            pair_issues.append(f"{off} / {on}: only one of the pair was run")
    ok_b = not any(res[c]["issues"] for c in ("T0", "T1", "T2", "T3")) and not [x for x in pair_issues if x.startswith(("T0", "T2"))]
    ok_c = all(c in res and not res[c]["issues"] for c in ("T4", "T5")) and not [x for x in pair_issues if x.startswith("T4")]
    rep = {"created_at": utc_now(), "checks": res, "pair_issues": pair_issues,
           "decision_6B": "controlled thinking verified" if ok_b else "blocked: " + "; ".join([f"{c}: {i}" for c in ("T0", "T1", "T2", "T3") for i in res[c]["issues"]] + pair_issues),
           "decision_6C": ("controlled thinking verified for the reference conditions" if ok_c else
                           "not run (reference images not authorised)" if not ("T4" in res or "T5" in res) else
                           "blocked: " + "; ".join([f"{c}: {i}" for c in ("T4", "T5") if c in res for i in res[c]["issues"]] + pair_issues)),
           "seed_note": "the seed is sent and the requests are accepted with it; whether the server uses it cannot be observed",
           "note": "interface only: no ground truth was read and no accuracy was computed"}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    L = ["# Next Generation phase 6: smoke-test interface check (no GT, no accuracy)", "", f"* 6B: **{rep['decision_6B']}**", f"* 6C: **{rep['decision_6C']}**",
         f"* {rep['seed_note']}", "", "| condition | run | n | responses with reasoning | tokens in / out / reasoning | cost USD | model ids | issues |",
         "|---|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        t = r["tokens"]
        L.append(f"| {c} | {r['run']} | {r['n']} | {r['reasoning_responses']} | {t['input']} / {t['output']} / {t['reasoning']} | {r['cost_usd']} | {r['model_versions']} | {'; '.join(r['issues']) or 'none'} |")
    L += ["", f"* pair checks: {pair_issues or 'off / on requests identical except enable_thinking'}"]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0 if ok_b else 1


if __name__ == "__main__":
    sys.exit(main())
