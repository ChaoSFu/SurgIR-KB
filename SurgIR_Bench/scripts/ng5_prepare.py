#!/usr/bin/env python3
"""Next Generation phase 5: smoke-test sample list and the pre-run call / token / cost estimate (dev_v2; no GT, no API).

  python scripts/ng5_prepare.py          # -> benchmark/splits/ng5_smoke3_dev_v2.json, reports/ng5_cost_estimate.{md,json}

Smoke list (fixed rule `ng5_smoke_v1`): the 3 unique dev_v2 image pairs with the smallest
sha256("ng5_smoke_v1|<top-view sha256>|<side-view sha256>"); label-free, chosen before any API call.

Estimate (no API call): the number of distinct model inputs of M0-M3 over the 124 records (duplicate image pairs, and
identical (pair, candidate list) inputs shared by M1 and M3, are sent once), and token / cost ranges.
* input tokens: M0 = mean input tokens of the recorded qwen4-max E1 run on the dev_v2 samples; M1-M3 add the
  candidate-prompt overhead measured on the Qwen3.5-9B runs (P3A / P3A20 minus E1; another tokenizer, so approximate);
* output tokens: without thinking = the Qwen3.5-9B mean of the same condition; with the fallback (provider thinking)
  = the recorded qwen4-max E1 mean;
* price: the per-1M-token prices recorded in the historical run's own config - NOT checked against the provider's
  current price list; reported as unverified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, read_jsonl, rel_to_bench, resolve_path, utc_now, write_json  # noqa: E402

SMOKE_RULE, SMOKE_N = "ng5_smoke_v1", 3


def refuse_test(sl_path: Path, sl: dict) -> None:
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("Next Generation phase 5 runs on dev_v2 only: test splits are never read")


def pair_key(q: dict) -> tuple[str, str]:
    v = {im["view"]: im["sha256"] for im in q["images"]}
    return v["topCam"], v["sideView"]


def smoke_pairs(questions: list[dict], n: int = SMOKE_N) -> list[str]:
    """Representative sample id (smallest id) of the n unique pairs with the smallest rule hash."""
    rep = {}
    for q in sorted(questions, key=lambda q: q["sample_id"]):
        rep.setdefault(pair_key(q), q["sample_id"])
    h = {k: hashlib.sha256(f"{SMOKE_RULE}|{k[0]}|{k[1]}".encode()).hexdigest() for k in rep}
    return [rep[k] for k in sorted(rep, key=lambda k: h[k])[:n]]


def run_dir(root: Path, exp: str, model: str = "Qwen3.5-9B", backend: str = "local") -> Path | None:
    runs = sorted(p.parent for p in (root / exp / backend / model).glob("*/experiment_metadata.json") if read_json(p).get("status") == "completed")
    return runs[-1] if runs else None


def mean_tokens(d: Path | None, ids: set, key: str) -> float | None:
    if d is None:
        return None
    vals = [r.get(key) for r in read_jsonl(d / "predictions.jsonl") if r["sample_id"] in ids and r.get(key) is not None and r.get("vlm_call", True)]
    return statistics.mean(vals) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--candidates", default="retrieval/candidates_ng4_dev_v2")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--smoke-out", default="benchmark/splits/ng5_smoke3_dev_v2.json")
    ap.add_argument("--out", default="reports/ng5_cost_estimate.md")
    a = ap.parse_args()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"])
    idset = set(ids)
    qs = [q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in idset]
    smoke = smoke_pairs(qs)
    write_json(resolve_path(a.smoke_out), {"name": "dev_v2_ng5_smoke3", "rule": f"{SMOKE_RULE}: smallest sha256(rule|top|side) over the unique dev_v2 pairs",
                                           "parent": sl.get("name"), "sample_ids": smoke, "n": len(smoke)})
    # ---- distinct model inputs per condition
    croot = resolve_path(a.candidates)
    cand = {g: {r["sample_id"]: r["ranking"] for r in read_jsonl(croot / g / "candidates.jsonl")} for g in ("B0", "H4")}
    pk = {q["sample_id"]: pair_key(q) for q in qs}
    inputs = {"M0": {pk[s] for s in ids}, "M1": {(pk[s], tuple(cand["B0"][s][:5])) for s in ids},
              "M2": {(pk[s], tuple(cand["B0"][s][:20])) for s in ids}, "M3": {(pk[s], tuple(cand["H4"][s][:5])) for s in ids}}
    shared_m1_m3 = len(inputs["M1"] & inputs["M3"])
    calls = {"M0": len(inputs["M0"]), "M1": len(inputs["M1"]), "M2": len(inputs["M2"]), "M3": len(inputs["M3"] - inputs["M1"])}
    # ---- tokens
    root = resolve_path(a.results_root)
    hist = sorted(p.parent for p in (root / "E1" / "api").glob("*/*/experiment_metadata.json"))
    hist = hist[-1] if hist else None
    e1_local, p0, p1 = run_dir(root, "E1"), run_dir(root, "P3A"), run_dir(root, "P3A20")
    api_in, api_out = mean_tokens(hist, idset, "input_tokens"), mean_tokens(hist, idset, "output_tokens")
    loc = {k: (mean_tokens(d, idset, "input_tokens"), mean_tokens(d, idset, "output_tokens")) for k, d in (("E1", e1_local), ("P0", p0), ("P1", p1))}
    overhead = {"M0": 0.0, "M1": loc["P0"][0] - loc["E1"][0], "M2": loc["P1"][0] - loc["E1"][0], "M3": loc["P0"][0] - loc["E1"][0]}
    out_no = {"M0": loc["E1"][1], "M1": loc["P0"][1], "M2": loc["P1"][1], "M3": loc["P0"][1]}
    pricing = (read_json(hist / "experiment_metadata.json")["model"].get("pricing") or {}) if hist else {}
    pin, pout = pricing.get("input_per_1m_tokens"), pricing.get("output_per_1m_tokens")
    est = {}
    for m, n in calls.items():
        tin = (api_in or 0) + overhead[m]
        row = {"new_calls_max": n, "input_tokens_per_call": round(tin), "input_tokens": round(n * tin),
               "output_tokens_no_thinking": round(n * (out_no[m] or 0)), "output_tokens_thinking": round(n * (api_out or 0))}
        for mode in ("no_thinking", "thinking"):
            row[f"cost_usd_{mode}"] = round(row["input_tokens"] / 1e6 * pin + row[f"output_tokens_{mode}"] / 1e6 * pout, 2) if pin is not None and pout is not None else None
        est[m] = row
    tot = {k: sum(r[k] for r in est.values() if r[k] is not None) for k in ("new_calls_max", "input_tokens", "output_tokens_no_thinking", "output_tokens_thinking")}
    for mode in ("no_thinking", "thinking"):
        vals = [r[f"cost_usd_{mode}"] for r in est.values()]
        tot[f"cost_usd_{mode}"] = round(sum(vals), 2) if None not in vals else None
    rep = {"created_at": utc_now(), "split": sl.get("name"), "records": len(ids), "unique_pairs": len(inputs["M0"]), "smoke": smoke,
           "distinct_inputs": {k: len(v) for k, v in inputs.items()}, "m1_m3_shared_inputs": shared_m1_m3, "estimate": est, "total": tot,
           "price_per_1m_tokens": {"input": pin, "output": pout, "source": f"recorded in {rel_to_bench(hist)} config" if hist else None, "verified": False},
           "token_sources": {"api_e1": rel_to_bench(hist) if hist else None, **{k: rel_to_bench(d) if d else None for k, d in (("E1_local", e1_local), ("P0", p0), ("P1", p1))}},
           "note": "upper bounds before cache hits; smoke-test calls are reused by the formal runs; input-token overheads come from another tokenizer"}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    L = ["# Next Generation phase 5: call, token and cost estimate (before any API call)", "",
         f"* smoke pairs ({SMOKE_RULE}): {smoke} -> {rel_to_bench(resolve_path(a.smoke_out))}",
         f"* distinct inputs: {rep['distinct_inputs']}; M1/M3 shared: {shared_m1_m3}",
         f"* price per 1M tokens: input {pin}, output {pout} USD - {rep['price_per_1m_tokens']['source']}; NOT verified against the current price list", "",
         "| condition | new calls (max) | input tokens / call | input tokens | output tokens (no thinking) | output tokens (thinking) | USD no thinking | USD thinking |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, r in list(est.items()) + [("total", {**tot, "input_tokens_per_call": "-"})]:
        L.append(f"| {m} | {r['new_calls_max']} | {r['input_tokens_per_call']} | {r['input_tokens']:,} | {r['output_tokens_no_thinking']:,} | {r['output_tokens_thinking']:,} | "
                 f"{r['cost_usd_no_thinking'] if r['cost_usd_no_thinking'] is not None else 'unknown'} | {r['cost_usd_thinking'] if r['cost_usd_thinking'] is not None else 'unknown'} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
