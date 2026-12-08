#!/usr/bin/env python3
"""Next Generation phase 6B/6C: pre-run checks and estimate (dev_v2; no GT, no API call).

  python scripts/ng6_prepare.py [--price-in USD_per_1M --price-out USD_per_1M]
      -> reports/ng6_prepare.{md,json}, reports/ng6_reference_manifest.json (local)

* smoke list: the three Phase-5 pairs (benchmark/splits/ng5_smoke3_dev_v2.json, rule ng5_smoke_v1), checked;
* D0 references of T4 / T5: for every dev record, the R14 top-5 types in order with their fixed rank-0 FineG reference -
  image id, file SHA-256, pixel SHA-256 (decoded RGB), modality, source and the rights status recorded in SurgIR-KB;
* authorisation summary: benchmark images are sent only by the user's own API runs (phase-5 decision); manufacturer
  reference images are BLOCKED for API use unless the rights status allows it or the user records an authorisation
  (runner gate: candidate_rec.reference_image_authorization);
* call / token / cost estimate per condition and replicate (within-replicate identical inputs counted once; tokens from
  the phase-5 API runs; reference-image tokens are a labelled heuristic). Without --price-in / --price-out the cost is
  "unknown"; the phase-5 recorded price is shown separately as a historical, unverified value, never as the current price.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402

CONDITIONS = {"T0": ("B0", "names", "off"), "T1": ("B0", "names", "on"), "T2": ("H4", "names", "off"), "T3": ("H4", "names", "on"),
              "T4": ("B0", "names_image", "off"), "T5": ("B0", "names_image", "on")}
SEEDS = {1: 1001, 2: 2002, 3: 3003}
SMOKE_IDS = ["ufg_major_d24b5c06_03", "ufg_minor_7ce09462_02", "ufg_major_3d5f3b03_03"]
LOCAL_ONLY = "local_research_use_only"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pixel_sha256(path: Path) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        return hashlib.sha256(repr(im.size).encode() + im.tobytes()).hexdigest()


def per_call(run: Path | None, key: str) -> float | None:
    if run is None:
        return None
    rows = [r for r in read_jsonl(run / "predictions.jsonl") if r.get("vlm_call", True) and r.get(key) is not None]
    return sum(r[key] for r in rows) / len(rows) if rows else None


def latest(root: Path) -> Path | None:
    runs = sorted(p.parent for p in root.glob("*/*/*/experiment_metadata.json") if read_json(p).get("status") == "completed")
    return runs[-1] if runs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--price-in", type=float, help="current input price, USD per 1M tokens (confirmed by the user)")
    ap.add_argument("--price-out", type=float, help="current output price, USD per 1M tokens (confirmed by the user)")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--smoke-list", default="benchmark/splits/ng5_smoke3_dev_v2.json")
    ap.add_argument("--candidates", default="retrieval/candidates_ng6_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--fineg", default="knowledge/fineg_kb_v1")
    ap.add_argument("--kb-root", default="..")
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--out", default="reports/ng6_prepare.md")
    ap.add_argument("--manifest-out", default="reports/ng6_reference_manifest.json")
    a = ap.parse_args()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("Next Generation phase 6 runs on dev_v2 only: test splits are never read")
    ids = sorted(sl["sample_ids"])
    smoke = read_json(resolve_path(a.smoke_list))
    if sorted(smoke["sample_ids"]) != sorted(SMOKE_IDS):
        raise SystemExit(f"{a.smoke_list} is not the phase-5 smoke list {SMOKE_IDS}")
    croot = resolve_path(a.candidates)
    cman = read_json(croot / "manifest.json")
    rank = {}
    for g in ("B0", "H4"):
        p = croot / g / "candidates.jsonl"
        if sha256_file(p) != cman["generators"][g]["output"]["sha256"]:
            raise SystemExit(f"{g} candidates do not match their manifest")
        rank[g] = {r["sample_id"]: r["ranking"] for r in read_jsonl(p)}
    kb = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    images = {r["image_id"]: r for r in read_jsonl(resolve_path(a.kb_root) / "data/manifests/images.jsonl")}
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in set(ids)}

    # ---- D0 reference manifest (T4 / T5)
    pix: dict[str, str] = {}
    manifest = {}
    for s in ids:
        rows = []
        for order, t in enumerate(rank["B0"][s][:5], 1):
            ref = kb[t].get("reference") or {}
            f = resolve_path(a.fineg) / ref["file"]
            if sha256_file(f) != ref["sha256"]:
                raise SystemExit(f"reference of {t} does not match the candidate package")
            if ref["image_id"] not in pix:
                pix[ref["image_id"]] = pixel_sha256(f)
            img = images.get(ref["image_id"], {})
            rows.append({"order": order, "type_id": t, "image_id": ref["image_id"], "rank_in_type": ref.get("rank_in_type"), "file_sha256": ref["sha256"],
                         "pixel_sha256": pix[ref["image_id"]], "modality": ref.get("modality"), "source_type": ref.get("source_type"),
                         "rights_status": img.get("rights_status")})
        manifest[s] = rows
    used = {r["image_id"]: r for rows in manifest.values() for r in rows}
    rights = Counter(r["rights_status"] for r in used.values())
    refs_blocked = any(LOCAL_ONLY in str(x) for x in rights)
    write_json(resolve_path(a.manifest_out), {"created_at": utc_now(), "rule": "R14 top 5, fixed FineG rank_in_type 0 reference per type (as D0 / P3D0)",
                                              "candidates_sha256": cman["generators"]["B0"]["output"]["sha256"], "records": manifest})

    # ---- distinct inputs per replicate (identical inputs within a replicate are sent once)
    pk = {s: tuple(im["sha256"] for im in qs[s]["images"]) for s in ids}
    inputs = {c: {(pk[s], tuple(rank[g][s][:5]), know, think) for s in ids} for c, (g, know, think) in CONDITIONS.items()}
    calls, seen = {}, set()
    for c in CONDITIONS:                                        # order of first use within a replicate
        calls[c] = len(inputs[c] - seen)
        seen |= inputs[c]
    # ---- tokens per call from the phase-5 API runs
    root = resolve_path(a.results_root)
    b1, r1 = latest(root / "NG5M1"), latest(root / "NG5DefM1")
    b0 = latest(root / "NG5M0")
    tin = per_call(b1, "input_tokens")
    out_off, out_on = per_call(b1, "output_tokens"), per_call(r1, "output_tokens")
    m0_in = per_call(b0, "input_tokens")
    ref_tokens = 5 * ((m0_in or 0) - 150) / 2 * (512 / 1000) ** 2 if m0_in else None   # heuristic: 5 references at <= 512 px
    hist = read_json(b1 / "experiment_metadata.json")["model"].get("pricing") if b1 else {}

    def cost(n_in, n_out, pin, pout):
        return round(n_in / 1e6 * pin + n_out / 1e6 * pout, 2) if pin is not None and pout is not None else None

    est = {}
    for c, (g, know, think) in CONDITIONS.items():
        n = calls[c] * len(SEEDS)
        per_in = (tin or 0) + (ref_tokens or 0 if know == "names_image" else 0)
        per_out = out_on if think == "on" else out_off
        row = {"calls_per_replicate": calls[c], "calls": n, "input_tokens": round(n * per_in), "output_tokens": round(n * (per_out or 0))}
        row["cost_usd"] = cost(row["input_tokens"], row["output_tokens"], a.price_in, a.price_out)
        row["cost_usd_at_phase5_recorded_price"] = cost(row["input_tokens"], row["output_tokens"], (hist or {}).get("input_per_1m_tokens"), (hist or {}).get("output_per_1m_tokens"))
        est[c] = row
    tot = {k: sum(r[k] or 0 for r in est.values()) for k in ("calls", "input_tokens", "output_tokens")}
    for k in ("cost_usd", "cost_usd_at_phase5_recorded_price"):
        vals = [r[k] for r in est.values()]
        tot[k] = round(sum(vals), 2) if None not in vals else None
    tot_6b = sum(est[c]["calls"] for c in ("T0", "T1", "T2", "T3"))
    rep = {"created_at": utc_now(), "split": sl.get("name"), "smoke": SMOKE_IDS, "seeds": SEEDS,
           "reference_images": {"unique_used": len(used), "modality": dict(Counter(r["modality"] for r in used.values())), "rights_status": dict(rights),
                                "decision": "BLOCKED for API use: rights recorded as local research use only; T4 / T5 need the user's authorization record"
                                if refs_blocked else "rights allow API use"},
           "benchmark_images": "sent only by the user's own API runs (phase-5 decision); the assistant sends nothing",
           "max_calls_without_sharing": {"6B": len(ids) and 94 * 4 * 3, "6C": 94 * 2 * 3}, "estimate": est, "total": tot, "total_6B_calls": tot_6b,
           "price": {"input": a.price_in, "output": a.price_out, "confirmed_by_user": a.price_in is not None and a.price_out is not None,
                     "phase5_recorded_price": hist, "note": "the phase-5 recorded price is historical and unverified, not the current official price"},
           "token_sources": {"input_per_call": rel_to_bench(b1) if b1 else None, "output_on": rel_to_bench(r1) if r1 else None,
                             "reference_tokens": "heuristic from the phase-5 M0 input tokens"}}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    L = ["# Next Generation phase 6B/6C: pre-run checks and estimate (no GT, no API call)", "",
         f"* smoke pairs (phase 5): {SMOKE_IDS}; seeds per replicate: {SEEDS}",
         f"* reference images (T4 / T5): {rep['reference_images']['unique_used']} unique, modality {rep['reference_images']['modality']}, rights {dict(rights)}",
         f"* reference images decision: **{rep['reference_images']['decision']}**", f"* benchmark images: {rep['benchmark_images']}",
         f"* price: {'confirmed by the user' if rep['price']['confirmed_by_user'] else 'NOT given - cost unknown'}; phase-5 recorded price {hist} is historical and unverified", "",
         "| condition | calls / replicate | calls (3 replicates) | input tokens | output tokens | USD (confirmed price) | USD at the phase-5 recorded price (historical) |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for c, r in list(est.items()) + [("total", {**tot, "calls_per_replicate": "-"})]:
        L.append(f"| {c} | {r['calls_per_replicate']} | {r['calls']} | {r['input_tokens']:,} | {r['output_tokens']:,} | "
                 f"{r['cost_usd'] if r['cost_usd'] is not None else 'unknown'} | {r['cost_usd_at_phase5_recorded_price']} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
