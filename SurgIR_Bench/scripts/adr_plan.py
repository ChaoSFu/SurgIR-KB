#!/usr/bin/env python3
"""ADR Step 2: attribute selection and contrastive evidence for A1-A3, without any VLM call or ground truth.

  python scripts/adr_plan.py

Reads the frozen R14 Top-20 candidates and the Discriminative Evidence Index, writes one plan per sample and variant
(results/ADR/dev_v2/plans/plans_<A>.jsonl), a GT-free summary (reports/adr_plans_dev_v2.md) and the pilot sample list:
a fixed random draw of `pilot.n_unique_pairs` unique image pairs (order of sha256(salt | image pair)), one sample each.
"""
from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.adr import plan as adr_plan  # noqa: E402
from surgir_bench.common import (git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now,  # noqa: E402
                                 write_json, write_jsonl)


def pilot_ids(rows: list[dict], n: int, salt: str) -> list[str]:
    first: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        first.setdefault(r["image_pair"], r["sample_id"])
    pairs = sorted(first, key=lambda p: hashlib.sha256(f"{salt}|{p}".encode()).hexdigest())
    return sorted(first[p] for p in pairs[:n])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/adr_v1.yaml")
    ap.add_argument("--out-dir", help="default: plans_dir of the ADR settings (adr_v1: results/ADR/dev_v2/plans)")
    ap.add_argument("--report", help="default: plans_report of the ADR settings (adr_v1: reports/adr_plans_dev_v2.md)")
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(a.config))
    cand_dir = resolve_path(cfg["candidates"]["out_dir"])
    cand_file = cand_dir / f"candidates_r14_top{cfg['candidates']['top_k']}.jsonl"
    rows = read_jsonl(cand_file)
    idx_dir = resolve_path(cfg["index"]["out_dir"])
    index = {r["index_id"]: r for r in read_jsonl(idx_dir / "evidence_index.jsonl")}
    out = resolve_path(a.out_dir or cfg.get("plans_dir", "results/ADR/dev_v2/plans"))
    out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for v in adr_plan.STRATEGIES:
        plans = [adr_plan.make_plan(r, v, index, cfg) for r in rows]
        write_jsonl(out / f"plans_{v}.jsonl", plans)
        sel = [s for p in plans for s in p["selected"]]
        refs = [e for s in sel for e in s["evidence"]]
        summ[v] = {"samples": len(plans), "with_plan": sum(p["n_selected"] > 0 for p in plans),
                   "with_effective_plan": sum(p["n_effective"] > 0 for p in plans),
                   "mean_selected": round(statistics.mean(p["n_selected"] for p in plans), 2),
                   "mean_effective": round(statistics.mean(p["n_effective"] for p in plans), 2),
                   "attributes": Counter(s["attribute"] for s in sel).most_common(),
                   "selected_with_two_states": sum(len(s["evidence"]) >= 2 for s in sel), "selected": len(sel),
                   "references": len(refs), "references_with_image": sum(e["knowledge_modality"] == "image+text" for e in refs),
                   "tiers": Counter(e.get("tier", "text_only") for e in refs).most_common(),
                   "mean_discriminability_selected": round(statistics.mean([s["discriminability_score"] for s in sel]), 4) if sel else 0.0,
                   "plans_sha256": sha256_file(out / f"plans_{v}.jsonl")}
    pil = pilot_ids(rows, int(cfg["pilot"]["n_unique_pairs"]), cfg["pilot"]["salt"])
    pil_path = cand_dir / f"pilot_{len(pil)}pairs.json"
    write_json(pil_path, {"name": f"dev_v2_adr_pilot{len(pil)}", "rule": f"first {len(pil)} unique image pairs by sha256('{cfg['pilot']['salt']}|pair'), "
                          "one sample each (smallest sample id); no ground truth", "n": len(pil), "sample_ids": pil})
    write_json(out / "plans_manifest.json", {"created_at": utc_now(), "git": git_info(), "plan_version": adr_plan.PLAN_VERSION, "adr_version": cfg["version"],
                                             "candidates": {"path": rel_to_bench(cand_file), "sha256": sha256_file(cand_file)},
                                             "index": read_json(idx_dir / "manifest.json")["content_hash"], "settings_sha256": sha256_file(resolve_path(a.config)),
                                             "summary": summ, "pilot": {"path": rel_to_bench(pil_path), "n": len(pil)}, "ground_truth_read": False, "vlm_calls": 0})
    L = [f"# ADR Step 2: attribute plans without VLM ({cfg['version']}, dev_v2, GT-free)", "", f"* candidates: `{rel_to_bench(cand_file)}`; index content hash "
         f"{read_json(idx_dir / 'manifest.json')['content_hash'][:12]}; plan version {adr_plan.PLAN_VERSION}", "",
         "| variant | samples with >=1 attribute | with a discriminative attribute | mean selected | mean discriminative | "
         "attributes with 2 value states | references with image | mean discriminability of selected |", "|---|---|---|---|---|---|---|---|"]
    for v, s in summ.items():
        L.append(f"| {v} | {s['with_plan']} | {s['with_effective_plan']} | {s['mean_selected']} | {s['mean_effective']} | "
                 f"{s['selected_with_two_states']} / {s['selected']} | {s['references_with_image']} / {s['references']} | {s['mean_discriminability_selected']} |")
    L += [""] + [f"* {v} attributes: {s['attributes']}; reference tiers: {s['tiers']}" for v, s in summ.items()]
    L += ["", f"* pilot: {len(pil)} unique image pairs -> `{rel_to_bench(pil_path)}`"]
    rp = resolve_path(a.report or cfg.get("plans_report", "reports/adr_plans_dev_v2.md"))
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
