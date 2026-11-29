#!/usr/bin/env python3
"""Evaluate stage-1 retrieval diagnostics (evaluation side: reads ground truth) and write one report.

  python scripts/eval_retrieval_diag.py --diag-dir retrieval/diag_dev_v2
  python scripts/eval_retrieval_diag.py --diag-dir retrieval/diag_dev_v2 --variants R0 R1 R2 R3 R4 --out reports/retrieval_stage1_dev_v2.md

Reads <diag-dir>/<variant>/rankings.jsonl + config.json (written by scripts/retrieval_diag.py without ground truth),
maps each GT class to its KB type with the SurgIR-KB audit label rules, and writes Markdown + JSON: the core table
(Recall@1/3/5/10/20, macro Recall@5/20, MRR, wrong Kelly/Crile top-1, samples gained / lost against the baseline at
5 / 10 / 20 with an exact McNemar p, ranking time), recall per GT family, the R3 channels and their union, part-reference coverage of the GT types,
the gained / lost samples and typical failure cases.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import mcnemar_exact  # noqa: E402
from surgir_bench.evaluation.retrieval_diag_eval import KS, gained_lost, gt_rank, summarize, union_recall  # noqa: E402

ORDER = ["R0", "R1", "R1-top", "R2", "R2-rrf", "R3", "R4"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--baseline", default="R0")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--e4-kb", default="knowledge/e4_kb_v1")
    ap.add_argument("--failures", type=int, default=12)
    ap.add_argument("--out", default="reports/retrieval_stage1_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type

    root = resolve_path(a.diag_dir)
    found = [d.name for d in root.iterdir() if (d / "rankings.jsonl").exists()]
    variants = a.variants or sorted(found, key=lambda v: (ORDER.index(v) if v in ORDER else 99, v))
    runs = {v: {"rows": {r["sample_id"]: r for r in read_jsonl(root / v / "rankings.jsonl")}, "cfg": read_json(root / v / "config.json")}
            for v in variants}
    ids = sorted(runs[a.baseline]["rows"])
    for v, r in runs.items():
        if sorted(r["rows"]) != ids:
            raise SystemExit(f"{v} covers other samples than {a.baseline}")
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    gtt = {s: cmap.get(gt[s]["class_id"]) for s in ids}
    unmapped = [s for s in ids if not gtt[s]]
    if unmapped:
        raise SystemExit(f"{len(unmapped)} samples have no KB type (not a retrieval split?): {unmapped[:3]}")
    fam = {s: gt[s]["L1"] for s in ids}
    names = {d["type_id"]: d["canonical_name"] for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    nm = lambda t: names.get(t, t)  # noqa: E731

    res, ranks = {}, {}
    for v, r in runs.items():
        ranks[v] = {s: gt_rank(r["rows"][s]["ranking"], gtt[s]) for s in ids}
        top1 = {s: (r["rows"][s]["ranking"] or [None])[0] for s in ids}
        res[v] = summarize(ranks[v], gtt, fam, top1)
        res[v]["spec"] = r["cfg"]["spec"]
        res[v]["timing"] = r["cfg"].get("timing", {})
        res[v]["git"] = (r["cfg"].get("git") or {}).get("commit_sha")
        if v != a.baseline:
            res[v]["vs_baseline"] = {}
            for k in (5, 10, 20):
                g, lo = gained_lost(ranks[a.baseline], ranks[v], k)
                res[v]["vs_baseline"][str(k)] = {"gained": g, "lost": lo, "mcnemar_p": round(mcnemar_exact(len(lo), len(g)), 4)}

    part_types = {x["type_id"] for x in read_jsonl(resolve_path(a.e4_kb) / "part_refs.jsonl")}
    covered = [s for s in ids if gtt[s] in part_types]
    channels = {}
    for v, r in runs.items():
        any_row = next(iter(r["rows"].values()))
        if "channels" not in any_row:
            continue
        ch = {c: {s: r["rows"][s]["channels"][c] for s in ids} for c in any_row["channels"]}
        out = {}
        for c, rk in ch.items():
            cr = {s: gt_rank(rk[s], gtt[s]) for s in ids}
            out[c] = {"all": {str(k): round(sum(1 for s in ids if cr[s] and cr[s] <= k) / len(ids), 4) for k in KS},
                      "part_covered_gt": {str(k): round(sum(1 for s in covered if cr[s] and cr[s] <= k) / max(len(covered), 1), 4) for k in KS}}
        out["union_top_global_side_part"] = [union_recall(ch["top_global"], ch["side_part"], gtt, k) for k in (5, 10)]
        out["union_top_global_side_global"] = [union_recall(ch["top_global"], ch["side_global"], gtt, k) for k in (5, 10)]
        channels[v] = out

    best = max(variants, key=lambda v: (res[v]["recall"]["20"], res[v]["recall"]["5"], -ORDER.index(v) if v in ORDER else 0))
    fails = sorted((s for s in ids if not ranks[best][s] or ranks[best][s] > 20), key=lambda s: (-(ranks[best][s] or 999), s))
    failure_rows = [{"sample_id": s, "gt_class": gt[s]["original_label"], "gt_L2": gt[s]["L2"], "gt_type": nm(gtt[s]),
                     "rank": ranks[best][s], "rank_R0": ranks[a.baseline][s], "top3": [nm(t) for t in runs[best]["rows"][s]["ranking"][:3]]}
                    for s in fails[:a.failures]]

    report = {"diag_dir": rel_to_bench(root), "n_samples": len(ids), "variants": variants, "baseline": a.baseline, "results": res,
              "channels": channels, "part_coverage": {"samples_with_part_reference_for_gt": len(covered), "of": len(ids),
                                                      "gt_types_with_part_reference": len({gtt[s] for s in covered}),
                                                      "gt_types": len(set(gtt.values()))},
              "best_by_recall20": best, "failure_cases": failure_rows, "n_failures_rank_over_20": len(fails),
              "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}}
    out_md = resolve_path(a.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_md.with_suffix(".json"), report)
    out_md.write_text(markdown(report, runs, nm, gt), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out_md)} (+ .json)")
    return 0


def markdown(rep: dict, runs: dict, nm, gt: dict) -> str:
    res, b = rep["results"], rep["baseline"]
    cfg0 = runs[b]["cfg"]
    L = [f"# Retrieval diagnostics, stage 1 ({rep['n_samples']} samples of {cfg0['inputs']['sample_list']['path']})", "",
         f"* Rankings from `{rep['diag_dir']}`; written without ground truth and without VLM calls; scored here (evaluation side).",
         f"* Gallery: {cfg0['inputs']['fineg_kb']['id']} ({cfg0['inputs']['fineg_kb']['n_references']} references, "
         f"{cfg0['inputs']['fineg_kb']['n_types']} types); encoder {cfg0['inputs']['encoder']['model_id']} "
         f"{cfg0['inputs']['encoder']['revision'][:12]}, frozen.",
         "* Code commits: " + ", ".join(sorted({f"{v} {(res[v]['git'] or '?')[:12]}" for v in rep["variants"]})) + "; evaluator "
         + f"{(rep['evaluator_git'].get('commit_sha') or '?')[:12]}" + (" (dirty)" if rep["evaluator_git"].get("dirty") else ""),
         "", "## Core results", "",
         "| variant | setting | R@1 | R@3 | R@5 | R@10 | R@20 | macro R@5 | macro R@20 | MRR | median rank | wrong Kelly/Crile top-1 | "
         f"vs {b} @5 (+/-, p) | vs {b} @10 (+/-, p) | vs {b} @20 (+/-, p) | ranking ms/sample |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        r, s = res[v], res[v]["spec"]
        vb = r.get("vs_baseline")
        dd = {k: (f"+{len(vb[k]['gained'])} / -{len(vb[k]['lost'])}, p={vb[k]['mcnemar_p']:.3g}" if vb else "-") for k in ("5", "10", "20")}
        L.append(f"| {v} | fg={s['fg']}, {s['fusion']}, side={s['side']} | " + " | ".join(pct(r["recall"][str(k)]) for k in KS)
                 + f" | {pct(r['macro_recall']['5'])} | {pct(r['macro_recall']['20'])} | {r['mrr']:.3f} | {r['median_rank']} | "
                 f"{r['kelly_crile_wrong_top1']} | {dd['5']} | {dd['10']} | {dd['20']} | {r['timing'].get('ranking_ms_per_sample')} |")
    fams = list(res[b]["per_family"])
    L += ["", "## Recall per GT family (samples with the GT type in the top 5 / top 20)", "",
          "| family | n | " + " | ".join(rep["variants"]) + " |", "|---|---|" + "---|" * len(rep["variants"])]
    for f in fams:
        L.append(f"| {f} | {res[b]['per_family'][f]['n']} | "
                 + " | ".join(f"{res[v]['per_family'][f]['R@5']} / {res[v]['per_family'][f]['R@20']}" for v in rep["variants"]) + " |")
    L += ["", "## Top-1 concentration", ""]
    for v in rep["variants"]:
        L.append(f"* {v}: " + ", ".join(f"{nm(t)} {n}" for t, n in res[v]["top1_most_common"]))
    pc = rep["part_coverage"]
    L += ["", "## Part references", "",
          f"* {pc['samples_with_part_reference_for_gt']} of {pc['of']} samples have a GT type with official part close-ups "
          f"({pc['gt_types_with_part_reference']} of {pc['gt_types']} GT types)."]
    for v, ch in rep["channels"].items():
        L += ["", f"### {v}: channels and unions", "", "| channel | " + " | ".join(f"R@{k}" for k in KS) + " | R@5 on part-covered GT | R@20 on part-covered GT |",
              "|---|" + "---|" * (len(KS) + 2)]
        for c in ("top_global", "side_global", "side_part"):
            if c in ch:
                L.append(f"| {c} | " + " | ".join(pct(ch[c]["all"][str(k)]) for k in KS)
                         + f" | {pct(ch[c]['part_covered_gt']['5'])} | {pct(ch[c]['part_covered_gt']['20'])} |")
        for key, label in (("union_top_global_side_part", "top_global + side_part"), ("union_top_global_side_global", "top_global + side_global")):
            L.append("* union " + label + ": " + "; ".join(f"top {u['k_per_channel']} of each -> recall {pct(u['recall'])} "
                                                             f"with {u['mean_candidates']} candidates on average" for u in ch[key]))
    L += ["", f"## Samples gained / lost against {b}", ""]
    for v in rep["variants"]:
        vb = res[v].get("vs_baseline")
        if not vb:
            continue
        for k in ("5", "10", "20"):
            g, lo = vb[k]["gained"], vb[k]["lost"]
            if g or lo:
                L.append(f"* {v} @{k}: gained {len(g)} " + (f"({', '.join(f'{s} {gt[s]['L2']}' for s in g)})" if g else "")
                         + f"; lost {len(lo)} " + (f"({', '.join(f'{s} {gt[s]['L2']}' for s in lo)})" if lo else ""))
    L += ["", f"## Failure cases of the best variant by R@20 ({rep['best_by_recall20']}): {rep['n_failures_rank_over_20']} samples "
          "with the GT type below rank 20", "", "| sample | GT class | GT KB type | rank | rank in " + b + " | top 3 |", "|---|---|---|---|---|---|"]
    for f in rep["failure_cases"]:
        L.append(f"| {f['sample_id']} | {f['gt_class']} | {f['gt_type']} | {f['rank']} | {f['rank_R0']} | {'; '.join(f['top3'])} |")
    fg = next((runs[v]["cfg"] for v in rep["variants"] if runs[v]["cfg"].get("foreground")), None)
    if fg:
        L += ["", "## Foreground extraction", "",
              f"* version {fg['foreground']['fg_version']}; query crops {fg['foreground']['query_status']}; references {fg['foreground']['ref_status']}",
              f"* encoder self-check on original images: {fg.get('selfcheck')}", f"* encoding time: {fg.get('encode_timing')}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
