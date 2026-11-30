#!/usr/bin/env python3
"""Evaluate stage-3 retrieval diagnostics on the dev split (evaluation side: reads ground truth) and write one report.

  python scripts/eval_retrieval_stage3.py --out reports/retrieval_stage3_dev_v2.md

Unified table over R0, R2, R5, R6, R10 (stages 1-2) and R11a/b, R12a/b, R13, R14 (stage 3; blocked variants are listed
with the reason), the R13 channels, recall per family, wrong top-1 types (Kelly / Crile and across KB families),
rotation gains per encoder, what image-to-text recovers that the best visual ranking misses (and whether that meets
the pre-specified R14 condition), fixed top-20 candidate budgets of the stage-2 rankings, cluster-bootstrap intervals of
the difference to R2 (duplicate groups and, conservatively, GT classes resampled whole) with recall on the unique image
pairs, and per-encoder score gaps (diagnostic only: cosine gaps are not comparable between encoders).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402
from surgir_bench.evaluation.retrieval_diag_eval import KS, gained_lost, gt_rank, summarize  # noqa: E402
from surgir_bench.evaluation.retrieval_stage2_eval import merged_pool  # noqa: E402

ROWS = [("R0", "R0 Original"), ("R2", "R2 Decoupled"), ("R5", "R5 Rotation"), ("R6", "R6 Safe ROI"), ("R10", "R10 Combined"),
        ("R11a", "R11a DINOv3"), ("R11b", "R11b DINOv3 Rotation"), ("R12a", "R12a SigLIP2"), ("R12b", "R12b SigLIP2 Rotation"),
        ("R13", "R13 Image-to-Text"), ("R13-v0", "R13 v0: mixed-case text (defective, superseded)"), ("R14", "R14 Visual + Text")]
VISUAL = ["R2", "R5", "R6", "R10", "R11a", "R11b", "R12a", "R12b"]
R14_MIN_RECOVERED = 3          # fixed before running: R14 only if R13's top 20 recovers >= 3 samples the best visual top 20 misses


def pct(x):
    return "N/A" if x is None else f"{100 * x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--baseline", default="R2")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--out", default="reports/retrieval_stage3_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type

    root = resolve_path(a.diag_dir)
    names = [v for v, _ in ROWS] + ["R2-prov"]
    cfgs = {v: read_json(root / v / "config.json") for v in names if (root / v / "config.json").exists()}
    rows = {v: {r["sample_id"]: r for r in read_jsonl(root / v / "rankings.jsonl")} for v in names if (root / v / "rankings.jsonl").exists()}
    ids = sorted(rows[a.baseline])
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    fam = {s: gt[s]["L1"] for s in ids}
    descs = {d["type_id"]: d for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    kbfam = {t: d.get("family") for t, d in descs.items()}
    nm = lambda t: (descs.get(t) or {}).get("canonical_name", t)  # noqa: E731

    # channels of R13 as extra rankings
    if "R13" in rows:
        for ch in ("top_text", "side_text"):
            rows[f"R13-{ch}"] = {s: {"ranking": rows["R13"][s]["channels"][ch]} for s in ids}
    ranks = {v: {s: gt_rank(rr[s]["ranking"], gtt[s]) for s in ids} for v, rr in rows.items()}
    res = {}
    for v, rr in rows.items():
        top1 = {s: rr[s]["ranking"][0] for s in ids}
        r = summarize(ranks[v], gtt, fam, top1)
        r["cross_family_wrong_top1"] = sum(1 for s in ids if top1[s] != gtt[s] and kbfam.get(top1[s]) != kbfam.get(gtt[s]))
        r["wrong_top1_types"] = Counter(top1[s] for s in ids if top1[s] != gtt[s]).most_common(6)
        r["vs_baseline"] = {}
        for k in (5, 20):
            g, lo = gained_lost(ranks[a.baseline], ranks[v], k)
            r["vs_baseline"][str(k)] = {"gained": g, "lost": lo, "mcnemar_p": round(mcnemar_exact(len(lo), len(g)), 4)}
        if "scores" in next(iter(rr.values())):
            sc = [rr[s]["scores"] for s in ids]
            r["score_gaps"] = {"top1_minus_top2_median": round(float(np.median([x[0] - x[1] for x in sc])), 4),
                               "top5_minus_top6_median": round(float(np.median([x[4] - x[5] for x in sc])), 4)}
        c = cfgs.get(v, {})
        r["timing"], r["index_bytes"], r["git"] = c.get("timing", {}), c.get("index_bytes"), (c.get("git") or {}).get("commit_sha")
        res[v] = r
    rep = {"n_samples": len(ids), "baseline": a.baseline, "results": res,
           "blocked": {v: c.get("blocked_reason") for v, c in cfgs.items() if c.get("status") == "blocked"},
           "encoders": {v: c.get("encoder") for v, c in cfgs.items() if c.get("encoder")},
           "evaluator_git": {k: x for k, x in git_info().items() if k != "dirty_files"}}
    if "R13" in cfgs:
        rep["text_knowledge"] = cfgs["R13"].get("text_knowledge")

    # rotation gain per encoder
    rot = {}
    for enc, (b, r_) in {"DINOv2": ("R2", "R5"), "DINOv3": ("R11a", "R11b"), "SigLIP2": ("R12a", "R12b")}.items():
        if b in ranks and r_ in ranks:
            rot[enc] = {}
            for k in (5, 20):
                g, lo = gained_lost(ranks[b], ranks[r_], k)
                rot[enc][str(k)] = {"from": res[b]["recall"][str(k)], "to": res[r_]["recall"][str(k)], "gained": len(g), "lost": len(lo),
                                    "p": round(mcnemar_exact(len(lo), len(g)), 4)}
    rep["rotation_by_encoder"] = rot

    # image-to-text complementarity and the R14 condition
    vis = [v for v in VISUAL if v in ranks]
    best_visual = max(vis, key=lambda v: (res[v]["recall"]["20"], res[v]["recall"]["5"]))
    rep["best_visual_by_r20"] = best_visual
    if "R13" in ranks:
        comp = {}
        for k in (5, 20):
            rec = sorted(s for s in ids if ranks["R13"][s] and ranks["R13"][s] <= k and not (ranks[best_visual][s] and ranks[best_visual][s] <= k))
            comp[str(k)] = {"recovered_vs_best_visual": len(rec), "samples": [f"{s} {gt[s]['L2']}" for s in rec]}
        any_visual20 = {s for s in ids if any(ranks[v][s] and ranks[v][s] <= 20 for v in vis)}
        comp["recovered_vs_every_visual_at_20"] = sum(1 for s in ids if ranks["R13"][s] and ranks["R13"][s] <= 20 and s not in any_visual20)
        comp["r14_condition"] = {"min_recovered_at_20": R14_MIN_RECOVERED, "met": comp["20"]["recovered_vs_best_visual"] >= R14_MIN_RECOVERED}
        rep["text_vs_visual"] = comp

    # fixed top-20 budgets of the stage-2 rankings
    if all(v in rows for v in ("R5", "R6", "R10")):
        def hit(pool, s):
            return gtt[s] in pool
        budgets = {"R5 top 20": {s: rows["R5"][s]["ranking"][:20] for s in ids}, "R6 top 20": {s: rows["R6"][s]["ranking"][:20] for s in ids},
                   "R10 top 20": {s: rows["R10"][s]["ranking"][:20] for s in ids},
                   "R5 top 10 + R6 top 10 (dedup, filled in R5 order)": {s: merged_pool(rows["R5"][s]["ranking"], rows["R6"][s]["ranking"], 10, 10, 20) for s in ids}}
        ref = {s: hit(budgets["R6 top 20"][s], s) for s in ids}
        wide = {}
        for k, pools in budgets.items():
            h = {s: hit(pools[s], s) for s in ids}
            fm = defaultdict(lambda: [0, 0])
            for s in ids:
                fm[fam[s]][0] += h[s]
                fm[fam[s]][1] += 1
            g = sum(h[s] and not ref[s] for s in ids)
            lo = sum(ref[s] and not h[s] for s in ids)
            wide[k] = {"recall": round(sum(h.values()) / len(ids), 4), "size": 20, "vs_R6_top20": f"+{g} / -{lo} (p={mcnemar_exact(lo, g):.3g})",
                       "per_family": {f: f"{x[0]}/{x[1]}" for f, x in fm.items()}}
        u = {s: set(rows["R5"][s]["ranking"][:20]) | set(rows["R6"][s]["ranking"][:20]) for s in ids}
        wide["union R5 top 20 + R6 top 20 (diagnostic, larger budget)"] = {"recall": round(sum(gtt[s] in u[s] for s in ids) / len(ids), 4),
                                                                           "size": round(float(np.mean([len(x) for x in u.values()])), 2)}
        rep["wide_pool"] = wide
    best20 = max([v for v in res if v in dict(ROWS)], key=lambda v: (res[v]["recall"]["20"], res[v]["recall"]["5"]))
    rep["best_r20"] = {"variant": best20, "recall20": res[best20]["recall"]["20"],
                       "in_top20_not_top5": sum(1 for s in ids if ranks[best20][s] and 5 < ranks[best20][s] <= 20),
                       "outside_top20": sum(1 for s in ids if not ranks[best20][s] or ranks[best20][s] > 20)}

    # uncertainty: byte-identical image pairs appear in both trays, so samples are not independent
    def hits(v, k, keep):
        return [bool(ranks[v][s] and ranks[v][s] <= k) for s in keep]
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    unc = {}
    for v in [x for x, _ in ROWS if x in ranks and not x.endswith("-v0")]:
        unc[v] = {"unique_pairs": {str(k): round(float(np.mean(hits(v, k, uniq))), 4) for k in (5, 20)}}
        if v != a.baseline:
            for k in (5, 20):
                unc[v][str(k)] = {u: paired_bootstrap(hits(a.baseline, k, ids), hits(v, k, ids), [cluster_key(gt[s], u) for s in ids])
                                  for u in ("duplicate_group", "class")}
    rep["uncertainty"] = {"n_unique_pairs": len(uniq), "n_resamples": 10000, "seed": 0, "rows": unc}

    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep, nm), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def markdown(rep: dict, nm) -> str:
    res = rep["results"]
    L = [f"# Retrieval diagnostics, stage 3 ({rep['n_samples']} dev_v2 samples)", "",
         "* Rankings written without ground truth and without VLM calls; 94-type space; scored here.",
         "* Code commits: " + ", ".join(sorted({f"{v} {(r.get('git') or '?')[:7]}" for v, r in res.items() if r.get("git")})),
         f"* Evaluator commit {(rep['evaluator_git'].get('commit_sha') or '?')[:7]}" + (" (dirty)" if rep["evaluator_git"].get("dirty") else "")]
    for v, why in rep["blocked"].items():
        L.append(f"* **{v} blocked**: {why.splitlines()[0]}")
    L += ["", "## Unified results", "",
          "| method | R@1 | R@3 | R@5 | R@10 | R@20 | macro R@5 | macro R@20 | MRR | median rank | wrong Kelly/Crile top-1 | wrong top-1 in another family | "
          "vs R2 @5 | vs R2 @20 | ranking ms / sample | feature build s | index MB |", "|---|" + "---|" * 16]
    extra = [("R13-top_text", "R13 top view to text only"), ("R13-side_text", "R13 side view to text only")]
    for v, label in ROWS + extra:
        if v in rep["blocked"]:
            L.append(f"| {label} | blocked: weights not available locally | " + " | ".join(["-"] * 15) + " |")
            continue
        if v not in res:
            L.append(f"| {label} | not run | " + " | ".join(["-"] * 15) + " |")
            continue
        r = res[v]
        vb = r["vs_baseline"]
        d = {k: (f"+{len(vb[k]['gained'])} / -{len(vb[k]['lost'])} (p={vb[k]['mcnemar_p']:.3g})" if v != rep["baseline"] else "-") for k in ("5", "20")}
        ib = r.get("index_bytes")
        L.append(f"| {label} | " + " | ".join(pct(r["recall"][str(k)]) for k in KS) + f" | {pct(r['macro_recall']['5'])} | {pct(r['macro_recall']['20'])} | "
                 f"{r['mrr']:.3f} | {r['median_rank']} | {r['kelly_crile_wrong_top1']} | {r['cross_family_wrong_top1']} | {d['5']} | {d['20']} | "
                 f"{r['timing'].get('ranking_ms_per_sample', '-')} | {r['timing'].get('feature_build_s', '-')} | {round(ib / 1e6, 2) if ib else '-'} |")
    vs = [v for v, _ in ROWS + extra if v in res]
    fams = list(res["R2"]["per_family"])
    L += ["", "## Recall per GT family (top 5 / top 20)", "", "| family | n | " + " | ".join(vs) + " |", "|---|---|" + "---|" * len(vs)]
    for f in fams:
        L.append(f"| {f} | {res['R2']['per_family'][f]['n']} | " + " | ".join(f"{res[v]['per_family'][f]['R@5']} / {res[v]['per_family'][f]['R@20']}" for v in vs) + " |")
    L += ["", "## Wrong top-1 types", ""] + [f"* {v}: " + ", ".join(f"{nm(t)} {n}" for t, n in res[v]["wrong_top1_types"]) for v in vs]
    L += ["", "## Rotation gain per encoder", ""] + [f"* {e}: " + "; ".join(f"R@{k} {pct(x['from'])} -> {pct(x['to'])} (+{x['gained']} / -{x['lost']}, p={x['p']:.3g})"
                                                                            for k, x in d.items()) for e, d in rep["rotation_by_encoder"].items()]
    if rep.get("text_vs_visual"):
        c = rep["text_vs_visual"]
        L += ["", f"## Image-to-text against the best visual ranking ({rep['best_visual_by_r20']})", "",
              f"* recovered at top 5: {c['5']['recovered_vs_best_visual']} ({', '.join(c['5']['samples'])})",
              f"* recovered at top 20: {c['20']['recovered_vs_best_visual']} ({', '.join(c['20']['samples'])})",
              f"* recovered at top 20 against every visual ranking: {c['recovered_vs_every_visual_at_20']}",
              f"* R14 condition (>= {c['r14_condition']['min_recovered_at_20']} recovered at top 20): {'met' if c['r14_condition']['met'] else 'not met'}"]
    if rep.get("text_knowledge"):
        L += ["", "## Text knowledge used by R13", "", f"* {rep['text_knowledge']['coverage']}", f"* texts truncated: {rep['text_knowledge'].get('texts_truncated')}"]
    if rep.get("wide_pool"):
        L += ["", "## Fixed top-20 candidate budgets (stage-2 rankings)", "", "| budget | recall | candidates | vs R6 top 20 | per family |", "|---|---|---|---|---|"]
        for k, x in rep["wide_pool"].items():
            L.append(f"| {k} | {pct(x['recall'])} | {x['size']} | {x.get('vs_R6_top20', '-')} | {x.get('per_family', '-')} |")
    if rep.get("uncertainty"):
        u = rep["uncertainty"]
        ci = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"  # noqa: E731
        L += ["", f"## Uncertainty against {rep['baseline']} (cluster bootstrap, {u['n_resamples']} resamples, seed {u['seed']})", "",
              f"Byte-identical image pairs sit in both trays: {rep['n_samples']} samples, {u['n_unique_pairs']} unique image pairs. "
              "Differences in recall points with 95% intervals; duplicate groups resampled whole, and (conservative) whole GT classes.", "",
              "| method | R@5 unique pairs | R@20 unique pairs | ΔR@5 (dup groups) | ΔR@5 (classes) | ΔR@20 (dup groups) | ΔR@20 (classes) |",
              "|---|---|---|---|---|---|---|"]
        for v, x in u["rows"].items():
            d = [ci(x[k][c]) if k in x else "-" for k in ("5", "20") for c in ("duplicate_group", "class")]
            L.append(f"| {v} | {pct(x['unique_pairs']['5'])} | {pct(x['unique_pairs']['20'])} | " + " | ".join(d) + " |")
    b = rep["best_r20"]
    L += ["", "## Best wide pool", "", f"* {b['variant']}: R@20 {pct(b['recall20'])}; GT in the top 20 but not the top 5: {b['in_top20_not_top5']}; outside the top 20: {b['outside_top20']}"]
    L += ["", "## Score gaps (diagnostic; not comparable across encoders)", ""] + [f"* {v}: {res[v]['score_gaps']}" for v in vs if res[v].get("score_gaps")]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
