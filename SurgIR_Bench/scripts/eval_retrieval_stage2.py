#!/usr/bin/env python3
"""Evaluate stage-2 retrieval diagnostics on the dev split (evaluation side: reads ground truth) and write one report.

  python scripts/eval_retrieval_stage2.py --e1-run results/E1/local/Qwen3.5-9B/<run_id> \
         --e4-compare reports/compare_e4_dev_v2.md --out reports/retrieval_stage2_dev_v2.md

Reads <diag-dir>/<variant>/{rankings,pools}.jsonl + config.json (written without ground truth), maps each GT class to
its KB type with the SurgIR-KB audit label rules and writes Markdown + JSON:
  * the unified table (R0, R2, R5-R10 + top-view-only rows): Recall@1/3/5/10/20, macro Recall@5/20, MRR, median rank,
    wrong Kelly/Crile top-1, samples gained / lost against R2 with an exact McNemar p, ranking time, feature build time,
    index size; fixed-pool variants report only their pool recall (N/A elsewhere);
  * per-family recall, wrong top-1 types, per-reference wrong top-1 counts;
  * R5: orientation of the winning references and score changes of GT and wrong types; R6: ROI status;
    R7: references per type in the two galleries for the failing types; R8: hubs before / after;
  * E1 vs visual retrieval, E1 vs the earlier E4 runs (from a compare_runs --samples report), complementarity of R2 and
    R1-top, score gaps of R2.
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
from surgir_bench.evaluation.paired import mcnemar_exact  # noqa: E402
from surgir_bench.evaluation.retrieval_diag_eval import KELLY_CRILE, KS, gained_lost, gt_rank, summarize  # noqa: E402
from surgir_bench.evaluation.retrieval_stage2_eval import (crosstab, merged_pool, parse_compare_samples, pool_hits,  # noqa: E402
                                                           score_gaps, transitions)

MAIN = [("R0", "R0 Original"), ("R2", "R2 Decoupled"), ("R5", "R5 Rotation"), ("R6", "R6 Safe ROI"), ("R7", "R7 Full Gallery"),
        ("R8", "R8 Hubness Calibration"), ("R9a", "R9a Type Rescue"), ("R9b", "R9b Family + Type Rescue"), ("R10", "R10 Best Combination")]
EXTRA = [("R2-top", "R2 top view only"), ("R5-top", "R5 top view only, rotation"), ("R6-top", "R6 top view only, safe ROI"),
         ("R1-top", "R1-top (stage 1, fg_v1 top view)"), ("R10-R5-R9b", "R5 pool + R9b semantic rescue")]
FOCUS = ["type:ferris_smith_forceps", "type:standard_tissue_forceps_toothed", "type:backhaus_towel_clamp", "type:webster_needle_holder",
         "type:metzenbaum_scissors"]


def pct(x):
    return "N/A" if x is None else f"{100 * x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--baseline", default="R2")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--e1-run", required=True, help="the E1 run R9 used (its evaluated_results.jsonl is read here)")
    ap.add_argument("--e4-compare", help="compare_runs --samples report with the earlier E4 runs on the same split")
    ap.add_argument("--out", default="reports/retrieval_stage2_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type

    root = resolve_path(a.diag_dir)
    rank_v = {d.name: d for d in root.iterdir() if (d / "rankings.jsonl").exists()}
    pool_v = {d.name: d for d in root.iterdir() if (d / "pools.jsonl").exists()}
    rows = {v: {r["sample_id"]: r for r in read_jsonl(d / "rankings.jsonl")} for v, d in rank_v.items()}
    pools = {v: {r["sample_id"]: r for r in read_jsonl(d / "pools.jsonl")} for v, d in pool_v.items()}
    cfgs = {v: read_json(d / "config.json") for v, d in {**rank_v, **pool_v}.items()}
    ids = sorted(rows[a.baseline])
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    fam = {s: gt[s]["L1"] for s in ids}
    descs = {d["type_id"]: d for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    nm = lambda t: (descs.get(t) or {}).get("canonical_name", t)  # noqa: E731
    rep = {"n_samples": len(ids), "baseline": a.baseline, "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}}

    # ---- full rankings
    ranks, res = {}, {}
    for v, rr in rows.items():
        if sorted(rr) != ids:
            raise SystemExit(f"{v} covers other samples")
        ranks[v] = {s: gt_rank(rr[s]["ranking"], gtt[s]) for s in ids}
    for v, rr in rows.items():
        top1 = {s: rr[s]["ranking"][0] for s in ids}
        r = summarize(ranks[v], gtt, fam, top1)
        r["wrong_top1_types"] = Counter(top1[s] for s in ids if top1[s] != gtt[s]).most_common(6)
        r["vs_baseline"] = {}
        for k in (5, 10, 20):
            g, lo = gained_lost(ranks[a.baseline], ranks[v], k)
            r["vs_baseline"][str(k)] = {"gained": g, "lost": lo, "mcnemar_p": round(mcnemar_exact(len(lo), len(g)), 4)}
        c = cfgs.get(v, {})
        r["timing"], r["index_bytes"], r["git"] = c.get("timing", {}), c.get("index_bytes"), (c.get("git") or {}).get("commit_sha")
        if "provenance" in next(iter(rr.values())):
            ref_wrong = Counter()
            for s in ids:
                if top1[s] != gtt[s]:
                    ref_wrong[rr[s]["provenance"][top1[s]]["top_ref"]] += 1
            r["wrong_top1_top_view_references"] = ref_wrong.most_common(8)
        res[v] = r
    if "R2-prov" in rows:
        rep["r2_prov_equals_stage1_r2"] = sum(rows["R2-prov"][s]["ranking"] == rows["R2"][s]["ranking"] for s in ids)
    base5 = {s: bool(ranks[a.baseline][s] and ranks[a.baseline][s] <= 5) for s in ids}

    # ---- fixed pools
    pres = {}
    for v, pp in pools.items():
        hits = pool_hits({s: [x["type_id"] for x in pp[s]["pool"]] for s in ids}, gtt)
        by_type = defaultdict(list)
        for s in ids:
            by_type[gtt[s]].append(hits[s])
        g = sorted(s for s in ids if hits[s] and not base5[s])
        lo = sorted(s for s in ids if base5[s] and not hits[s])
        src = Counter(x["source"] for s in ids for x in pp[s]["pool"])
        rescued_by = Counter(next(x["source"] for x in pp[s]["pool"] if x["type_id"] == gtt[s]) for s in ids if hits[s])
        fam_c = defaultdict(lambda: [0, 0])
        for s in ids:
            fam_c[fam[s]][0] += hits[s]
            fam_c[fam[s]][1] += 1
        pres[v] = {"recall5": round(sum(hits.values()) / len(ids), 4),
                   "macro_recall5": round(sum(sum(x) / len(x) for x in by_type.values()) / len(by_type), 4),
                   "vs_baseline_top5": {"gained": g, "lost": lo, "mcnemar_p": round(mcnemar_exact(len(lo), len(g)), 4)},
                   "slot_sources": dict(src), "gt_found_by": dict(rescued_by), "per_family": {f: f"{x[0]}/{x[1]}" for f, x in fam_c.items()},
                   "e1_mapping": cfgs[v].get("e1_mapping"), "git": (cfgs[v].get("git") or {}).get("commit_sha")}
    rep["results"], rep["pools"] = res, pres

    # ---- R5 rotation analysis (top view only and fused)
    rot = {}
    for v, b in (("R5-top", "R2-top"), ("R5", "R2-prov")):
        if v not in rows or b not in rows:
            continue
        gt_angle, wrong_angle, d_gt, d_wrong = Counter(), Counter(), [], []
        fam_change = defaultdict(lambda: [0, 0, 0])
        type_change = defaultdict(list)
        for s in ids:
            pv = rows[v][s]["provenance"]
            g = pv[gtt[s]]
            gt_angle[g["top_angle"]] += 1
            d_gt.append(g["top_score"] - g["top_score_0deg"])
            t1 = rows[v][s]["ranking"][0]
            if t1 != gtt[s]:
                wrong_angle[pv[t1]["top_angle"]] += 1
                d_wrong.append(pv[t1]["top_score"] - pv[t1]["top_score_0deg"])
            dr = (ranks[b][s] or 999) - (ranks[v][s] or 999)
            fam_change[fam[s]][0 if dr > 0 else (1 if dr < 0 else 2)] += 1
            type_change[nm(gtt[s])].append(dr)
        rot[v] = {"baseline": b, "gt_best_angle": dict(gt_angle), "wrong_top1_best_angle": dict(wrong_angle),
                  "gt_score_gain_from_rotation": {"mean": round(float(np.mean(d_gt)), 4), "median": round(float(np.median(d_gt)), 4)},
                  "wrong_top1_score_gain_from_rotation": {"mean": round(float(np.mean(d_wrong)), 4) if d_wrong else None,
                                                          "median": round(float(np.median(d_wrong)), 4) if d_wrong else None},
                  "family_rank_better_worse_same": {f: x for f, x in fam_change.items()},
                  "type_mean_rank_gain": sorted(((t, round(float(np.mean(x)), 1), len(x)) for t, x in type_change.items()), key=lambda z: -z[1])}
    rep["rotation"] = rot

    # ---- R6 ROI status
    for v in ("R6", "R6-top"):
        if v in cfgs and "roi" in cfgs[v]:
            rep.setdefault("roi", {})[v] = cfgs[v]["roi"]["status"]

    # ---- R7 gallery counts
    kb = resolve_path(a.kb_root)
    g_rows = [r for r in read_jsonl(kb / "data/processed/vision/global_rows.jsonl") if len(r.get("type_ids") or []) == 1]
    n901 = Counter(r["type_ids"][0] for r in g_rows)
    mod901 = defaultdict(Counter)
    for r in g_rows:
        mod901[r["type_ids"][0]][r["modality"]] += 1
    n373 = Counter(r["type_id"] for r in read_jsonl(resolve_path(a.fineg_kb) / "representatives.jsonl"))
    if "R7" in rows:
        focus = []
        for t in FOCUS + sorted({gtt[s] for s in ids} - set(FOCUS)):
            ss = [s for s in ids if gtt[s] == t]
            focus.append({"type": nm(t), "focus": t in FOCUS, "refs_373": n373[t], "refs_901": n901[t], "modality_901": dict(mod901[t]),
                          "samples": len(ss), "median_rank_R2": float(np.median([ranks["R2"][s] for s in ss])) if ss else None,
                          "median_rank_R7": float(np.median([ranks["R7"][s] for s in ss])) if ss else None})
        wt2 = Counter(rows["R2"][s]["ranking"][0] for s in ids if rows["R2"][s]["ranking"][0] != gtt[s])
        wt7 = Counter(rows["R7"][s]["ranking"][0] for s in ids if rows["R7"][s]["ranking"][0] != gtt[s])
        all_t = sorted(n901)
        x = np.array([n901[t] for t in all_t], float)
        y = np.array([wt7[t] for t in all_t], float)
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        rep["gallery"] = {"per_type": focus, "wrong_top1_R2": wt2.most_common(6), "wrong_top1_R7": wt7.most_common(6),
                          "spearman_refs901_vs_wrong_top1_R7": round(float(np.corrcoef(rx, ry)[0, 1]), 3)}

    # ---- E1 vs visual retrieval, E1 vs earlier E4
    e1 = {r["sample_id"]: r for r in read_jsonl(resolve_path(a.e1_run) / "evaluated_results.jsonl") if r["sample_id"] in set(ids)}
    e1_l1 = {s: bool(e1[s]["L1"]["correct"]) for s in ids}
    e1_l2 = {s: bool(e1[s]["L2"]["correct"]) for s in ids}
    sem = {"E1_L1_accuracy": round(sum(e1_l1.values()) / len(ids), 4), "E1_L2_accuracy": round(sum(e1_l2.values()) / len(ids), 4),
           "E1_L1_merged_accuracy": round(sum(bool(e1[s]["L1"]["correct_merged"]) for s in ids) / len(ids), 4),
           "E1_L2_vs_R2_top5": crosstab(e1_l2, base5), "E1_L1_correct_and_R2_top5_miss": sum(e1_l1[s] and not base5[s] for s in ids)}
    if "R9a" in pools:
        e1info = {s: pools["R9a"][s]["e1"] for s in ids}
        sem["E1_answer_to_KB_type"] = sum(1 for s in ids if e1info[s]["type"]) / len(ids)
        sem["E1_answer_to_KB_family"] = sum(1 for s in ids if e1info[s]["family"]) / len(ids)
        sem["E1_mapped_type_is_GT_type"] = sum(1 for s in ids if e1info[s]["type"] == gtt[s])
        sem["E1_L2_strings"] = Counter(e1info[s]["L2"] for s in ids).most_common(10)
    if a.e4_compare:
        per = parse_compare_samples(resolve_path(a.e4_compare).read_text(encoding="utf-8"))
        miss = [s for s in ids if s not in per]
        sem["E4_source"] = {"file": a.e4_compare, "samples_found": len(ids) - len(miss)}
        for lab in ("E4-global", "E4-cards"):
            if all(lab in per.get(s, {}) for s in ids):
                sem[f"E1_to_{lab}_L2"] = transitions(e1_l2, {s: per[s][lab]["L2"] for s in ids})
                sem[f"E1_to_{lab}_L1"] = transitions(e1_l1, {s: per[s][lab]["L1"] for s in ids})
    rep["semantic"] = sem

    # ---- complementarity of R2 and R1-top, R2 score gaps
    if "R1-top" in rows:
        u_hits, sizes, m_hits = {}, [], {}
        for s in ids:
            u = set(rows["R2"][s]["ranking"][:5]) | set(rows["R1-top"][s]["ranking"][:5])
            sizes.append(len(u))
            u_hits[s] = gtt[s] in u
            m_hits[s] = gtt[s] in merged_pool(rows["R2"][s]["ranking"], rows["R1-top"][s]["ranking"], 3, 2, 5)
        fam_gl = defaultdict(lambda: [0, 0])
        for s in ids:
            if m_hits[s] and not base5[s]:
                fam_gl[fam[s]][0] += 1
            if base5[s] and not m_hits[s]:
                fam_gl[fam[s]][1] += 1
        rep["complementarity"] = {"union_top5_recall": round(sum(u_hits.values()) / len(ids), 4), "union_mean_size": round(float(np.mean(sizes)), 2),
                                  "R2top3_R1top_top2_recall": round(sum(m_hits.values()) / len(ids), 4),
                                  "fixed5_vs_R2_top5": {"gained": sum(m_hits[s] and not base5[s] for s in ids),
                                                        "lost": sum(base5[s] and not m_hits[s] for s in ids)},
                                  "fixed5_family_gained_lost": {f: x for f, x in fam_gl.items()}}
    rep["score_gaps_R2"] = score_gaps(rows["R2"], ranks["R2"])

    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep, nm), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def markdown(rep: dict, nm) -> str:
    res, pres = rep["results"], rep["pools"]
    L = [f"# Retrieval diagnostics, stage 2 ({rep['n_samples']} dev_v2 samples)", "",
         "* Rankings / pools written without ground truth and without new VLM calls; scored here. 94-type space throughout.",
         "* Code commits: " + ", ".join(sorted({f"{v} {(r.get('git') or '?')[:7]}" for v, r in {**res, **pres}.items()})),
         f"* Evaluator commit {(rep['evaluator_git'].get('commit_sha') or '?')[:7]}" + (" (dirty)" if rep["evaluator_git"].get("dirty") else "")]
    if "r2_prov_equals_stage1_r2" in rep:
        L.append(f"* R2-prov reproduces stage-1 R2 on {rep['r2_prov_equals_stage1_r2']}/{rep['n_samples']} samples")
    L += ["", "## Unified results", "",
          "| method | R@1 | R@3 | R@5 | R@10 | R@20 | macro R@5 | macro R@20 | MRR | median rank | wrong Kelly/Crile top-1 | vs R2 @5 | vs R2 @20 | "
          "ranking ms / sample | feature build s | index MB |", "|---|" + "---|" * 15]
    for v, label in MAIN + EXTRA:
        if v in res and v not in pres:                 # a directory with a pool reports the pool
            r = res[v]
            vb = r["vs_baseline"]
            d = {k: (f"+{len(vb[k]['gained'])} / -{len(vb[k]['lost'])} (p={vb[k]['mcnemar_p']:.3g})" if v != rep["baseline"] else "-") for k in ("5", "20")}
            ib = r.get("index_bytes")
            L.append(f"| {label} | " + " | ".join(pct(r["recall"][str(k)]) for k in KS) + f" | {pct(r['macro_recall']['5'])} | {pct(r['macro_recall']['20'])} | "
                     f"{r['mrr']:.3f} | {r['median_rank']} | {r['kelly_crile_wrong_top1']} | {d['5']} | {d['20']} | "
                     f"{r['timing'].get('ranking_ms_per_sample', '-')} | {r['timing'].get('feature_build_s', '-')} | {round(ib / 1e6, 2) if ib else '-'} |")
        elif v in pres:
            p = pres[v]
            vb = p["vs_baseline_top5"]
            L.append(f"| {label} | N/A | N/A | {pct(p['recall5'])} | N/A | N/A | {pct(p['macro_recall5'])} | N/A | N/A | N/A | N/A | "
                     f"+{len(vb['gained'])} / -{len(vb['lost'])} (p={vb['mcnemar_p']:.3g}) | N/A | - | - | - |")
    L += ["", "## Recall per GT family (top 5 / top 20)", ""]
    vs = [v for v, _ in MAIN + EXTRA if v in res]
    fams = list(res["R2"]["per_family"])
    L += ["| family | n | " + " | ".join(vs) + " |", "|---|---|" + "---|" * len(vs)]
    for f in fams:
        L.append(f"| {f} | {res['R2']['per_family'][f]['n']} | " + " | ".join(f"{res[v]['per_family'][f]['R@5']} / {res[v]['per_family'][f]['R@20']}" for v in vs) + " |")
    L += ["", "## Wrong top-1 types and the references behind them", ""]
    for v in vs:
        r = res[v]
        L.append(f"* {v}: " + ", ".join(f"{nm(t)} {n}" for t, n in r["wrong_top1_types"])
                 + (f"; top-view references behind wrong top-1: " + ", ".join(f"{x} ({n})" for x, n in r["wrong_top1_top_view_references"][:5])
                    if r.get("wrong_top1_top_view_references") else ""))
    for v, rt in rep.get("rotation", {}).items():
        L += ["", f"## Rotation: {v} against {rt['baseline']}", "",
              f"* best angle of the GT type's winning reference (counter-clockwise): {rt['gt_best_angle']}",
              f"* best angle behind wrong top-1 types: {rt['wrong_top1_best_angle']}",
              f"* top-view score gained by rotation: GT type mean {rt['gt_score_gain_from_rotation']['mean']} (median {rt['gt_score_gain_from_rotation']['median']}); "
              f"wrong top-1 mean {rt['wrong_top1_score_gain_from_rotation']['mean']} (median {rt['wrong_top1_score_gain_from_rotation']['median']})",
              "* GT rank better / worse / same, by family: " + "; ".join(f"{f} {x[0]}/{x[1]}/{x[2]}" for f, x in rt["family_rank_better_worse_same"].items()),
              "* mean GT rank gain by type (best first): " + "; ".join(f"{t} {g:+} (n={n})" for t, g, n in rt["type_mean_rank_gain"][:6])
              + " ... " + "; ".join(f"{t} {g:+} (n={n})" for t, g, n in rt["type_mean_rank_gain"][-4:])]
    if rep.get("roi"):
        L += ["", "## Safe ROI", ""] + [f"* {v}: {st}" for v, st in rep["roi"].items()]
    if rep.get("gallery"):
        g = rep["gallery"]
        L += ["", "## Gallery 373 vs 901", "", "| GT type | refs 373 | refs 901 | modality 901 | samples | median GT rank R2 | median GT rank R7 |", "|---|---|---|---|---|---|---|"]
        for x in g["per_type"]:
            L.append(f"| {'**' + x['type'] + '**' if x['focus'] else x['type']} | {x['refs_373']} | {x['refs_901']} | {x['modality_901']} | {x['samples']} | "
                     f"{x['median_rank_R2']} | {x['median_rank_R7']} |")
        L += ["", f"* wrong top-1 types R2: " + ", ".join(f"{nm(t)} {n}" for t, n in g["wrong_top1_R2"]),
              f"* wrong top-1 types R7: " + ", ".join(f"{nm(t)} {n}" for t, n in g["wrong_top1_R7"]),
              f"* Spearman (references per type in 901, wrong top-1 count in R7): {g['spearman_refs901_vs_wrong_top1_R7']}"]
    if pres:
        L += ["", "## Semantic candidate rescue", ""]
        for v, p in pres.items():
            L.append(f"* {v}: pool recall {pct(p['recall5'])}; slot sources {p['slot_sources']}; GT found by {p['gt_found_by']}; per family {p['per_family']}")
    s = rep.get("semantic", {})
    L += ["", "## E1 against visual retrieval and the earlier E4 runs", ""] + [f"* {k}: {v}" for k, v in s.items()]
    if rep.get("complementarity"):
        L += ["", "## R2 and R1-top complementarity", ""] + [f"* {k}: {v}" for k, v in rep["complementarity"].items()]
    L += ["", "## R2 score gaps", ""] + [f"* {k}: {v}" for k, v in rep["score_gaps_R2"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
