#!/usr/bin/env python3
"""Evaluate the multimodal retrieval study, phase 1, on the dev split (evaluation side: reads ground truth).

  python scripts/eval_retrieval_mg.py --out reports/retrieval_mg_dev_v2.md

Text-only rankings T0 (= R13), T1, T2, T3, T3-best (diagnostic), T4 and the view channels; fusions with R12b (RRF k=60):
R14 (= R12b + T0), R12b + R13 top-view text, R12b + T1..T4. Per ranking: Recall@1/3/5/10/20, macro Recall@5/20, MRR,
median rank, the 94 unique image pairs, recall per GT family and per KB family, wrong top-1 in another KB family,
samples recovered / degraded against the reference (T0 for text, R14 for fusions) with exact McNemar p, paired
cluster-bootstrap intervals (duplicate groups; whole GT classes) of the R@1 / R@5 / R@20 / MRR differences, knowledge
coverage strata (GT type with or without morphology knowledge, the fixed T2 subset, fallback slots, top-1 share of the
types without morphology), text truncation (from the step-1 audit) and timing. The best multi-granular text method is
picked on the text-only results by the rule in configs/retrieval_mg.yaml; fused results do not enter that choice.
Per-group diagnostics: every group channel of T3 alone, per view, ranks only the types that have the group and is
scored on the samples whose GT type has it (chance R@k = k / number of such types).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402
from surgir_bench.evaluation.retrieval_diag_eval import KS, gained_lost, gt_rank, summarize  # noqa: E402
from surgir_bench.retrieval import multigranular as mg  # noqa: E402

TEXT_ROWS = [("T0", "T0 = R13: all texts, one mean embedding"), ("T1", "T1 identity only (name, aliases, family)"),
             ("T2", "T2 morphology only (name-free)"), ("T3", "T3 multi-granular (4 groups, z-mean)"),
             ("T3-best", "T3-best: best text per group (diagnostic)"), ("T4", "T4 view-aware groups"),
             ("T3-neutral", "T3-neutral: missing group = 0 (post-hoc diagnostic)"), ("T4-neutral", "T4-neutral: missing group = 0 (post-hoc diagnostic)")]
CHANNEL_ROWS = [("R13-top_text", "R13 top view only"), ("R13-side_text", "R13 side view only"), ("T3-top_text", "T3 top view, 4 groups"),
                ("T3-side_text", "T3 side view, 4 groups"), ("T4-top_text", "T4 top view: identity + global + handle"),
                ("T4-side_text", "T4 side view: working end")]
FUSION_ROWS = [("R12b", "R12b SigLIP2 image (rotation)"), ("R14", "R14 = R12b + T0"), ("F-R13-top_text", "R12b + R13 top-view text"),
               ("F-T1", "R12b + T1"), ("F-T2", "R12b + T2"), ("F-T3", "R12b + T3"), ("F-T4", "R12b + T4")]
BOOT_KS = (1, 5, 20)


def pct(x):
    return "N/A" if x is None else f"{100 * x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mg-dir", default="retrieval/mg_dev_v2")
    ap.add_argument("--stage3-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--config", default="configs/retrieval_mg.yaml")
    ap.add_argument("--audit", default="reports/type_text_audit.json", help="step-1 audit (token counts, truncation)")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/retrieval_mg_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type

    mgd, s3 = resolve_path(a.mg_dir), resolve_path(a.stage3_dir)
    settings = load_yaml(resolve_path(a.config))
    rows, cfgs = {}, {}
    for v in ("R12b", "R13", "R14"):
        rows[v] = {r["sample_id"]: r for r in read_jsonl(s3 / v / "rankings.jsonl")}
        cfgs[v] = read_json(s3 / v / "config.json")
    for v in [x for x, _ in TEXT_ROWS] + [x for x, _ in FUSION_ROWS if x.startswith("F-")]:
        rows[v] = {r["sample_id"]: r for r in read_jsonl(mgd / v / "rankings.jsonl")}
        cfgs[v] = read_json(mgd / v / "config.json")
    ids = sorted(rows["T0"])
    for src, pre in (("R13", "R13"), ("T3", "T3"), ("T4", "T4")):
        for ch in ("top_text", "side_text"):
            rows[f"{pre}-{ch}"] = {s: {"ranking": rows[src][s]["channels"][ch]} for s in ids}
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    fam = {s: gt[s]["L1"] for s in ids}
    descs = {d["type_id"]: d for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    kbfam = {t: d.get("family") for t, d in descs.items()}
    nm = lambda t: (descs.get(t) or {}).get("canonical_name", t)  # noqa: E731
    usage = read_json(mgd / "group_usage.json")
    cov = usage["coverage"]
    no_morph = set(cov["types_without_morphology"])
    n_types = cov["types"]
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    morph_subset = [s for s in ids if gtt[s] not in no_morph]                     # fixed by KB coverage, not by results

    ranks = {v: {s: gt_rank(rr[s]["ranking"], gtt[s]) for s in ids} for v, rr in rows.items()}
    res = {}
    for v, rr in rows.items():
        top1 = {s: rr[s]["ranking"][0] for s in ids}
        r = summarize(ranks[v], gtt, fam, top1)
        r["unique_pairs"] = {**{f"R@{k}": round(float(np.mean([bool(ranks[v][s] and ranks[v][s] <= k) for s in uniq])), 4) for k in KS},
                             "MRR": round(float(np.mean([1.0 / ranks[v][s] if ranks[v][s] else 0.0 for s in uniq])), 4)}
        wrong = [s for s in ids if top1[s] != gtt[s]]
        r["cross_family_wrong_top1"] = sum(1 for s in wrong if kbfam.get(top1[s]) != kbfam.get(gtt[s]))
        r["wrong_top1_types"] = Counter(top1[s] for s in wrong).most_common(6)
        r["top1_without_morphology"] = {"all": sum(1 for s in ids if top1[s] in no_morph), "wrong": sum(1 for s in wrong if top1[s] in no_morph),
                                        "wrong_total": len(wrong)}
        r["top5_share_without_morphology"] = round(float(np.mean([sum(t in no_morph for t in rr[s]["ranking"][:5]) / 5 for s in ids])), 4)
        fm = defaultdict(lambda: [0, 0, 0, 0])
        kf = defaultdict(lambda: [0, 0, 0, 0])
        for s in ids:
            for d, key in ((fm, fam[s]), (kf, kbfam.get(gtt[s]))):
                d[key][0] += 1
                for i, k in enumerate((1, 5, 20), 1):
                    d[key][i] += bool(ranks[v][s] and ranks[v][s] <= k)
        r["per_family_1_5_20"] = {f: x for f, x in sorted(fm.items(), key=lambda kv: -kv[1][0])}
        r["per_kb_family_1_5_20"] = {f: x for f, x in sorted(kf.items(), key=lambda kv: -kv[1][0])}
        strata = {"GT with morphology": morph_subset, "GT without morphology": [s for s in ids if gtt[s] in no_morph]}
        r["by_coverage"] = {k: {"n": len(ss), **{f"R@{kk}": round(float(np.mean([bool(ranks[v][s] and ranks[v][s] <= kk) for s in ss])), 4) if ss else None
                                                  for kk in (1, 5, 20)},
                                "MRR": round(float(np.mean([1.0 / ranks[v][s] if ranks[v][s] else 0.0 for s in ss])), 4) if ss else None}
                            for k, ss in strata.items()}
        c = cfgs.get(v, {})
        r["timing"] = c.get("timing", {})
        res[v] = r

    def hits(v, k, keep):
        return [bool(ranks[v][s] and ranks[v][s] <= k) for s in keep]

    def rr_(v, keep):
        return [1.0 / ranks[v][s] if ranks[v][s] else 0.0 for s in keep]

    def compare(ref, v):
        out = {}
        for k in BOOT_KS:
            g, lo = gained_lost(ranks[ref], ranks[v], k)
            out[f"R@{k}"] = {"gained": len(g), "lost": len(lo), "mcnemar_p": round(mcnemar_exact(len(lo), len(g)), 4),
                             **{u: paired_bootstrap(hits(ref, k, ids), hits(v, k, ids), [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples)
                                for u in ("duplicate_group", "class")},
                             "recovered": [{"sample": s, "gt": nm(gtt[s]), "rank": [ranks[ref][s], ranks[v][s]]} for s in g],
                             "degraded": [{"sample": s, "gt": nm(gtt[s]), "rank": [ranks[ref][s], ranks[v][s]]} for s in lo]}
        out["MRR"] = {u: paired_bootstrap(rr_(ref, ids), rr_(v, ids), [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples)
                      for u in ("duplicate_group", "class")}
        return out

    comps = {}
    for v, _ in TEXT_ROWS + CHANNEL_ROWS:
        if v != "T0":
            comps[f"{v} vs T0"] = compare("T0", v)
    for v, _ in FUSION_ROWS:
        if v != "R14":
            comps[f"{v} vs R14"] = compare("R14", v)
    comps["F-R13-top_text vs R12b"] = compare("R12b", "F-R13-top_text")

    # pre-specified choice of the best multi-granular text method (text-only results)
    sel = settings["selection"]
    cand = sorted(sel["candidates"], key=lambda v: (-res[v]["mrr"], -res[v]["recall"]["5"], v))
    best = cand[0]
    lo = comps[f"{best} vs T0"]["MRR"]["duplicate_group"]["ci_low"]
    selection = {"rule": sel, "order": [(v, res[v]["mrr"], res[v]["recall"]["5"]) for v in cand], "best": best,
                 "clear_gain_vs_T0": bool(lo > 0), "mrr_diff_vs_T0": comps[f"{best} vs T0"]["MRR"]["duplicate_group"], "fusion": f"F-{best}"}

    # knowledge coverage of the dev GT types and fallback slots
    dev_types = sorted(set(gtt.values()))
    groups_of = {t: [g for g in mg.GROUPS if t not in cov["types_missing_group"][g]] for t in dev_types}
    n_by_type = Counter(gtt.values())
    coverage = {"gallery_types": n_types, "gallery_without_morphology": len(no_morph), "gallery_share_without_morphology": round(len(no_morph) / n_types, 4),
                "types_per_group": cov["types_per_group"], "dev_gt_types": len(dev_types),
                "dev_gt_types_without_morphology": sorted(nm(t) for t in dev_types if t in no_morph),
                "dev_samples_gt_without_morphology": sum(1 for s in ids if gtt[s] in no_morph),
                "dev_gt_group_profiles": dict(Counter("+".join(g for g in mg.MORPH_GROUPS if g in groups_of[t]) or "none" for t in dev_types)),
                "dev_samples_per_group": {g: sum(n_by_type[t] for t in dev_types if g in groups_of[t]) for g in mg.GROUPS},
                "fallback_slots_dev_samples": {v: {view: Counter(int(cfgs[v]["fallback_slots_per_type"][view][gtt[s]]) for s in ids)
                                                   for view in ("topCam", "sideView")} for v in ("T3", "T4")},
                "per_dev_type": {nm(t): {"samples": n_by_type[t], "groups": groups_of[t]} for t in dev_types}}
    # every group channel alone (types with the group only; samples whose GT type has the group)
    group_diag = {}
    for g in mg.GROUPS:
        keep = [s for s in ids if g in groups_of_all(cov, gtt[s])]
        n_g = cov["types_per_group"][g]
        for ch in ("top_text", "side_text"):
            rk = {s: gt_rank(rows["T3"][s]["groups"][g][ch], gtt[s]) for s in keep}
            group_diag[f"{g} / {ch}"] = {"n_samples": len(keep), "n_types": n_g, "chance_R@5": round(min(5, n_g) / n_g, 4),
                                         **{f"R@{k}": round(float(np.mean([bool(rk[s] and rk[s] <= k) for s in keep])), 4) for k in (1, 5, 20)},
                                         "MRR": round(float(np.mean([1.0 / rk[s] if rk[s] else 0.0 for s in keep])), 4)}
    # T2 on the fixed morphology subset
    t2_subset = {}
    for v in ("T0", "T1", "T2", "T3", "T4", "T3-neutral", "T4-neutral"):
        rk = {s: ranks[v][s] for s in morph_subset}
        t2_subset[v] = {"n": len(morph_subset), **{f"R@{k}": round(float(np.mean([bool(rk[s] and rk[s] <= k) for s in morph_subset])), 4) for k in KS},
                        "MRR": round(float(np.mean([1.0 / rk[s] if rk[s] else 0.0 for s in morph_subset])), 4)}
    t2_unscored = {"gt_unscored_samples": sum(1 for s in ids if ranks["T2"][s] > rows["T2"][s]["n_scored"]),
                   "n_scored_types": rows["T2"][ids[0]]["n_scored"]}

    audit = read_json(resolve_path(a.audit)) if resolve_path(a.audit).exists() else None
    trunc = {"audit": {k: audit["summary"][k] for k in ("tokens", "mg_tokens")} if audit else "run scripts/type_text_audit.py",
             "truncated_texts": audit["summary"]["truncated_texts"] if audit else None,
             "encoder_count": {"R13": cfgs["T0"]["text_knowledge"].get("r13_texts_truncated"),
                               "multi-granular": cfgs["T3"]["text_knowledge"].get("texts_truncated_new")}}
    agg = read_json(mgd / "aggregation_stats.json")["per_type"]
    agg_sum = {k: {"median": round(float(np.median([d[k] for d in agg.values() if k in d])), 4), "min": round(min(d[k] for d in agg.values() if k in d), 4)}
               for k in ("norm_of_mean_before_renormalising", "cos_T0_T1", "cos_T0_T2", "cos_T1_T2")}
    timing = {"ranking_ms_per_sample": {v: res[v]["timing"].get("ranking_ms_per_sample") for v in res if res[v]["timing"]},
              "text_encoding": cfgs["T3"]["text_knowledge"].get("mg_text_cache"), "r13_text_encoding": cfgs["T0"]["text_knowledge"].get("r13_text_cache"),
              "query_encoding": cfgs["T3"]["text_knowledge"].get("query_cache")}
    rep = {"n_samples": len(ids), "n_unique_pairs": len(uniq), "results": res, "comparisons": comps, "selection": selection,
           "coverage": coverage, "t2_subset": t2_subset, "group_channels": group_diag, "t2_unscored": t2_unscored, "truncation": trunc,
           "aggregation": agg_sum, "timing": timing, "reproduction": {"T0_vs_R13": cfgs["T0"].get("reproduction"),
                                                                     "F-T0_vs_R14": read_json(mgd / "F-T0" / "config.json").get("reproduces_R14")},
           "code_commits": {v: (c.get("git") or {}).get("commit_sha") for v, c in cfgs.items()},
           "evaluator_git": {k: x for k, x in git_info().items() if k != "dirty_files"}, "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}}
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def groups_of_all(cov: dict, t: str) -> list[str]:
    return [g for g in mg.GROUPS if t not in cov["types_missing_group"][g]]


def markdown(rep: dict) -> str:
    res, comps = rep["results"], rep["comparisons"]
    ci = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"  # noqa: E731
    cim = lambda d: f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"  # noqa: E731
    L = [f"# Multimodal retrieval study, phase 1 ({rep['n_samples']} dev_v2 samples, {rep['n_unique_pairs']} unique image pairs)", "",
         "* Rankings written without ground truth and without VLM calls; 94-type space; exploratory dev results.",
         f"* Reproduction: {rep['reproduction']}",
         f"* Evaluator commit {(rep['evaluator_git'].get('commit_sha') or '?')[:7]}" + (" (dirty)" if rep["evaluator_git"].get("dirty") else ""), ""]

    def table(rows_, ref):
        T = ["| method | R@1 | R@3 | R@5 | R@10 | R@20 | macro R@5 | MRR | median | unique R@1 / R@5 / R@20 / MRR | wrong top-1 other family | "
             f"vs {ref} R@1 (+/-, p) | vs {ref} R@5 | vs {ref} R@20 | ms / sample |", "|---|" + "---|" * 14]
        for v, label in rows_:
            r = res[v]
            u = r["unique_pairs"]
            c = comps.get(f"{v} vs {ref}")
            d = [f"+{c[k]['gained']} / -{c[k]['lost']} (p={c[k]['mcnemar_p']:.3g})" if c else "-" for k in ("R@1", "R@5", "R@20")]
            T.append(f"| {label} | " + " | ".join(pct(r["recall"][str(k)]) for k in KS) + f" | {pct(r['macro_recall']['5'])} | {r['mrr']:.3f} | "
                     f"{r['median_rank']} | {pct(u['R@1'])} / {pct(u['R@5'])} / {pct(u['R@20'])} / {u['MRR']:.3f} | {r['cross_family_wrong_top1']} | "
                     + " | ".join(d) + f" | {r['timing'].get('ranking_ms_per_sample', '-')} |")
        return T

    L += ["## Text-only retrieval", ""] + table(TEXT_ROWS + CHANNEL_ROWS, "T0")
    L += ["", "## Fusion with R12b (RRF k=60)", ""] + table(FUSION_ROWS, "R14")
    s = rep["selection"]
    L += ["", "## Pre-specified choice of the best multi-granular text method", "",
          f"* order (MRR, R@5): {s['order']}; best: {s['best']}; MRR vs T0 (dup groups) {cim(s['mrr_diff_vs_T0'])}; "
          f"clear gain: {'yes' if s['clear_gain_vs_T0'] else 'no'}; fusion: {s['fusion']}"]
    L += ["", "## Paired cluster bootstrap (95% intervals, percentage points; MRR in absolute units)", "",
          "| comparison | ΔR@1 dup | ΔR@1 class | ΔR@5 dup | ΔR@5 class | ΔR@20 dup | ΔR@20 class | ΔMRR dup | ΔMRR class |", "|---|" + "---|" * 8]
    for k, c in comps.items():
        L.append(f"| {k} | " + " | ".join(ci(c[f"R@{kk}"][u]) for kk in BOOT_KS for u in ("duplicate_group", "class")) + " | "
                 + " | ".join(cim(c["MRR"][u]) for u in ("duplicate_group", "class")) + " |")
    allv = [v for v, _ in TEXT_ROWS + FUSION_ROWS]
    fams = list(res["T0"]["per_family_1_5_20"])
    L += ["", "## Per GT family (R@1 / R@5 / R@20, samples)", "", "| family | n | " + " | ".join(allv) + " |", "|---|---|" + "---|" * len(allv)]
    for f in fams:
        L.append(f"| {f} | {res['T0']['per_family_1_5_20'][f][0]} | " + " | ".join("/".join(str(x) for x in res[v]['per_family_1_5_20'][f][1:]) for v in allv) + " |")
    kfs = list(res["T0"]["per_kb_family_1_5_20"])
    L += ["", "## Per KB family of the GT type (R@1 / R@5 / R@20, samples)", "", "| KB family | n | " + " | ".join(allv) + " |", "|---|---|" + "---|" * len(allv)]
    for f in kfs:
        L.append(f"| {f} | {res['T0']['per_kb_family_1_5_20'][f][0]} | " + " | ".join("/".join(str(x) for x in res[v]['per_kb_family_1_5_20'][f][1:]) for v in allv) + " |")
    L += ["", "## Knowledge coverage and missing-knowledge bias", "", f"* {rep['coverage']}", "",
          "| method | GT with morphology: n, R@1 / R@5 / R@20, MRR | GT without morphology | top-1 on a type without morphology (all / wrong of wrong) | top-5 share without morphology |",
          "|---|---|---|---|---|"]
    for v in allv:
        b = res[v]["by_coverage"]
        f = lambda x: f"{x['n']}: {pct(x['R@1'])} / {pct(x['R@5'])} / {pct(x['R@20'])}, {x['MRR']:.3f}"  # noqa: E731
        t = res[v]["top1_without_morphology"]
        L.append(f"| {v} | {f(b['GT with morphology'])} | {f(b['GT without morphology'])} | {t['all']} / {t['wrong']} of {t['wrong_total']} | "
                 f"{pct(res[v]['top5_share_without_morphology'])} |")
    L += ["", f"* fixed morphology subset (GT type has morphology knowledge): {rep['t2_subset']}", f"* T2 unscored: {rep['t2_unscored']}"]
    L += ["", "## Each group channel alone (T3 group embeddings; types with the group; samples whose GT type has it)", "",
          "| group / view | samples | types | chance R@5 | R@1 | R@5 | R@20 | MRR |", "|---|---|---|---|---|---|---|---|"]
    for k, x in rep["group_channels"].items():
        L.append(f"| {k} | {x['n_samples']} | {x['n_types']} | {pct(x['chance_R@5'])} | {pct(x['R@1'])} | {pct(x['R@5'])} | {pct(x['R@20'])} | {x['MRR']:.3f} |")
    L += ["", "## Wrong top-1 types", ""] + [f"* {v}: " + ", ".join(f"{t} {n}" for t, n in res[v]["wrong_top1_types"]) for v in allv]
    L += ["", "## Recovered / degraded samples", ""]
    for k, c in comps.items():
        for kk in BOOT_KS:
            x = c[f"R@{kk}"]
            if x["recovered"] or x["degraded"]:
                L.append(f"* {k} @ {kk}: recovered {[(r['sample'], r['gt'], r['rank']) for r in x['recovered']]}; "
                         f"degraded {[(r['sample'], r['gt'], r['rank']) for r in x['degraded']]}")
    L += ["", "## Truncation, aggregation, timing", "", f"* truncation: {rep['truncation']}", f"* aggregation: {rep['aggregation']}", f"* timing: {rep['timing']}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
