#!/usr/bin/env python3
"""Phase 8 evaluation side (reads GT): metrics, comparisons, oracle, image diagnostics, RQ decisions, reports.

  python scripts/phase8_eval.py [--dataset-root PATH_TO_FGVC12]   # images in the local cases page only if given

Committed reports (aggregate tables, no per-sample GT): ../reports/phase8_*.md, ../reports/phase8_results.csv.
Local only: reports/phase8_eval.json (per-sample gained / lost ids), reports/phase8_cases.html.
"""
from __future__ import annotations

import argparse
import csv
import html
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402

ROOT_REPORTS = Path(__file__).resolve().parents[2] / "reports"
K_ARMS = ["K02", "K03", "K04", "K05", "K06"]
TEXT_ARMS = ["K00", "K01", *K_ARMS, *[f"CA-{k}" for k in K_ARMS], "K04m", "K05m", "T01", "T02", "T03", "T04", "T05", "T06", "T07", "M1", "M2",
             "A01", "A02", "A03", "A04", "A05", "A06", "A07", "NP"]
IMG_ARMS = ["I-max", "I-top3", "I-mean", "I-photo", "I-illus"]


def fmt(x, pct=True):
    if x is None:
        return "-"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def ci(c, key):
    lo, hi = c[key]
    return f"[{lo:+.3f}, {hi:+.3f}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="retrieval/phase8_dev_v2")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--n-resamples", type=int, default=10000)
    a = ap.parse_args()
    d = resolve_path(a.dir)
    man = read_json(d / "manifest.json")
    if not all(man["checks"].values()) or not man["kb_v1_hash"]["unchanged"]:
        raise SystemExit("the ranking run failed its reproduction checks")
    kl = read_json(d / "knowledge_log.json")
    tax = bp1tax.load(resolve_path(a.benchmark_root) / "phase1_taxonomy_v1.json")
    sl = read_json(resolve_path(man["sample_list"]["path"]))
    ids = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    gtl = {s: U.gt_labels(gt[s], tax) for s in ids}
    unit = bp1tax.unit_of
    seen = set(tax["dev_seen_types"])
    names = ["R12b", "R13", "R14", *TEXT_ARMS, *[f"F-{x}" for x in TEXT_ARMS], *IMG_ARMS]
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings" / f"{n}.jsonl")} for n in names}
    PS = {sp: {n: EV.per_sample(rk[n], ids, gtl, tax, None if sp == "94" else seen) for n in names} for sp in ("94", "24")}
    SUM = {sp: {n: EV.summarize(PS[sp][n], ids, gtl, gt, unit) for n in names} for sp in ("94", "24")}
    affected = kl["affected_types"]
    sub_ids = {arm: [s for s in ids if gtl[s]["kb_type"] in set(ts)] for arm, ts in affected.items()}

    def cmp(ref, new, sp="94", subset=None):
        idx = ids if subset is None else subset
        return EV.compare(PS[sp][ref], PS[sp][new], idx, gt, a.n_resamples)

    res = {"created_at": utc_now(), "n": len(ids), "summaries": SUM, "comparisons": {}, "oracle": {}, "decisions": {}}
    C = res["comparisons"]

    def add(key, ref, new, arm_for_subset=None, sp="94"):
        main = cmp(ref, new, sp)
        sub = cmp(ref, new, sp, sub_ids[arm_for_subset]) if arm_for_subset and sub_ids.get(arm_for_subset) else None
        df1 = SUM[sp][new]["L2_macro_f1"] - SUM[sp][ref]["L2_macro_f1"]
        C[key] = {"ref": ref, "new": new, "space": sp, "main": main, "affected": sub, "dF1": round(df1, 6), "decision": EV.decide(main, df1, sub)}
        return C[key]

    # 8A: expanded knowledge vs KB v1 (text-only and fused), controls, LLM vs rules
    for k in K_ARMS:
        add(f"{k}-vs-K01", "K01", k, k)
        add(f"F-{k}-vs-R14", "R14", f"F-{k}", k)
        add(f"{k}-vs-CA-{k}", f"CA-{k}", k, k)
        add(f"F-{k}-vs-F-CA-{k}", f"F-CA-{k}", f"F-{k}", k)
        add(f"{k}-vs-K01-24", "K01", k, k, "24")
    add("K05m-vs-K04m", "K04m", "K05m", "K05m")
    add("F-K05m-vs-F-K04m", "F-K04m", "F-K05m", "K05m")
    add("K05-vs-K04", "K04", "K05")
    add("F-K05-vs-F-K04", "F-K04", "F-K05")
    add("K06-vs-K04", "K04", "K06")
    # names / zero-shot anchors
    add("K01-vs-K00", "K00", "K01")
    add("F-K00-vs-K00", "K00", "F-K00")
    add("R14-vs-K00", "K00", "R14")
    add("R14-vs-F-K00", "F-K00", "R14")
    # 8B
    for key, ref, new in (("T02-vs-T01", "T01", "T02"), ("T03-vs-T02", "T02", "T03"), ("T04-vs-T02", "T02", "T04"), ("T03-vs-T04", "T04", "T03"),
                          ("T05-vs-T03", "T03", "T05"), ("T06-vs-T03", "T03", "T06"), ("T07-vs-T03", "T03", "T07"), ("T06-vs-T02", "T02", "T06"),
                          ("M1-vs-T02", "T02", "M1"), ("M2-vs-T02", "T02", "M2"), ("T03-vs-M1", "M1", "T03"), ("T03-vs-K01", "K01", "T03")):
        add(key, ref, new)
        add(f"F-{key}", f"F-{ref}", f"F-{new}")
    # 8C: vs frozen R13 (protocol) and vs A02 (same texts, aggregation only)
    for x in ("A01", "A02", "A03", "A04", "A05", "A06", "A07", "NP"):
        add(f"{x}-vs-A00", "R13", x)
        add(f"F-{x}-vs-R14", "R14", f"F-{x}")
        if x != "A02":
            add(f"{x}-vs-A02", "A02", x)
            add(f"F-{x}-vs-F-A02", "F-A02", f"F-{x}")
    # image diagnostics vs R12b (all samples; photo / illustration also on commonly covered GT types)
    cov = kl["image_coverage"]
    both = set(cov["I-photo"]) & set(cov["I-illus"])
    common_ids = [s for s in ids if gtl[s]["kb_type"] in both]
    for x in ("I-top3", "I-mean", "I-photo", "I-illus"):
        add(f"{x}-vs-R12b", "R12b", x)
        C[f"{x}-vs-R12b-common"] = {"ref": "R12b", "new": x, "space": "94", "main": cmp("R12b", x, "94", common_ids), "affected": None, "dF1": None,
                                     "decision": None, "n_common": len(common_ids)}
    C["I-photo-vs-I-illus-common"] = {"ref": "I-illus", "new": "I-photo", "space": "94", "main": cmp("I-illus", "I-photo", "94", common_ids),
                                       "affected": None, "dF1": None, "decision": None, "n_common": len(common_ids)}
    # oracle
    P = PS["94"]
    for combo in (["K00", "R12b"], ["K00", "R13"], ["K00", "R14"], ["R12b", "R13"], ["K00", "R12b", "R13", "R14"]):
        res["oracle"]["+".join(combo)] = EV.oracle(P, combo, ids, gtl)
    # RQ decisions (protocol section 9)
    order = ["SUPPORTED", "PARTIALLY_SUPPORTED", "INCONCLUSIVE", "NOT_SUPPORTED", "NOT_EVALUATED"]
    best = lambda keys: min((C[k]["decision"] for k in keys), key=order.index)  # noqa: E731
    D = res["decisions"]
    D["RQ1"] = {"decision": best([f"{k}-vs-K01" for k in K_ARMS] + [f"F-{k}-vs-R14" for k in K_ARMS]),
                "per_arm": {k: {"text": C[f"{k}-vs-K01"]["decision"], "fused": C[f"F-{k}-vs-R14"]["decision"],
                                "vs_count_control": C[f"{k}-vs-CA-{k}"]["decision"]} for k in K_ARMS}}
    D["RQ2"] = {"decision": best(["K05m-vs-K04m", "F-K05m-vs-F-K04m"]), "matched_text": C["K05m-vs-K04m"]["decision"],
                "matched_fused": C["F-K05m-vs-F-K04m"]["decision"], "unmatched_text_K05_vs_K04": C["K05-vs-K04"]["decision"]}
    D["RQ3"] = {"decision": best(["T03-vs-T04"]), "T03_vs_T04": C["T03-vs-T04"]["decision"], "T05_vs_T03": C["T05-vs-T03"]["decision"],
                "T04_vs_T02": C["T04-vs-T02"]["decision"]}
    D["RQ4"] = {"decision": best(["T06-vs-T03", "T07-vs-T03"]), "T06_vs_T03": C["T06-vs-T03"]["decision"], "T07_vs_T03": C["T07-vs-T03"]["decision"]}
    D["RQ5"] = {"decision": best([f"{x}-vs-A00" for x in ("A03", "A04", "A05", "NP")]),
                "vs_A00": {x: C[f"{x}-vs-A00"]["decision"] for x in ("A02", "A03", "A04", "A05", "NP")},
                "vs_A02_same_texts": {x: C[f"{x}-vs-A02"]["decision"] for x in ("A03", "A04", "A05", "NP")}}
    o = res["oracle"]["K00+R12b"]
    D["RQ6"] = {"decision": C["F-K00-vs-K00"]["decision"], "oracle_K00_R12b": {k: o[k] for k in ("oracle_L2_acc", "baseline_L2_acc", "recoverable_error_rate")},
                "F-K00_vs_K00": C["F-K00-vs-K00"]["decision"]}
    rep = [x for x in ("A01", "A02", "A03", "A04", "A05", "A06", "A07", "NP")]
    allthree = {x: all(v > 0 for v in (C[f"{x}-vs-A00"]["main"]["dL2"], C[f"{x}-vs-A00"]["dF1"], C[f"{x}-vs-A00"]["main"]["dMRR"])) for x in rep}
    allthree_f = {x: all(v > 0 for v in (C[f"F-{x}-vs-R14"]["main"]["dL2"], C[f"F-{x}-vs-R14"]["dF1"], C[f"F-{x}-vs-R14"]["main"]["dMRR"])) for x in rep}
    D["RQ7"] = {"decision": "PARTIALLY_SUPPORTED" if any(allthree.values()) or any(allthree_f.values()) else "NOT_SUPPORTED",
                "text_all_three_up": allthree, "fused_all_three_up": allthree_f}
    net = {k: {"gained": C[f"F-{k}-vs-R14"]["main"]["unique_gained"], "lost": C[f"F-{k}-vs-R14"]["main"]["unique_lost"]} for k in K_ARMS + rep}
    D["RQ8"] = {"decision": "SUPPORTED" if any(v["lost"] < v["gained"] for v in net.values()) else "NOT_SUPPORTED",
                "fused_vs_R14_unique_pairs": net, "note": "SUPPORTED here only means some arm has fewer unique pairs lost than gained"}

    # ---------------------------------------------------------------- outputs
    out_local = resolve_path("reports")
    out_local.mkdir(parents=True, exist_ok=True)
    write_json(out_local / "phase8_eval.json", res)
    with (ROOT_REPORTS / "phase8_results.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        cols = ["L2_acc", "L2_macro_f1", "MRR", "R@1", "R@3", "R@5", "R@10", "R@20", "L1_acc", "L1_macro_f1", "macro_recall", "unique_pair_L2_acc"]
        w.writerow(["space", "method"] + cols)
        for sp in ("94", "24"):
            for n in names:
                w.writerow([sp, n] + [SUM[sp][n][c] for c in cols])
    write_reports(res, SUM, C, D, man, kl, ids, common_ids)
    cases_html(out_local / "phase8_cases.html", PS["94"], rk, ids, gt, gtl, tax, C, a.dataset_root)
    print({k: v["decision"] for k, v in D.items()})
    return 0


def row(n, S, sp="94"):
    s = S[sp][n]
    return f"| {n} | {fmt(s['L1_acc'])} | {fmt(s['L2_acc'])} | {fmt(s['L2_macro_f1'])} | {fmt(s['MRR'], False)} | {fmt(s['R@5'])} | {fmt(s['R@20'])} |"


def pair_row(n, S, sp="94"):
    s, f = S[sp][n], S[sp][f"F-{n}"]
    return (f"| {n} | {fmt(s['L1_acc'])} | {fmt(s['L2_acc'])} | {fmt(s['L2_macro_f1'])} | {fmt(s['MRR'], False)} | {fmt(f['L2_acc'])} | "
            f"{fmt(f['L2_macro_f1'])} | {fmt(f['R@5'])} | {fmt(f['MRR'], False)} |")


def cmp_row(key, C):
    c = C[key]
    m = c["main"]
    sub = c["affected"]
    s = f"{sub['dMRR']:+.3f} (n={sub['n']})" if sub else "-"
    return (f"| {key} | {m['dL2']:+.3f} {ci(m, 'dL2_ci_dup')} | {c['dF1']:+.3f} | {m['dMRR']:+.3f} {ci(m, 'dMRR_ci_dup')} | {m['gained']}/{m['lost']} | {s} | "
            f"{c['decision']} |") if c.get("dF1") is not None else (f"| {key} | {m['dL2']:+.3f} {ci(m, 'dL2_ci_dup')} | - | {m['dMRR']:+.3f} {ci(m, 'dMRR_ci_dup')} | "
                                                                  f"{m['gained']}/{m['lost']} | n={m['n']} | - |")


HEAD_PAIR = ("| Arm | I2T L1 | I2T L2 | I2T F1 | I2T MRR | RRF L2 | RRF F1 | RRF R@5 | RRF MRR |", "|---|---|---|---|---|---|---|---|---|")
HEAD_CMP = ("| Comparison (new − ref) | ΔL2 [95% CI dup] | ΔF1 | ΔMRR [95% CI dup] | gained/lost | ΔMRR affected | Decision |", "|---|---|---|---|---|---|---|")


def write_reports(res, S, C, D, man, kl, ids, common_ids):
    R = ROOT_REPORTS
    gen = f"Generated {res['created_at']} by `SurgIR_Bench/scripts/phase8_eval.py` from `retrieval/phase8_dev_v2` (dev_v2, {len(ids)} records). L2 = evaluation-type accuracy (= R@1), F1 = L2 macro-F1; % values except MRR."
    # baseline reproduction
    L = ["# Phase 8.0: baseline reproduction", "", gen, "", "## Checks", ""] + [f"- {k}: **{v}**" for k, v in man["checks"].items()]
    L += [f"- KB v1 hash before / after: `{man['kb_v1_hash']['before']['sha256'][:8]}` / `{man['kb_v1_hash']['after']['sha256'][:8]}`",
          f"- Frozen caches: references `{man['frozen']['reference_features']['key']}`, R13 texts `{man['frozen']['type_text_features']['key']}`",
          "", "## Baselines (94 types)", "", "| Method | L1 | L2 | F1 | MRR | R@5 | R@20 |", "|---|---|---|---|---|---|---|"]
    L += [row(n, S) for n in ("K00", "R12b", "R13", "R14", "F-K00", "K05", "F-K05")]
    L += ["", "K00 = SigLIP2 zero-shot (B06 template), F-K00 = name-only RRF with R12b, K05 = historical K2 (identical texts), F-K05 = F-K2.",
          "", "## 24-type candidate space (bp1 dev_seen_types)", "", "| Method | L1 | L2 | F1 | MRR | R@5 | R@20 |", "|---|---|---|---|---|---|---|"]
    L += [row(n, S, "24") for n in ("K00", "R12b", "R13", "R14", "F-K00")]
    L += ["", "Historical retrieval reports scored at the KB-type level; these tables use the unified evaluation types (the two standard forceps types merged), so R@1 equals the L2 accuracy of the unified evaluator."]
    (R / "phase8_baseline_reproduction.md").write_text("\n".join(L) + "\n")
    # oracle
    L = ["# Phase 8.0: oracle analysis", "", gen, "", "| Combination | Baseline L2 | Oracle L2 | Recoverable errors | R@5 ceiling | R@10 ceiling | R@20 ceiling | both / only base / only alt / both wrong |",
         "|---|---|---|---|---|---|---|---|"]
    for k, o in res["oracle"].items():
        t = o.get("table")
        L.append(f"| {k} | {fmt(o['baseline_L2_acc'])} | {fmt(o['oracle_L2_acc'])} | {fmt(o['recoverable_error_rate'])} | {fmt(o['R@5_ceiling'])} | {fmt(o['R@10_ceiling'])} | "
                 f"{fmt(o['R@20_ceiling'])} | {'/'.join(str(t[x]) for x in ('both_correct', 'only_baseline', 'only_alternative', 'both_wrong')) if t else '-'} |")
    L += ["", "Baseline = the first method of the combination. Recoverable errors = baseline errors that another method of the combination gets right.", "",
          "## Per GT family (L2 accuracy, K00 + R12b + R13 + R14)", "", "| Family | n | K00 | R12b | R13 | R14 | Oracle |", "|---|---|---|---|---|---|---|"]
    for f, v in res["oracle"]["K00+R12b+R13+R14"]["per_family"].items():
        L.append(f"| {f} | {v['n']} | {fmt(v['K00'])} | {fmt(v['R12b'])} | {fmt(v['R13'])} | {fmt(v['R14'])} | {fmt(v['oracle'])} |")
    (R / "phase8_oracle_analysis.md").write_text("\n".join(L) + "\n")
    # knowledge coverage
    st, kc = man["arm_stats"], man["knowledge_counts"]
    L = ["# Phase 8: knowledge coverage of the arms", "", gen, "", "| Arm | Source | Selected | Dropped (already in K1) | Types with additions | Added texts | Texts total | Mean texts / type | Max tokens |",
         "|---|---|---|---|---|---|---|---|---|"]
    src = {"K02": "KB v2 release (education, directly supported)", "K03": "KB v3 pre_llm", "K04": "KB v3 rules_baseline", "K05": "KB v3 qwen4max (= K2)",
           "K06": "text KB 1.0 (qwen4-max round 1)"}
    for k in K_ARMS:
        c = kc[k]
        L.append(f"| {k} | {src[k]} | {c.get('selected', c.get('type_level', 0) + c.get('variant_level', 0))} | {c.get('dropped_known')} | {c.get('types_with_additions')} | "
                 f"{c.get('texts_added')} | {st[k]['texts']} | {st[k]['texts_per_type_mean']} | {st[k]['max_tokens']} |")
    L += ["", f"- K06 support of its additions: {kc['K06'].get('support')}; type-level {kc['K06'].get('type_level')}, variant-level candidate sets {kc['K06'].get('variant_level')}; "
          f"dropped: non-visual {kc['K06'].get('dropped_non_visual')}, single-product / conflicting {kc['K06'].get('dropped_single_or_conflicting')}.",
          f"- K02 KB v2 values: {kc['K02'].get('kb_v2_values')}.",
          f"- Control B (matched): {len(kl['matched_types_K04m_K05m'])} types and {sum(len(v) for v in kl['matched_types_K04m_K05m'].values())} attribute fields covered by both K04 and K05; one text per field in each.",
          f"- 8B / 8C pool (KB v3 qwen4max; tiers kb_v1 / source_supported / llm_verified): {man['pool_log']}.",
          f"- Discriminative attributes: {man['discriminative_log']}; compact description: {man['representation_log']}.",
          "", "## Text statistics of every arm", "", "| Arm | Aggregation | Texts | Distinct | Mean / type | Max / type | Max tokens |", "|---|---|---|---|---|---|---|"]
    for k, v in st.items():
        L.append(f"| {k} | {v['agg']} | {v['texts']} | {v['distinct_texts']} | {v['texts_per_type_mean']} | {v['texts_per_type_max']} | {v['max_tokens']} |")
    (R / "phase8_knowledge_coverage.md").write_text("\n".join(L) + "\n")
    # 8A
    L = ["# Phase 8A: controlled knowledge-version comparison", "", gen, "", "## 94 types", "", *HEAD_PAIR]
    L += [pair_row(n, S) for n in ("K00", "K01", *K_ARMS, *[f"CA-{k}" for k in K_ARMS], "K04m", "K05m")]
    L += ["", "K01 = frozen R13 (its RRF = frozen R14). CA-X = control A (K01 + the same number of repeated K1 texts per affected type). K04m / K05m = control B (matched types and attribute fields).",
          "", "## 24 types", "", *HEAD_PAIR] + [pair_row(n, S, "24") for n in ("K00", "K01", *K_ARMS)]
    L += ["", "## Comparisons", "", *HEAD_CMP] + [cmp_row(k, C) for k in C if any(k.startswith(p) for p in (*K_ARMS, *[f"F-{x}" for x in K_ARMS], "K01-vs", "F-K00", "R14-vs"))]
    (R / "phase8a_knowledge_version_results.md").write_text("\n".join(L) + "\n")
    # 8B
    L = ["# Phase 8B: visual knowledge selection", "", gen, "", "Pool: KB v3 qwen4max claims, tiers kb_v1 / source_supported / llm_verified, scopes type_typical / type_invariant / variant_specific; names and aliases from the KB v1 name dictionary.", "", *HEAD_PAIR]
    L += [pair_row(n, S) for n in ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "M1", "M2")]
    L += ["", "## Comparisons", "", *HEAD_CMP] + [cmp_row(k, C) for k in C if k.startswith(("T0", "M1", "M2", "F-T0", "F-M1", "F-M2"))]
    (R / "phase8b_visual_knowledge_results.md").write_text("\n".join(L) + "\n")
    # 8C
    L = ["# Phase 8C: knowledge representation and aggregation", "", gen, "", *HEAD_PAIR, row_r13(S)]
    L += [pair_row(n, S) for n in ("A01", "A02", "A03", "A04", "A05", "A06", "A07", "NP")]
    L += ["", "A00 = frozen R13 (KB v1 texts); A01-A07 / NP use the 8B pool (names, aliases, morphology). The *-vs-A02 rows isolate the aggregation (same texts).",
          "", "## Comparisons", "", *HEAD_CMP] + [cmp_row(k, C) for k in C if k.startswith(("A0", "NP", "F-A0", "F-NP"))]
    (R / "phase8c_representation_results.md").write_text("\n".join(L) + "\n")
    # image diagnostics
    cov = man["image_coverage"]
    L = ["# Phase 8C: image aggregation diagnostics (R12b references unchanged)", "", gen, "", "| Rule | Types covered | L1 | L2 | F1 | MRR | R@5 | R@20 |", "|---|---|---|---|---|---|---|---|"]
    for n in IMG_ARMS:
        s = S["94"][n]
        L.append(f"| {n} | {cov[n]} | {fmt(s['L1_acc'])} | {fmt(s['L2_acc'])} | {fmt(s['L2_macro_f1'])} | {fmt(s['MRR'], False)} | {fmt(s['R@5'])} | {fmt(s['R@20'])} |")
    L += ["", f"Photo-only and illustration-only rank only the types that have a reference of that form; a type without one is not counted as a visual failure. Common-coverage subset: {len(common_ids)} records whose GT type has both forms.",
          "", "| Comparison | n | ΔL2 [95% CI dup] | ΔMRR [95% CI dup] | gained/lost |", "|---|---|---|---|---|"]
    for k in ("I-top3-vs-R12b", "I-mean-vs-R12b", "I-photo-vs-R12b", "I-illus-vs-R12b", "I-photo-vs-R12b-common", "I-illus-vs-R12b-common", "I-photo-vs-I-illus-common"):
        m = C[k]["main"]
        L.append(f"| {k} | {m['n']} | {m['dL2']:+.3f} {ci(m, 'dL2_ci_dup')} | {m['dMRR']:+.3f} {ci(m, 'dMRR_ci_dup')} | {m['gained']}/{m['lost']} |")
    (R / "phase8_image_aggregation_diagnostics.md").write_text("\n".join(L) + "\n")


def row_r13(S):
    s, f = S["94"]["R13"], S["94"]["R14"]
    return (f"| A00 (R13) | {fmt(s['L1_acc'])} | {fmt(s['L2_acc'])} | {fmt(s['L2_macro_f1'])} | {fmt(s['MRR'], False)} | {fmt(f['L2_acc'])} | "
            f"{fmt(f['L2_macro_f1'])} | {fmt(f['R@5'])} | {fmt(f['MRR'], False)} |")


def cases_html(path, P, rk, ids, gt, gtl, tax, C, dataset_root):
    """Local page: per record the GT and the top-5 of the key methods, with the records gained / lost by the key comparisons."""
    keys = ["K05-vs-K01", "K06-vs-K01", "F-K05-vs-R14", "F-K06-vs-R14", "T06-vs-T03", "NP-vs-A00", "F-K00-vs-K00"]
    marks = {s: [] for s in ids}
    for k in keys:
        for s in C[k]["main"]["gained_ids"]:
            marks[s].append(f"<span style='color:#080'>+{k}</span>")
        for s in C[k]["main"]["lost_ids"]:
            marks[s].append(f"<span style='color:#b00'>−{k}</span>")
    name = tax["type_name"]
    meth = ["K00", "R12b", "R13", "R14", "K05", "K06", "F-K05", "F-K06", "NP", "F-NP"]
    H = ["<!doctype html><meta charset=utf-8><title>Phase 8 cases (dev_v2, local)</title><style>body{font:12px system-ui;margin:16px}td,th{border:1px solid #ccc;padding:2px 4px;vertical-align:top}"
         "table{border-collapse:collapse}.ok{background:#e6f5e6}</style><h1>Phase 8 cases (dev_v2)</h1><p>Local diagnostic page (reads GT). Top-5 evaluation types per method; green = correct top-1.</p>",
         "<table><tr><th>sample</th><th>GT</th><th>changes</th>" + "".join(f"<th>{m}</th>" for m in meth) + "</tr>"]
    for s in ids:
        cells = []
        for m in meth:
            p = P[m][s]
            cells.append(f"<td class='{'ok' if p['correct'] else ''}'>" + "<br>".join(html.escape(name.get(t, t))[:28] for t in p["top5"]) + "</td>")
        H.append(f"<tr><td>{html.escape(s)}</td><td>{html.escape(name.get(gtl[s]['type'], gtl[s]['type']))}</td><td>{' '.join(marks[s])}</td>{''.join(cells)}</tr>")
    path.write_text("\n".join(H + ["</table>"]))


if __name__ == "__main__":
    sys.exit(main())
