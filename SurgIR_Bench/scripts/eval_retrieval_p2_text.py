#!/usr/bin/env python3
"""Evaluate the phase-2 knowledge-contribution controls on the dev split (evaluation side: reads ground truth).

  python scripts/eval_retrieval_p2_text.py --out reports/retrieval_p2_text_dev_v2.md

For K0, N, S, K1, K3, K2 (retrieval/knowledge_controls.py), each as text (both views), text (top view), R12b + text
(F-X, the R14 rule) and R12b + top-view text (F-X-top, the R14-TopText rule): Recall@1/3/5/10/20, macro R@5, MRR, the
94 unique image pairs, recall per GT family. Paired comparisons along the decomposition ladder
  N vs K0 (name repetition)   K3 vs N (template + structure words, wrong values)   K1 vs K3 (true vs mismatched values)
  K1 vs S (one sentence vs separate encoding)   K2 vs K1 (KB v3 additions)
with exact McNemar counts, recovered / degraded samples and cluster-bootstrap intervals (duplicate groups; GT classes),
on all 124 samples and on fixed knowledge-coverage subsets: GT type with KB v1 morphology, GT type whose morphology the
shuffle actually changed, GT type with KB v3 additions.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402
from surgir_bench.evaluation.retrieval_diag_eval import KS, gained_lost, gt_rank, summarize  # noqa: E402

VARIANTS = ("K0", "N", "S", "K1", "K3", "K2")
LADDER = [("N", "K0", "name repetition"), ("K3", "N", "template + structure words with mismatched values"),
          ("K1", "K3", "true vs mismatched structure values"), ("K1", "S", "joint sentence vs separate encoding"),
          ("K2", "K1", "KB v3 additions"), ("K1", "K0", "all KB v1 structure texts")]
FORMS = (("", "text, both views"), ("-top", "text, top view"), ("F-", "R12b + text (R14 rule)"), ("F-top", "R12b + top-view text (R14-TopText rule)"))


def name_of(v: str, form: str) -> str:
    return {"": v, "-top": f"{v}-top", "F-": f"F-{v}", "F-top": f"F-{v}-top"}[form]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="retrieval/p2text_dev_v2")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/retrieval_p2_text_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type

    root = resolve_path(a.dir)
    rows = {}
    for v in VARIANTS:
        rr = {r["sample_id"]: r for r in read_jsonl(root / v / "rankings.jsonl")}
        rows[v] = {s: r["ranking"] for s, r in rr.items()}
        rows[f"{v}-top"] = {s: r["channels"]["top_text"] for s, r in rr.items()}
        for f in ("", "-top"):
            rows[f"F-{v}{f}"] = {r["sample_id"]: r["ranking"] for r in read_jsonl(root / f"F-{v}{f}" / "rankings.jsonl")}
    ids = sorted(rows["K1"])
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    fam = {s: gt[s]["L1"] for s in ids}
    descs = {d["type_id"]: d for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    nm = lambda t: (descs.get(t) or {}).get("canonical_name", t)  # noqa: E731
    log = read_json(root / "knowledge_log.json")
    summ = read_json(root / "summary.json")
    morph = {t for t, v in log["k3_slots"].items() if v}
    changed = set(log["shuffle"]["types_changed"])
    v3 = set(log["kb_v3"]["types_with_additions"])
    subsets = {"all": ids, "GT with KB v1 morphology": [s for s in ids if gtt[s] in morph],
               "GT morphology changed by the shuffle": [s for s in ids if gtt[s] in changed],
               "GT with KB v3 additions": [s for s in ids if gtt[s] in v3]}
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    ranks = {v: {s: gt_rank(r[s], gtt[s]) for s in ids} for v, r in rows.items()}

    def metrics(v, keep):
        rk = {s: ranks[v][s] for s in keep}
        return {"n": len(keep), **{f"R@{k}": round(float(np.mean([bool(rk[s] and rk[s] <= k) for s in keep])), 4) for k in KS},
                "MRR": round(float(np.mean([1.0 / rk[s] if rk[s] else 0.0 for s in keep])), 4)} if keep else {"n": 0}

    res = {}
    for v, rr in rows.items():
        top1 = {s: rr[s][0] for s in ids}
        r = summarize(ranks[v], gtt, fam, top1)
        r["subsets"] = {k: metrics(v, ss) for k, ss in subsets.items()}
        r["unique_pairs"] = metrics(v, uniq)
        r["wrong_top1_types"] = Counter(nm(top1[s]) for s in ids if top1[s] != gtt[s]).most_common(5)
        res[v] = r

    def hits(v, k, keep):
        return [bool(ranks[v][s] and ranks[v][s] <= k) for s in keep]

    def compare(new, ref, keep):
        out = {}
        if not keep:
            return out
        cl = {u: [cluster_key(gt[s], u) for s in keep] for u in ("duplicate_group", "class")}
        for k in (1, 5, 20):
            g, lo = gained_lost({s: ranks[ref][s] for s in keep}, {s: ranks[new][s] for s in keep}, k)
            out[f"R@{k}"] = {"gained": len(g), "lost": len(lo), "mcnemar_p": round(mcnemar_exact(len(lo), len(g)), 4),
                             **{u: paired_bootstrap(hits(ref, k, keep), hits(new, k, keep), cl[u], n_resamples=a.n_resamples) for u in cl},
                             "recovered": Counter(nm(gtt[s]) for s in g).most_common(), "degraded": Counter(nm(gtt[s]) for s in lo).most_common()}
        rr_ = lambda v: [1.0 / ranks[v][s] if ranks[v][s] else 0.0 for s in keep]  # noqa: E731
        out["MRR"] = {u: paired_bootstrap(rr_(ref), rr_(new), cl[u], n_resamples=a.n_resamples) for u in cl}
        return out

    comps = {}
    for form, _ in FORMS:
        for new, ref, what in LADDER:
            for sub, keep in subsets.items():
                if sub == "GT morphology changed by the shuffle" and "K3" not in (new, ref):
                    continue
                if sub == "GT with KB v3 additions" and "K2" not in (new, ref):
                    continue
                comps[f"{name_of(new, form)} vs {name_of(ref, form)} @ {sub}"] = {"what": what, **compare(name_of(new, form), name_of(ref, form), keep)}
    rep = {"n_samples": len(ids), "n_unique_pairs": len(uniq), "subset_sizes": {k: len(v) for k, v in subsets.items()}, "results": res,
           "comparisons": comps, "generation": summ, "evaluator_git": {k: x for k, x in git_info().items() if k != "dirty_files"},
           "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}}
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(out.read_text(encoding="utf-8")[:6000])
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def markdown(rep: dict) -> str:
    res, comps = rep["results"], rep["comparisons"]
    ci = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"  # noqa: E731
    cim = lambda d: f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"  # noqa: E731
    L = [f"# Phase 2: knowledge-contribution controls ({rep['n_samples']} dev_v2 samples, {rep['n_unique_pairs']} unique pairs)", "",
         f"* checks: {rep['generation']['checks']}; KB v1 hash unchanged: {rep['generation']['kb_v1_hash']['unchanged']}",
         f"* shuffle: {rep['generation']['shuffle']}", f"* KB v3: {rep['generation']['kb_v3']}", f"* subsets: {rep['subset_sizes']}", ""]
    for form, label in FORMS:
        L += [f"## {label}", "", "| variant | R@1 | R@3 | R@5 | R@10 | R@20 | macro R@5 | MRR | unique R@1 / R@5 / R@20 / MRR | KB v1 morphology subset R@1 / R@5 / MRR | shuffled subset R@1 / R@5 / MRR | KB v3 subset R@1 / R@5 / MRR |",
              "|---|" + "---|" * 11]
        for v in VARIANTS:
            r = res[name_of(v, form)]
            u, sb = r["unique_pairs"], r["subsets"]
            f = lambda x: f"{pct(x['R@1'])} / {pct(x['R@5'])} / {x['MRR']:.3f}"  # noqa: E731
            L.append(f"| {v} | " + " | ".join(pct(r["recall"][str(k)]) for k in KS) + f" | {pct(r['macro_recall']['5'])} | {r['mrr']:.3f} | "
                     f"{pct(u['R@1'])} / {pct(u['R@5'])} / {pct(u['R@20'])} / {u['MRR']:.3f} | {f(sb['GT with KB v1 morphology'])} | "
                     f"{f(sb['GT morphology changed by the shuffle'])} | {f(sb['GT with KB v3 additions'])} |")
        L.append("")
    L += ["## Paired comparisons (cluster bootstrap 95%: duplicate groups / GT classes)", "",
          "| comparison | n | ΔR@1 (+/-) | ΔR@5 (+/-) | ΔR@20 (+/-) | ΔMRR dup | ΔMRR class |", "|---|---|---|---|---|---|---|"]
    for k, c in comps.items():
        if "R@1" not in c:
            continue
        cell = lambda m: f"{ci(c[m]['duplicate_group'])} (+{c[m]['gained']}/-{c[m]['lost']}, p={c[m]['mcnemar_p']:.3g})"  # noqa: E731
        L.append(f"| {k} | {c['R@1']['duplicate_group']['n_samples']} | {cell('R@1')} | {cell('R@5')} | {cell('R@20')} | {cim(c['MRR']['duplicate_group'])} | {cim(c['MRR']['class'])} |")
    L += ["", "## Wrong top-1 types", ""] + [f"* {v}: {res[v]['wrong_top1_types']}" for v in VARIANTS]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
