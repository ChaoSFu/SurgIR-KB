#!/usr/bin/env python3
"""Next Generation phase 4, retrieval evaluation: H0 / H1 / H2 (phase 3A) and H3 / H4 (family prototypes), dev_v2 only.

  python scripts/eval_ng4_retrieval.py          # after scripts/ng4_prototypes.py (and --h4 when the H3 rule passed)

Family level: Family R@1 / R@3 / MRR of each family ranking (H0 = H1: families by their best type in the full R14
ranking; H2: image-to-family text; H3: prototype cosine over the covered families, an uncovered GT family counts as a
miss; H4: fused). Type level: R@1/3/5/10/20 and MRR, top-5 retention and rank 6-20 recovery, per-family R@5, on 124
records and 94 unique pairs; paired comparisons (exact McNemar; duplicate-group and class bootstrap, 10,000, seed 0).
Checks: the family bias of each prior, hemostatic and thumb forceps, whether a better GT family rank turns into a better
GT type rank, and how concentrated the gains are (duplicate groups, classes).

Rules fixed before the run:
* H4 (experiment C) runs only if H3's R@5 difference against H0 is > 0 with a duplicate-group lower bound > 0.
* An H3 / H4 recognition run needs, for that prior: R@5 vs H0 with a duplicate-group lower bound > 0 (class interval
  reported beside it) AND no clear degradation against H2 (the duplicate-group interval of its R@5 difference against
  H2 does not lie entirely below 0).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402
from surgir_bench.retrieval import hierarchy as hz  # noqa: E402

_spec = importlib.util.spec_from_file_location("eval_ng3_hierarchy", Path(__file__).resolve().parent / "eval_ng3_hierarchy.py")
ng3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ng3)

KS = (1, 3, 5, 10, 20)


def fam_summary(ranks: list[int | None]) -> dict:
    return {"Family R@1": round(float(np.mean([r == 1 for r in ranks])), 6), "Family R@3": round(float(np.mean([r is not None and r <= 3 for r in ranks])), 6),
            "Family MRR": round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 6)}


def compare(ids, uniq, gt, ra, rb, k, n_resamples) -> dict:
    a_ = [bool(ra[s] and ra[s] <= k) for s in ids]
    b_ = [bool(rb[s] and rb[s] <= k) for s in ids]
    g = [s for s, x, y in zip(ids, a_, b_) if y and not x]
    lo = [s for s, x, y in zip(ids, a_, b_) if x and not y]
    us = set(uniq)
    out = {"diff": round(float(np.mean(b_) - np.mean(a_)), 6), "gained": len(g), "lost": len(lo), "mcnemar_p": float(f"{mcnemar_exact(len(lo), len(g)):.4g}"),
           "gained_unique": sum(s in us for s in g), "lost_unique": sum(s in us for s in lo),
           "mcnemar_p_unique": float(f"{mcnemar_exact(sum(s in us for s in lo), sum(s in us for s in g)):.4g}"), "gained_ids": g, "lost_ids": lo}
    for u in ("duplicate_group", "class"):
        bs = paired_bootstrap(a_, b_, [cluster_key(gt[s], u) for s in ids], n_resamples=n_resamples)
        out[f"ci95_{u}"] = [round(bs["ci_low"], 4), round(bs["ci_high"], 4)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--ng3", default="retrieval/ng3_dev_v2")
    ap.add_argument("--ng4", default="retrieval/ng4_dev_v2")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng4_retrieval_dev_v2.md")
    ap.add_argument("--page", default="reports/ng4_retrieval_cases_dev_v2.html")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    a = ap.parse_args()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    ng3.refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"])
    from surgir_bench.evaluation.ground_truth import load_ground_truth
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    rows, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: rows[s] for s in ids}                                       # dev rows only from here on
    del rows
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    types = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    family_of = {t: r["family"] for t, r in types.items()}
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    gfam = {s: family_of[gtt[s]] for s in ids}
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]

    R, F, sources = {}, {}, {}
    m3, m4 = read_json(resolve_path(a.ng3) / "manifest.json"), read_json(resolve_path(a.ng4) / "manifest.json")
    for k, root, man in (("H0", a.ng3, m3), ("H1", a.ng3, m3), ("H2", a.ng3, m3), ("H3", a.ng4, m4), ("H4", a.ng4, m4)):
        if k not in man["outputs"]:
            continue
        p = resolve_path(root) / k / "rankings.jsonl"
        if sha256_file(p) != man["outputs"][k]["sha256"]:
            raise SystemExit(f"{k} rankings do not match their manifest")
        rows_k = {r["sample_id"]: r for r in read_jsonl(p) if r["sample_id"] in set(ids)}
        R[k] = {s: rows_k[s]["ranking"] for s in ids}
        sources[k] = man["outputs"][k]
        if k in ("H2", "H3", "H4"):
            F[k] = {s: rows_k[s]["family_order"] for s in ids}
    F["H0"] = {s: hz.h1_family_order(R["H0"][s], family_of) for s in ids}
    F["H1"] = F["H0"]
    methods = [k for k in ("H0", "H1", "H2", "H3", "H4") if k in R]
    rank = {k: {s: ng3.rank_of(R[k][s], gtt[s]) for s in ids} for k in methods}
    frank = {k: {s: (F[k][s].index(gfam[s]) + 1 if gfam[s] in F[k][s] else None) for s in ids} for k in methods}
    for k in methods:
        for s in ids:
            if (rank[k][s] is not None and rank[k][s] <= 20) != (rank["H0"][s] is not None and rank["H0"][s] <= 20):
                raise SystemExit(f"{k} changed R@20")

    rep = {"phase": "Next Generation phase 4: hierarchical retrieval validation (retrieval side)", "split": sl.get("name"), "exploratory": True,
           "created_at": utc_now(), "n_records": len(ids), "n_unique_pairs": len(uniq), "sources": sources,
           "prototype_coverage": m4.get("coverage"), "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}}
    rep["metrics"] = {k: {"records": ng3.summary([rank[k][s] for s in ids]) | fam_summary([frank[k][s] for s in ids]),
                          "unique_pairs": ng3.summary([rank[k][s] for s in uniq]) | fam_summary([frank[k][s] for s in uniq])} for k in methods}
    h0 = rank["H0"]
    late = [s for s in ids if h0[s] and 5 < h0[s] <= 20]
    top5 = [s for s in ids if h0[s] and h0[s] <= 5]
    rep["recovery"] = {k: {"rank_6_20_into_top5": sum(bool(rank[k][s] and rank[k][s] <= 5) for s in late), "of": len(late),
                           "top5_kept": sum(bool(rank[k][s] and rank[k][s] <= 5) for s in top5), "top5": len(top5)} for k in methods}
    pairs = [("H2", "H0"), ("H3", "H0"), ("H3", "H2")] + ([("H4", "H0"), ("H4", "H2"), ("H4", "H3")] if "H4" in R else [])
    rep["comparisons"] = {f"{n} vs {r}": {f"R@{k}": compare(ids, uniq, gt, rank[r], rank[n], k, a.n_resamples) for k in (1, 3, 5, 10)} for n, r in pairs}
    by = defaultdict(list)
    for s in ids:
        by[gfam[s]].append(s)
    rep["per_family_R@5"] = {f: {"n": len(v), **{k: sum(bool(rank[k][s] and rank[k][s] <= 5) for s in v) for k in methods}} for f, v in sorted(by.items())}
    rep["per_family_family_R@1"] = {f: {"n": len(v), **{k: sum(frank[k][s] == 1 for s in v) for k in methods}} for f, v in sorted(by.items())}
    # ---- checks
    rep["family_bias_top1"] = {k: Counter(F[k][s][0] for s in ids).most_common(5) for k in methods}
    trans = {}
    for k in methods:
        if k in ("H0", "H1"):
            continue
        better = [s for s in ids if frank[k][s] is not None and frank["H0"][s] is not None and frank[k][s] < frank["H0"][s]]
        worse = [s for s in ids if frank["H0"][s] is not None and (frank[k][s] is None or frank[k][s] > frank["H0"][s])]
        cmp_ = lambda s: "better" if (rank[k][s] or 99) < (h0[s] or 99) else "worse" if (rank[k][s] or 99) > (h0[s] or 99) else "same"  # noqa: E731
        trans[k] = {"gt_family_rank_better": dict(Counter(cmp_(s) for s in better)), "n_better": len(better),
                    "gt_family_rank_worse": dict(Counter(cmp_(s) for s in worse)), "n_worse": len(worse)}
    rep["family_to_type"] = trans
    conc = {}
    for key, c in rep["comparisons"].items():
        g = c["R@5"]["gained_ids"]
        conc[key] = {"gained": len(g), "duplicate_groups": len({cluster_key(gt[s], 'duplicate_group') for s in g}),
                     "classes": len({gt[s]["class_id"] for s in g}), "families": dict(Counter(gfam[s] for s in g))}
    rep["gain_concentration_R@5"] = conc
    # ---- rules
    dec = {}
    if "H3" in R:
        c = rep["comparisons"]["H3 vs H0"]["R@5"]
        dec["run_H4"] = bool(c["diff"] > 0 and c["ci95_duplicate_group"][0] > 0)
    for k in ("H3", "H4"):
        if k not in R:
            continue
        c0, c2 = rep["comparisons"][f"{k} vs H0"]["R@5"], rep["comparisons"][f"{k} vs H2"]["R@5"]
        dec[f"{k}_recognition_run"] = {"dR@5_vs_H0": c0["diff"], "lb_dup": c0["ci95_duplicate_group"][0], "ci_class": c0["ci95_class"],
                                       "dR@5_vs_H2": c2["diff"], "ci_dup_vs_H2": c2["ci95_duplicate_group"],
                                       "pass": bool(c0["ci95_duplicate_group"][0] > 0 and c2["ci95_duplicate_group"][1] >= 0)}
    rep["decision"] = dec
    rep["gt_rank"] = rank
    rep["gt_family_rank"] = frank
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    page(resolve_path(a.page), a, rep, R, F, ids, gtt, gfam, types, family_of, methods)
    return 0


def page(out: Path, a, rep, R, F, ids, gtt, gfam, types, family_of, methods) -> None:
    """Local page (benchmark images): records whose GT enters or leaves the top 5 under H2 / H3 / H4 against H0."""
    import base64
    import html
    import io
    from PIL import Image
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in set(ids)}
    root = resolve_path(a.dataset_root)

    def tb(path):
        with Image.open(path) as im:
            im = im.convert("RGB")
        im.thumbnail((170, 170))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    tags = defaultdict(list)
    for key, c in rep["comparisons"].items():
        if key.endswith("vs H0"):
            for s in c["R@5"]["gained_ids"]:
                tags[s].append(f"{key.split()[0]} into top 5")
            for s in c["R@5"]["lost_ids"]:
                tags[s].append(f"{key.split()[0]} out of top 5")
    H = ["<!doctype html><meta charset='utf-8'><title>NG phase 4 retrieval cases (dev_v2, local)</title><style>body{font:13px system-ui;margin:16px}"
         ".c{border:1px solid #ccc;margin:10px 0;padding:6px} td{vertical-align:top;padding:2px 8px} .gt{background:#fff1b8;font-weight:600} img{margin:2px}</style>",
         "<h1>NG phase 4: family priors over the R14 top 20 (dev_v2) - local file</h1><p>Benchmark images: local research use only. "
         "Yellow = GT type / GT family. Each prior's first three families are listed under the table.</p>"]
    for s in sorted(tags):
        q = qs[s]
        H.append(f"<div class='c'><b>{html.escape(s)}</b> GT {html.escape(types[gtt[s]]['canonical_name'])} ({html.escape(gfam[s])}) - {html.escape('; '.join(tags[s]))}<br>")
        H += [f"<img src='{tb(root / im['path'])}'>" for im in q["images"]]
        H.append("<table><tr>" + "".join(f"<th>{m}</th>" for m in methods) + "</tr>")
        for i in range(10):
            H.append("<tr>" + "".join(f"<td class='{'gt' if R[m][s][i] == gtt[s] else ''}'>{i + 1}. {html.escape(types[R[m][s][i]]['canonical_name'])} "
                                      f"<small>({html.escape(family_of[R[m][s][i]])})</small></td>" for m in methods) + "</tr>")
        H.append("<tr>" + "".join("<td><small>" + ", ".join(f"<span class='{'gt' if f == gfam[s] else ''}'>{html.escape(f)}</span>" for f in F[m][s][:3])
                                  + "</small></td>" for m in methods) + "</tr></table></div>")
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {out.name} ({len(tags)} records)")


def markdown(rep: dict) -> str:
    L = [f"# {rep['phase']} ({rep['split']}, exploratory)", "", f"* {rep['n_records']} records, {rep['n_unique_pairs']} unique pairs",
         f"* prototype coverage: {json.dumps({k: v for k, v in (rep['prototype_coverage'] or {}).items() if k not in ('per_family',)})}", "",
         "| method | set | " + " | ".join(f"R@{k}" for k in KS) + " | MRR | Family R@1 | Family R@3 | Family MRR |", "|---|---|" + "---|" * (len(KS) + 4)]
    for m, v in rep["metrics"].items():
        for unit, x in v.items():
            L.append(f"| {m} | {unit} | " + " | ".join(f"{x[f'R@{k}']:.1%}" for k in KS) + f" | {x['MRR']:.3f} | {x['Family R@1']:.1%} | {x['Family R@3']:.1%} | {x['Family MRR']:.3f} |")
    L += ["", "| comparison | k | diff | +/- records (p) | +/- unique (p) | CI dup groups | CI classes |", "|---|---|---|---|---|---|---|"]
    for c, d in rep["comparisons"].items():
        for k, x in d.items():
            L.append(f"| {c} | {k} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p']:.3g}) | +{x['gained_unique']}/-{x['lost_unique']} "
                     f"({x['mcnemar_p_unique']:.3g}) | [{x['ci95_duplicate_group'][0] * 100:+.1f}, {x['ci95_duplicate_group'][1] * 100:+.1f}] | "
                     f"[{x['ci95_class'][0] * 100:+.1f}, {x['ci95_class'][1] * 100:+.1f}] |")
    for k in ("recovery", "per_family_R@5", "per_family_family_R@1", "family_bias_top1", "family_to_type", "gain_concentration_R@5", "decision"):
        L.append(f"* {k}: {json.dumps(rep[k])}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
