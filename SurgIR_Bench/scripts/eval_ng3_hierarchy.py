#!/usr/bin/env python3
"""Next Generation phase 3A, evaluation side: family priors over the R14 top 20 (dev_v2 only, exploratory).

  python scripts/eval_ng3_hierarchy.py        # after scripts/ng3_hierarchy.py

Correctness is type level: the GT class is mapped to its KB type by the frozen SurgIR-KB label rules (the same
mapping as every earlier retrieval evaluation); the GT family is that type's candidate-KB family. Reports, on the 124
records and the 94 unique image pairs: R@1/3/5/10/20 and MRR of H0 / H1 / H2; the evaluation-only oracle (GT family
first inside the top 20, an upper bound that is never a method); family coverage of the top 20 and top 5; how many
GT at ranks 6-20 the oracle and H1 / H2 bring into the top 5; GT lost from the top 5; the GT's rank among same-family
candidates; family vs same-family type errors; per-family R@5; paired comparisons H1 / H2 vs H0 (exact McNemar,
duplicate-group and class bootstrap, 10,000 resamples, seed 0).

Continuation rule (fixed before the run): a prior "improves R@5" when its R@5 difference against H0 is > 0 and the
duplicate-group bootstrap 95% lower bound is > 0. Without such a prior the hierarchical rerank route stops.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file,  # noqa: E402
                                 utc_now, write_json)
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402
from surgir_bench.retrieval import hierarchy as hz  # noqa: E402

KS = (1, 3, 5, 10, 20)
METHODS = ("H0", "H1", "H2", "Oracle")
COMPARE = (("H1", "H0"), ("H2", "H0"), ("H2", "H1"))


def refuse_test(sl_path: Path, sl: dict) -> None:
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("Next Generation phase 3 runs on dev_v2 only: test splits are never read")


def rank_of(r: list[str], t: str) -> int | None:
    return r.index(t) + 1 if t in r else None


def summary(ranks: list[int | None]) -> dict:
    out = {f"R@{k}": round(float(np.mean([x is not None and x <= k for x in ranks])), 4) for k in KS}
    out["MRR"] = round(float(np.mean([1.0 / x if x else 0.0 for x in ranks])), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--rankings", default="retrieval/ng3_dev_v2")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng3_hierarchy_dev_v2.md")
    ap.add_argument("--page", default="reports/ng3_hierarchy_cases_dev_v2.html")
    a = ap.parse_args()
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = list(sl["sample_ids"])
    idset = set(ids)
    from surgir_bench.evaluation.ground_truth import load_ground_truth
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    gt_rows, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_rows[s] for s in ids}                                   # dev rows only from here on
    del gt_rows
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    types = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    family_of = {t: r["family"] for t, r in types.items()}
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    if any(t not in types for t in gtt.values()):
        raise SystemExit("a dev GT class has no KB type in the candidate space")
    gfam = {s: family_of[gtt[s]] for s in ids}
    root = resolve_path(a.rankings)
    man = read_json(root / "manifest.json")
    R = {}
    for k in ("H0", "H1", "H2"):
        p = root / k / "rankings.jsonl"
        if sha256_file(p) != man["outputs"][k]["sha256"]:
            raise SystemExit(f"{k} rankings do not match their manifest")
        R[k] = {r["sample_id"]: r["ranking"] for r in read_jsonl(p) if r["sample_id"] in idset}
    R["Oracle"] = {s: hz.oracle_family_first(R["H0"][s], family_of, gfam[s]) for s in ids}   # evaluation only
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    rank = {m: {s: rank_of(R[m][s], gtt[s]) for s in ids} for m in METHODS}
    if any(rank[m][s] is not None and rank["H0"][s] is not None and (rank[m][s] <= 20) != (rank["H0"][s] <= 20) for m in METHODS for s in ids):
        raise SystemExit("R@20 changed: a variant moved a type across rank 20")

    rep = {"phase": "Next Generation phase 3A: family priors over the R14 top 20", "split": sl.get("name"), "exploratory": True,
           "created_at": utc_now(), "n_records": len(ids), "n_unique_pairs": len(uniq), "rankings_manifest": man["outputs"],
           "family_texts": man["family_texts"], "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}, "oracle_note": "evaluation-only upper bound (GT family first); not a method"}
    rep["metrics"] = {m: {"records": summary([rank[m][s] for s in ids]), "unique_pairs": summary([rank[m][s] for s in uniq])} for m in METHODS}

    # ---- family diagnostics on H0
    top20_fam = {s: {family_of[t] for t in R["H0"][s][:20]} for s in ids}
    top5_fam = {s: {family_of[t] for t in R["H0"][s][:5]} for s in ids}
    h0 = rank["H0"]
    late = [s for s in ids if h0[s] and 5 < h0[s] <= 20]
    top5 = [s for s in ids if h0[s] and h0[s] <= 5]
    within = {}
    for s in ids:
        if h0[s] and h0[s] <= 20:
            same = [t for t in R["H0"][s][:20] if family_of[t] == gfam[s]]
            within[s] = same.index(gtt[s]) + 1
    top1 = {s: R["H0"][s][0] for s in ids}
    rep["family"] = {
        "gt_family_in_top20": sum(gfam[s] in top20_fam[s] for s in ids), "gt_family_in_top5": sum(gfam[s] in top5_fam[s] for s in ids),
        "gt_type_in_top20": sum(bool(h0[s] and h0[s] <= 20) for s in ids), "n": len(ids),
        "gt_rank_6_20": len(late), "gt_in_top5": len(top5),
        "same_family_candidates_in_top20_mean": round(float(np.mean([sum(family_of[t] == gfam[s] for t in R["H0"][s][:20]) for s in ids])), 2),
        "gt_rank_within_family": dict(sorted(Counter(min(v, 6) for v in within.values()).items())),
        "top1_errors": {"correct": sum(top1[s] == gtt[s] for s in ids),
                        "same_family_type_error": sum(top1[s] != gtt[s] and family_of[top1[s]] == gfam[s] for s in ids),
                        "family_error": sum(family_of[top1[s]] != gfam[s] for s in ids)},
        "top5_misses": {"gt_family_in_top5": sum(gfam[s] in top5_fam[s] for s in ids if s not in top5),
                        "gt_family_not_in_top5": sum(gfam[s] not in top5_fam[s] for s in ids if s not in top5)}}
    rep["recovery"] = {}
    for m in ("Oracle", "H1", "H2"):
        rep["recovery"][m] = {"rank_6_20_into_top5": sum(bool(rank[m][s] and rank[m][s] <= 5) for s in late),
                              "top5_lost": sum(not (rank[m][s] and rank[m][s] <= 5) for s in top5),
                              "into_top5_ids": [s for s in late if rank[m][s] and rank[m][s] <= 5],
                              "lost_ids": [s for s in top5 if not (rank[m][s] and rank[m][s] <= 5)]}
    # ---- paired comparisons
    comps = {}
    for new, ref in COMPARE:
        comps[f"{new} vs {ref}"] = {}
        for k in (1, 3, 5, 10):
            a_ = [bool(rank[ref][s] and rank[ref][s] <= k) for s in ids]
            b_ = [bool(rank[new][s] and rank[new][s] <= k) for s in ids]
            g = sum(y and not x for x, y in zip(a_, b_))
            lo = sum(x and not y for x, y in zip(a_, b_))
            ua = [bool(rank[ref][s] and rank[ref][s] <= k) for s in uniq]
            ub = [bool(rank[new][s] and rank[new][s] <= k) for s in uniq]
            gu = sum(y and not x for x, y in zip(ua, ub))
            lu = sum(x and not y for x, y in zip(ua, ub))
            comps[f"{new} vs {ref}"][f"R@{k}"] = {
                "diff": round(float(np.mean(b_) - np.mean(a_)), 6), "gained": g, "lost": lo, "mcnemar_p": float(f"{mcnemar_exact(lo, g):.4g}"),
                "gained_unique": gu, "lost_unique": lu, "mcnemar_p_unique": float(f"{mcnemar_exact(lu, gu):.4g}"),
                **{f"ci95_{u}": [round(x, 4) for x in (lambda b: (b["ci_low"], b["ci_high"]))(paired_bootstrap(a_, b_, [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples))]
                   for u in ("duplicate_group", "class")}}
    rep["comparisons"] = comps
    # ---- per family
    by = defaultdict(list)
    for s in ids:
        by[gfam[s]].append(s)
    rep["per_family_R@5"] = {f: {"n": len(v), **{m: sum(bool(rank[m][s] and rank[m][s] <= 5) for s in v) for m in METHODS}} for f, v in sorted(by.items())}
    rep["within_family_rank_mean"] = {m: round(float(np.mean([[t for t in R[m][s][:20] if family_of[t] == gfam[s]].index(gtt[s]) + 1
                                                               for s in within])), 3) for m in METHODS}
    # ---- decision
    rep["decision"] = {m: {"dR@5": comps[f"{m} vs H0"]["R@5"]["diff"], "lower_bound": comps[f"{m} vs H0"]["R@5"]["ci95_duplicate_group"][0],
                           "improves_R@5": bool(comps[f"{m} vs H0"]["R@5"]["diff"] > 0 and comps[f"{m} vs H0"]["R@5"]["ci95_duplicate_group"][0] > 0)}
                       for m in ("H1", "H2")}
    rep["decision"]["continue_hierarchical_rerank"] = any(v["improves_R@5"] for v in rep["decision"].values() if isinstance(v, dict))
    rep["gt_rank"] = {m: rank[m] for m in METHODS}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    page(resolve_path(a.page), a, rep, R, ids, gtt, family_of, types, late, top5)
    return 0


def markdown(rep: dict) -> str:
    L = [f"# {rep['phase']} ({rep['split']}, exploratory)", "", f"* {rep['n_records']} records, {rep['n_unique_pairs']} unique image pairs; {rep['oracle_note']}", "",
         "| method | set | " + " | ".join(f"R@{k}" for k in KS) + " | MRR |", "|---|---|" + "---|" * (len(KS) + 1)]
    for m, v in rep["metrics"].items():
        for unit, x in v.items():
            L.append(f"| {m} | {unit} | " + " | ".join(f"{x[f'R@{k}']:.1%}" for k in KS) + f" | {x['MRR']:.3f} |")
    L += ["", "| comparison | k | diff | +/- records (p) | +/- unique (p) | CI dup groups | CI classes |", "|---|---|---|---|---|---|---|"]
    for c, d in rep["comparisons"].items():
        for k, x in d.items():
            L.append(f"| {c} | {k} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p']:.3g}) | +{x['gained_unique']}/-{x['lost_unique']} "
                     f"({x['mcnemar_p_unique']:.3g}) | [{x['ci95_duplicate_group'][0] * 100:+.1f}, {x['ci95_duplicate_group'][1] * 100:+.1f}] | "
                     f"[{x['ci95_class'][0] * 100:+.1f}, {x['ci95_class'][1] * 100:+.1f}] |")
    L += ["", f"* family: {json.dumps(rep['family'])}", f"* recovery: {json.dumps({m: {k: v for k, v in x.items() if not k.endswith('ids')} for m, x in rep['recovery'].items()})}",
          f"* within-family GT rank (mean, GT in top 20): {rep['within_family_rank_mean']}", f"* per-family R@5: {json.dumps(rep['per_family_R@5'])}",
          f"* decision: {json.dumps(rep['decision'])}"]
    return "\n".join(L) + "\n"


def page(out: Path, a, rep, R, ids, gtt, family_of, types, late, top5) -> None:
    """Local page (benchmark images): records whose GT moves into or out of the top 5 under H1 / H2 / the oracle."""
    from PIL import Image
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in set(ids)}
    root = resolve_path(a.dataset_root)

    def tb(path):
        with Image.open(path) as im:
            im = im.convert("RGB")
        im.thumbnail((180, 180))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    show = sorted(set().union(*(set(x["into_top5_ids"]) | set(x["lost_ids"]) for x in rep["recovery"].values())))
    H = ["<!doctype html><meta charset='utf-8'><title>NG phase 3A cases (dev_v2, local)</title><style>body{font:13px system-ui;margin:16px}"
         ".c{border:1px solid #ccc;margin:10px 0;padding:6px} td{vertical-align:top;padding:2px 8px} .gt{background:#fff1b8;font-weight:600} img{margin:2px}</style>",
         "<h1>NG phase 3A: family priors over the R14 top 20 (dev_v2) - local file</h1><p>Benchmark images: local research use only. "
         "Yellow = GT type. Oracle = GT family first (evaluation only).</p>"]
    for s in show:
        q = qs[s]
        tags = [f"{m}: {'into top 5' if s in x['into_top5_ids'] else 'lost from top 5'}" for m, x in rep["recovery"].items() if s in x["into_top5_ids"] or s in x["lost_ids"]]
        H.append(f"<div class='c'><b>{html.escape(s)}</b> GT {html.escape(types[gtt[s]]['canonical_name'])} ({html.escape(family_of[gtt[s]])}) - {html.escape('; '.join(tags))}<br>")
        H += [f"<img src='{tb(root / im['path'])}'>" for im in q["images"]]
        H.append("<table><tr>" + "".join(f"<th>{m}</th>" for m in METHODS) + "</tr>")
        for i in range(10):
            H.append("<tr>" + "".join(f"<td class='{'gt' if R[m][s][i] == gtt[s] else ''}'>{i + 1}. {html.escape(types[R[m][s][i]]['canonical_name'])} "
                                      f"<small>({html.escape(family_of[R[m][s][i]])})</small></td>" for m in METHODS) + "</tr>")
        H.append("</table></div>")
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({len(show)} records)")


if __name__ == "__main__":
    sys.exit(main())
