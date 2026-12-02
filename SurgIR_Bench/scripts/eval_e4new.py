#!/usr/bin/env python3
"""Evaluate E4-New candidate-assisted recognition (phase 2) on the dev split (evaluation side: reads ground truth).

  python scripts/eval_e4new.py --out reports/e4new_dev_v2.md
  python scripts/eval_e4new.py --backend mock --model mock-e4new --exp A=E4NewMockA ...     # pipeline check only

Picks, per condition, the latest completed run under results/<experiment id>/<backend>/<model>/ whose method_params
match (condition, generator): A, B, C with B0 (R14), and C with B1 (R14-TopText). Only runs made in the required Python
environment (--env-kind / --env-name, recorded by the runner) are used, and all selected runs must share the same torch
and transformers versions (greedy outputs can change with library versions); every other run is listed as excluded. Optionally the dev_v2 subset of an
E1 zero-shot run of the same model as a no-candidate reference. Per run, on 124 records and on the 94 unique image
pairs: L1 / L2 accuracy, L3 strict accuracy on evaluable labels, hierarchical exact match; GT in the top 5; L2 accuracy
when the GT is / is not in the top 5; GT in the top 5 but L2 wrong; which candidate the answer names (or outside the
candidates); Unknown and invalid outputs; VLM calls, tokens and time (cache hits are not calls). Paired comparisons
(B vs A, C vs A, C vs B, C-B1 vs C-B0) with exact McNemar and cluster bootstrap (duplicate groups; GT classes); recall
per family; and an error attribution from the paired A / B / C design.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402

ROWS = [("A-B0", "A", "B0", "A: candidate names (R14 top 5)"), ("B-B0", "B", "B0", "B: + KB v1 text"),
        ("C-B0", "C", "B0", "C: + text + catalogue image"), ("C-B1", "C", "B1", "C with R14-TopText top 5")]
PAIRS = [("B-B0", "A-B0"), ("C-B0", "A-B0"), ("C-B0", "B-B0"), ("C-B1", "C-B0")]
LEVELS = ("L1", "L2", "L3", "HEM")


def norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def run_env(meta: dict) -> dict:
    rt = meta.get("runtime") or {}
    pe, pk = rt.get("python_env") or {}, rt.get("packages") or {}
    return {"kind": pe.get("kind"), "name": pe.get("name"), "prefix_hash": pe.get("prefix_hash"), "python": rt.get("python"),
            "torch": pk.get("torch"), "transformers": pk.get("transformers")}


def find_run(root: Path, cond: str, gen: str, env_kind: str | None, env_name: str | None) -> tuple[Path | None, list[dict]]:
    """-> (latest completed matching run in the required environment, the other runs of this condition with the reason)."""
    best, seen = None, []
    for d in sorted(root.glob("*")) if root.exists() else []:
        m = d / "experiment_metadata.json"
        if not m.exists():
            continue
        meta = read_json(m)
        p = meta.get("method_params") or {}
        if p.get("condition") != cond or p.get("generator") != gen:
            continue
        env = run_env(meta)
        why = None
        if meta.get("status") != "completed" or not (d / "evaluated_results.jsonl").exists():
            why = f"status {meta.get('status')}"
        elif (env_kind and env["kind"] != env_kind) or (env_name and env["name"] != env_name):
            why = f"python environment {env['kind']}:{env['name']} (torch {env['torch']}, transformers {env['transformers']})"
        seen.append({"run": rel_to_bench(d), "env": env, "excluded_because": why})
        if why is None:
            best = d
    for x in seen:
        if x["excluded_because"] is None and best is not None and x["run"] != rel_to_bench(best):
            x["excluded_because"] = "an older completed run of the same condition"
    return best, [x for x in seen if x["excluded_because"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--backend", default="local")
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--exp", nargs="*", default=["A=E4NewA", "B=E4NewB", "C=E4NewC"], help="condition=experiment id")
    ap.add_argument("--e1-run", help="E1 zero-shot run dir of the same model (its dev_v2 subset is a no-candidate reference)")
    ap.add_argument("--env-kind", default="venv", help="required Python environment kind of the runs (runtime.python_env.kind)")
    ap.add_argument("--env-name", default=".venv", help="required Python environment name (runtime.python_env.name)")
    ap.add_argument("--allow-mixed-versions", action="store_true", help="accept selected runs whose torch / transformers versions differ")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--candidates", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/e4new_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type

    sl = read_json(resolve_path(a.sample_list))
    if str(sl.get("name", "")).startswith("test"):
        raise SystemExit("this evaluation runs on the dev split only")
    ids = sorted(sl["sample_ids"])
    exp = dict(x.split("=", 1) for x in a.exp)
    base = resolve_path(a.results_root)
    runs, excluded = {}, []
    env_req = (a.env_kind, a.env_name) if a.backend != "mock" else (None, None)
    for key, cond, gen, _ in ROWS:
        d, ex = find_run(base / exp[cond] / a.backend / a.model, cond, gen, *env_req)
        excluded += [dict(x, condition=key) for x in ex]
        if d is not None:
            runs[key] = d
    if not runs:
        raise SystemExit("no completed E4-New runs found in the required environment")
    envs = {k: run_env(read_json(d / "experiment_metadata.json")) for k, d in runs.items()}
    versions = {(e["torch"], e["transformers"]) for e in envs.values()}
    if len(versions) > 1 and not a.allow_mixed_versions:
        raise SystemExit(f"the selected runs use different library versions: {envs}")
    if a.e1_run:
        runs["E1"] = resolve_path(a.e1_run)
        envs["E1"] = run_env(read_json(runs["E1"] / "experiment_metadata.json"))
        envs["E1"]["matches_e4new_versions"] = (envs["E1"]["torch"], envs["E1"]["transformers"]) in versions
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl") if r["sample_id"] in set(ids)} for k, d in runs.items()}
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")} for k, d in runs.items()}
    for k, e in ev.items():
        miss = sorted(set(ids) - set(e))
        if miss:
            raise SystemExit(f"run {k} lacks {len(miss)} dev samples (e.g. {miss[:2]})")
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt_all.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    l2_to_type = defaultdict(set)
    for r in gt_all.values():
        if cmap.get(r["class_id"]):
            l2_to_type[norm(r["L2"])].add(cmap[r["class_id"]])
    kbt = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    name_to_type = defaultdict(set)
    for t, r in kbt.items():
        for n in [r["canonical_name"], *r["verified_aliases"]]:
            name_to_type[norm(n)].add(t)
    cand = {g: {r["sample_id"]: r["ranking"][:5] for r in read_jsonl(resolve_path(a.candidates) / g / "candidates.jsonl")} for g in ("B0", "B1")}
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    fam = {s: gt[s]["L1"] for s in ids}

    def correct(k, s, lvl):
        r = ev[k][s]
        if lvl == "HEM":
            return bool(r["hierarchical_exact"])
        if lvl == "L3":
            return bool(r["L3"]["strict"]) if r["l3_evaluable"] else None
        return bool(r[lvl]["correct"])

    def predicted_type(k, s):
        r = ev[k][s]
        p = (r.get("prediction") or {}).get("L2")
        for key in (norm(r["L2"].get("pred_vocab")), norm(p)):
            ts = l2_to_type.get(key) or name_to_type.get(key)
            if ts and len(ts) == 1:
                return next(iter(ts))
        return None

    res = {}
    for k in runs:
        gen = "B1" if k == "C-B1" else "B0"
        c5 = cand[gen]
        out = {"run": rel_to_bench(runs[k]), "n": len(ids)}
        meta = read_json(runs[k] / "experiment_metadata.json")
        out["model"] = {x: (meta.get("model") or {}).get(x) for x in ("backend", "name")}
        out["generation"] = meta.get("generation")
        out["git"] = (meta.get("git") or {}).get("commit_sha")
        for subset, keep in (("all", ids), ("unique_pairs", uniq)):
            m = {}
            for lvl in LEVELS:
                vals = [correct(k, s, lvl) for s in keep]
                vals = [v for v in vals if v is not None]
                m[lvl] = round(float(np.mean(vals)), 4) if vals else None
                m[f"{lvl}_n"] = len(vals)
            in5 = [s for s in keep if gtt[s] in c5[s]]
            out5 = [s for s in keep if gtt[s] not in c5[s]]
            m["gt_in_top5"] = round(len(in5) / len(keep), 4)
            m["L2_given_gt_in_top5"] = round(float(np.mean([correct(k, s, "L2") for s in in5])), 4) if in5 else None
            m["L2_given_gt_not_in_top5"] = round(float(np.mean([correct(k, s, "L2") for s in out5])), 4) if out5 else None
            m["gt_in_top5_but_L2_wrong"] = round(sum(1 for s in in5 if not correct(k, s, "L2")) / len(keep), 4)
            m["n_gt_in_top5"], m["n_gt_not_in_top5"] = len(in5), len(out5)
            m["L2_unknown"] = round(float(np.mean([bool(ev[k][s]["L2"]["unknown"]) for s in keep])), 4)
            m["invalid"] = round(float(np.mean([not ev[k][s]["valid"] for s in keep])), 4)
            out[subset] = m
        picks = Counter()
        for s in ids:
            t = predicted_type(k, s)
            picks["unmapped" if t is None else (f"candidate {c5[s].index(t) + 1}" if t in c5[s] else "outside candidates")] += 1
        out["answer_vs_candidates"] = dict(sorted(picks.items()))
        pf = defaultdict(lambda: [0, 0])
        for s in ids:
            pf[fam[s]][0] += 1
            pf[fam[s]][1] += correct(k, s, "L2")
        out["L2_per_family"] = {f: f"{x[1]}/{x[0]}" for f, x in sorted(pf.items(), key=lambda kv: -kv[1][0])}
        if k != "E1":
            pr = pred[k]
            calls = [s for s in ids if pr[s].get("vlm_call")]
            out["cost"] = {"records": len(ids), "vlm_calls": len(calls), "cache_hits": len(ids) - len(calls),
                           "input_tokens": int(sum(pr[s].get("input_tokens") or 0 for s in calls)),
                           "output_tokens": int(sum(pr[s].get("output_tokens") or 0 for s in calls)),
                           "inference_s": round(sum((pr[s].get("latency_ms") or 0) for s in calls) / 1000, 1),
                           "images_per_call": Counter(len(pr[s].get("images_sent") or []) for s in calls).most_common()}
            out["knowledge_coverage"] = {"candidates_with_features": sum(1 for s in ids for c in pr[s]["candidates"]["shown"] if c["n_features"]),
                                         "candidates_without_features": sum(1 for s in ids for c in pr[s]["candidates"]["shown"] if c["n_features"] == 0),
                                         "candidates_with_reference": sum(1 for s in ids for c in pr[s]["candidates"]["shown"] if c["reference"]),
                                         "candidates_shown": sum(len(pr[s]["candidates"]["shown"]) for s in ids)}
        res[k] = out

    comps = {}
    for new, ref in PAIRS + ([("C-B0", "E1"), ("A-B0", "E1")] if "E1" in runs else []):
        if new not in runs or ref not in runs:
            continue
        c = {}
        for lvl in ("L1", "L2", "HEM"):
            r_ = [correct(ref, s, lvl) for s in ids]
            n_ = [correct(new, s, lvl) for s in ids]
            g = sum(1 for x, y in zip(r_, n_) if y and not x)
            lo = sum(1 for x, y in zip(r_, n_) if x and not y)
            c[lvl] = {"gained": g, "lost": lo, "mcnemar_p": round(mcnemar_exact(lo, g), 4),
                      **{u: paired_bootstrap(r_, n_, [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples) for u in ("duplicate_group", "class")}}
        comps[f"{new} vs {ref}"] = c

    # reference without a VLM: the generator's own top-1 type equals the GT type (type space, not benchmark L2 names)
    top1 = {g: [cand[g][s][0] == gtt[s] for s in ids] for g in ("B0", "B1")}
    retrieval_top1 = {}
    for k, g in (("A-B0", "B0"), ("B-B0", "B0"), ("C-B0", "B0"), ("C-B1", "B1")):
        if k not in runs:
            continue
        n_ = [correct(k, s, "L2") for s in ids]
        gg = sum(1 for x, y in zip(top1[g], n_) if y and not x)
        lo = sum(1 for x, y in zip(top1[g], n_) if x and not y)
        retrieval_top1[k] = {"generator": g, "top1_type_accuracy": round(float(np.mean(top1[g])), 4), "L2": res[k]["all"]["L2"],
                             "gained": gg, "lost": lo, "mcnemar_p": round(mcnemar_exact(lo, gg), 4),
                             "bootstrap_dup": paired_bootstrap(top1[g], n_, [cluster_key(gt[s], "duplicate_group") for s in ids], n_resamples=a.n_resamples)}
    named_but_unscored = {}
    for k in runs:
        c_ = Counter()
        for s in ids:
            t = gtt[s]
            names = {norm(n) for n in [kbt[t]["canonical_name"], *kbt[t]["verified_aliases"]]} if t in kbt else set()
            if norm((ev[k][s].get("prediction") or {}).get("L2")) in names and not correct(k, s, "L2"):
                c_[f"{gt[s]['L2']} <- {ev[k][s]['prediction']['L2']}"] += 1
        named_but_unscored[k] = dict(c_)
    attribution = {}
    if all(k in runs for k in ("A-B0", "B-B0", "C-B0")):
        cat = Counter()
        for s in ids:
            ok = {k: correct(k, s, "L2") for k in ("A-B0", "B-B0", "C-B0")}
            if gtt[s] not in cand["B0"][s]:
                cat["GT not in top 5 (candidate recall)" + (" - C still right" if ok["C-B0"] else "")] += 1
            elif ok["C-B0"]:
                cat["GT in top 5, C right" + (" (A wrong: knowledge helped)" if not ok["A-B0"] else "")] += 1
            elif ok["A-B0"] or ok["B-B0"]:
                cat["GT in top 5, C wrong but A or B right (knowledge or image misled)"] += 1
            else:
                cat["GT in top 5, wrong in A, B and C (VLM cannot disambiguate)"] += 1
        attribution["C-B0"] = dict(cat)
    rep = {"n_samples": len(ids), "n_unique_pairs": len(uniq), "protocol": "candidate-assisted open recognition (open-ended E1 task)",
           "environment_required": {"kind": env_req[0], "name": env_req[1]}, "run_environments": envs, "excluded_runs": excluded,
           "results": res, "comparisons": comps, "attribution": attribution, "retrieval_top1_reference": retrieval_top1,
           "gt_type_named_but_not_scored": named_but_unscored, "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}, "backend": a.backend, "model": a.model}
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def markdown(rep: dict) -> str:
    res = rep["results"]
    ci = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"  # noqa: E731
    labels = {k: lbl for k, _, _, lbl in ROWS} | {"E1": "E1 zero-shot (no candidates)"}
    L = [f"# E4-New candidate-assisted recognition ({rep['n_samples']} dev_v2 records, {rep['n_unique_pairs']} unique image pairs)", "",
         f"* protocol: {rep['protocol']}; backend {rep['backend']}, model {rep['model']}" + ("  **(mock: not model predictions)**" if rep["backend"] == "mock" else ""),
         f"* required environment: {rep['environment_required']}"]
    L += [f"* used {k}: {res[k]['run']} - {rep['run_environments'][k]}" for k in res]
    L += [f"* excluded {x['condition']}: {x['run']} - {x['excluded_because']}" for x in rep["excluded_runs"]] + [""]
    for subset in ("all", "unique_pairs"):
        L += [f"## {'124 records' if subset == 'all' else '94 unique image pairs'}", "",
              "| run | L1 | L2 | L3 strict (evaluable) | HEM | GT in top 5 | L2 given GT in top 5 | L2 given GT not in top 5 | GT in top 5 but L2 wrong | L2 Unknown | invalid |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in res.items():
            m = r[subset]
            L.append(f"| {labels[k]} | {pct(m['L1'])} | {pct(m['L2'])} | {pct(m['L3'])} (n={m['L3_n']}) | {pct(m['HEM'])} | {pct(m['gt_in_top5'])} | "
                     f"{pct(m['L2_given_gt_in_top5'])} (n={m['n_gt_in_top5']}) | {pct(m['L2_given_gt_not_in_top5'])} (n={m['n_gt_not_in_top5']}) | "
                     f"{pct(m['gt_in_top5_but_L2_wrong'])} | {pct(m['L2_unknown'])} | {pct(m['invalid'])} |")
        L.append("")
    L += ["## Paired comparisons (cluster bootstrap 95%, duplicate groups; exact McNemar)", "", "| comparison | ΔL1 | ΔL2 (+/-, p) | ΔL2 by class | ΔHEM |", "|---|---|---|---|---|"]
    for k, c in rep["comparisons"].items():
        L.append(f"| {k} | {ci(c['L1']['duplicate_group'])} | {ci(c['L2']['duplicate_group'])} (+{c['L2']['gained']}/-{c['L2']['lost']}, p={c['L2']['mcnemar_p']:.3g}) | "
                 f"{ci(c['L2']['class'])} | {ci(c['HEM']['duplicate_group'])} |")
    L += ["", "## Answer vs candidates, families, cost, coverage", ""]
    for k, r in res.items():
        L.append(f"* {labels[k]}: answers {r['answer_vs_candidates']}; L2 per family {r['L2_per_family']}")
        if r.get("cost"):
            L.append(f"  - cost {r['cost']}; knowledge {r['knowledge_coverage']}")
    if rep.get("retrieval_top1_reference"):
        L += ["", "## Against the generator's own top-1 (no VLM; type match)", ""]
        for k, x in rep["retrieval_top1_reference"].items():
            b = x["bootstrap_dup"]
            L.append(f"* {labels[k]}: top-1 {pct(x['top1_type_accuracy'])} vs L2 {pct(x['L2'])}; +{x['gained']} / -{x['lost']} (p={x['mcnemar_p']:.3g}); "
                     f"diff {100 * b['diff']:+.1f} [{100 * b['ci_low']:+.1f}, {100 * b['ci_high']:+.1f}]")
        L += ["", f"* answers naming the GT KB type that the benchmark aliases do not score: {rep['gt_type_named_but_not_scored']}"]
    if rep["attribution"]:
        L += ["", "## Error attribution (C with R14 top 5, paired A / B / C)", ""] + [f"* {k}: {v}" for k, v in rep["attribution"]["C-B0"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
