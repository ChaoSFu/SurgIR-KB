#!/usr/bin/env python3
"""test_v2 confirmation, evaluation side (reads ground truth): the analysis pre-registered in docs/test_v2_confirmation_plan.md.

  python scripts/confirm_test_v2_eval.py --protocol docs/test_v2_confirmation_plan.md

Runs once. Refuses to overwrite an existing report unless --rerun-reason is given (the reason is recorded). Checks that
every run belongs to the approved protocol (frozen candidates of retrieval/confirm_test_v2 with the protocol hash, the
.venv environment with transformers 5.24.1, one GPU). Runs made with --no-eval (as the plan prescribes) are scored first,
by the runner's own scorer (evaluate_run, frozen parser and aliases). Stops without writing anything if an arm has no
completed run. Then reports:
  * retrieval arms (R12b, R13, R14 = B0, B1, B2, T1, text controls) - Recall@1/3/5/10/20, macro R@5, MRR;
  * recognition arms (E1, E2, E3, qwen4-max reference, A, B, C, D0, D1, A20, C-B1) - L1 / L2 / L3 strict / HEM, GT in the
    candidates, conditional L2, Unknown / invalid, per family, cost; on 516 records and 394 unique image pairs;
  * the primary family H2a-c, H3, H5, H6, H7: two-sided exact McNemar on unique pairs (H5: two-sided cluster-bootstrap p
    over unique pairs), Holm-adjusted; H4 as an interval; secondary S1-S4 (unadjusted); the decision rules of section 6;
  * intervals: cluster bootstrap over duplicate groups and over GT classes (10,000 resamples, seed 0);
  * type-level L2 as a sensitivity analysis only.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench import protocol  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.evaluate import evaluate_run  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402

ARMS = [("A", "TV2A", "A", "B0", 5), ("B", "TV2B", "B", "B0", 5), ("C", "TV2C", "C", "B0", 5), ("D0", "TV2D0", "D0", "B0", 5),
        ("D1", "TV2D1", "D1", "B0", 5), ("A20", "TV2A20", "A", "B0", 20), ("C-B1", "TV2C", "C", "B1", 5)]
EXISTING = {"E1": "results/E1/local/Qwen3.5-9B/20261127-085629_627c80eb", "E2": "results/E2/local/Qwen3.5-9B/20261128-143951_2d3f6ddd",
            "E3": "results/E3/local/Qwen3.5-9B/20261127-101054_01500004", "E1-qwen4max": "results/E1/api/qwen4-max/20261129-025900_52369b94"}
PRIMARY = [("H2a", "A", "E1", "A > E1"), ("H2b", "A", "E2", "A > E2"), ("H2c", "A", "E3", "A > E3"), ("H3", "B", "A", "B < A"),
           ("H5", None, None, "(C - B) - (D0 - A) > 0"), ("H6", "D1", "D0", "D1 != D0"), ("H7", "A20", "A", "A20 < A")]
RETRIEVAL = ["R12b", "R13", "B0", "B1", "B2", "T1", "K0", "N", "S", "K1", "K3", "K2"]
KS = (1, 3, 5, 10, 20)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=lambda k: pvals[k])
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def bootstrap_p(values: list[float], n_resamples: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Two-sided bootstrap p of mean(values) = 0 (values: one per independent unit) -> (p, ci_low, ci_high)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_resamples, len(v)))].mean(axis=1)
    p = min(1.0, 2 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0))))
    lo, hi = np.quantile(means, [0.025, 0.975])
    return p, float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", help="the approved, committed plan (required for a test split)")
    ap.add_argument("--sample-list", default="benchmark/splits/test_v2_seed42.json")
    ap.add_argument("--confirm-dir", default="retrieval/confirm_test_v2")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--backend", default="local")
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--exp", nargs="*", default=[], help="override arm=experiment id (pipeline checks only)")
    ap.add_argument("--existing", nargs="*", default=[], help="override E1=... E2=... (pipeline checks only)")
    ap.add_argument("--env-kind", default="venv")
    ap.add_argument("--env-name", default=".venv")
    ap.add_argument("--transformers", default="5.24.1")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/confirm_test_v2.md")
    ap.add_argument("--rerun-reason", help="required to overwrite an existing report; recorded in it")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    e4, p3 = _script("eval_e4new"), _script("eval_p3")
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    proto = protocol.require(sl.get("name"), sl_path, a.protocol)
    out = resolve_path(a.out)
    previous = None
    if out.with_suffix(".json").exists():
        if not a.rerun_reason:
            raise SystemExit(f"{rel_to_bench(out)} exists: the confirmation is evaluated once (give --rerun-reason to re-evaluate, it is recorded)")
        previous = read_json(out.with_suffix(".json")).get("evaluations", [])
    ids = sorted(sl["sample_ids"])
    idset = set(ids)
    cdir = resolve_path(a.confirm_dir)
    cman, rman = read_json(cdir / "candidates" / "manifest.json"), read_json(cdir / "manifest.json")
    for m, what in ((cman, "candidates"), (rman, "rankings")):
        if (m.get("protocol") or {}).get("sha256") != (proto or {}).get("sha256") or m["sample_list"]["name"] != sl.get("name"):
            raise SystemExit(f"the confirmation {what} were not made under this protocol for this split")

    # ---- runs
    exp = {k: e for k, e, *_ in ARMS} | dict(x.split("=", 1) for x in a.exp)
    env_req = (a.env_kind, a.env_name) if a.backend != "mock" else (None, None)
    # the plan runs inference with --no-eval: such runs are scored here, by the runner's own scorer with the frozen parser and aliases
    scored = []
    for root in sorted({resolve_path(a.results_root) / exp[key] / a.backend / a.model for key, *_ in ARMS}):
        for d in sorted(root.glob("*")) if root.exists() else []:
            m = d / "experiment_metadata.json"
            if m.exists() and read_json(m).get("status") == "completed" and not (d / "evaluated_results.jsonl").exists():
                evaluate_run(d, resolve_path(a.benchmark_root), resolve_path(a.aliases))
                scored.append(rel_to_bench(d))
    runs, excluded, issues = {}, [], []
    for key, _e, cond, gen, k in ARMS:
        d, ex = e4.find_run(resolve_path(a.results_root) / exp[key] / a.backend / a.model, cond, gen, *env_req)
        excluded += [dict(x, arm=key) for x in ex]
        if d is None:
            issues.append(f"{key}: no completed run")
            continue
        meta = read_json(d / "experiment_metadata.json")
        mp = meta.get("method_params") or {}
        if int(mp.get("top_k", 5)) != k or mp.get("candidates_sha256") != cman["generators"][gen]["output"]["sha256"]:
            raise SystemExit(f"{key}: {rel_to_bench(d)} did not use the frozen confirmation candidates (top_k {mp.get('top_k')})")
        if a.backend != "mock":
            if not p3.devices(meta)["single_device"]:
                raise SystemExit(f"{key}: {rel_to_bench(d)} did not run on one GPU")
            if e4.run_env(meta)["transformers"] != a.transformers:
                raise SystemExit(f"{key}: {rel_to_bench(d)} used transformers {e4.run_env(meta)['transformers']}")
        runs[key] = d
    if issues:
        raise SystemExit("not evaluated, every arm needs a completed run: " + "; ".join(issues))
    for key, path in (EXISTING | dict(x.split("=", 1) for x in a.existing)).items():
        d = resolve_path(path)
        env = e4.run_env(read_json(d / "experiment_metadata.json"))
        if a.backend != "mock" and env["transformers"] != a.transformers:
            raise SystemExit(f"{key}: {path} used transformers {env['transformers']}")
        runs[key] = d
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    for k in runs:
        if set(ev[k]) != idset:
            raise SystemExit(f"run {k} does not cover the {len(ids)} samples of {sl.get('name')}")

    # ---- ground truth (evaluation side only)
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt_all.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    norm = e4.norm
    kbt = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    cands_rank = {g: {r["sample_id"]: r["ranking"] for r in read_jsonl(cdir / "candidates" / g / "candidates.jsonl")} for g in ("B0", "B1")}
    topk = {k: kk for k, _e, _c, _g, kk in ARMS} | {k: 0 for k in EXISTING}
    gen_of = {k: g for k, _e, _c, g, _k in ARMS}

    def named_gt(k, s):
        t = gtt[s]
        return t in kbt and norm((ev[k][s].get("prediction") or {}).get("L2")) in {norm(n) for n in [kbt[t]["canonical_name"], *kbt[t]["verified_aliases"]]}

    def correct(k, s, lvl):
        r = ev[k][s]
        if lvl == "L2T":
            return bool(r["L2"]["correct"]) or named_gt(k, s)
        if lvl == "HEM":
            return bool(r["hierarchical_exact"])
        if lvl == "L3":
            return bool(r["L3"]["strict"]) if r["l3_evaluable"] else None
        return bool(r[lvl]["correct"])

    def rate(vals):
        vals = [v for v in vals if v is not None]
        return (round(float(np.mean(vals)), 4), len(vals)) if vals else (None, 0)

    res = {}
    for k in runs:
        r = {"run": rel_to_bench(runs[k]), "env": e4.run_env(read_json(runs[k] / "experiment_metadata.json"))}
        for sub, keep in (("records", ids), ("unique_pairs", uniq)):
            m = {lvl: rate([correct(k, s, lvl) for s in keep])[0] for lvl in ("L1", "L2", "L3", "HEM", "L2T")}
            m["L3_n"] = rate([correct(k, s, "L3") for s in keep])[1]
            if topk[k]:
                inn = [s for s in keep if gtt[s] in cands_rank[gen_of[k]][s][: topk[k]]]
                m.update(gt_in_candidates=round(len(inn) / len(keep), 4), n_in=len(inn), L2_given_in=rate([correct(k, s, "L2") for s in inn])[0],
                         L2_given_out=rate([correct(k, s, "L2") for s in keep if s not in set(inn)])[0])
            m.update(unknown=rate([bool(ev[k][s]["L2"]["unknown"]) for s in keep])[0], invalid=rate([not ev[k][s]["valid"] for s in keep])[0])
            r[sub] = m
        fam = defaultdict(lambda: [0, 0])
        for s in ids:
            fam[gt[s]["L1"]][0] += 1
            fam[gt[s]["L1"]][1] += correct(k, s, "L2")
        r["L2_per_family"] = {f: f"{x[1]}/{x[0]}" for f, x in sorted(fam.items(), key=lambda kv: -kv[1][0])}
        p = pred[k]
        calls = [s for s in ids if p[s].get("vlm_call", True)]
        r["cost"] = {"vlm_calls": len(calls), "input_tokens": int(sum(p[s].get("input_tokens") or 0 for s in calls)),
                     "output_tokens": int(sum(p[s].get("output_tokens") or 0 for s in calls)), "inference_s": round(sum(p[s].get("latency_ms") or 0 for s in calls) / 1000, 1)}
        res[k] = r

    def cmp(new, ref, lvl="L2"):
        r_ = [correct(ref, s, lvl) for s in ids]
        n_ = [correct(new, s, lvl) for s in ids]
        U = set(uniq)
        gu = sum(1 for s, x, y in zip(ids, r_, n_) if s in U and y and not x)
        lu = sum(1 for s, x, y in zip(ids, r_, n_) if s in U and x and not y)
        return {"diff_records": round(float(np.mean(n_) - np.mean(r_)), 4), "gained_unique": gu, "lost_unique": lu, "mcnemar_p_unique": mcnemar_exact(lu, gu),
                "gained_records": sum(1 for x, y in zip(r_, n_) if y and not x), "lost_records": sum(1 for x, y in zip(r_, n_) if x and not y),
                **{u: paired_bootstrap(r_, n_, [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples) for u in ("duplicate_group", "class")}}

    hyp, pvals = {}, {}
    for h, new, ref, what in PRIMARY:
        if h == "H5":
            if not all(x in runs for x in ("A", "B", "C", "D0")):
                continue
            d = {s: (int(correct("C", s, "L2")) - int(correct("B", s, "L2"))) - (int(correct("D0", s, "L2")) - int(correct("A", s, "L2"))) for s in ids}
            p, lo, hi = bootstrap_p([d[s] for s in uniq], a.n_resamples)
            hyp[h] = {"what": what, "estimate_unique": round(float(np.mean([d[s] for s in uniq])), 4), "bootstrap_unique": [lo, hi], "p": p,
                      **{u: paired_bootstrap([0] * len(ids), [d[s] for s in ids], [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples)
                         for u in ("duplicate_group", "class")}}
        else:
            if new not in runs or ref not in runs:
                continue
            c = cmp(new, ref)
            hyp[h] = {"what": what, **c, "p": c["mcnemar_p_unique"]}
        pvals[h] = hyp[h]["p"]
    adj = holm(pvals)
    for h in hyp:
        hyp[h]["p_holm"] = adj[h]
        hyp[h]["significant"] = adj[h] < 0.05
    h4 = cmp("D0", "A") if "D0" in runs and "A" in runs else None
    secondary = {}
    if "C-B1" in runs and "C" in runs:
        secondary["S4 C(B1) - C"] = cmp("C-B1", "C")
    sens = {h: cmp(n, r, "L2T") for h, n, r, _ in PRIMARY if n and n in runs and r in runs}

    # ---- retrieval
    rk = {n: {r["sample_id"]: r for r in read_jsonl(cdir / "rankings" / f"{n}.jsonl")} for n in RETRIEVAL + [f"F-{v}" for v in ("K0", "N", "S", "K1", "K3", "K2")]}

    def grank(rows, s):
        rr = rows[s]["ranking"]
        return rr.index(gtt[s]) + 1 if gtt[s] in rr else None

    def rmetrics(n):
        ranks = {s: grank(rk[n], s) for s in ids}
        m = {f"R@{k}": round(float(np.mean([bool(ranks[s] and ranks[s] <= k) for s in ids])), 4) for k in KS}
        m["MRR"] = round(float(np.mean([1 / ranks[s] if ranks[s] else 0 for s in ids])), 4)
        bt = defaultdict(list)
        for s in ids:
            bt[gtt[s]].append(bool(ranks[s] and ranks[s] <= 5))
        m["macro_R@5"] = round(float(np.mean([np.mean(v) for v in bt.values()])), 4)
        m["unique_R@5"] = round(float(np.mean([bool(ranks[s] and ranks[s] <= 5) for s in uniq])), 4)
        m["unique_R@20"] = round(float(np.mean([bool(ranks[s] and ranks[s] <= 20) for s in uniq])), 4)
        return m, ranks

    rmet, rranks = {}, {}
    for n in rk:
        rmet[n], rranks[n] = rmetrics(n)

    def rcmp(new, ref, metric):
        if metric == "MRR":
            f = lambda n: [1 / rranks[n][s] if rranks[n][s] else 0.0 for s in ids]  # noqa: E731
        else:
            k = int(metric.split("@")[1])
            f = lambda n: [bool(rranks[n][s] and rranks[n][s] <= k) for s in ids]  # noqa: E731
        out = {u: paired_bootstrap(f(ref), f(new), [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples) for u in ("duplicate_group", "class")}
        if metric != "MRR":
            r_, n_ = f(ref), f(new)
            U = set(uniq)
            gu = sum(1 for s, x, y in zip(ids, r_, n_) if s in U and y and not x)
            lu = sum(1 for s, x, y in zip(ids, r_, n_) if s in U and x and not y)
            out.update(gained_unique=gu, lost_unique=lu, mcnemar_p_unique=mcnemar_exact(lu, gu))
        return out

    secondary.update({"S1 R14 - R12b R@5": rcmp("B0", "R12b", "R@5"), "S1 R14 - R12b R@20": rcmp("B0", "R12b", "R@20"),
                      "S1 R14 - R12b MRR": rcmp("B0", "R12b", "MRR"), "S2 B1 - R14 R@20": rcmp("B1", "B0", "R@20"),
                      "S3 N - K0 MRR": rcmp("N", "K0", "MRR"), "S3 K3 - N MRR": rcmp("K3", "N", "MRR"), "S3 K1 - K3 MRR": rcmp("K1", "K3", "MRR"),
                      "S3 K2 - K1 MRR": rcmp("K2", "K1", "MRR")})

    # ---- decision rules (section 6)
    dec = {}
    if "H6" in hyp and "D1" in runs and "A" in runs:
        d1a = cmp("D1", "A")
        dec["D1 becomes the default"] = bool(hyp["H6"]["significant"] and hyp["H6"]["diff_records"] > 0 and d1a["duplicate_group"]["ci_high"] >= 0)
        dec["D1 vs A (for the rule)"] = d1a["duplicate_group"]
    if "H3" in hyp:
        dec["report: KB v1 morphology text lowers recognition"] = bool(hyp["H3"]["significant"] and hyp["H3"]["diff_records"] < 0)
    if "H7" in hyp:
        dec["report: more candidates lower recognition"] = bool(hyp["H7"]["significant"] and hyp["H7"]["diff_records"] < 0)
    if h4:
        dec["report: images alone add to recognition (H4 lower bound > 0)"] = bool(h4["duplicate_group"]["ci_low"] > 0)

    rep = {"protocol": proto, "split": {"name": sl.get("name"), "n": len(ids), "unique_pairs": len(uniq)}, "evaluated_at": utc_now(),
           "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "runs": {k: rel_to_bench(d) for k, d in runs.items()},
           "excluded_runs": excluded, "scored_here": scored, "results": res, "primary": hyp, "H4": h4, "secondary": secondary,
           "sensitivity_L2T": sens, "decisions": dec, "retrieval": rmet, "bootstrap": {"n_resamples": a.n_resamples, "seed": 0},
           "evaluations": (previous or []) + [{"at": utc_now(), "reason": a.rerun_reason or "first evaluation",
                                                "git": (git_info() or {}).get("commit_sha")}]}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def markdown(rep: dict) -> str:
    ci = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"  # noqa: E731
    L = [f"# Confirmation on {rep['split']['name']} ({rep['split']['n']} records, {rep['split']['unique_pairs']} unique image pairs)", "",
         f"* protocol {rep['protocol']}", f"* evaluations {rep['evaluations']}", f"* scored here (runs made with --no-eval) {rep['scored_here']}", ""]
    L += ["## Primary family (Holm)", "", "| id | hypothesis | estimate (records) | 95% CI dup groups | unique +/- | p | p Holm | significant |", "|---|---|---|---|---|---|---|---|"]
    for h, x in rep["primary"].items():
        if h == "H5":
            L.append(f"| {h} | {x['what']} | {100 * x['duplicate_group']['diff']:+.1f} | {ci(x['duplicate_group'])} | - | {x['p']:.3g} | {x['p_holm']:.3g} | {x['significant']} |")
        else:
            L.append(f"| {h} | {x['what']} | {100 * x['diff_records']:+.1f} | {ci(x['duplicate_group'])} | +{x['gained_unique']}/-{x['lost_unique']} | {x['p']:.3g} | {x['p_holm']:.3g} | {x['significant']} |")
    if rep["H4"]:
        L += ["", f"* H4 D0 - A: {ci(rep['H4']['duplicate_group'])} (classes {ci(rep['H4']['class'])})"]
    L += ["", "## Decisions (section 6)", ""] + [f"* {k}: {v}" for k, v in rep["decisions"].items()]
    L += ["", "## Recognition", "", "| run | L1 | L2 | L3 | HEM | L2 unique | GT in cands | L2 given in | L2T |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep["results"].items():
        m, u = r["records"], r["unique_pairs"]
        L.append(f"| {k} | {pct(m['L1'])} | {pct(m['L2'])} | {pct(m['L3'])} | {pct(m['HEM'])} | {pct(u['L2'])} | {pct(m.get('gt_in_candidates'))} | {pct(m.get('L2_given_in'))} | {pct(m['L2T'])} |")
    L += ["", "## Retrieval", "", "| arm | R@1 | R@5 | R@20 | MRR | macro R@5 |", "|---|---|---|---|---|---|"]
    for n, m in rep["retrieval"].items():
        L.append(f"| {n} | {pct(m['R@1'])} | {pct(m['R@5'])} | {pct(m['R@20'])} | {m['MRR']:.3f} | {pct(m['macro_R@5'])} |")
    L += ["", "## Secondary (unadjusted)", ""] + [f"* {k}: {ci(v['duplicate_group'])}" + (f", unique +{v['gained_unique']}/-{v['lost_unique']} p={v['mcnemar_p_unique']:.3g}" if "gained_unique" in v else "")
                                                for k, v in rep["secondary"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
