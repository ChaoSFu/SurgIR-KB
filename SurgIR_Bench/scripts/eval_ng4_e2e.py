#!/usr/bin/env python3
"""Next Generation phase 4, experiment A: end-to-end recognition with the H2 candidates vs P0 (dev_v2 only, exploratory).

  python scripts/eval_ng4_e2e.py          # after the NG4H2 run is synced back (and NG4H3 / NG4H4 when they ran)

P0 is the phase-3 run P3A (R14 top 5, condition A = names). NG4H2 changes one thing only: the candidates and their order
come from H2. Both runs must use the same model, prompt, condition, top 5, single GPU and library versions; each run's
candidates must match its frozen generator. Correctness is the standard scorer's (runs without evaluated_results.jsonl
are scored here first with the runner's scorer); L2T = L2 correct or the answer names the GT KB type.

Reports, on 124 records and 94 unique pairs: L1, L2, L2T, L3 strict (evaluable records), HEM; L2 with the GT inside /
outside the candidate set; answers right outside the candidates; the 8 GT that H2 brought into the top 5; P0-correct
records that degrade; records whose top 5 is identical / the same set in another order / a different set; L2 per GT
family; paired comparisons against P0 (exact McNemar on records and unique pairs; duplicate-group and class bootstrap).
The main comparison is the L2 difference against P0. A family-accuracy gain alone is never a recognition gain.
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

from surgir_bench import protocol  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.evaluate import evaluate_run  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402

LEVELS = ("L1", "L2", "L2T", "L3", "HEM")
RUNS = {"P0": ("P3A", "B0"), "H2": ("NG4H2", "H2"), "H3": ("NG4H3", "H3"), "H4": ("NG4H4", "H4")}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rate(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 6) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--candidates", default="retrieval/candidates_ng4_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--ng3-report", default="reports/ng3_hierarchy_dev_v2.json")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng4_e2e_dev_v2.md")
    a = ap.parse_args()
    e4, p3 = _script("eval_e4new"), _script("eval_p3")
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    if protocol.is_test(sl.get("name"), sl_path):
        raise SystemExit("Next Generation phase 4 is dev_v2 only: test splits are never read")
    ids = sorted(sl["sample_ids"])
    idset = set(ids)
    base = resolve_path(a.results_root)
    cman = read_json(resolve_path(a.candidates) / "manifest.json")

    # ---- runs (score --no-eval runs first)
    scored, runs, meta = [], {}, {}
    for key, (exp, gen) in RUNS.items():
        root = base / exp / "local" / a.model
        for d in sorted(root.glob("*")) if root.exists() else []:
            m = d / "experiment_metadata.json"
            if m.exists() and read_json(m).get("status") == "completed" and not (d / "evaluated_results.jsonl").exists():
                evaluate_run(d, resolve_path(a.benchmark_root), resolve_path(a.aliases))
                scored.append(rel_to_bench(d))
        d, _ = e4.find_run(root, "A", gen, "venv", ".venv")
        if d is None:
            if key in ("P0", "H2"):
                raise SystemExit(f"not evaluated: no completed {exp} run (condition A, generator {gen}) in .venv")
            continue
        md = read_json(d / "experiment_metadata.json")
        mp = md.get("method_params") or {}
        if int(mp.get("top_k", 0)) != 5 or mp.get("knowledge") != "names":
            raise SystemExit(f"{key}: {rel_to_bench(d)} is not condition A with the top 5")
        if not p3.devices(md)["single_device"]:
            raise SystemExit(f"{key}: {rel_to_bench(d)} did not run on one GPU")
        want = cman["generators"][gen]["output"]["sha256"]
        if mp.get("candidates_sha256") != want:
            raise SystemExit(f"{key}: {rel_to_bench(d)} used other candidates than the frozen generator {gen}")
        runs[key], meta[key] = d, md
    envs = {k: e4.run_env(m) for k, m in meta.items()}
    if len({(e["torch"], e["transformers"]) for e in envs.values()}) > 1:
        raise SystemExit(f"the runs use different library versions: {envs}")
    if len({m["prompt"]["sha256"] for m in meta.values()}) > 1 or len({json.dumps(m.get("generation"), sort_keys=True) for m in meta.values()}) > 1:
        raise SystemExit("the runs use different prompts or decoding")
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    for k in runs:
        if set(ev[k]) != idset:
            raise SystemExit(f"run {k} does not cover the {len(ids)} dev samples")

    # ---- GT (dev rows only), KB names, candidates
    from surgir_bench.evaluation.ground_truth import load_ground_truth
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    rows, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: rows[s] for s in ids}
    del rows
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    kbt = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    norm = e4.norm
    names_of = {t: {norm(n) for n in [r["canonical_name"], *r["verified_aliases"]]} for t, r in kbt.items()}
    l2_to_type, name_to_type = defaultdict(set), defaultdict(set)
    for r in gt.values():
        if cmap.get(r["class_id"]):
            l2_to_type[norm(r["L2"])].add(cmap[r["class_id"]])
    for t, ns in names_of.items():
        for n in ns:
            name_to_type[n].add(t)
    cand = {}
    for k in runs:
        gen = RUNS[k][1]
        cand[k] = {r["sample_id"]: r["ranking"][:5] for r in read_jsonl(resolve_path(a.candidates) / gen / "candidates.jsonl")}
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]

    def correct(k, s, lvl):
        r = ev[k][s]
        if lvl == "L2T":
            return bool(r["L2"]["correct"]) or norm((r.get("prediction") or {}).get("L2")) in names_of.get(gtt[s], set())
        if lvl == "HEM":
            return bool(r["hierarchical_exact"])
        if lvl == "L3":
            return bool(r["L3"]["strict"]) if r["l3_evaluable"] else None
        return bool(r[lvl]["correct"])

    def ptype(k, s):
        r = ev[k][s]
        for key in (norm(r["L2"].get("pred_vocab")), norm((r.get("prediction") or {}).get("L2"))):
            ts = l2_to_type.get(key) or name_to_type.get(key)
            if ts and len(ts) == 1:
                return next(iter(ts))
        return None

    res = {}
    for k in runs:
        out = {"run": rel_to_bench(runs[k]), "generator": RUNS[k][1], "env": envs[k]}
        for subset, keep in (("records", ids), ("unique_pairs", uniq)):
            m = {lvl: rate(correct(k, s, lvl) for s in keep) for lvl in LEVELS}
            m["L3_n"] = sum(1 for s in keep if ev[k][s]["l3_evaluable"])
            inn = [s for s in keep if gtt[s] in cand[k][s]]
            outs = [s for s in keep if gtt[s] not in cand[k][s]]
            m.update({"gt_in_candidates": rate(gtt[s] in cand[k][s] for s in keep), "L2_given_in": rate(correct(k, s, "L2") for s in inn),
                      "L2_given_out": rate(correct(k, s, "L2") for s in outs), "n_in": len(inn),
                      "correct_outside_candidates": sum(1 for s in keep if correct(k, s, "L2") and ptype(k, s) not in cand[k][s]),
                      "unknown": rate(bool(ev[k][s]["L2"]["unknown"]) for s in keep), "invalid": rate(not ev[k][s]["valid"] for s in keep)})
            out[subset] = m
        pf = defaultdict(lambda: [0, 0])
        for s in ids:
            pf[gt[s]["L1"]][0] += 1
            pf[gt[s]["L1"]][1] += correct(k, s, "L2")
        out["L2_per_family"] = {f: f"{x[1]}/{x[0]}" for f, x in sorted(pf.items(), key=lambda kv: -kv[1][0])}
        calls = [pred[k][s] for s in ids if pred[k][s].get("vlm_call")]
        out["cost"] = {"vlm_calls": len(calls), "cache_hits": len(ids) - len(calls), "input_tokens": int(sum(c.get("input_tokens") or 0 for c in calls)),
                       "output_tokens": int(sum(c.get("output_tokens") or 0 for c in calls)), "inference_s": round(sum(c.get("latency_ms") or 0 for c in calls) / 1000, 1)}
        res[k] = out

    def compare(new, lvl):
        r_ = [correct("P0", s, lvl) for s in ids]
        n_ = [correct(new, s, lvl) for s in ids]
        keep = [i for i, (x, y) in enumerate(zip(r_, n_)) if x is not None and y is not None]
        r_, n_, kid = [r_[i] for i in keep], [n_[i] for i in keep], [ids[i] for i in keep]
        g = [s for s, x, y in zip(kid, r_, n_) if y and not x]
        lo = [s for s, x, y in zip(kid, r_, n_) if x and not y]
        us = set(uniq)
        gu, lu = [s for s in g if s in us], [s for s in lo if s in us]
        return {"diff": round(float(np.mean(n_) - np.mean(r_)), 6), "gained": len(g), "lost": len(lo), "mcnemar_p_records": float(f"{mcnemar_exact(len(lo), len(g)):.4g}"),
                "gained_unique": len(gu), "lost_unique": len(lu), "mcnemar_p_unique_pairs": float(f"{mcnemar_exact(len(lu), len(gu)):.4g}"),
                **{u: (lambda b: [round(b["ci_low"], 4), round(b["ci_high"], 4)])(paired_bootstrap(r_, n_, [cluster_key(gt[s], u) for s in kid], n_resamples=a.n_resamples))
                   for u in ("duplicate_group", "class")}, "recovered": g, "degraded": lo}

    comps = {f"{k} vs P0": {lvl: compare(k, lvl) for lvl in ("L1", "L2", "L2T", "HEM")} for k in runs if k != "P0"}
    ng3 = read_json(resolve_path(a.ng3_report))
    new8 = ng3["recovery"]["H2"]["into_top5_ids"]
    p0_right = [s for s in ids if correct("P0", s, "L2")]
    extra = {}
    for k in runs:
        if k == "P0":
            continue
        kind = {s: "identical top 5" if cand[k][s] == cand["P0"][s] else "same set, new order" if set(cand[k][s]) == set(cand["P0"][s]) else "different set"
                for s in ids}
        sub = {}
        for c in ("identical top 5", "same set, new order", "different set"):
            ss = [s for s in ids if kind[s] == c]
            sub[c] = {"n": len(ss), "P0_L2": sum(correct("P0", s, "L2") for s in ss), f"{k}_L2": sum(correct(k, s, "L2") for s in ss),
                      "same_answer": sum((ev[k][s].get("prediction") or {}) == (ev["P0"][s].get("prediction") or {}) for s in ss),
                      "cache_hits": sum(not pred[k][s].get("vlm_call") for s in ss)}
        extra[k] = {"by_top5_change": sub, "P0_correct": len(p0_right), "P0_correct_degraded": sum(not correct(k, s, "L2") for s in p0_right),
                    "new_gt_in_top5" if k == "H2" else "h2_new_gt": {"n": len(new8), "L2_correct": sum(correct(k, s, "L2") for s in new8),
                                                                    "L2T_correct": sum(correct(k, s, "L2T") for s in new8),
                                                                    "P0_L2_correct": sum(correct("P0", s, "L2") for s in new8), "ids": new8}}
    # added after the runs (descriptive): where the GT sits in the candidate list, and how many same-family competitors
    fam = {t: r["family"] for t, r in kbt.items()}
    post = {}
    for k in runs:
        pos = defaultdict(lambda: [0, 0])
        for s in ids:
            p = str(cand[k][s].index(gtt[s]) + 1) if gtt[s] in cand[k][s] else "out"
            pos[p][1] += 1
            pos[p][0] += correct(k, s, "L2")
        gin = [s for s in ids if gtt[s] in cand[k][s]]
        post[k] = {"L2_by_gt_position": {p: f"{c}/{n}" for p, (c, n) in sorted(pos.items())},
                   "distinct_families_in_top5": round(float(np.mean([len({fam[t] for t in cand[k][s]}) for s in ids])), 3),
                   "same_family_competitors_of_gt": round(float(np.mean([sum(fam[t] == fam[gtt[s]] for t in cand[k][s] if t != gtt[s]) for s in gin])), 3)}
        if k != "P0":
            mv = Counter()
            for s in comps[f"{k} vs P0"]["L2"]["degraded"]:
                a_, b_ = (cand["P0"][s].index(gtt[s]) + 1 if gtt[s] in cand["P0"][s] else 9), (cand[k][s].index(gtt[s]) + 1 if gtt[s] in cand[k][s] else 9)
                mv["gt_lower" if b_ > a_ else "gt_same_position" if a_ == b_ else "gt_higher"] += 1
            post[k]["degraded_gt_position_change"] = dict(mv)
    for k in extra:
        extra[k]["post_hoc"] = post[k]
    extra["P0_post_hoc"] = post["P0"]
    rep = {"phase": "Next Generation phase 4, experiment A: end-to-end recognition with the H2 candidates", "split": sl.get("name"), "exploratory": True,
           "created_at": utc_now(), "n_records": len(ids), "n_unique_pairs": len(uniq), "runs": {k: rel_to_bench(d) for k, d in runs.items()},
           "scored_here": scored, "results": res, "comparisons": comps, "analyses": extra, "candidates_manifest_sha256": sha256_file(resolve_path(a.candidates) / "manifest.json"),
           "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    return 0


def markdown(rep: dict) -> str:
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = [f"# {rep['phase']} ({rep['split']}, exploratory)", "", f"* runs: {rep['runs']}; scored here: {rep['scored_here']}", "",
         "| run | set | L1 | L2 | L2T | L3 strict | HEM | GT in top 5 | L2 GT in | L2 GT out | right outside | Unknown |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep["results"].items():
        for unit in ("records", "unique_pairs"):
            m = r[unit]
            L.append(f"| {k} | {unit} | {pct(m['L1'])} | {pct(m['L2'])} | {pct(m['L2T'])} | {pct(m['L3'])} | {pct(m['HEM'])} | {pct(m['gt_in_candidates'])} | "
                     f"{pct(m['L2_given_in'])} | {pct(m['L2_given_out'])} | {m['correct_outside_candidates']} | {pct(m['unknown'])} |")
    L += ["", "| comparison | level | diff | +/- records (p) | +/- unique (p) | CI dup groups | CI classes |", "|---|---|---|---|---|---|---|"]
    for c, d in rep["comparisons"].items():
        for lvl, x in d.items():
            L.append(f"| {c} | {lvl} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p_records']:.3g}) | +{x['gained_unique']}/-{x['lost_unique']} "
                     f"({x['mcnemar_p_unique_pairs']:.3g}) | [{x['duplicate_group'][0] * 100:+.1f}, {x['duplicate_group'][1] * 100:+.1f}] | "
                     f"[{x['class'][0] * 100:+.1f}, {x['class'][1] * 100:+.1f}] |")
    L += ["", f"* analyses: {json.dumps(rep['analyses'])}", f"* L2 per family: {json.dumps({k: r['L2_per_family'] for k, r in rep['results'].items()})}",
          f"* cost: {json.dumps({k: r['cost'] for k, r in rep['results'].items()})}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
