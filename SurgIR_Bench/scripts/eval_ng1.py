#!/usr/bin/env python3
"""Next Generation phase 1 evaluation: small-set candidate comparison (dev_v2 only, exploratory; reads ground truth).

  python scripts/eval_ng1.py                      # -> reports/ng1_dev_v2.{md,json}

Methods, reported separately by output protocol (paired comparisons only within a protocol):
  candidate-restricted identification (the chosen candidate is rendered as the answer; L3 is always Unknown):
    Top1  the R14 top 1, no VLM
    P2    candidate-ID selection over the R14 top 5 (NG1P2)
    P3    pairwise comparison of the R14 top 5 (NG1P3)
  candidate-assisted open recognition (prompts/e4new_candidates_v1.yaml, names only):
    P0    R14 top 5 = phase-3 A1 (results/P3A), reused
    P1    R14 top 20 = phase-3 A20 (results/P3A20), reused
    P4    setwise: the group winners of the R14 top 20 (at most 4) (NG1P4)
    P5    P4 + the protected R14 top 1 (at most 5) (NG1P5)
Runs made with --no-eval are scored here first with the runner's own scorer. Every run must come from the .venv
environment on one GPU with the same torch / transformers versions.

Reports per method (124 records and 94 unique image pairs): L1 / L2 / L3 strict / HEM, type-level L2 (sensitivity),
coverage of the candidate pool and of the final compact set, L2 given the GT in / outside the final set, correct answers
outside the candidates, Unknown / invalid, per family, cost (fresh VLM calls, tokens, time); paired comparisons with
exact McNemar (records and unique pairs) and cluster-bootstrap intervals (duplicate groups, classes); the five extra
analyses of the phase (newly recalled GT ranks 6-20, top-5 GT lost, Unknown in groups without the GT, pairwise vs
selection, setwise vs top 20); pairwise and selection diagnostics. Everything here is exploratory.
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
from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, write_json  # noqa: E402
from surgir_bench.evaluation.evaluate import evaluate_run  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.normalization import load_aliases  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402
from surgir_bench.evaluation.scoring import class_signature, score_sample  # noqa: E402

RUNS = {"P0": ("P3A", "A", 5), "P1": ("P3A20", "A", 20), "P2": ("NG1P2", "P2", 5), "P3": ("NG1P3", "P3", 5),
        "P4": ("NG1P4", "P4", 20), "P5": ("NG1P5", "P5", 20)}
LABELS = {"Top1": "R14 top 1 (no VLM)", "P2": "P2 candidate-ID selection, top 5", "P3": "P3 pairwise comparison, top 5",
          "P0": "P0 open recognition, top 5", "P1": "P1 open recognition, top 20", "P4": "P4 setwise winners (<= 4)",
          "P5": "P5 setwise + protected top 1 (<= 5)"}
ID_METHODS, OPEN_METHODS = ("Top1", "P2", "P3"), ("P0", "P1", "P4", "P5")
PAIRS = [("P2", "Top1"), ("P3", "Top1"), ("P3", "P2"), ("P4", "P0"), ("P4", "P1"), ("P5", "P0"), ("P5", "P1"), ("P5", "P4")]
LEVELS = ("L1", "L2", "L3", "HEM", "L2T")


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
    ap.add_argument("--backend", default="local")
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--exp", nargs="*", default=[], help="override method=experiment id (e.g. P0=P3MockA for a pipeline check)")
    ap.add_argument("--env-kind", default="venv")
    ap.add_argument("--env-name", default=".venv")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--candidates", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng1_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    e4, p3 = _script("eval_e4new"), _script("eval_p3")
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    if protocol.is_test(sl.get("name"), sl_path):
        raise SystemExit("Next Generation phase 1 is dev_v2 only: test splits are never read")
    ids = sorted(sl["sample_ids"])
    idset = set(ids)
    exp = {k: v[0] for k, v in RUNS.items()} | dict(x.split("=", 1) for x in a.exp)
    base = resolve_path(a.results_root)
    env_req = (a.env_kind, a.env_name) if a.backend != "mock" else (None, None)

    # ---- runs (score --no-eval runs first, with the runner's scorer)
    scored = []
    for key in ("P2", "P3", "P4", "P5"):
        root = base / exp[key] / a.backend / a.model
        for d in sorted(root.glob("*")) if root.exists() else []:
            m = d / "experiment_metadata.json"
            if m.exists() and read_json(m).get("status") == "completed" and not (d / "evaluated_results.jsonl").exists():
                evaluate_run(d, resolve_path(a.benchmark_root), resolve_path(a.aliases))
                scored.append(rel_to_bench(d))
    runs, excluded, dev, issues = {}, [], {}, []
    for key, (_, cond, k) in RUNS.items():
        d, ex = e4.find_run(base / exp[key] / a.backend / a.model, cond, "B0", *env_req)
        excluded += [dict(x, method=key) for x in ex]
        if d is None:
            issues.append(f"{key}: no completed run under {exp[key]}")
            continue
        meta = read_json(d / "experiment_metadata.json")
        mp = meta.get("method_params") or {}
        if int(mp.get("pool", mp.get("top_k", 5))) != k:
            raise SystemExit(f"{key}: {rel_to_bench(d)} uses {mp.get('pool', mp.get('top_k'))} candidates, expected {k}")
        dev[key] = p3.devices(meta)
        if a.backend != "mock" and not dev[key]["single_device"]:
            raise SystemExit(f"{key}: {rel_to_bench(d)} ran on {dev[key]['devices']}; this phase uses one GPU")
        runs[key] = d
    if issues:
        raise SystemExit("not evaluated: " + "; ".join(issues))
    envs = {k: e4.run_env(read_json(d / "experiment_metadata.json")) for k, d in runs.items()}
    if len({(e["torch"], e["transformers"]) for e in envs.values()}) > 1:
        raise SystemExit(f"selected runs use different library versions: {envs}")
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    for k in runs:
        if set(ev[k]) != idset:
            raise SystemExit(f"run {k} does not cover the {len(ids)} dev samples")

    # ---- frozen R14 ranking, ground truth, KB names
    croot = resolve_path(a.candidates)
    cman = read_json(croot / "manifest.json")
    if sha256_file(croot / "B0" / "candidates.jsonl") != cman["generators"]["B0"]["output"]["sha256"]:
        raise SystemExit("the frozen R14 candidates do not match their manifest")
    ranking = {r["sample_id"]: r["ranking"] for r in read_jsonl(croot / "B0" / "candidates.jsonl")}
    for k in ("P2", "P3", "P4", "P5"):
        if (read_json(runs[k] / "experiment_metadata.json").get("method_params") or {}).get("candidates_sha256") != cman["generators"]["B0"]["output"]["sha256"]:
            raise SystemExit(f"{k} did not use the frozen R14 candidates")
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt_all.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    norm = e4.norm
    kbt = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    names_of = {t: {norm(n) for n in [r["canonical_name"], *r["verified_aliases"]]} for t, r in kbt.items()}
    l2_to_type, name_to_type = defaultdict(set), defaultdict(set)
    for r in gt_all.values():
        if cmap.get(r["class_id"]):
            l2_to_type[norm(r["L2"])].add(cmap[r["class_id"]])
    for t, ns in names_of.items():
        for n in ns:
            name_to_type[n].add(t)
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    rank = {s: (ranking[s].index(gtt[s]) + 1 if gtt[s] in ranking[s] else None) for s in ids}

    # ---- R14 top 1 (no VLM): the top candidate rendered like P2 and scored by the standard scorer
    al, classes = load_aliases(resolve_path(a.aliases)), class_signature(list(gt_all.values()))
    ev["Top1"] = {}
    for s in ids:
        t = kbt[ranking[s][0]]
        rec = {"status": "success", "raw_response": json.dumps({"L1": t["family_name"], "L2": t["canonical_name"], "L3": "Unknown"})}
        ev["Top1"][s] = score_sample(gt[s], rec, al, classes)
    methods = ["Top1", "P2", "P3", "P0", "P1", "P4", "P5"]

    def selected(k, s):                                    # the candidate a candidate-restricted method chose
        if k == "Top1":
            return ranking[s][0]
        c = pred[k][s].get("comparison") or {}
        return c.get("selected_type") if k == "P2" else c.get("winner_type")

    def pool(k, s):
        return ranking[s][: RUNS[k][2]] if k in RUNS else ranking[s][:1]

    def final_set(k, s):
        if k in ID_METHODS:
            return [selected(k, s)] if selected(k, s) else []
        if k in ("P0", "P1"):
            return ranking[s][: RUNS[k][2]]
        return (pred[k][s].get("comparison") or {}).get("final_set") or []

    def named_gt(k, s):
        return gtt[s] in names_of and norm((ev[k][s].get("prediction") or {}).get("L2")) in names_of[gtt[s]]

    def correct(k, s, lvl):
        r = ev[k][s]
        if lvl == "L2T":
            return bool(r["L2"]["correct"]) or named_gt(k, s)
        if lvl == "HEM":
            return bool(r["hierarchical_exact"])
        if lvl == "L3":
            return bool(r["L3"]["strict"]) if r["l3_evaluable"] else None
        return bool(r[lvl]["correct"])

    def ptype(k, s):
        if k in ID_METHODS:
            return selected(k, s)
        r = ev[k][s]
        for key in (norm(r["L2"].get("pred_vocab")), norm((r.get("prediction") or {}).get("L2"))):
            ts = l2_to_type.get(key) or name_to_type.get(key)
            if ts and len(ts) == 1:
                return next(iter(ts))
        return None

    # ---- per-method results
    res = {}
    for k in methods:
        out = {"label": LABELS[k], "protocol": "identification" if k in ID_METHODS else "open recognition",
               "run": rel_to_bench(runs[k]) if k in runs else None, "env": envs.get(k), "devices": dev.get(k)}
        for subset, keep in (("all", ids), ("unique_pairs", uniq)):
            m = {lvl: rate(correct(k, s, lvl) for s in keep) for lvl in LEVELS}
            m["L3_n"] = sum(1 for s in keep if ev[k][s]["l3_evaluable"])
            fs = {s: final_set(k, s) for s in keep}
            inn = [s for s in keep if gtt[s] in fs[s]]
            out_ = [s for s in keep if gtt[s] not in fs[s]]
            m.update({"pool": RUNS[k][2] if k in RUNS else 1, "pool_coverage": rate(gtt[s] in pool(k, s) for s in keep),
                      "final_coverage": rate(gtt[s] in fs[s] for s in keep), "final_size_mean": rate(len(fs[s]) for s in keep),
                      "n_in_final": len(inn), "L2_given_in_final": rate(correct(k, s, "L2") for s in inn),
                      "L2_given_out_final": rate(correct(k, s, "L2") for s in out_),
                      "correct_outside_candidates": sum(1 for s in keep if correct(k, s, "L2") and ptype(k, s) not in fs[s]),
                      "unknown": rate(bool(ev[k][s]["L2"]["unknown"]) for s in keep), "invalid": rate(not ev[k][s]["valid"] for s in keep)})
            out[subset] = m
        pf = defaultdict(lambda: [0, 0])
        for s in ids:
            pf[gt[s]["L1"]][0] += 1
            pf[gt[s]["L1"]][1] += correct(k, s, "L2")
        out["L2_per_family"] = {f: f"{x[1]}/{x[0]}" for f, x in sorted(pf.items(), key=lambda kv: -kv[1][0])}
        if k in runs:
            pr = pred[k]
            if k in ("P0", "P1"):
                calls = [pr[s] for s in ids if pr[s].get("vlm_call")]
                fresh = [{"kind": "open", "input_tokens": c.get("input_tokens"), "output_tokens": c.get("output_tokens"),
                          "latency_ms": c.get("latency_ms")} for c in calls]
                hits = len(ids) - len(calls)
            else:
                every = [c for s in ids for c in pr[s].get("calls") or []]
                fresh, hits = [c for c in every if not c["hit"]], sum(c["hit"] for c in every)
            kinds = Counter("pair" if c["kind"].startswith("pair") else c["kind"] for c in fresh)
            out["cost"] = {"vlm_calls": len(fresh), "cache_hits": hits, "calls_by_kind": dict(sorted(kinds.items())),
                           "input_tokens": int(sum(c.get("input_tokens") or 0 for c in fresh)),
                           "output_tokens": int(sum(c.get("output_tokens") or 0 for c in fresh)),
                           "inference_s": round(sum(c.get("latency_ms") or 0 for c in fresh) / 1000, 1)}
        res[k] = out

    # ---- paired comparisons within a protocol
    def compare(new, ref, lvl):
        r_ = [correct(ref, s, lvl) for s in ids]
        n_ = [correct(new, s, lvl) for s in ids]
        g = [s for s, x, y in zip(ids, r_, n_) if y and not x]
        lo = [s for s, x, y in zip(ids, r_, n_) if x and not y]
        us = set(uniq)
        gu, lu = [s for s in g if s in us], [s for s in lo if s in us]
        return {"diff": round(float(np.mean(n_) - np.mean(r_)), 6), "gained": len(g), "lost": len(lo),
                "mcnemar_p_records": float(f"{mcnemar_exact(len(lo), len(g)):.4g}"), "gained_unique": len(gu), "lost_unique": len(lu),
                "mcnemar_p_unique_pairs": float(f"{mcnemar_exact(len(lu), len(gu)):.4g}"),
                **{u: paired_bootstrap(r_, n_, [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples) for u in ("duplicate_group", "class")},
                "recovered": g, "degraded": lo}

    comps = {f"{n} vs {r}": {lvl: compare(n, r, lvl) for lvl in (("L2", "L2T") if n in ID_METHODS else ("L1", "L2", "HEM", "L2T"))}
             for n, r in PAIRS}

    # ---- extra analyses
    top5 = [s for s in ids if rank[s] and rank[s] <= 5]
    late = [s for s in ids if rank[s] and 5 < rank[s] <= 20]
    p0_right = [s for s in top5 if correct("P0", s, "L2")]
    extra = {"gt_rank_counts": {"top5": len(top5), "rank_6_20": len(late), "beyond_20": sum(1 for s in ids if not rank[s] or rank[s] > 20)}}
    extra["1_newly_recalled_rank_6_20"] = {
        k: {"in_final_set": sum(gtt[s] in final_set(k, s) for s in late), "L2_correct": sum(correct(k, s, "L2") for s in late),
            "L2T_correct": sum(correct(k, s, "L2T") for s in late)} for k in ("P0", "P1", "P4", "P5")}
    extra["2_top5_gt_lost"] = {
        k: {"gt_lost_from_final_set": sum(gtt[s] not in final_set(k, s) for s in top5), "L2_correct": sum(correct(k, s, "L2") for s in top5),
            "P0_correct_degraded": sum(not correct(k, s, "L2") for s in p0_right), "P0_correct": len(p0_right)}
        for k in ("P0", "P1", "P2", "P3", "P4", "P5")}
    extra["3_groups"] = groups_analysis(pred, ids, uniq, gtt)
    extra["4_pairwise_vs_selection"] = {
        "P2_picks_gt_when_in_top5": sum(selected("P2", s) == gtt[s] for s in top5),
        "P3_picks_gt_when_in_top5": sum(selected("P3", s) == gtt[s] for s in top5),
        "Top1_is_gt_when_in_top5": sum(ranking[s][0] == gtt[s] for s in top5), "n_top5": len(top5),
        "P2_unknown_when_in_top5": sum((pred["P2"][s]["comparison"].get("answer") or {}).get("status") == "unknown" for s in top5),
        "P2_unknown_when_not_in_top5": sum((pred["P2"][s]["comparison"].get("answer") or {}).get("status") == "unknown" for s in ids if s not in top5),
        "n_not_top5": len(ids) - len(top5),
        "agreement_P2_P3": sum(selected("P2", s) == selected("P3", s) for s in ids),
        "P3_keeps_R14_top1": sum(selected("P3", s) == ranking[s][0] for s in ids), "n": len(ids)}
    extra["5_setwise_vs_top20"] = {k: comps[k]["L2"] | {"recovered": len(comps[k]["L2"]["recovered"]), "degraded": len(comps[k]["L2"]["degraded"])}
                                   for k in ("P4 vs P1", "P5 vs P1")}
    # added after the runs (descriptive): split by whether all four groups answered Unknown, a split made by the model's own
    # group answers (no GT); on the fallback records the P4 / P5 final call has the P0 input
    fb = [s for s in ids if (pred["P4"][s].get("comparison") or {}).get("fallback")]
    extra["5_by_fallback"] = {
        name: {"n": len(sub), "gt_rank": dict(sorted(Counter("top5" if rank[s] and rank[s] <= 5 else "6-20" if rank[s] and rank[s] <= 20
                                                             else ">20" for s in sub).items())),
               **{f"{k}_L2": sum(correct(k, s, "L2") for s in sub) for k in ("P0", "P1", "P4", "P5")},
               **({"P4_raw_identical_to_P0": sum((pred["P4"][s].get("raw_response") or "").strip() == (pred["P0"][s].get("raw_response") or "").strip()
                                                 for s in sub)} if name == "all groups Unknown (fallback to the P0 input)" else {})}
        for name, sub in (("all groups Unknown (fallback to the P0 input)", fb), ("at least one group winner", [s for s in ids if s not in fb]))}
    extra["name_generation_vs_discrimination"] = {     # descriptive, across protocols, GT in the top 5
        "n_top5": len(top5), "P0_L2": sum(correct("P0", s, "L2") for s in top5), "P0_L2T": sum(correct("P0", s, "L2T") for s in top5),
        "P0_answer_is_a_candidate": sum(ptype("P0", s) in ranking[s][:5] for s in top5),
        "P2_picks_gt": sum(selected("P2", s) == gtt[s] for s in top5), "P2_L2": sum(correct("P2", s, "L2") for s in top5),
        "same_type_P0_P2": sum(ptype("P0", s) is not None and ptype("P0", s) == selected("P2", s) for s in top5)}
    diag = {"P2": selection_diag(pred["P2"], uniq, gtt, ranking), "P3": pairwise_diag(pred["P3"], uniq, gtt)}
    setwise = {k: {"final_size": dict(sorted(Counter(len(final_set(k, s)) for s in ids).items())),
                   "fallback_top5": sum(bool((pred[k][s].get("comparison") or {}).get("fallback")) for s in ids),
                   "protected_top1_added": sum(not pred[k][s]["comparison"].get("fallback") and ranking[s][0] not in (pred[k][s]["comparison"].get("winners") or [])
                                               for s in ids) if k == "P5" else None,
                   "group_calls_served_by_cache": sum(c["hit"] for s in ids for c in pred[k][s].get("calls") or [] if c["kind"].startswith("group")),
                   "group_calls_fresh": sum(not c["hit"] for s in ids for c in pred[k][s].get("calls") or [] if c["kind"].startswith("group"))}
               for k in ("P4", "P5")}

    rep = {"phase": "Next Generation phase 1: small-set candidate comparison", "split": sl.get("name"), "n_samples": len(ids),
           "n_unique_pairs": len(uniq), "exploratory": True, "runs": {k: rel_to_bench(d) for k, d in runs.items()}, "scored_here": scored,
           "excluded_runs": excluded, "results": res, "comparisons": comps, "extra": extra, "diagnostics": diag, "setwise": setwise,
           "gt_types": gtt, "gt_rank": rank, "candidates_sha256": cman["generators"]["B0"]["output"]["sha256"],
           "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "bootstrap": {"n_resamples": a.n_resamples, "seed": 0},
           "backend": a.backend, "model": a.model}
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def groups_analysis(pred, ids, uniq, gtt) -> dict:
    """Per group of P4: with the GT in the group, how often the model picks it, another candidate, Unknown or nothing usable;
    without the GT, how often it answers Unknown (correct rejection) or still names a winner."""
    out = {}
    for subset, keep in (("all", ids), ("unique_pairs", uniq)):
        rows = defaultdict(Counter)
        for s in keep:
            for g in pred["P4"][s]["comparison"]["groups"]:
                has = gtt[s] in g["types"]
                st = g["answer"]["status"]
                tag = ("gt" if g["winner"] == gtt[s] else "other") if st == "ok" else st
                rows[f"group {g['group']}"][("with_gt " if has else "without_gt ") + tag] += 1
                rows["all groups"][("with_gt " if has else "without_gt ") + tag] += 1
        out[subset] = {k: dict(sorted(v.items())) for k, v in rows.items()}
    return out


def selection_diag(pr, uniq, gtt, ranking) -> dict:
    st = Counter((pr[s]["comparison"].get("answer") or {}).get("status") for s in uniq)
    ch = Counter(pr[s]["comparison"].get("answer", {}).get("choice") for s in uniq if pr[s]["comparison"].get("answer", {}).get("status") == "ok")
    return {"unit": "unique image pairs", "answers": dict(st), "chosen_rank": dict(sorted(ch.items())),
            "gt_in_top5": sum(gtt[s] in ranking[s][:5] for s in uniq)}


def pairwise_diag(pr, uniq, gtt) -> dict:
    ans, sw, n_cyc, cyc, fb, ties, gt_pairs = Counter(), Counter(), 0, 0, 0, 0, Counter()
    for s in uniq:
        c = pr[s]["comparison"]
        types = c["types"]
        fb += bool(c["prior_fallback"])
        ties += bool(c["tie_broken_by_rank"])
        n_cyc += c["cycles"] > 0
        cyc += c["cycles"]
        for p in c["pairs"]:
            ans[p["answer"] or "invalid"] += 1
            if gtt[s] in (types[p["i"]], types[p["j"]]):
                win = {"A": types[p["i"]], "B": types[p["j"]]}.get(p["answer"])
                gt_pairs["gt wins" if win == gtt[s] else "gt loses" if win else (p["answer"] or "invalid")] += 1
            if "swapped_answer" in p:
                sw["pairs"] += 1
                sw["consistent"] += p["consistent"]
                sw["decisive_flip"] += p["decisive_flip"]
                sw["swapped " + (p["swapped_answer"] or "invalid")] += 1
                sw["fixed " + (p["answer"] or "invalid")] += 1
    total = sum(ans.values())
    decisive = ans["A"] + ans["B"]
    return {"unit": "unique image pairs", "n_samples": len(uniq), "comparisons": total, "answers": dict(ans),
            "decisive_share": round(decisive / total, 4) if total else None,
            "A_share_of_decisive (A = better R14 rank)": round(ans["A"] / decisive, 4) if decisive else None,
            "prior_fallback_samples": fb, "tie_samples": ties, "samples_with_cycles": n_cyc, "cycles": cyc,
            "pairs_with_gt": dict(gt_pairs), "swap_check": dict(sw),
            "swap_samples": sum(1 for s in uniq if pr[s]["comparison"].get("swap_checked"))}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def pv(p):
    return "< 1e-4" if p < 1e-4 else f"{p:.3g}"


def markdown(rep: dict) -> str:
    R = rep["results"]
    ci = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"  # noqa: E731
    L = [f"# Next Generation phase 1: small-set candidate comparison ({rep['split']}, {rep['n_samples']} records, "
         f"{rep['n_unique_pairs']} unique image pairs) - exploratory", "",
         f"* runs: {rep['runs']}", f"* scored here: {rep['scored_here']}", f"* GT rank in R14: {rep['extra']['gt_rank_counts']}", ""]
    for proto, keys in (("Candidate-restricted identification (L3 is always Unknown)", ID_METHODS), ("Candidate-assisted open recognition", OPEN_METHODS)):
        L += [f"## {proto}", "", "| method | L1 | L2 | L3 | HEM | L2T | L2 unique | pool cov. | final cov. | final size | L2 in final | L2 out | correct outside | Unknown | invalid |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in keys:
            m, u = R[k]["all"], R[k]["unique_pairs"]
            L.append(f"| {R[k]['label']} | {pct(m['L1'])} | {pct(m['L2'])} | {pct(m['L3'])} | {pct(m['HEM'])} | {pct(m['L2T'])} | {pct(u['L2'])} | "
                     f"{pct(m['pool_coverage'])} | {pct(m['final_coverage'])} | {m['final_size_mean']:.2f} | {pct(m['L2_given_in_final'])} | "
                     f"{pct(m['L2_given_out_final'])} | {m['correct_outside_candidates']} | {pct(m['unknown'])} | {pct(m['invalid'])} |")
        L.append("")
    L += ["## Paired comparisons (exploratory, unadjusted)", "", "| comparison | level | diff [dup groups] | classes | +/- records (p) | +/- unique (p) |", "|---|---|---|---|---|---|"]
    for name, c in rep["comparisons"].items():
        for lvl, x in c.items():
            L.append(f"| {name} | {lvl} | {ci(x['duplicate_group'])} | [{100 * x['class']['ci_low']:+.1f}, {100 * x['class']['ci_high']:+.1f}] | "
                     f"+{x['gained']}/-{x['lost']} ({pv(x['mcnemar_p_records'])}) | +{x['gained_unique']}/-{x['lost_unique']} ({pv(x['mcnemar_p_unique_pairs'])}) |")
    L += ["", "## Extra analyses", ""] + [f"* {k}: {json.dumps(v)}" for k, v in rep["extra"].items() if k != "5_setwise_vs_top20"]
    L += ["", "## Diagnostics", ""] + [f"* {k}: {json.dumps(v)}" for k, v in rep["diagnostics"].items()]
    L += [f"* setwise {k}: {json.dumps(v)}" for k, v in rep["setwise"].items()]
    L += ["", "## Per family L2", "", "| method | " + " | ".join(R["P0"]["L2_per_family"]) + " |", "|---|" + "---|" * len(R["P0"]["L2_per_family"])]
    for k, r in R.items():
        L.append(f"| {k} | " + " | ".join(r["L2_per_family"].get(f, "-") for f in R["P0"]["L2_per_family"]) + " |")
    L += ["", "## Cost", "", "| method | VLM calls | cache hits | by kind | input tokens | output tokens | inference |", "|---|---|---|---|---|---|---|"]
    for k, r in R.items():
        if r.get("cost"):
            c = r["cost"]
            L.append(f"| {k} | {c['vlm_calls']} | {c['cache_hits']} | {c['calls_by_kind']} | {c['input_tokens']:,} | {c['output_tokens']:,} | {c['inference_s']} s |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
