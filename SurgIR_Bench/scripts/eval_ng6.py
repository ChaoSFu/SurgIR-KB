#!/usr/bin/env python3
"""Next Generation phase 6B / 6C: controlled thinking and visual references, replicate-aware evaluation (dev_v2 only).

  python scripts/eval_ng6.py                     # after the NG6T<c>R<k> API runs (k = 1, 2, 3) are synced back
  python scripts/eval_ng6.py --prefix NG6Mock --backend mock --out reports/ng6_mock_pipeline_check.md --page reports/ng6_mock_cases.html

Conditions (qwen4-max, temperature 0, 8192 output tokens, prompt e4new_candidates_v1, top 5; only the listed factor moves):
  T0 R14 off   T1 R14 on   T2 H4 off   T3 H4 on   T4 R14 + D0 references off   T5 R14 + D0 references on
Each condition has three replicates (seed 1001 / 2002 / 3003, own cache namespace). 6B needs T0-T3 x 3; 6C (T4 / T5) is
reported as blocked when none of its runs exists. Scoring: the separate dev ground truth with the standard scorer.

Statistics (fixed before the runs). The unit is the record: its correctness is averaged over the three replicates
(0, 1/3, 2/3, 1). Effects are paired differences of these means; interactions are differences of effects, per record:
  6B: hierarchy off T2-T0, hierarchy on T3-T1, thinking with R14 T1-T0, thinking with H4 T3-T2,
      reasoning x hierarchy (T3-T1)-(T2-T0)
  6C: visual off T4-T0, visual on T5-T1, reasoning x visual (T5-T1)-(T4-T0)
95% intervals by resampling duplicate image groups (all conditions and replicates of a record move together; 10,000,
seed 0), class resampling as sensitivity, two-sided bootstrap p (resolution 1e-4). Holm within each phase's primary
set: 6B {hierarchy on, reasoning x hierarchy}; 6C {visual off, visual on, reasoning x visual}. Each replicate's own
effect is reported to check that the direction is stable. Replicates are never pooled as independent samples and no
McNemar test is applied to averaged correctness.
"""
from __future__ import annotations

import argparse
import base64
import html
import importlib.util
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.dev_gt import load_dev_gt, score_run  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key  # noqa: E402

COND = {"T0": ("B0", "names", False), "T1": ("B0", "names", True), "T2": ("H4", "names", False), "T3": ("H4", "names", True),
        "T4": ("B0", "names_image", False), "T5": ("B0", "names_image", True)}
REPS = {1: 1001, 2: 2002, 3: 3003}
EFFECTS = {"hierarchy_off (T2-T0)": (("T2", 1), ("T0", -1)), "hierarchy_on (T3-T1)": (("T3", 1), ("T1", -1)),
           "thinking_R14 (T1-T0)": (("T1", 1), ("T0", -1)), "thinking_H4 (T3-T2)": (("T3", 1), ("T2", -1)),
           "reasoning_x_hierarchy ((T3-T1)-(T2-T0))": (("T3", 1), ("T1", -1), ("T2", -1), ("T0", 1)),
           "visual_off (T4-T0)": (("T4", 1), ("T0", -1)), "visual_on (T5-T1)": (("T5", 1), ("T1", -1)),
           "reasoning_x_visual ((T5-T1)-(T4-T0))": (("T5", 1), ("T1", -1), ("T4", -1), ("T0", 1))}
PRIMARY = {"6B": ("hierarchy_on (T3-T1)", "reasoning_x_hierarchy ((T3-T1)-(T2-T0))"),
           "6C": ("visual_off (T4-T0)", "visual_on (T5-T1)", "reasoning_x_visual ((T5-T1)-(T4-T0))")}
BUCKETS = (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rate(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 6) if xs else None


def latest(root: Path, backend: str = "*", model: str = "*") -> Path | None:
    runs = sorted(p.parent for p in root.glob(f"{backend}/{model}/*/experiment_metadata.json") if read_json(p).get("status") == "completed")
    return runs[-1] if runs else None


def effect_values(mean: dict, terms, ids) -> list[float]:
    return [sum(w * mean[c][s] for c, w in terms) for s in ids]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="NG6")
    ap.add_argument("--backend", default="api")
    ap.add_argument("--model", default="*")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--dev-gt", default="benchmark/dev_v2_ground_truth.jsonl")
    ap.add_argument("--candidates", default="retrieval/candidates_ng6_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--reference-manifest", default="reports/ng6_reference_manifest.json")
    ap.add_argument("--ng4-retrieval", default="reports/ng4_retrieval_dev_v2.json")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--price-in", type=float, help="current input price, USD per 1M tokens (confirmed by the user); default: the run's recorded cost")
    ap.add_argument("--price-out", type=float)
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng6_dev_v2.md")
    ap.add_argument("--page", default="reports/ng6_cases_dev_v2.html")
    a = ap.parse_args()
    e4, ng5 = _script("eval_e4new"), _script("eval_ng5")
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("Next Generation phase 6 is dev_v2 only: test splits are never read")
    ids = sorted(sl["sample_ids"])
    gt, gman = load_dev_gt(resolve_path(a.dev_gt), ids)
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    kbt = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    fam = {t: r["family"] for t, r in kbt.items()}
    norm = e4.norm
    names_of = {t: {norm(n) for n in [r["canonical_name"], *r["verified_aliases"]]} for t, r in kbt.items()}
    l2_to_type, name_to_type = defaultdict(set), defaultdict(set)
    for r in gt.values():
        if cmap.get(r["class_id"]):
            l2_to_type[norm(r["L2"])].add(cmap[r["class_id"]])
    for t, ns in names_of.items():
        for n in ns:
            name_to_type[n].add(t)
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    croot = resolve_path(a.candidates)
    cman = read_json(croot / "manifest.json")
    rank = {g: {r["sample_id"]: r["ranking"] for r in read_jsonl(croot / g / "candidates.jsonl")} for g in ("B0", "H4")}

    # ---- runs and their settings
    runs, meta, issues = {}, {}, []
    for c in COND:
        for k in REPS:
            d = latest(resolve_path(a.results_root) / f"{a.prefix}{c}R{k}", a.backend, a.model)
            if d is not None:
                runs[(c, k)], meta[(c, k)] = d, read_json(d / "experiment_metadata.json")
    have = {c for c, _ in runs}
    for c in ("T0", "T1", "T2", "T3"):
        if any((c, k) not in runs for k in REPS):
            raise SystemExit(f"6B incomplete: {c} needs replicates 1-3 ({a.prefix}{c}R1..R3)")
    six_c = all((c, k) in runs for c in ("T4", "T5") for k in REPS)
    if not six_c and (have & {"T4", "T5"}):
        raise SystemExit("6C incomplete: T4 and T5 need replicates 1-3 each (or none of them)")
    conds = [c for c in COND if c in have]
    for (c, k), m in meta.items():
        gen, know, think = COND[c]
        mp, g = m.get("method_params") or {}, m.get("generation") or {}
        if mp.get("candidates_sha256") != cman["generators"][gen]["output"]["sha256"] or mp.get("knowledge") != know or int(mp.get("top_k", 0)) != 5:
            issues.append(f"{c}R{k}: not {gen} top 5 with {know}")
        if a.backend != "mock":
            if g.get("seed") != REPS[k] or g.get("temperature") != 0 or int(g.get("max_output_tokens", 0)) != 8192:
                issues.append(f"{c}R{k}: seed / temperature / output limit differ from the protocol")
            if bool(((m.get("model") or {}).get("extra_body") or {}).get("enable_thinking")) != think:
                issues.append(f"{c}R{k}: enable_thinking does not match")
            if (m.get("candidate_rec") or {}).get("inference_cache") != f"results/_vlm_input_cache_ng6_r{k}":
                issues.append(f"{c}R{k}: cache namespace is not replicate {k}")
    if a.backend != "mock" and len({m["model"].get("name") for m in meta.values()}) > 1:
        issues.append("runs use different model ids")
    if len({m["prompt"]["sha256"] for m in meta.values()}) > 1:
        issues.append("runs use different prompts")
    if issues:
        raise SystemExit("not comparable: " + "; ".join(issues))
    pred = {key: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl") if r["sample_id"] in gt} for key, d in runs.items()}
    sc = {key: score_run(d, gt, resolve_path(a.aliases)) for key, d in runs.items()}

    def cands(c, s):
        return rank[COND[c][0]][s][:5]

    def correct(c, k, s, lvl="L2"):
        r = sc[(c, k)][s]
        if lvl == "L2T":
            return bool(r["L2"]["correct"]) or norm((r.get("prediction") or {}).get("L2")) in names_of.get(gtt[s], set())
        if lvl == "HEM":
            return bool(r["hierarchical_exact"])
        if lvl == "L3":
            return bool(r["L3"]["strict"]) if r["l3_evaluable"] else None
        return bool(r[lvl]["correct"])

    def ptype(c, k, s):
        r = sc[(c, k)][s]
        for key in (norm(r["L2"].get("pred_vocab")), norm((r.get("prediction") or {}).get("L2"))):
            ts = l2_to_type.get(key) or name_to_type.get(key)
            if ts and len(ts) == 1:
                return next(iter(ts))
        return None

    # ---- per run, per condition
    per_run, per_cond = {}, {}
    for (c, k) in sorted(runs):
        out = {"run": rel_to_bench(runs[(c, k)]), "seed": (meta[(c, k)].get("generation") or {}).get("seed")}
        for subset, keep in (("records", ids), ("unique_pairs", uniq)):
            m = {lvl: rate(correct(c, k, s, lvl) for s in keep) for lvl in ("L1", "L2", "L2T", "L3", "HEM")}
            inn = [s for s in keep if gtt[s] in cands(c, s)]
            outs = [s for s in keep if gtt[s] not in cands(c, s)]
            table = {}
            for gi in ("gt_in", "gt_out"):
                for ai in ("answer_in", "answer_out"):
                    ss = [s for s in keep if (gtt[s] in cands(c, s)) == (gi == "gt_in") and (ptype(c, k, s) in cands(c, s)) == (ai == "answer_in")]
                    table[f"{gi}/{ai}"] = {"n": len(ss), "L2": sum(correct(c, k, s) for s in ss), "type_right": sum(ptype(c, k, s) == gtt[s] for s in ss)}
            n_ok = sum(correct(c, k, s) for s in keep)
            if sum(x["n"] for x in table.values()) != len(keep) or sum(x["L2"] for x in table.values()) != n_ok or \
                    sum(correct(c, k, s) for s in inn) + sum(correct(c, k, s) for s in outs) != n_ok:
                raise SystemExit(f"denominator check failed for {c}R{k} {subset}")
            pos = {}
            for name, lo, hi in BUCKETS:
                ss = [s for s in keep if gtt[s] in cands(c, s) and lo <= cands(c, s).index(gtt[s]) + 1 <= hi]
                if ss:
                    pos[name] = f"{sum(correct(c, k, s) for s in ss)}/{len(ss)}"
            m.update({"unknown": rate(bool(sc[(c, k)][s]["L2"]["unknown"]) for s in keep), "invalid": rate(not sc[(c, k)][s]["valid"] for s in keep),
                      "gt_in_candidates": rate(gtt[s] in cands(c, s) for s in keep), "L2_given_in": rate(correct(c, k, s) for s in inn),
                      "L2_given_out": rate(correct(c, k, s) for s in outs), "answer_in_candidates": rate(ptype(c, k, s) in cands(c, s) for s in keep),
                      "correct_outside_candidates": sum(1 for s in keep if correct(c, k, s) and ptype(c, k, s) not in cands(c, s)),
                      "L2_by_gt_position": pos, "same_family_competitors_of_gt": rate(sum(fam[t] == fam[gtt[s]] for t in cands(c, s) if t != gtt[s]) for s in inn),
                      "type_right_not_L2": sum(correct(c, k, s, "L2T") and not correct(c, k, s) for s in keep),
                      "answer_maps_to_no_kb_type": sum(ptype(c, k, s) is None for s in keep), "gt_answer_table": table})
            out[subset] = m
        pf = defaultdict(lambda: [0, 0])
        for s in ids:
            pf[gt[s]["L1"]][0] += 1
            pf[gt[s]["L1"]][1] += correct(c, k, s)
        out["L2_per_family"] = {f: f"{x[1]}/{x[0]}" for f, x in sorted(pf.items(), key=lambda kv: -kv[1][0])}
        pr = pred[(c, k)]
        calls = [pr[s] for s in ids if s in pr and pr[s].get("vlm_call", True)]
        lat = [x.get("latency_ms") or 0 for x in calls]
        tin, tout = int(sum(x.get("input_tokens") or 0 for x in calls)), int(sum(x.get("output_tokens") or 0 for x in calls))
        out["cost"] = {"calls": len(calls), "cache_hits": len(ids) - len(calls), "input_tokens": tin, "output_tokens": tout,
                       "reasoning_tokens": int(sum(x.get("reasoning_tokens") or 0 for x in calls)),
                       "cost_usd": (round(tin / 1e6 * a.price_in + tout / 1e6 * a.price_out, 4) if a.price_in is not None and a.price_out is not None
                                    else round(sum(x.get("cost_usd") or 0 for x in calls), 4)),
                       "cost_basis": "price confirmed on the command line" if a.price_in is not None else "cost recorded by the client at the configured price (not verified)",
                       "latency_mean_ms": round(float(np.mean(lat)), 1) if lat else None, "latency_median_ms": round(float(np.median(lat)), 1) if lat else None,
                       "failed": sum(1 for s in ids if pr.get(s, {}).get("status") != "success"),
                       "model_versions_returned": sorted({str(pr[s].get("model_version")) for s in ids if s in pr}),
                       "call_window": [min((pr[s].get("timestamp") or "") for s in ids if s in pr), max((pr[s].get("timestamp") or "") for s in ids if s in pr)]}
        per_run[f"{c}R{k}"] = out
    for c in conds:
        rows = [per_run[f"{c}R{k}"]["records"] for k in REPS]
        per_cond[c] = {lvl: {"mean": round(float(np.mean([r[lvl] for r in rows])), 6), "sd": round(float(np.std([r[lvl] for r in rows], ddof=1)), 6),
                             "range": [min(r[lvl] for r in rows), max(r[lvl] for r in rows)], "replicates": [r[lvl] for r in rows]}
                       for lvl in ("L1", "L2", "L2T", "HEM", "L2_given_in")}
        per_cond[c]["unique_pairs_L2_mean"] = round(float(np.mean([per_run[f"{c}R{k}"]["unique_pairs"]["L2"] for k in REPS])), 6)

    # ---- effects on per-record replicate means
    mean = {c: {s: float(np.mean([correct(c, k, s) for k in REPS])) for s in ids} for c in conds}
    effects = {}
    for name, terms in EFFECTS.items():
        if any(c not in conds for c, _ in terms):
            effects[name] = {"status": "not run"}
            continue
        vals = effect_values(mean, terms, ids)
        per_rep = {k: round(float(np.mean([sum(w * correct(c, k, s) for c, w in terms) for s in ids])), 6) for k in REPS}
        signs = {np.sign(v) for v in per_rep.values()}
        effects[name] = {"mean": round(float(np.mean(vals)), 6), "unique_pairs_mean": round(float(np.mean([vals[ids.index(s)] for s in uniq])), 6),
                         **{u: ng5.cluster_bootstrap(vals, [cluster_key(gt[s], u) for s in ids], a.n_resamples) for u in ("duplicate_group", "class")},
                         "per_replicate": per_rep, "direction_stable": len(signs - {0.0}) <= 1 and 0.0 not in signs}
    primary = {}
    for ph, names in PRIMARY.items():
        if all(effects[n].get("status") != "not run" for n in names):
            p = {n: effects[n]["duplicate_group"]["p_boot"] for n in names}
            primary[ph] = {"p": p, "holm": ng5.holm(p)}
        else:
            primary[ph] = {"status": "blocked / not run"}

    # ---- mechanism analyses
    ret = read_json(resolve_path(a.ng4_retrieval))
    h4_new = ret["comparisons"]["H4 vs H0"]["R@5"]["gained_ids"]
    both = [s for s in ids if gtt[s] in cands("T0", s) and gtt[s] in cands("T2", s)]
    comp_up = [s for s in both if sum(fam[t] == fam[gtt[s]] for t in cands("T2", s)) > sum(fam[t] == fam[gtt[s]] for t in cands("T0", s))]
    mech = {"h4_new_recall": {"n": len(h4_new), **{c: {"per_replicate": [sum(correct(c, k, s) for s in h4_new) for k in REPS]} for c in ("T2", "T3")}},
            "r14_right_degraded_by_h4": {f"{off}->{on}": [sum(correct(off, k, s) and not correct(on, k, s) for s in ids) for k in REPS]
                                         for off, on in (("T0", "T2"), ("T1", "T3"))},
            "gt_in_both_r14_and_h4": {"n": len(both), **{c: round(float(np.mean([mean[c][s] for s in both])), 6) for c in ("T0", "T1", "T2", "T3")}},
            "more_same_family_competitors_in_h4": {"n": len(comp_up), **{c: {"mean": round(float(np.mean([mean[c][s] for s in comp_up])), 6) if comp_up else None,
                                                                              "per_replicate": [sum(correct(c, k, s) for s in comp_up) for k in REPS]}
                                                                          for c in ("T0", "T1", "T2", "T3")}}}
    if six_c:
        refs = read_json(resolve_path(a.reference_manifest))["records"] if resolve_path(a.reference_manifest).exists() else {}
        gt_ref_mod = {s: next((r["modality"] for r in refs.get(s, []) if r["type_id"] == gtt[s]), None) for s in ids}
        inn = [s for s in ids if gtt[s] in cands("T0", s)]
        mech["visual"] = {
            "L2_given_in": {c: round(float(np.mean([mean[c][s] for s in inn])), 6) for c in ("T0", "T1", "T4", "T5")},
            "by_gt_position": {name: {c: round(float(np.mean([mean[c][s] for s in inn if lo <= cands("T0", s).index(gtt[s]) + 1 <= hi])), 6)
                                      for c in ("T0", "T1", "T4", "T5")} for name, lo, hi in BUCKETS if any(lo <= cands("T0", s).index(gtt[s]) + 1 <= hi for s in inn)},
            "by_gt_reference_modality": {mod: {"n": len(ss), **{c: round(float(np.mean([mean[c][s] for s in ss])), 6) for c in ("T0", "T1", "T4", "T5")}}
                                         for mod in sorted({gt_ref_mod[s] for s in inn if gt_ref_mod[s]}) for ss in [[s for s in inn if gt_ref_mod[s] == mod]]},
            "clamps_forceps": {f: {c: round(float(np.mean([mean[c][s] for s in ids if gt[s]["L1"] == f])), 6) for c in ("T0", "T1", "T4", "T5")}
                               for f in ("Clamps", "Forceps")},
            "degraded": {f"{a_}->{b_}": [sum(correct(a_, k, s) and not correct(b_, k, s) for s in ids) for k in REPS] for a_, b_ in (("T0", "T4"), ("T1", "T5"))},
            "naming_type_right_not_L2": {c: [per_run[f"{c}R{k}"]["records"]["type_right_not_L2"] for k in REPS] for c in ("T0", "T1", "T4", "T5")}}
    cost = {}
    for c in conds:
        rr = [per_run[f"{c}R{k}"]["cost"] for k in REPS]
        cost[c] = {"calls": sum(x["calls"] for x in rr), "cost_usd": round(sum(x["cost_usd"] for x in rr), 4),
                   "reasoning_tokens": sum(x["reasoning_tokens"] for x in rr), "output_tokens": sum(x["output_tokens"] for x in rr),
                   "latency_mean_ms": round(float(np.mean([x["latency_mean_ms"] or 0 for x in rr])), 1),
                   "latency_median_ms": round(float(np.median([x["latency_median_ms"] or 0 for x in rr])), 1)}
    per_point = {}
    for off, on in (("T0", "T1"), ("T2", "T3"), ("T4", "T5")):
        if off in conds and on in conds:
            d = per_cond[on]["L2"]["mean"] - per_cond[off]["L2"]["mean"]
            per_point[f"{on} vs {off}"] = (round((cost[on]["cost_usd"] - cost[off]["cost_usd"]) / 3 / (100 * d), 4) if d > 0 else "no positive gain")
    rep = {"phase": "Next Generation phase 6B / 6C: controlled thinking and visual references", "split": sl.get("name"), "exploratory": True,
           "created_at": utc_now(), "dev_gt": {"path": rel_to_bench(resolve_path(a.dev_gt)), "sha256": gman["sha256"]}, "n_records": len(ids),
           "n_unique_pairs": len(uniq), "phase_6C": "run" if six_c else "blocked / not run (reference images not authorised)",
           "runs": {f"{c}R{k}": rel_to_bench(d) for (c, k), d in sorted(runs.items())},
           "run_settings": {f"{c}R{k}": {"generation": m.get("generation"), "extra_body": (m.get("model") or {}).get("extra_body"),
                                         "send_seed": (m.get("model") or {}).get("send_seed"), "cache": (m.get("candidate_rec") or {}).get("inference_cache"),
                                         "reference_image_authorization": (m.get("candidate_rec") or {}).get("reference_image_authorization"),
                                         "prompt_sha256": m["prompt"]["sha256"], "candidates_sha256": (m.get("method_params") or {}).get("candidates_sha256"),
                                         "git": (m.get("git") or {}).get("commit_sha")} for (c, k), m in sorted(meta.items())},
           "per_run": per_run, "per_condition": per_cond, "effects": effects, "primary": primary, "mechanism": mech, "cost": cost,
           "extra_cost_per_L2_point_usd": per_point, "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    page(resolve_path(a.page), a, ids, gt, gtt, kbt, sc, conds, cands, correct)
    return 0


def markdown(rep: dict) -> str:
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = [f"# {rep['phase']} ({rep['split']}, exploratory)", "", f"* 6C: {rep['phase_6C']}", f"* dev GT: {rep['dev_gt']}", "",
         "| condition | L2 mean | SD | range | replicates | L2T mean | L1 mean | L2 with GT in top 5 | unique pairs L2 |", "|---|---|---|---|---|---|---|---|---|"]
    for c, x in rep["per_condition"].items():
        L.append(f"| {c} | {pct(x['L2']['mean'])} | {x['L2']['sd'] * 100:.1f} | [{pct(x['L2']['range'][0])}, {pct(x['L2']['range'][1])}] | "
                 f"{', '.join(pct(v) for v in x['L2']['replicates'])} | {pct(x['L2T']['mean'])} | {pct(x['L1']['mean'])} | {pct(x['L2_given_in']['mean'])} | {pct(x['unique_pairs_L2_mean'])} |")
    L += ["", "## Effects on per-record replicate means (strict L2)", "",
          "| effect | mean | CI dup groups | CI classes | p boot | per replicate | direction stable |", "|---|---|---|---|---|---|---|"]
    for n, e in rep["effects"].items():
        if e.get("status"):
            L.append(f"| {n} | {e['status']} | | | | | |")
            continue
        g, c = e["duplicate_group"], e["class"]
        L.append(f"| {n} | {e['mean'] * 100:+.1f} | [{g['ci95'][0] * 100:+.1f}, {g['ci95'][1] * 100:+.1f}] | [{c['ci95'][0] * 100:+.1f}, {c['ci95'][1] * 100:+.1f}] | "
                 f"{g['p_boot']:.3g} | {', '.join(f'{v * 100:+.1f}' for v in e['per_replicate'].values())} | {e['direction_stable']} |")
    L += ["", f"* primary (Holm within phase): {json.dumps(rep['primary'])}", f"* mechanism: {json.dumps(rep['mechanism'])}",
          f"* cost: {json.dumps(rep['cost'])}", f"* extra cost per +1 L2 point (USD per replicate run of 124 records): {json.dumps(rep['extra_cost_per_L2_point_usd'])}",
          "", "| run | L2 records | L2 unique pairs | calls | cache hits | failed | reasoning tokens | median latency ms | model ids |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in rep["per_run"].items():
        c = v["cost"]
        L.append(f"| {k} | {pct(v['records']['L2'])} | {pct(v['unique_pairs']['L2'])} | {c['calls']} | {c['cache_hits']} | {c['failed']} | {c['reasoning_tokens']} | "
                 f"{c['latency_median_ms']} | {c['model_versions_returned']} |")
    return "\n".join(L) + "\n"


def page(out: Path, a, ids, gt, gtt, kbt, sc, conds, cands, correct) -> None:
    """Local page (benchmark images): per record, the answer of every condition and replicate, with the candidates."""
    from PIL import Image
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in set(ids)}
    root = resolve_path(a.dataset_root)

    def tb(path):
        with Image.open(path) as im:
            im = im.convert("RGB")
        im.thumbnail((160, 160))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def tags(s):
        t = []
        for off, on, lab in (("T0", "T2", "H4 off"), ("T1", "T3", "H4 on"), ("T0", "T4", "references off"), ("T1", "T5", "references on")):
            if off in conds and on in conds:
                d = sum(correct(on, k, s) for k in REPS) - sum(correct(off, k, s) for k in REPS)
                if d:
                    t.append(f"{lab}: {'better' if d > 0 else 'worse'}")
        if any(0 < sum(correct(c, k, s) for k in REPS) < 3 for c in conds):
            t.append("replicates disagree")
        return t or ["no difference"]

    all_tags = sorted({x for s in ids for x in tags(s)})
    H = ["<!doctype html><meta charset='utf-8'><title>NG phase 6B/6C cases (dev_v2, local)</title><style>body{font:13px system-ui;margin:16px}"
         ".c{border:1px solid #ccc;margin:10px 0;padding:6px} td,th{border:1px solid #ddd;padding:3px 6px;vertical-align:top} table{border-collapse:collapse}"
         ".ok{color:#0a6b2d;font-weight:600} .no{color:#a11} .gt{background:#fff1b8} .tag{background:#eef;border-radius:4px;padding:1px 6px;margin:2px}</style>",
         "<h1>NG phase 6B/6C: thinking, H4 and references, three replicates (dev_v2) - local file</h1><p>Benchmark images: local research use only.</p>",
         "<p>Filter: <select id='f' onchange='flt()'><option value=''>all records</option>" + "".join(f"<option>{html.escape(t)}</option>" for t in all_tags)
         + "</select> <span id='n'></span></p><script>function flt(){var v=document.getElementById('f').value,n=0;document.querySelectorAll('.c').forEach(function(c){"
         "var on=!v||c.dataset.tags.split('|').indexOf(v)>=0;c.style.display=on?'':'none';n+=on});document.getElementById('n').textContent=n+' records'}</script>"]
    for s in ids:
        t = tags(s)
        H.append(f"<div class='c' data-tags='{html.escape('|'.join(t))}'><b>{html.escape(s)}</b> GT {html.escape(str(gt[s]['L2']))} ({html.escape(str(gt[s]['L1']))}) "
                 + "".join(f"<span class='tag'>{html.escape(x)}</span>" for x in t) + "<br>")
        H += [f"<img src='{tb(root / im['path'])}'>" for im in qs[s]["images"]]
        H.append("<table><tr><th>condition</th><th>candidates</th>" + "".join(f"<th>replicate {k}</th>" for k in REPS) + "</tr>")
        for c in conds:
            cs = ", ".join(f"<span class='{'gt' if x == gtt[s] else ''}'>{html.escape(kbt[x]['canonical_name'])}</span>" for x in cands(c, s))
            cells = "".join(f"<td class='{'ok' if correct(c, k, s) else 'no'}'>{html.escape(str((sc[(c, k)][s].get('prediction') or {}).get('L2')))}</td>" for k in REPS)
            H.append(f"<tr><td>{c}</td><td><small>{cs}</small></td>{cells}</tr>")
        H.append("</table></div>")
    H.append("<script>flt()</script>")
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({len(ids)} records)")


if __name__ == "__main__":
    sys.exit(main())
