#!/usr/bin/env python3
"""Next Generation phase 5: cross-VLM capability validation, evaluation side (dev_v2 only, exploratory).

  python scripts/eval_ng5.py                                   # Model B = the latest NG5M0-NG5M3 API runs
  python scripts/eval_ng5.py --b-prefix NG5Mock --b-backend mock --out reports/ng5_mock_pipeline_check.md   # pipeline check

Model A = Qwen3.5-9B, existing runs only: M0 = E1 (zero-shot), M1 = P3A (P0, R14 top 5 + names), M2 = P3A20 (P1, top 20),
M3 = NG4H4 (H4 top 5). Model B = the API model, runs <prefix>M0 ... <prefix>M3 with the same prompts, candidates and order.
Both models' runs are checked condition by condition (prompt, candidate file and top k, knowledge = names, dev coverage);
Model B's decoding, returned model identifiers and thinking are recorded. Correctness is the standard scorer's (runs
without evaluated_results.jsonl are scored first); L2T = L2 correct or the answer names the GT KB type.

Per run, on 124 records and 94 unique pairs: L1, L2, L2T, L3 strict, HEM, Unknown, invalid, L2 per GT family; with
candidates: GT coverage; L2 with the GT inside / outside; share of answers inside the candidates; right answers outside;
L2 by the GT's position; same-family competitors of the GT; a 2 x 2 table GT in/out x answer in/out with strict-L2 and
KB-type correctness; denominator checks (groups add up to the totals).

Primary comparisons (fixed before the runs; Holm over the 9):
* per model (exact McNemar on records): assistance M1 - M0, expansion M2 - M1, hierarchical M3 - M1;
* interactions (B difference - A difference, per record, paired): assistance, expansion, hierarchical; 95% intervals
  by resampling duplicate groups and classes (10,000, seed 0); two-sided bootstrap p from the duplicate-group draws.
Every interval of a difference also gets the duplicate-group and class bootstrap. A difference that is significant for
one model and not the other is never read as an interaction; only the interaction term is.

Reference arm (protocol amendment, descriptive only, never in the Holm family): Model B again in M0-M3 with the
provider-default decoding (runs <r-prefix>M0 ... M3, thinking as shipped). Reported: its own metrics and within-model
effects, reference minus main per condition (same model, decoding changed), the difference of each effect between
the two decodings (paired cluster bootstrap), and a drift check of reference M0 against the recorded E1 API run.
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

from surgir_bench import protocol  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.evaluate import evaluate_run  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402

CONDS = ("M0", "M1", "M2", "M3")
A_RUNS = {"M0": "E1", "M1": "P3A", "M2": "P3A20", "M3": "NG4H4"}
CAND = {"M0": (None, 0), "M1": ("B0", 5), "M2": ("B0", 20), "M3": ("H4", 5)}
EFFECTS = {"assistance": ("M1", "M0"), "expansion": ("M2", "M1"), "hierarchical": ("M3", "M1")}
LEVELS = ("L1", "L2", "L2T", "L3", "HEM")
BUCKETS = (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-10", 6, 10), ("11-20", 11, 20))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rate(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 6) if xs else None


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = float(f"{run:.6g}")
    return out


def cluster_bootstrap(values: list[float], clusters: list[str], n_resamples: int = 10000, seed: int = 0) -> dict:
    """Mean of per-record values with whole clusters resampled; percentile 95% CI and a two-sided bootstrap p."""
    v = np.asarray(values, dtype=float)
    idx: dict[str, int] = {}
    cid = np.array([idx.setdefault(c, len(idx)) for c in clusters])
    s = np.bincount(cid, weights=v, minlength=len(idx))
    n = np.bincount(cid, minlength=len(idx)).astype(float)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples)
    for a in range(0, n_resamples, 1000):
        k = min(1000, n_resamples - a)
        d = rng.integers(0, len(idx), size=(k, len(idx)))
        draws[a:a + k] = s[d].sum(1) / n[d].sum(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2 * min(float(np.mean(draws <= 0)), float(np.mean(draws >= 0))))
    p = max(p, 1.0 / n_resamples)                          # resolution limit: never report a bootstrap p of 0
    return {"mean": round(float(v.mean()), 6), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_boot": float(f"{p:.6g}"),
            "p_boot_at_resolution_limit": p <= 1.0 / n_resamples}


def find_run(root: Path, backend: str, model: str) -> Path | None:
    runs = sorted(p.parent for p in root.glob(f"{backend}/{model}/*/experiment_metadata.json") if read_json(p).get("status") == "completed")
    return runs[-1] if runs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--a-model", default="Qwen3.5-9B")
    ap.add_argument("--b-prefix", default="NG5")
    ap.add_argument("--b-backend", default="api")
    ap.add_argument("--b-model", default="*", help="run folder of Model B (default: any; all four must share one model id unless mock)")
    ap.add_argument("--r-prefix", default="NG5Def", help="reference arm (provider-default decoding); skipped if none of its runs exists")
    ap.add_argument("--r-backend", default=None, help="default: the Model B backend")
    ap.add_argument("--r-model", default="*")
    ap.add_argument("--history", default="results/E1/api", help="recorded E1 API runs, for the drift check of reference M0")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--candidates", default="retrieval/candidates_ng4_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--ng4-retrieval", default="reports/ng4_retrieval_dev_v2.json")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng5_dev_v2.md")
    ap.add_argument("--page", default="reports/ng5_cases_dev_v2.html")
    a = ap.parse_args()
    e4 = _script("eval_e4new")
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    if protocol.is_test(sl.get("name"), sl_path):
        raise SystemExit("Next Generation phase 5 is dev_v2 only: test splits are never read")
    ids = sorted(sl["sample_ids"])
    idset = set(ids)
    base = resolve_path(a.results_root)
    croot = resolve_path(a.candidates)
    cman = read_json(croot / "manifest.json")
    cand_rank = {g: {r["sample_id"]: r["ranking"] for r in read_jsonl(croot / g / "candidates.jsonl")} for g in ("B0", "H4")}

    # ---- runs
    runs, meta, scored = {}, {}, []
    for model, prefix in (("A", None), ("B", a.b_prefix)):
        for c in CONDS:
            exp = A_RUNS[c] if model == "A" else f"{prefix}{c}"
            d = find_run(base / exp, "local" if model == "A" else a.b_backend, a.a_model if model == "A" else a.b_model)
            if d is None:
                raise SystemExit(f"not evaluated: no completed {exp} run for model {model}")
            if not (d / "evaluated_results.jsonl").exists():
                evaluate_run(d, resolve_path(a.benchmark_root), resolve_path(a.aliases))
                scored.append(rel_to_bench(d))
            runs[(model, c)], meta[(model, c)] = d, read_json(d / "experiment_metadata.json")
    r_backend = a.r_backend or a.b_backend
    found = {c: find_run(base / f"{a.r_prefix}{c}", r_backend, a.r_model) for c in CONDS}
    if any(found.values()) and not all(found.values()):
        raise SystemExit(f"reference arm incomplete: {[c for c, d in found.items() if d is None]} missing for {a.r_prefix}")
    models = ("A", "B", "R") if all(found.values()) else ("A", "B")
    if "R" in models:
        for c, d in found.items():
            if not (d / "evaluated_results.jsonl").exists():
                evaluate_run(d, resolve_path(a.benchmark_root), resolve_path(a.aliases))
                scored.append(rel_to_bench(d))
            runs[("R", c)], meta[("R", c)] = d, read_json(d / "experiment_metadata.json")
    issues = []
    for c in CONDS:
        ma = meta[("A", c)]
        for other in models[1:]:
            if ma["prompt"]["sha256"] != meta[(other, c)]["prompt"]["sha256"]:
                issues.append(f"{c}: prompts differ ({other})")
        gen, k = CAND[c]
        if gen:
            want = cman["generators"][gen]["output"]["sha256"]
            for m in [meta[(x, c)] for x in models]:
                mp = m.get("method_params") or {}
                if mp.get("candidates_sha256") != want or int(mp.get("top_k", 0)) != k or mp.get("knowledge") != "names":
                    issues.append(f"{c}: {m['experiment_id']} is not {gen} top {k} with names (candidates {str(mp.get('candidates_sha256'))[:12]})")
    if len({meta[(x, c)]["model"].get("name") for x in models[1:] for c in CONDS}) > 1 and a.b_backend != "mock":
        issues.append("Model B runs (main and reference) use different model ids")
    if issues:
        raise SystemExit("not comparable: " + "; ".join(issues))
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    for k in runs:
        if set(ev[k]) != idset:
            raise SystemExit(f"run {k} does not cover the {len(ids)} dev samples")

    # ---- GT (dev rows only) and KB names
    from surgir_bench.evaluation.ground_truth import load_ground_truth
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    rows, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: rows[s] for s in ids}
    del rows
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

    def cands(c, s):
        gen, k = CAND[c]
        return cand_rank[gen][s][:k] if gen else []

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

    # ---- per run
    res = {}
    for (model, c), d in runs.items():
        k = (model, c)
        out = {"run": rel_to_bench(d), "model": meta[k]["model"].get("name"), "experiment": meta[k]["experiment_id"],
               "generation": meta[k].get("generation"), "prompt_sha256": meta[k]["prompt"]["sha256"],
               "candidates_sha256": (meta[k].get("method_params") or {}).get("candidates_sha256"),
               "overlays": meta[k].get("config_overlays"), "git_commit": (meta[k].get("git") or {}).get("commit_sha"),
               "sample_list_sha256": sha256_file(d / "sample_list.json") if (d / "sample_list.json").exists() else None,
               "fingerprint_sha256": meta[k].get("fingerprint_sha256"),
               "model_block": {x: (meta[k].get("model") or {}).get(x) for x in ("backend", "provider", "name", "image_detail", "extra_body", "reasoning")}}
        for subset, keep in (("records", ids), ("unique_pairs", uniq)):
            m = {lvl: rate(correct(k, s, lvl) for s in keep) for lvl in LEVELS}
            m.update({"L3_n": sum(1 for s in keep if ev[k][s]["l3_evaluable"]), "unknown": rate(bool(ev[k][s]["L2"]["unknown"]) for s in keep),
                      "invalid": rate(not ev[k][s]["valid"] for s in keep), "n": len(keep), "L2_correct": sum(correct(k, s, "L2") for s in keep),
                      "type_right_not_L2": sum(correct(k, s, "L2T") and not correct(k, s, "L2") for s in keep),
                      "answer_maps_to_no_kb_type": sum(ptype(k, s) is None for s in keep)})
            if CAND[c][0]:
                inn = [s for s in keep if gtt[s] in cands(c, s)]
                outs = [s for s in keep if gtt[s] not in cands(c, s)]
                table = {}
                for gi in ("gt_in", "gt_out"):
                    for ai in ("answer_in", "answer_out"):
                        ss = [s for s in keep if (gtt[s] in cands(c, s)) == (gi == "gt_in") and (ptype(k, s) in cands(c, s)) == (ai == "answer_in")]
                        table[f"{gi}/{ai}"] = {"n": len(ss), "L2": sum(correct(k, s, "L2") for s in ss), "type_right": sum(ptype(k, s) == gtt[s] for s in ss)}
                pos = {}
                for name, lo, hi in BUCKETS:
                    ss = [s for s in keep if gtt[s] in cands(c, s) and lo <= cands(c, s).index(gtt[s]) + 1 <= hi]
                    if ss:
                        pos[name] = f"{sum(correct(k, s, 'L2') for s in ss)}/{len(ss)}"
                m.update({"gt_in_candidates": rate(gtt[s] in cands(c, s) for s in keep), "n_gt_in": len(inn), "n_gt_out": len(outs),
                          "L2_given_in": rate(correct(k, s, "L2") for s in inn), "L2_given_out": rate(correct(k, s, "L2") for s in outs),
                          "answer_in_candidates": rate(ptype(k, s) in cands(c, s) for s in keep),
                          "correct_outside_candidates": sum(1 for s in keep if correct(k, s, "L2") and ptype(k, s) not in cands(c, s)),
                          "L2_by_gt_position": pos, "gt_answer_table": table,
                          "same_family_competitors_of_gt": rate(sum(fam[t] == fam[gtt[s]] for t in cands(c, s) if t != gtt[s]) for s in inn)})
                checks = {"n_in + n_out = n": len(inn) + len(outs) == len(keep),
                          "correct_in + correct_out = L2 correct": sum(correct(k, s, "L2") for s in inn) + sum(correct(k, s, "L2") for s in outs) == m["L2_correct"],
                          "table cells add up": sum(x["n"] for x in table.values()) == len(keep) and sum(x["L2"] for x in table.values()) == m["L2_correct"]}
                m["denominator_checks"] = checks
                if not all(checks.values()):
                    raise SystemExit(f"denominator check failed for {k} {subset}: {checks}")
            out[subset] = m
        pf = defaultdict(lambda: [0, 0])
        for s in ids:
            pf[gt[s]["L1"]][0] += 1
            pf[gt[s]["L1"]][1] += correct(k, s, "L2")
        out["L2_per_family"] = {f: f"{x[1]}/{x[0]}" for f, x in sorted(pf.items(), key=lambda kv: -kv[1][0])}
        pr = pred[k]
        calls = [pr[s] for s in ids if pr[s].get("vlm_call", True)]
        ex = [((pr[s].get("extra") or {}).get("reasoning_content_present"), pr[s].get("reasoning_tokens")) for s in ids]
        out["cost"] = {"model_calls": len(calls), "cache_hits": len(ids) - len(calls), "input_tokens": int(sum(x.get("input_tokens") or 0 for x in calls)),
                       "output_tokens": int(sum(x.get("output_tokens") or 0 for x in calls)), "reasoning_tokens": int(sum(x.get("reasoning_tokens") or 0 for x in calls)),
                       "cost_usd": round(sum(x.get("cost_usd") or 0 for x in calls), 4) if model != "A" else None,
                       "latency_s": round(sum(x.get("latency_ms") or 0 for x in calls) / 1000, 1),
                       "latency_median_ms": round(float(np.median([x.get("latency_ms") or 0 for x in calls])), 1) if calls else None,
                       "model_versions_returned": sorted({str(pr[s].get("model_version")) for s in ids}),
                       "thinking_observed": any(bool(x) or (y or 0) > 0 for x, y in ex)}
        res[f"{model}:{c}"] = out

    # ---- comparisons
    def vec(model, c, lvl, keep):
        return [bool(correct((model, c), s, lvl)) for s in keep]

    def diff_stats(new, ref, keep):
        g = sum(y and not x for x, y in zip(ref, new))
        lo = sum(x and not y for x, y in zip(ref, new))
        return g, lo

    def paired(k_ref, k_new, lvl):
        r0, r1 = [bool(correct(k_ref, s, lvl)) for s in ids], [bool(correct(k_new, s, lvl)) for s in ids]
        g, lo = diff_stats(r1, r0, ids)
        u0, u1 = [bool(correct(k_ref, s, lvl)) for s in uniq], [bool(correct(k_new, s, lvl)) for s in uniq]
        gu, lu = diff_stats(u1, u0, uniq)
        return {"diff": round(float(np.mean(r1) - np.mean(r0)), 6), "gained": g, "lost": lo, "mcnemar_p": float(f"{mcnemar_exact(lo, g):.6g}"),
                "gained_unique": gu, "lost_unique": lu, "mcnemar_p_unique": float(f"{mcnemar_exact(lu, gu):.6g}"),
                **{u: (lambda b: [round(b["ci_low"], 4), round(b["ci_high"], 4)])(paired_bootstrap(r0, r1, [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples))
                   for u in ("duplicate_group", "class")}}

    def effect_diff(m_new, m_ref, c1, c0, lvl):
        """Per-record (m_new effect) - (m_ref effect), cluster-bootstrapped."""
        dR = np.array(vec(m_ref, c1, lvl, ids), float) - np.array(vec(m_ref, c0, lvl, ids), float)
        dN = np.array(vec(m_new, c1, lvl, ids), float) - np.array(vec(m_new, c0, lvl, ids), float)
        d = list(dN - dR)
        out = {f"{m_ref}_diff": round(float(dR.mean()), 6), f"{m_new}_diff": round(float(dN.mean()), 6),
               **{u: cluster_bootstrap(d, [cluster_key(gt[s], u) for s in ids], a.n_resamples) for u in ("duplicate_group", "class")}}
        out["unique_pairs_mean"] = round(float(np.mean([d[ids.index(s)] for s in uniq])), 6)
        return out

    comps, pvals = {}, {}
    for model in ("A", "B"):
        for name, (c1, c0) in EFFECTS.items():
            entry = {lvl: paired((model, c0), (model, c1), lvl) for lvl in ("L1", "L2", "L2T", "HEM")}
            comps[f"{model}: {name} ({c1} - {c0})"] = entry
            pvals[f"{model}: {name}"] = entry["L2"]["mcnemar_p"]
    inter = {}
    for name, (c1, c0) in EFFECTS.items():
        entry = {}
        for lvl in ("L2", "L2T"):
            dA = np.array(vec("A", c1, lvl, ids), float) - np.array(vec("A", c0, lvl, ids), float)
            dB = np.array(vec("B", c1, lvl, ids), float) - np.array(vec("B", c0, lvl, ids), float)
            d = list(dB - dA)
            entry[lvl] = {"A_diff": round(float(dA.mean()), 6), "B_diff": round(float(dB.mean()), 6),
                          **{u: cluster_bootstrap(d, [cluster_key(gt[s], u) for s in ids], a.n_resamples) for u in ("duplicate_group", "class")}}
            uu = [ids.index(s) for s in uniq]
            entry[lvl]["unique_pairs_mean"] = round(float(np.mean([d[i] for i in uu])), 6)
        inter[name] = entry
        pvals[f"interaction: {name}"] = entry["L2"]["duplicate_group"]["p_boot"]
    between = {}
    for c in CONDS:
        r0, r1 = vec("A", c, "L2", ids), vec("B", c, "L2", ids)
        g, lo = diff_stats(r1, r0, ids)
        between[c] = {"diff": round(float(np.mean(r1) - np.mean(r0)), 6), "gained": g, "lost": lo, "mcnemar_p": float(f"{mcnemar_exact(lo, g):.6g}"),
                      **{u: (lambda b: [round(b["ci_low"], 4), round(b["ci_high"], 4)])(paired_bootstrap(r0, r1, [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples))
                         for u in ("duplicate_group", "class")}}
    primary = {"p": pvals, "holm": holm(pvals), "family_size": len(pvals),
               "tests": "McNemar exact (records) for the six within-model L2 differences; two-sided duplicate-group bootstrap p for the three interactions"}
    reference = None
    if "R" in models:                                   # descriptive only: never added to pvals / Holm
        reference = {"note": "provider-default decoding of Model B; descriptive reference, not in the Holm family",
                     "decoding": {c: meta[("R", c)].get("generation") for c in CONDS},
                     "within_model": {f"R: {name} ({c1} - {c0})": {lvl: paired(("R", c0), ("R", c1), lvl) for lvl in ("L2", "L2T")}
                                      for name, (c1, c0) in EFFECTS.items()},
                     "reference_minus_main": {c: {lvl: paired(("B", c), ("R", c), lvl) for lvl in ("L2", "L2T")} for c in CONDS},
                     "effect_difference_reference_minus_main": {name: {lvl: effect_diff("R", "B", c1, c0, lvl) for lvl in ("L2", "L2T")}
                                                                for name, (c1, c0) in EFFECTS.items()}}
        hist = [p_.parent for p_ in resolve_path(a.history).glob("*/*/experiment_metadata.json")
                if read_json(p_).get("status") == "completed" and read_json(p_)["model"].get("name") == meta[("R", "M0")]["model"].get("name")
                and read_json(p_)["prompt"]["sha256"] == meta[("R", "M0")]["prompt"]["sha256"]]
        reference["drift_vs_recorded_E1"] = {"status": "skipped: no recorded E1 API run of the same model and prompt"}
        if hist:
            h = sorted(hist)[-1]
            if not (h / "evaluated_results.jsonl").exists():
                evaluate_run(h, resolve_path(a.benchmark_root), resolve_path(a.aliases))
            hev = {r["sample_id"]: r for r in read_jsonl(h / "evaluated_results.jsonl") if r["sample_id"] in idset}
            if set(hev) != idset:
                reference["drift_vs_recorded_E1"] = {"status": f"skipped: {rel_to_bench(h)} does not cover the dev_v2 samples"}
            else:
                same = sum((hev[s].get("prediction") or {}).get("L2") == (ev[("R", "M0")][s].get("prediction") or {}).get("L2") for s in ids)
                agree = Counter((bool(hev[s]["L2"]["correct"]), bool(correct(("R", "M0"), s, "L2"))) for s in ids)
                reference["drift_vs_recorded_E1"] = {"status": "done", "history_run": rel_to_bench(h), "history_date": read_json(h / "experiment_metadata.json").get("started_at"),
                                                     "identical_L2_answer": same, "n": len(ids),
                                                     "L2_history": round(float(np.mean([bool(hev[s]["L2"]["correct"]) for s in ids])), 6),
                                                     "L2_reference_M0": round(float(np.mean([bool(correct(("R", "M0"), s, "L2")) for s in ids])), 6),
                                                     "both_right": agree[(True, True)], "history_only": agree[(True, False)],
                                                     "reference_only": agree[(False, True)], "both_wrong": agree[(False, False)]}

    # ---- failure analyses
    ret = read_json(resolve_path(a.ng4_retrieval))
    h4_new = ret["comparisons"]["H4 vs H0"]["R@5"]["gained_ids"]
    r14 = {s: (cand_rank["B0"][s].index(gtt[s]) + 1 if gtt[s] in cand_rank["B0"][s] else None) for s in ids}
    late = [s for s in ids if r14[s] and 5 < r14[s] <= 20]
    fa = {}
    for model in models:
        m1_right = [s for s in ids if correct((model, "M1"), s, "L2")]
        deg = [s for s in m1_right if not correct((model, "M3"), s, "L2")]
        changed = [s for s in ids if cands("M3", s) != cands("M1", s)]
        comp_up = [s for s in changed if gtt[s] in cands("M3", s) and gtt[s] in cands("M1", s)
                   and sum(fam[t] == fam[gtt[s]] for t in cands("M3", s)) > sum(fam[t] == fam[gtt[s]] for t in cands("M1", s))]
        fa[model] = {"top20_new_recall_rank_6_20": {"n": len(late), "M2_L2": sum(correct((model, "M2"), s, "L2") for s in late),
                                                    "M2_L2T": sum(correct((model, "M2"), s, "L2T") for s in late)},
                     "h4_new_recall": {"n": len(h4_new), "M3_L2": sum(correct((model, "M3"), s, "L2") for s in h4_new),
                                       "M3_L2T": sum(correct((model, "M3"), s, "L2T") for s in h4_new)},
                     "M1_right_degraded_in_M3": {"n_M1_right": len(m1_right), "degraded": len(deg)},
                     "more_same_family_competitors_in_M3": {"n": len(comp_up), "M1_L2": sum(correct((model, "M1"), s, "L2") for s in comp_up),
                                                            "M3_L2": sum(correct((model, "M3"), s, "L2") for s in comp_up)},
                     "M1_L2_by_gt_rank": res[f"{model}:M1"]["records"]["L2_by_gt_position"],
                     "M2_L2_by_gt_rank": res[f"{model}:M2"]["records"]["L2_by_gt_position"],
                     "naming": {c: {"type_right_not_L2": res[f"{model}:{c}"]["records"]["type_right_not_L2"],
                                    "answer_maps_to_no_kb_type": res[f"{model}:{c}"]["records"]["answer_maps_to_no_kb_type"]} for c in CONDS}}
    rep = {"phase": "Next Generation phase 5: cross-VLM capability validation", "split": sl.get("name"), "exploratory": True, "created_at": utc_now(),
           "n_records": len(ids), "n_unique_pairs": len(uniq), "runs": {f"{m}:{c}": rel_to_bench(d) for (m, c), d in runs.items()}, "scored_here": scored,
           "results": res, "within_model": comps, "interactions": inter, "between_models": between, "primary": primary, "reference": reference,
           "failure_analysis": fa,
           "candidates_manifest_sha256": sha256_file(croot / "manifest.json"), "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    page(resolve_path(a.page), a, ids, gt, gtt, kbt, ev, cands, correct, models)
    return 0


def markdown(rep: dict) -> str:
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = [f"# {rep['phase']} ({rep['split']}, exploratory)", "", f"* runs: {json.dumps(rep['runs'])}", "",
         "| model:condition | set | L1 | L2 | L2T | L3 strict | HEM | Unknown | invalid | GT in cands | L2 GT in | L2 GT out | answer in cands | right outside |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep["results"].items():
        for unit in ("records", "unique_pairs"):
            m = r[unit]
            L.append(f"| {k} | {unit} | {pct(m['L1'])} | {pct(m['L2'])} | {pct(m['L2T'])} | {pct(m['L3'])} | {pct(m['HEM'])} | {pct(m['unknown'])} | {pct(m['invalid'])} | "
                     f"{pct(m.get('gt_in_candidates'))} | {pct(m.get('L2_given_in'))} | {pct(m.get('L2_given_out'))} | {pct(m.get('answer_in_candidates'))} | {m.get('correct_outside_candidates', '-')} |")
    L += ["", "## Primary comparisons (Holm over 9)", "", "| comparison | p | Holm p |", "|---|---|---|"]
    for k, p in rep["primary"]["p"].items():
        L.append(f"| {k} | {p:.4g} | {rep['primary']['holm'][k]:.4g} |")
    L += ["", "## Within-model differences", "", "| comparison | level | diff | +/- (p) | +/- unique (p) | CI dup groups | CI classes |", "|---|---|---|---|---|---|---|"]
    for c, d in rep["within_model"].items():
        for lvl, x in d.items():
            L.append(f"| {c} | {lvl} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p']:.3g}) | +{x['gained_unique']}/-{x['lost_unique']} ({x['mcnemar_p_unique']:.3g}) | "
                     f"[{x['duplicate_group'][0] * 100:+.1f}, {x['duplicate_group'][1] * 100:+.1f}] | [{x['class'][0] * 100:+.1f}, {x['class'][1] * 100:+.1f}] |")
    L += ["", "## Interactions (B difference - A difference)", "", "| effect | level | A diff | B diff | interaction | CI dup groups | CI classes | p boot |", "|---|---|---|---|---|---|---|---|"]
    for e, d in rep["interactions"].items():
        for lvl, x in d.items():
            g, c = x["duplicate_group"], x["class"]
            L.append(f"| {e} | {lvl} | {x['A_diff'] * 100:+.1f} | {x['B_diff'] * 100:+.1f} | {g['mean'] * 100:+.1f} | [{g['ci95'][0] * 100:+.1f}, {g['ci95'][1] * 100:+.1f}] | "
                     f"[{c['ci95'][0] * 100:+.1f}, {c['ci95'][1] * 100:+.1f}] | {g['p_boot']:.3g} |")
    ref = rep.get("reference")
    if ref:
        L += ["", "## Reference arm: Model B with provider-default decoding (descriptive, not in the Holm family)", "",
              "| comparison | level | diff | +/- (p) | CI dup groups | CI classes |", "|---|---|---|---|---|---|"]
        for c, d in list(ref["within_model"].items()) + [(f"R - B {k}", v) for k, v in ref["reference_minus_main"].items()]:
            for lvl, x in d.items():
                L.append(f"| {c} | {lvl} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p']:.3g}) | "
                         f"[{x['duplicate_group'][0] * 100:+.1f}, {x['duplicate_group'][1] * 100:+.1f}] | [{x['class'][0] * 100:+.1f}, {x['class'][1] * 100:+.1f}] |")
        L += ["", "| effect | level | main (B) diff | reference (R) diff | R - B | CI dup groups | CI classes |", "|---|---|---|---|---|---|---|"]
        for e, d in ref["effect_difference_reference_minus_main"].items():
            for lvl, x in d.items():
                g, c = x["duplicate_group"], x["class"]
                L.append(f"| {e} | {lvl} | {x['B_diff'] * 100:+.1f} | {x['R_diff'] * 100:+.1f} | {g['mean'] * 100:+.1f} | "
                         f"[{g['ci95'][0] * 100:+.1f}, {g['ci95'][1] * 100:+.1f}] | [{c['ci95'][0] * 100:+.1f}, {c['ci95'][1] * 100:+.1f}] |")
        L.append(f"* drift check of reference M0 against the recorded E1 API run: {json.dumps(ref.get('drift_vs_recorded_E1'))}")
    else:
        L += ["", "## Reference arm", "", "* not run (no reference runs found)"]
    L += ["", f"* between models (B - A, L2): {json.dumps(rep['between_models'])}", f"* failure analysis: {json.dumps(rep['failure_analysis'])}",
          f"* L2 per family: {json.dumps({k: r['L2_per_family'] for k, r in rep['results'].items()})}",
          f"* candidate tables: {json.dumps({k: r['records'].get('gt_answer_table') for k, r in rep['results'].items() if r['records'].get('gt_answer_table')})}",
          f"* cost: {json.dumps({k: r['cost'] for k, r in rep['results'].items()})}"]
    return "\n".join(L) + "\n"


def page(out: Path, a, ids, gt, gtt, kbt, ev, cands, correct, models=("A", "B")) -> None:
    """Local page (benchmark images): per record, both models' answers in M0-M3 with the candidates shown; filter tags."""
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

    def tags(s):
        t = []
        for c in CONDS:
            a_, b_ = correct(("A", c), s, "L2"), correct(("B", c), s, "L2")
            if a_ != b_:
                t.append(f"{c}: {'B only' if b_ else 'A only'}")
        for m in ("A", "B"):
            if correct((m, "M1"), s, "L2") and not correct((m, "M3"), s, "L2"):
                t.append(f"{m}: M3 degrades M1")
            if not correct((m, "M1"), s, "L2") and correct((m, "M2"), s, "L2"):
                t.append(f"{m}: top 20 recovers")
        return t or ["no difference"]

    all_tags = sorted({x for s in ids for x in tags(s)})
    H = ["<!doctype html><meta charset='utf-8'><title>NG phase 5 cases (dev_v2, local)</title><style>body{font:13px system-ui;margin:16px}"
         ".c{border:1px solid #ccc;margin:10px 0;padding:6px} td,th{border:1px solid #ddd;padding:3px 6px;vertical-align:top} table{border-collapse:collapse}"
         ".ok{color:#0a6b2d;font-weight:600} .no{color:#a11} .gt{background:#fff1b8} .tag{background:#eef;border-radius:4px;padding:1px 6px;margin:2px}</style>",
         "<h1>NG phase 5: cross-VLM cases (dev_v2) - local file</h1><p>Benchmark images: local research use only. Yellow = GT type among the candidates.</p>",
         "<p>Filter: <select id='f' onchange='flt()'><option value=''>all records</option>" + "".join(f"<option>{html.escape(t)}</option>" for t in all_tags)
         + "</select> <span id='n'></span></p><script>function flt(){var v=document.getElementById('f').value,n=0;document.querySelectorAll('.c').forEach(function(c){"
         "var on=!v||c.dataset.tags.split('|').indexOf(v)>=0;c.style.display=on?'':'none';n+=on});document.getElementById('n').textContent=n+' records'}</script>"]
    for s in ids:
        q, t = qs[s], tags(s)
        H.append(f"<div class='c' data-tags='{html.escape('|'.join(t))}'><b>{html.escape(s)}</b> GT {html.escape(str(gt[s]['L2']))} "
                 f"({html.escape(str(gt[s]['L1']))}) " + "".join(f"<span class='tag'>{html.escape(x)}</span>" for x in t) + "<br>")
        H += [f"<img src='{tb(root / im['path'])}'>" for im in q["images"]]
        heads = {"A": "Qwen3.5-9B (A)", "B": "API model, controlled (B)", "R": "API model, provider default (R)"}
        H.append("<table><tr><th>condition</th><th>candidates</th>" + "".join(f"<th>{heads[m]}</th>" for m in models) + "</tr>")
        for c in CONDS:
            cs = ", ".join(f"<span class='{'gt' if x == gtt[s] else ''}'>{html.escape(kbt[x]['canonical_name'])}</span>" for x in cands(c, s)) or "-"
            cell = lambda m: (lambda p, ok: f"<td class='{'ok' if ok else 'no'}'>{html.escape(str(p))}</td>")(  # noqa: E731
                (ev[(m, c)][s].get("prediction") or {}).get("L2"), correct((m, c), s, "L2"))
            H.append(f"<tr><td>{c}</td><td><small>{cs}</small></td>" + "".join(cell(m) for m in models) + "</tr>")
        H.append("</table></div>")
    H.append("<script>flt()</script>")
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({len(ids)} records)")


if __name__ == "__main__":
    sys.exit(main())
