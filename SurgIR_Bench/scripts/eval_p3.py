#!/usr/bin/env python3
"""Evaluate phase 3 (visual evidence effectiveness) on the dev split (evaluation side: reads ground truth).

  python scripts/eval_p3.py --e1-run <E1 run dir> --out reports/p3_dev_v2.md

Runs (latest completed run per experiment id in the required Python environment; phase-3 runs must use one GPU):
  A    names, R14 top 5 (phase 2; model split over several GPUs)     A1   the same on one A100 (phase 3; fresh cache)
  B    names + KB v1 text   C   names + text + fixed image   C-B1   C with R14-TopText (phase 2, one A100)
  D0   names + fixed image (rank 0)   D1   names + query-conditioned image   A20   names, R14 top 20
  E1   zero-shot, no candidates (reference)
Sensitivity (not the protocol): L2T also counts an answer that names the GT KB type (canonical name or verified alias)
but is not accepted by the benchmark aliases. Reports on 124 records and 94 unique image pairs: L1 / L2 / L3 strict / HEM, L2 given the GT in / not in the candidate
set, correct answers outside the candidates, how many answers resolve to one KB type, Unknown / invalid outputs, the
candidate rank the answer names, recall per family, cost; the A1-vs-A reproduction; paired comparisons (McNemar on records
and on unique pairs; cluster bootstrap over duplicate groups and over GT classes) incl. the 2 x 2 text x image interaction;
the A20 analysis; the D1 reference analysis (which image, its modality, whether its product's documented curvature agrees
with the GT variant); and an error attribution. Known alias / granularity scoring issues are listed, the protocol is kept.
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

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402

RUNS = [("A", "A", "B0", 5, "A names (phase 2, 3 GPUs)", False), ("A1", "A", "B0", 5, "A names (one A100)", True),
        ("B", "B", "B0", 5, "B names + text", False), ("C", "C", "B0", 5, "C names + text + fixed image", False),
        ("C-B1", "C", "B1", 5, "C with R14-TopText", False), ("D0", "D0", "B0", 5, "D0 names + fixed image", True),
        ("D1", "D1", "B0", 5, "D1 names + query-conditioned image", True), ("A20", "A", "B0", 20, "A20 names, top 20", True)]
EXP = {"A": "E4NewA", "A1": "P3A", "B": "E4NewB", "C": "E4NewC", "C-B1": "E4NewC", "D0": "P3D0", "D1": "P3D1", "A20": "P3A20"}
PAIRS = [("A1", "A", "reproduction on one GPU"), ("D0", "A1", "image without text"), ("C", "B", "image with text"),
         ("C", "D0", "text with image"), ("B", "A1", "text without image"), ("D1", "D0", "query-conditioned vs fixed image"),
         ("A20", "A1", "top 20 vs top 5 names"), ("D1", "A1", "query-conditioned image vs names only")]
LEVELS = ("L1", "L2", "L3", "HEM")


def _e4new():
    spec = importlib.util.spec_from_file_location("eval_e4new", Path(__file__).resolve().parent / "eval_e4new.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def devices(meta: dict) -> dict:
    rt = (meta.get("model") or {}).get("runtime") or {}
    dm = rt.get("hf_device_map")
    devs = sorted({str(v) for v in dm.values()}) if dm else [str(rt.get("device"))]
    return {"devices": devs, "single_device": len(devs) <= 1, "gpus_visible": len(meta.get("gpu") or []),
            "gpu_names": sorted({g.get("name") for g in meta.get("gpu") or [] if isinstance(g, dict)})}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--backend", default="local")
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--exp", nargs="*", default=[], help="override run key=experiment id (e.g. A1=P3A)")
    ap.add_argument("--e1-run")
    ap.add_argument("--env-kind", default="venv")
    ap.add_argument("--env-name", default=".venv")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--candidates", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/p3_dev_v2.md")
    a = ap.parse_args()
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    e4 = _e4new()
    sl = read_json(resolve_path(a.sample_list))
    if str(sl.get("name", "")).startswith("test"):
        raise SystemExit("dev split only")
    ids = sorted(sl["sample_ids"])
    exp = {**EXP, **dict(x.split("=", 1) for x in a.exp)}
    base = resolve_path(a.results_root)
    env_req = (a.env_kind, a.env_name) if a.backend != "mock" else (None, None)
    runs, excluded, labels, dev = {}, [], {}, {}
    for key, cond, gen, k, label, one_gpu in RUNS:
        d, ex = e4.find_run(base / exp[key] / a.backend / a.model, cond, gen, *env_req)
        excluded += [dict(x, run_key=key) for x in ex]
        if d is None:
            continue
        meta = read_json(d / "experiment_metadata.json")
        if int((meta.get("method_params") or {}).get("top_k", 5)) != k:
            raise SystemExit(f"{key}: {rel_to_bench(d)} has top_k {(meta.get('method_params') or {}).get('top_k')}, expected {k}")
        dev[key] = devices(meta)
        if one_gpu and a.backend != "mock" and not dev[key]["single_device"]:
            raise SystemExit(f"{key}: {rel_to_bench(d)} ran on {dev[key]['devices']}; phase-3 runs must use one GPU")
        runs[key], labels[key] = d, label
    if a.e1_run:
        runs["E1"], labels["E1"] = resolve_path(a.e1_run), "E1 zero-shot (no candidates)"
    envs = {k: e4.run_env(read_json(d / "experiment_metadata.json")) for k, d in runs.items()}
    if len({(e["torch"], e["transformers"]) for e in envs.values()}) > 1:
        raise SystemExit(f"selected runs use different library versions: {envs}")
    idset = set(ids)
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl") if r["sample_id"] in idset} for k, d in runs.items()}
    for k in runs:
        if set(ev[k]) != idset:
            raise SystemExit(f"run {k} does not cover the {len(ids)} dev samples")
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt_all.values()), resolve_path(a.kb_root))
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    norm = e4.norm
    l2_to_type = defaultdict(set)
    for r in gt_all.values():
        if cmap.get(r["class_id"]):
            l2_to_type[norm(r["L2"])].add(cmap[r["class_id"]])
    kbt = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    name_to_type = defaultdict(set)
    for t, r in kbt.items():
        for n in [r["canonical_name"], *r["verified_aliases"]]:
            name_to_type[norm(n)].add(t)
    ranking = {g: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(a.candidates) / g / "candidates.jsonl")} for g in ("B0", "B1")}
    topk = {key: (20 if key == "A20" else 5) for key in runs}
    gen_of = {key: ("B1" if key == "C-B1" else "B0") for key in runs}
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    fam = {s: gt[s]["L1"] for s in ids}

    def correct(k, s, lvl):
        r = ev[k][s]
        if lvl == "L2T":                       # sensitivity only: an answer naming the GT KB type also counts
            return bool(r["L2"]["correct"]) or named_gt(k, s)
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

    def cands(k, s):
        return ranking[gen_of[k]][s][: topk[k]]

    def named_gt(k, s):
        t = gtt[s]
        return t in kbt and norm((ev[k][s].get("prediction") or {}).get("L2")) in {norm(n) for n in [kbt[t]["canonical_name"], *kbt[t]["verified_aliases"]]}

    res = {}
    for k in runs:
        out = {"run": rel_to_bench(runs[k]), "label": labels[k], "env": envs[k], "devices": dev.get(k)}
        for subset, keep in (("all", ids), ("unique_pairs", uniq)):
            m = {}
            for lvl in LEVELS:
                vals = [v for v in (correct(k, s, lvl) for s in keep) if v is not None]
                m[lvl], m[f"{lvl}_n"] = (round(float(np.mean(vals)), 4) if vals else None), len(vals)
            cs = {s: cands(k, s) for s in keep}
            inn = [s for s in keep if gtt[s] in cs[s]]
            out_ = [s for s in keep if gtt[s] not in cs[s]]
            m["L2_type_level"] = round(float(np.mean([correct(k, s, "L2T") for s in keep])), 4)
            m.update({"candidates": topk[k] if k != "E1" else 0, "gt_in_set": round(len(inn) / len(keep), 4), "n_in": len(inn), "n_out": len(out_),
                      "L2_given_in": round(float(np.mean([correct(k, s, "L2") for s in inn])), 4) if inn else None,
                      "L2_given_out": round(float(np.mean([correct(k, s, "L2") for s in out_])), 4) if out_ else None,
                      "correct_outside_candidates": sum(1 for s in keep if correct(k, s, "L2") and ptype(k, s) not in cs[s]),
                      "resolvable": round(float(np.mean([ptype(k, s) is not None for s in keep])), 4),
                      "unknown": round(float(np.mean([bool(ev[k][s]["L2"]["unknown"]) for s in keep])), 4),
                      "invalid": round(float(np.mean([not ev[k][s]["valid"] for s in keep])), 4)})
            out[subset] = m
        rk = Counter()
        for s in ids:
            t = ptype(k, s)
            rk["unresolved" if t is None else (str(cands(k, s).index(t) + 1) if t in cands(k, s) else "outside")] += 1
        out["answer_rank"] = dict(sorted(rk.items(), key=lambda kv: (len(kv[0]), kv[0])))
        pf = defaultdict(lambda: [0, 0])
        for s in ids:
            pf[fam[s]][0] += 1
            pf[fam[s]][1] += correct(k, s, "L2")
        out["L2_per_family"] = {f: f"{x[1]}/{x[0]}" for f, x in sorted(pf.items(), key=lambda kv: -kv[1][0])}
        out["named_gt_type_not_scored"] = sorted(f"{gt[s]['L2']} <- {ev[k][s]['prediction']['L2']}" for s in ids if named_gt(k, s) and not correct(k, s, "L2"))
        if k != "E1":
            pr = pred[k]
            calls = [s for s in ids if pr[s].get("vlm_call")]
            out["cost"] = {"vlm_calls": len(calls), "cache_hits": len(ids) - len(calls),
                           "input_tokens": int(sum(pr[s].get("input_tokens") or 0 for s in calls)),
                           "input_tokens_per_call": round(sum(pr[s].get("input_tokens") or 0 for s in calls) / max(len(calls), 1), 1),
                           "output_tokens": int(sum(pr[s].get("output_tokens") or 0 for s in calls)),
                           "inference_s": round(sum((pr[s].get("latency_ms") or 0) for s in calls) / 1000, 1),
                           "images_per_call": dict(Counter(len(pr[s].get("images_sent") or []) for s in calls))}
        res[k] = out

    def clusters(keep, unit):
        return [cluster_key(gt[s], unit) for s in keep]

    def compare(new, ref, lvl="L2"):
        r_ = [correct(ref, s, lvl) for s in ids]
        n_ = [correct(new, s, lvl) for s in ids]
        g = [s for s, x, y in zip(ids, r_, n_) if y and not x]
        lo = [s for s, x, y in zip(ids, r_, n_) if x and not y]
        gu, lu = [s for s in g if s in set(uniq)], [s for s in lo if s in set(uniq)]
        return {"diff": round(float(np.mean(n_) - np.mean(r_)), 4), "gained": len(g), "lost": len(lo), "mcnemar_p_records": round(mcnemar_exact(len(lo), len(g)), 4),
                "gained_unique": len(gu), "lost_unique": len(lu), "mcnemar_p_unique_pairs": round(mcnemar_exact(len(lu), len(gu)), 4),
                **{u: paired_bootstrap(r_, n_, clusters(ids, u), n_resamples=a.n_resamples) for u in ("duplicate_group", "class")},
                "recovered": [{"sample": s, "gt": gt[s]["L2"], "before": ev[ref][s]["prediction"]["L2"] if ev[ref][s].get("prediction") else None,
                               "after": ev[new][s]["prediction"]["L2"] if ev[new][s].get("prediction") else None} for s in g],
                "degraded": [{"sample": s, "gt": gt[s]["L2"], "before": ev[ref][s]["prediction"]["L2"] if ev[ref][s].get("prediction") else None,
                              "after": ev[new][s]["prediction"]["L2"] if ev[new][s].get("prediction") else None} for s in lo]}

    comps = {}
    for new, ref, what in PAIRS + ([("A1", "E1", "names vs no candidates")] if "E1" in runs else []):
        if new in runs and ref in runs:
            comps[f"{new} vs {ref}"] = {"what": what, **{lvl: compare(new, ref, lvl) for lvl in ("L1", "L2", "HEM", "L2T")}}
    interaction = None
    if all(k in runs for k in ("A1", "B", "C", "D0")):
        d = [(int(correct("C", s, "L2")) - int(correct("B", s, "L2"))) - (int(correct("D0", s, "L2")) - int(correct("A1", s, "L2"))) for s in ids]
        interaction = {"definition": "(C - B) - (D0 - A1) on per-record L2 correctness",
                       **{u: paired_bootstrap([0] * len(ids), d, clusters(ids, u), n_resamples=a.n_resamples) for u in ("duplicate_group", "class")},
                       "cells": {k: res[k]["all"]["L2"] for k in ("A1", "B", "D0", "C")}}
    repro = None
    if "A" in runs and "A1" in runs:
        same_raw = sum(1 for s in ids if pred["A"][s].get("raw_response") == pred["A1"][s].get("raw_response"))
        same_pred = sum(1 for s in ids if pred["A"][s].get("prediction") == pred["A1"][s].get("prediction"))
        diff_l2 = [s for s in ids if correct("A", s, "L2") != correct("A1", s, "L2")]
        repro = {"identical_raw_responses": same_raw, "identical_predictions": same_pred, "n": len(ids),
                 "identical_raw_unique_pairs": sum(1 for s in uniq if pred["A"][s].get("raw_response") == pred["A1"][s].get("raw_response")),
                 "L2_correctness_differs": len(diff_l2), "differing_samples": [{"sample": s, "A": ev["A"][s]["prediction"], "A1": ev["A1"][s]["prediction"]}
                                                                              for s in ids if pred["A"][s].get("raw_response") != pred["A1"][s].get("raw_response")],
                 "devices": {"A": dev.get("A"), "A1": dev.get("A1")}}
    a20 = None
    if "A20" in runs and "A1" in runs:
        rank = {s: (ranking["B0"][s].index(gtt[s]) + 1 if gtt[s] in ranking["B0"][s] else None) for s in ids}
        new_recall = [s for s in ids if rank[s] and 5 < rank[s] <= 20]
        a1_right_top5 = [s for s in ids if rank[s] and rank[s] <= 5 and correct("A1", s, "L2")]
        a20 = {"gt_in_top5": sum(1 for s in ids if rank[s] and rank[s] <= 5), "gt_in_top20": sum(1 for s in ids if rank[s] and rank[s] <= 20),
               "newly_recalled_rank_6_20": len(new_recall), "newly_recalled_correct_in_A20": sum(correct("A20", s, "L2") for s in new_recall),
               "A20_L2_given_gt_in_top5": round(float(np.mean([correct("A20", s, "L2") for s in ids if rank[s] and rank[s] <= 5])), 4),
               "A1_L2_given_gt_in_top5": round(float(np.mean([correct("A1", s, "L2") for s in ids if rank[s] and rank[s] <= 5])), 4),
               "A1_correct_top5_lost_in_A20": sum(1 for s in a1_right_top5 if not correct("A20", s, "L2")), "A1_correct_top5": len(a1_right_top5),
               "A20_answers_rank_6_20": sum(1 for s in ids if ptype("A20", s) in ranking["B0"][s][5:20]),
               "A20_wrong_answers_rank_6_20": sum(1 for s in ids if ptype("A20", s) in ranking["B0"][s][5:20] and not correct("A20", s, "L2")),
               "newly_recalled": [{"sample": s, "gt_rank": rank[s], "A20": ev["A20"][s]["prediction"]["L2"] if ev["A20"][s].get("prediction") else None,
                                   "correct": correct("A20", s, "L2")} for s in new_recall]}
    d1 = None
    if "D1" in runs and "D0" in runs:
        d1 = reference_analysis(pred, ev, gtt, gt, ids, resolve_path(a.kb_root), correct)
    attribution = {k: attribute(k, ids, gtt, cands, correct, ptype, named_gt, runs) for k in ("A1", "D0", "D1", "A20") if k in runs}
    rep = {"n_samples": len(ids), "n_unique_pairs": len(uniq), "protocol": "candidate-assisted open recognition (open-ended E1 task)",
           "environment_required": {"kind": env_req[0], "name": env_req[1]}, "excluded_runs": excluded, "results": res, "comparisons": comps,
           "interaction": interaction, "reproduction": repro, "a20": a20, "d1": d1, "attribution": attribution, "gt_types": gtt,
           "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "bootstrap": {"n_resamples": a.n_resamples, "seed": 0},
           "backend": a.backend, "model": a.model}
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


def product_values(kb_root: Path, attribute: str) -> dict[str, set]:
    out = defaultdict(set)
    for p in read_jsonl(kb_root / "data/knowledge_cards/product_cards.jsonl"):
        for f in p.get("source_facts") or []:
            if f["attribute"] == attribute and f.get("value") is not None:
                out[p["product_id"]].add(str(f["value"]).lower())
    return out


def reference_analysis(pred, ev, gtt, gt, ids, kb_root, correct) -> dict:
    """D0 vs D1 images of the GT type when it is among the candidates: same image?, modality, and whether the documented
    curvature of the image's products agrees with the GT variant (evaluation only)."""
    curv = product_values(kb_root, "curvature")
    slots = Counter()
    for k in ("D0", "D1"):
        for s in ids:
            for c in pred[k][s]["candidates"]["shown"]:
                slots[(k, rep_of(c["reference"]).get("modality"))] += 1
    rows, agree = [], Counter()
    for s in ids:
        sh0 = {c["type_id"]: c for c in pred["D0"][s]["candidates"]["shown"]}
        sh1 = {c["type_id"]: c for c in pred["D1"][s]["candidates"]["shown"]}
        t = gtt[s]
        if t not in sh0:
            continue
        g_curv = ((ev["D0"][s]["L3"].get("gt_attributes") or {}).get("curvature"))
        row = {"sample": s, "gt_type": t, "same_image": sh0[t]["reference"] == sh1[t]["reference"], "d1_image_type": rep_of(sh1[t]["reference"]).get("modality"),
               "d0_correct": correct("D0", s, "L2"), "d1_correct": correct("D1", s, "L2"), "gt_curvature": g_curv}
        rows.append(row)
        if g_curv:
            for k, sh in (("D0", sh0), ("D1", sh1)):
                prods = rep_of(sh[t]["reference"]).get("product_ids") or []
                vals = set().union(*(curv.get(p, set()) for p in prods)) if prods else set()
                v = "unknown" if not vals else ("match" if vals == {str(g_curv).lower()} else ("mixed" if str(g_curv).lower() in vals else "mismatch"))
                agree[(k, v)] += 1
                row[f"{k}_curvature_agreement"] = v
            row["curvature_changed"] = row["D0_curvature_agreement"] != row["D1_curvature_agreement"]
    return {"slots_by_image_type": {f"{k}:{m}": n for (k, m), n in sorted(slots.items())},
            "gt_type_in_top5": len(rows), "gt_image_differs": sum(1 for r in rows if not r["same_image"]),
            "gt_image_d1_photo": sum(1 for r in rows if r["d1_image_type"] == "photo"),
            "curvature_agreement": {f"{k}:{v}": n for (k, v), n in sorted(agree.items())},
            "curvature_agreement_changed": [{k: r[k] for k in ("sample", "gt_type", "gt_curvature", "D0_curvature_agreement", "D1_curvature_agreement",
                                                                "d0_correct", "d1_correct")} for r in rows if r.get("curvature_changed")],
            "outcome_when_gt_image_differs": dict(Counter(f"D0 {'right' if r['d0_correct'] else 'wrong'} -> D1 {'right' if r['d1_correct'] else 'wrong'}"
                                                          for r in rows if not r["same_image"])),
            "outcome_when_gt_image_same": dict(Counter(f"D0 {'right' if r['d0_correct'] else 'wrong'} -> D1 {'right' if r['d1_correct'] else 'wrong'}"
                                                       for r in rows if r["same_image"]))}


_REPS: dict[str, dict] = {}


def rep_of(image_id: str) -> dict:
    if not _REPS:
        for r in read_jsonl(resolve_path("knowledge/fineg_kb_v1") / "representatives.jsonl"):
            _REPS[r["image_id"]] = r
    return _REPS.get(image_id) or {}


def attribute(k, ids, gtt, cands, correct, ptype, named_gt, runs) -> dict:
    """Operational attribution of the wrong L2 answers of run k (first matching category)."""
    c = Counter()
    for s in ids:
        if correct(k, s, "L2"):
            continue
        t = ptype(k, s)
        if gtt[s] not in cands(k, s):
            c["candidate recall: GT not among the candidates"] += 1
        elif named_gt(k, s):
            c["output expression: names the GT type, not accepted by the benchmark aliases"] += 1
        elif t is None:
            c["output expression: generic or unresolvable name"] += 1
        elif t not in cands(k, s):
            c["answer outside the candidates"] += 1
        elif k != "A1" and "A1" in runs and correct("A1", s, "L2"):
            if k == "A20":
                c["candidate interference: A1 (top 5) right, A20 now names a " + ("rank 6-20 candidate" if cands(k, s).index(t) >= 5 else "another top-5 candidate")] += 1
            elif k in ("D0", "D1"):
                c["visual knowledge mismatch: names-only A1 right, the image misled"] += 1
            else:
                c["another candidate chosen where names-only A1 was right"] += 1
        else:
            c["VLM discrimination: another candidate chosen" + (" (also wrong in A1)" if k != "A1" and "A1" in runs else "")] += 1
    return dict(c.most_common())


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def markdown(rep: dict) -> str:
    res = rep["results"]
    ci = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]"  # noqa: E731
    L = [f"# Phase 3: visual evidence effectiveness ({rep['n_samples']} dev_v2 records, {rep['n_unique_pairs']} unique image pairs)", "",
         f"* protocol: {rep['protocol']}; backend {rep['backend']}, model {rep['model']}" + ("  **(mock: not model predictions)**" if rep["backend"] == "mock" else ""),
         f"* required environment: {rep['environment_required']}"]
    L += [f"* {k}: {r['run']} | {r['env']} | {r['devices']}" for k, r in res.items()]
    L += [f"* excluded {x['run_key']}: {x['run']} - {x['excluded_because']}" for x in rep["excluded_runs"]] + [""]
    for subset in ("all", "unique_pairs"):
        L += [f"## {'124 records' if subset == 'all' else '94 unique image pairs'}", "",
              "| run | cands | L1 | L2 | L3 strict | HEM | GT in set | L2 given in | L2 given out | correct outside cands | resolvable | Unknown | invalid | L2T (sensitivity) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in res.items():
            m = r[subset]
            L.append(f"| {r['label']} | {m['candidates']} | {pct(m['L1'])} | {pct(m['L2'])} | {pct(m['L3'])} (n={m['L3_n']}) | {pct(m['HEM'])} | {pct(m['gt_in_set'])} | "
                     f"{pct(m['L2_given_in'])} (n={m['n_in']}) | {pct(m['L2_given_out'])} (n={m['n_out']}) | {m['correct_outside_candidates']} | {pct(m['resolvable'])} | "
                     f"{pct(m['unknown'])} | {pct(m['invalid'])} | {pct(m['L2_type_level'])} |")
        L.append("")
    L += ["## Paired comparisons (L2 unless stated; bootstrap over duplicate groups / GT classes; McNemar on records / unique pairs)", "",
          "| comparison | what | ΔL2 dup | ΔL2 class | +/- records (p) | +/- unique (p) | ΔL1 dup | ΔHEM dup | L2T +/- (p) |", "|---|---|---|---|---|---|---|---|---|"]
    for k, c in rep["comparisons"].items():
        x = c["L2"]
        L.append(f"| {k} | {c['what']} | {ci(x['duplicate_group'])} | {ci(x['class'])} | +{x['gained']}/-{x['lost']} (p={x['mcnemar_p_records']:.3g}) | "
                 f"+{x['gained_unique']}/-{x['lost_unique']} (p={x['mcnemar_p_unique_pairs']:.3g}) | {ci(c['L1']['duplicate_group'])} | {ci(c['HEM']['duplicate_group'])} | "
                 f"+{c['L2T']['gained']}/-{c['L2T']['lost']} (p={c['L2T']['mcnemar_p_records']:.3g}) |")
    if rep["interaction"]:
        i = rep["interaction"]
        L += ["", f"* interaction {i['definition']}: {ci(i['duplicate_group'])} (dup groups), {ci(i['class'])} (classes); cells {i['cells']}"]
    if rep["reproduction"]:
        r = rep["reproduction"]
        L += ["", f"* reproduction A1 vs A: identical raw responses {r['identical_raw_responses']}/{r['n']}, identical predictions {r['identical_predictions']}, "
                  f"L2 correctness differs on {r['L2_correctness_differs']}; devices {r['devices']}"]
    if rep["a20"]:
        L += ["", "## A20", "", f"* {dict((k, v) for k, v in rep['a20'].items() if k != 'newly_recalled')}"]
    if rep["d1"]:
        L += ["", "## D1 references", "", f"* {rep['d1']}"]
    L += ["", "## Answer rank, families, cost", ""]
    for k, r in res.items():
        L.append(f"* {r['label']}: answer rank {r['answer_rank']}; L2 per family {r['L2_per_family']}; GT type named but not scored {r['named_gt_type_not_scored']}")
        if r.get("cost"):
            L.append(f"  - cost {r['cost']}")
    L += ["", "## Error attribution", ""] + [f"* {k}: {v}" for k, v in rep["attribution"].items()]
    L += ["", "## Recovered / degraded (L2)", ""]
    for k, c in rep["comparisons"].items():
        L.append(f"* {k}: recovered {Counter(x['gt'] for x in c['L2']['recovered']).most_common()}; degraded {Counter(x['gt'] for x in c['L2']['degraded']).most_common()}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
