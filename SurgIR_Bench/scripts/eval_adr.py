#!/usr/bin/env python3
"""Evaluate ADR on the dev split (evaluation side: reads ground truth) - plans alone, or a finished observation run.

  python scripts/eval_adr.py --plans-only                                  # Step 2: are the plans discriminative for the GT?
  python scripts/eval_adr.py --run-dir results/ADR/dev_v2/<backend_model>/<run_id>

Plans: per variant, the share of samples whose selected attributes have usable knowledge for the GT type and separate it
from a rival (a candidate ranked above the GT, or the rank-2 candidate when the GT is first), and reference coverage.
Run: R@1/3/5/10/20, macro R@5, MRR, R@5 given GT in the top 20, recovery / regression / net gain against A0 at 1 and 5,
McNemar, recall on unique image pairs and cluster-bootstrap intervals (duplicate groups; GT classes), per family, unknown
rate, evidence for / against the GT type's KB knowledge (consistency with the KB, NOT attribute accuracy: there are no
independent attribute labels), calls, tokens, latency, and a failure breakdown. Everything is exploratory dev data.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.adr.index import compat_pairs, incompatible_sets  # noqa: E402
from surgir_bench.adr.rerank import judge  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, git_info, load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, write_json  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402

KS = (1, 3, 5, 10, 20)
CURVATURE_WORDS = (("RIGHT ANGLE", {"angled"}), ("CURVED", {"curved", "curved_sideways"}), ("STRAIGHT", {"straight"}))


def stated_curvature(label: str) -> set | None:
    """Curvature written in the class name (the only attribute whose class-name wording is unambiguous here)."""
    up = label.upper()
    return next((v for w, v in CURVATURE_WORDS if w in up), None)


def observation_checks(rows: dict, ids: list[str], gt: dict) -> dict:
    """Over the distinct calls: does the same (sample, attribute) get the same value in different calls, and does an
    observed curvature agree with the curvature in the class name? (No independent attribute labels exist.)"""
    uniq = {}
    for v, rr in rows.items():
        if v == "A0":
            continue
        for s in ids:
            r = rr[s]
            for o in r.get("observations", []):
                uniq.setdefault((s, r.get("call_key"), o["attribute"]), o)
    by = defaultdict(list)
    for (s, _, a), o in uniq.items():
        if o["status"] == "observed":
            by[(s, a)].append(o["observed_value"])
    multi = [v for v in by.values() if len(v) >= 2]
    cur = Counter()
    for (s, _, a), o in uniq.items():
        want = stated_curvature(gt[s]["original_label"]) if a == "curvature" else None
        if want is None:
            continue
        if o["status"] != "observed":
            cur["not_observed"] += 1
        else:
            cur[("agree" if o["observed_value"] in want else "disagree") + f"_{o.get('source_view')}_view"] += 1
    return {"distinct_observations": len(uniq), "seen_in_several_calls": len(multi), "same_value_every_call": sum(len(set(v)) == 1 for v in multi),
            "curvature_vs_class_name": dict(cur)}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def rank_of(ranking: list[str], t: str) -> int | None:
    return ranking.index(t) + 1 if t in ranking else None


def hit(r, k):
    return bool(r and r <= k)


def rivals(cands: list[str], gt: str) -> list[str]:
    r = rank_of(cands, gt)
    if r is None:
        return []
    return cands[:r - 1] if r > 1 else cands[1:2]


def plan_diag(plan: dict, gt: str, index: dict, cp) -> dict:
    """Does the plan contain an attribute that separates the GT type from a rival? (GT used for evaluation only)."""
    cands = plan["candidates"]
    if gt not in cands:
        return {"gt_in_pool": False, "gt_known": False, "effective": False}
    rv = rivals(cands, gt)
    known = eff = False
    for s in plan["selected"]:
        a = s["attribute"]
        g = index.get(f"{gt}|{a}")
        if not (g and g["can_support"]):
            continue
        known = True
        for t in rv:
            e = index.get(f"{t}|{a}")
            if e and e["can_support"] and incompatible_sets(a, g["attribute_values"], e["attribute_values"], cp):
                eff = True
    return {"gt_in_pool": True, "gt_known": known, "effective": eff}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/adr_v1.yaml")
    ap.add_argument("--plans-dir", help="default: plans_dir of --config")
    ap.add_argument("--plans-only", action="store_true")
    ap.add_argument("--run-dir")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--exclude-pairs-of", help="sample list (e.g. the pilot): leave out every sample with the same image pair")
    ap.add_argument("--out")
    a = ap.parse_args()
    if not a.plans_only and not a.run_dir:
        raise SystemExit("give --plans-only or --run-dir")
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    cfg = load_yaml(resolve_path(a.config))
    cp = compat_pairs(cfg)
    index = {r["index_id"]: r for r in read_jsonl(resolve_path(cfg["index"]["out_dir"]) / "evidence_index.jsonl")}
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    descs = {d["type_id"]: d for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    nm = lambda t: (descs.get(t) or {}).get("canonical_name", t)  # noqa: E731

    if a.plans_only:
        pdir = resolve_path(a.plans_dir or cfg.get("plans_dir", "results/ADR/dev_v2/plans"))
        plans = {v: {p["sample_id"]: p for p in read_jsonl(pdir / f"plans_{v}.jsonl")} for v in ("A1", "A2", "A3")}
        ids = sorted(plans["A1"])
        gt = {s: gt_all[s] for s in ids}
        cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
        gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
        rep = {"mode": "plans", "n_samples": len(ids), "variants": {}}
        pairs = {s: plans["A1"][s]["image_pair"] for s in ids}
        uniq = sorted({pairs[s] for s in ids})
        for v, pv in plans.items():
            d = {s: plan_diag(pv[s], gtt[s], index, cp) for s in ids}
            in_pool = [s for s in ids if d[s]["gt_in_pool"]]
            gt_any = {s: any(index.get(f"{gtt[s]}|{x}", {}).get("can_support") for x in cfg["index"]["attributes"]) for s in ids}
            first = {}
            for s in ids:
                first.setdefault(pairs[s], s)
            fam = defaultdict(lambda: [0, 0])
            for s in in_pool:
                fam[gt[s]["L1"]][0] += d[s]["effective"]
                fam[gt[s]["L1"]][1] += 1
            sel = [x for s in ids for x in pv[s]["selected"]]
            rep["variants"][v] = {
                "gt_in_pool": len(in_pool), "gt_type_has_any_usable_attribute": sum(gt_any[s] for s in in_pool),
                "plan_covers_gt": sum(d[s]["gt_known"] for s in in_pool), "plan_effective_for_gt": sum(d[s]["effective"] for s in in_pool),
                "plan_effective_unique_pairs": f"{sum(d[first[p]]['effective'] for p in uniq if d[first[p]]['gt_in_pool'])} / "
                                               f"{sum(d[first[p]]['gt_in_pool'] for p in uniq)}",
                "per_family_effective": {f: f"{x[0]}/{x[1]}" for f, x in sorted(fam.items())},
                "selected_attributes": len(sel), "with_reference_image": sum(any(e.get("file") for e in x["evidence"]) for x in sel),
                "with_two_states": sum(len(x["evidence"]) >= 2 for x in sel),
                "with_two_images": sum(sum(bool(e.get("file")) for e in x["evidence"]) >= 2 for x in sel)}
        L = ["# ADR Step 2: plan diagnostics against the GT (dev_v2; no VLM)", "",
             "A plan is effective for a sample if one of its selected attributes has usable KB knowledge for the GT type and a clearly "
             "different value for a rival (a candidate ranked above the GT, or the rank-2 candidate when the GT is first).", "",
             "| variant | GT in top 20 | GT type has any usable attribute | plan covers GT | plan effective for GT | effective (unique pairs) | "
             "selected attributes with image | with 2 states | with 2 images |", "|---|---|---|---|---|---|---|---|---|"]
        for v, x in rep["variants"].items():
            L.append(f"| {v} | {x['gt_in_pool']} | {x['gt_type_has_any_usable_attribute']} | {x['plan_covers_gt']} | {x['plan_effective_for_gt']} | "
                     f"{x['plan_effective_unique_pairs']} | {x['with_reference_image']} / {x['selected_attributes']} | {x['with_two_states']} | {x['with_two_images']} |")
        L += [""] + [f"* {v} effective per GT family: {x['per_family_effective']}" for v, x in rep["variants"].items()]
        out = resolve_path(a.out or ("reports/adr_plans_eval_dev_v2.md" if cfg["version"] == "adr_v1" else f"reports/adr_plans_eval_{cfg['version']}_dev_v2.md"))
    else:
        run = resolve_path(a.run_dir)
        man = read_json(run / "run_manifest.json")
        cfg = man["adr_config"]["settings"]                    # the settings the run used (adr_v1, adr_v2, ...)
        cp = compat_pairs(cfg)
        index = {r["index_id"]: r for r in read_jsonl(resolve_path(cfg["index"]["out_dir"]) / "evidence_index.jsonl")}
        variants = [v for v in man["variants"] if (run / f"rankings_{v}.jsonl").exists()]
        rows = {v: {r["sample_id"]: r for r in read_jsonl(run / f"rankings_{v}.jsonl")} for v in variants}
        ids = sorted(rows["A0"])
        excluded = None
        if a.exclude_pairs_of:                               # e.g. the samples whose results shaped adr_v2
            pairs = {r["sample_id"]: r["image_pair"] for r in read_jsonl(resolve_path(cfg["candidates"]["out_dir"])
                                                                         / f"candidates_r14_top{cfg['candidates']['top_k']}.jsonl")}
            drop = {pairs[x] for x in read_json(resolve_path(a.exclude_pairs_of))["sample_ids"]}
            excluded = {"list": a.exclude_pairs_of, "samples": sum(pairs[x] in drop for x in ids)}
            ids = [x for x in ids if pairs[x] not in drop]
            if not ids:
                raise SystemExit(f"no samples left after leaving out the image pairs of {a.exclude_pairs_of}")
            rows = {v: {x: rr[x] for x in ids} for v, rr in rows.items()}
        gt = {s: gt_all[s] for s in ids}
        cmap = gt_class_to_kb_type(list(gt.values()), resolve_path(a.kb_root))
        gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
        cands = {s: rows["A0"][s]["ranking"] for s in ids}
        rk = {v: {s: rank_of(rows[v][s]["ranking"], gtt[s]) for s in ids} for v in variants}
        uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
        in20 = [s for s in ids if rk["A0"][s]]
        res = {}
        for v in variants:
            r = rk[v]
            byc = defaultdict(list)
            for s in ids:
                byc[gt[s]["class_id"]].append(hit(r[s], 5))
            x = {"recall": {str(k): float(np.mean([hit(r[s], k) for s in ids])) for k in KS},
                 "unique_pairs": {str(k): float(np.mean([hit(r[s], k) for s in uniq])) for k in (1, 5)},
                 "macro_r5": float(np.mean([np.mean(b) for b in byc.values()])),
                 "mrr": float(np.mean([1 / r[s] if r[s] else 0.0 for s in ids])),
                 "cond_r5_given_top20": float(np.mean([hit(r[s], 5) for s in in20])) if in20 else None}
            if v != "A0":
                for k in (1, 5):
                    rec = [s for s in ids if hit(r[s], k) and not hit(rk["A0"][s], k)]
                    reg = [s for s in ids if hit(rk["A0"][s], k) and not hit(r[s], k)]
                    base_h = [hit(rk["A0"][s], k) for s in ids]
                    oth_h = [hit(r[s], k) for s in ids]
                    x[f"at{k}"] = {"recovery": rec, "regression": reg, "net": len(rec) - len(reg), "mcnemar_p": mcnemar_exact(len(reg), len(rec)),
                                   "ci_dup": paired_bootstrap(base_h, oth_h, [cluster_key(gt[s], "duplicate_group") for s in ids]),
                                   "ci_class": paired_bootstrap(base_h, oth_h, [cluster_key(gt[s], "class") for s in ids])}
                obs = [o for s in ids for o in rows[v][s].get("observations", [])]
                st = Counter(o["status"] for o in obs)
                x["observations"] = {"n": len(obs), "status": dict(st), "unknown_rate": (len(obs) - st.get("observed", 0)) / len(obs) if obs else None}
                ev = Counter()
                for s in ids:
                    for o in rows[v][s].get("observations", []):
                        if o["status"] == "observed":
                            sc, why = judge(index.get(f"{gtt[s]}|{o['attribute']}"), o["observed_value"], o["attribute"], cp)
                            ev["for_gt" if sc > 0 else "against_gt" if sc < 0 else f"neutral:{why}"] += 1
                x["evidence_vs_gt_knowledge"] = dict(ev)
                x["samples_reordered"] = sum(rows[v][s].get("changed", False) for s in ids)
                x["samples_with_observation"] = sum(rows[v][s].get("n_observed", 0) > 0 for s in ids)
                x["effective_attributes_mean"] = statistics.mean(
                    sum(1 for o in rows[v][s].get("observations", []) if o["status"] == "observed") for s in ids)
                # failure breakdown, GT in top 20 but not first
                fail = Counter()
                for s in in20:
                    if hit(r[s], 1):
                        continue
                    p = {"candidates": cands[s], "selected": [{"attribute": t} for t in rows[v][s].get("selected", [])]}
                    d = plan_diag(p, gtt[s], index, cp)
                    o_eff = [o for o in rows[v][s].get("observations", []) if o["status"] == "observed"]
                    js = [judge(index.get(f"{gtt[s]}|{o['attribute']}"), o["observed_value"], o["attribute"], cp)[0] for o in o_eff]
                    if not d["gt_known"]:
                        fail["knowledge: GT type has no usable knowledge on the selected attributes"] += 1
                    elif not d["effective"]:
                        fail["knowledge: no selected attribute separates GT from a rival"] += 1
                    elif not o_eff:
                        fail["evidence not visible: no attribute observed"] += 1
                    elif any(j < 0 for j in js) or not any(j > 0 for j in js):
                        fail["observation vs GT knowledge: observed values do not support the GT type"] += 1
                    else:
                        fail["reranking: GT supported but still not first"] += 1
                x["failures_not_top1"] = dict(fail.most_common())
                fam = defaultdict(lambda: [0, 0, 0])
                for s in ids:
                    f = fam[gt[s]["L1"]]
                    f[0] += hit(rk["A0"][s], 1)
                    f[1] += hit(r[s], 1)
                    f[2] += 1
                x["per_family_r1"] = {k_: f"{f[0]} -> {f[1]} / {f[2]}" for k_, f in sorted(fam.items())}
            res[v] = x
        calls = read_jsonl(run / "calls.jsonl") if (run / "calls.jsonl").exists() else []
        checks = observation_checks(rows, ids, gt)
        rep = {"mode": "run", "adr_version": cfg["version"], "run": rel_to_bench(run), "excluded": excluded, "backend": man["model"], "n_samples": len(ids), "n_unique_pairs": len(uniq),
               "n_gt_in_top20": len(in20), "results": res, "stats": man.get("stats"), "observation_checks": checks,
               "calls": {"made": len(calls), "success": sum(c["status"] == "success" for c in calls),
                         "input_tokens": sum(c.get("input_tokens") or 0 for c in calls), "output_tokens": sum(c.get("output_tokens") or 0 for c in calls),
                         "latency_s": round(sum(c.get("latency_ms") or 0 for c in calls) / 1000, 1)},
               "evaluator_git": {k: x for k, x in git_info().items() if k != "dirty_files"}}
        mock = man["model"].get("backend") == "mock"
        L = [f"# ADR evaluation ({cfg['version']}; {rep['run']}, {len(ids)} samples, {len(uniq)} unique image pairs)", "",
             *(["**MOCK BACKEND: configured strings, not model observations. Not an experimental result.**", ""] if mock else []),
             *([f"* left out: {excluded['samples']} samples sharing an image pair with `{excluded['list']}`", ""] if excluded else []),
             f"* backend {man['model']}; GT in the R14 top 20: {len(in20)}; calls {rep['calls']}", "",
             "| method | R@1 | R@3 | R@5 | R@10 | R@20 | macro R@5 | MRR | R@5 given GT in top 20 | R@1 / R@5 unique pairs | "
             "recovery / regression @1 | recovery / regression @5 | ΔR@1 [dup groups] | ΔR@5 [dup groups] |", "|---|" + "---|" * 13]
        lab = {"A0": "A0 R14", "A1": "A1 Fixed", "A2": "A2 Candidate-aware", "A3": "A3 Observation-aware ADR"}
        for v, x in res.items():
            rr = x["recall"]
            if v == "A0":
                tail = "- | - | - | -"
            else:
                c1, c5 = x["at1"]["ci_dup"], x["at5"]["ci_dup"]
                tail = (f"+{len(x['at1']['recovery'])} / -{len(x['at1']['regression'])} (p={x['at1']['mcnemar_p']:.3g}) | "
                        f"+{len(x['at5']['recovery'])} / -{len(x['at5']['regression'])} (p={x['at5']['mcnemar_p']:.3g}) | "
                        f"{100 * c1['diff']:+.1f} [{100 * c1['ci_low']:+.1f}, {100 * c1['ci_high']:+.1f}] | "
                        f"{100 * c5['diff']:+.1f} [{100 * c5['ci_low']:+.1f}, {100 * c5['ci_high']:+.1f}]")
            L.append(f"| {lab.get(v, v)} | {pct(rr['1'])} | {pct(rr['3'])} | {pct(rr['5'])} | {pct(rr['10'])} | {pct(rr['20'])} | {pct(x['macro_r5'])} | "
                     f"{x['mrr']:.3f} | {pct(x['cond_r5_given_top20'])} | {pct(x['unique_pairs']['1'])} / {pct(x['unique_pairs']['5'])} | {tail} |")
        for v, x in res.items():
            if v == "A0":
                continue
            L += ["", f"## {lab[v]}", "", f"* observations: {x['observations']}", f"* evidence against / for the GT type's KB knowledge: {x['evidence_vs_gt_knowledge']}",
                  f"* samples with an observed attribute: {x['samples_with_observation']}; reordered: {x['samples_reordered']}; "
                  f"mean observed attributes: {x['effective_attributes_mean']:.2f}",
                  f"* recovered @1: {', '.join(f'{s} ({nm(gtt[s])})' for s in x['at1']['recovery']) or '-'}",
                  f"* regressed @1: {', '.join(f'{s} ({nm(gtt[s])})' for s in x['at1']['regression']) or '-'}",
                  f"* recovered @5: {', '.join(x['at5']['recovery']) or '-'}; regressed @5: {', '.join(x['at5']['regression']) or '-'}",
                  f"* GT in top 20 but not first, by cause: {x['failures_not_top1']}", f"* R@1 per family (A0 -> {v}): {x['per_family_r1']}"]
        L += ["", "## Observation checks (all variants, distinct calls)", "",
              f"* same (sample, attribute) observed in several calls: {checks['seen_in_several_calls']}; same value every time: "
              f"{checks['same_value_every_call']}",
              f"* curvature against the class name (CURVED / STRAIGHT / RIGHT ANGLE), by the view the model reported: "
              f"{checks['curvature_vs_class_name']}",
              "* Neither is attribute accuracy: there are no independent attribute labels; class names state only some attributes."]
        out = resolve_path(a.out or f"reports/adr_eval_{run.name}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), rep)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"written: {rel_to_bench(out)} (+ .json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
