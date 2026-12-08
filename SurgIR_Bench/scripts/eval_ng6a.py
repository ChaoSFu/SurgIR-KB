#!/usr/bin/env python3
"""Next Generation phase 6A: fair retrieval baseline (dev_v2 only, exploratory; Qwen3.5-9B, no API).

  python scripts/eval_ng6a.py        # after NG6F0-NG6F2 are synced back (F3 = P3A and F4 = NG4H4 are reused)

Five candidate generators, frozen (retrieval/candidates_ng6_dev_v2): F0 R2 (DINOv2), F1 R12b (SigLIP2 image-to-image),
F2 R13 (SigLIP2 image-to-text), F3 R14 = B0, F4 H4. Every run is P0 with only the generator changed (same prompt,
condition A = names, top 5, decoding, one GPU, .venv); this is checked run by run. All scoring uses the separate dev
ground truth (benchmark/dev_v2_ground_truth.jsonl) with the standard per-sample scorer.

Reported on 124 records and 94 unique pairs: type-level R@1/3/5/10/20 and MRR; the no-VLM control (the top-1 type's
canonical name rendered as the answer: strict L2, L2T, type-level R@1); the top-5 candidate-assisted run (L1, L2, L2T,
L3 strict, HEM, GT in the candidates, L2 with the GT inside / outside, right answers outside); the VLM gain over the
direct top 1; L2 per GT family.

Primary comparisons (fixed before the runs; Holm over the three): F3 - F0, F3 - F1, F3 - F2 in strict L2 of the
candidate-assisted run - exact McNemar on the 94 unique pairs, with duplicate-group bootstrap intervals (10,000, seed 0)
and class resampling as sensitivity. The same differences for the direct top 1 and R@5, and F4 - F3, are descriptive.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.dev_gt import load_dev_gt, score_record, score_run  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, mcnemar_exact, paired_bootstrap  # noqa: E402

F = {"F0": ("NG6F0", "R2"), "F1": ("NG6F1", "R12b"), "F2": ("NG6F2", "R13"), "F3": ("P3A", "B0"), "F4": ("NG4H4", "H4")}
PRIMARY = (("F3", "F0"), ("F3", "F1"), ("F3", "F2"))
KS = (1, 3, 5, 10, 20)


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
    ap.add_argument("--exp", nargs="*", default=[], help="override F=experiment id (e.g. F0=NG6MockF0 for a pipeline check)")
    ap.add_argument("--backend", default="local")
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--allow-mixed", action="store_true", help="pipeline check only: skip the environment checks")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--dev-gt", default="benchmark/dev_v2_ground_truth.jsonl")
    ap.add_argument("--candidates", default="retrieval/candidates_ng6_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--aliases", default="configs/answer_aliases.json")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng6a_dev_v2.md")
    a = ap.parse_args()
    e4, p3, ng5 = _script("eval_e4new"), _script("eval_p3"), _script("eval_ng5")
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
    uniq = [s for s in ids if not gt[s].get("duplicate_group") or gt[s]["duplicate_group"] == s]
    croot = resolve_path(a.candidates)
    cman = read_json(croot / "manifest.json")
    rank = {}
    for g in {g for _, g in F.values()}:
        p = croot / g / "candidates.jsonl"
        if sha256_file(p) != cman["generators"][g]["output"]["sha256"]:
            raise SystemExit(f"{g} candidates do not match their manifest")
        rank[g] = {r["sample_id"]: r["ranking"] for r in read_jsonl(p)}
    exp = {k: v[0] for k, v in F.items()} | dict(x.split("=", 1) for x in a.exp)

    # ---- runs
    runs, meta = {}, {}
    for k, (_, gen) in F.items():
        root = resolve_path(a.results_root) / exp[k] / a.backend / a.model
        if a.allow_mixed:
            cands = sorted(p.parent for p in root.glob("*/experiment_metadata.json") if read_json(p).get("status") == "completed")
            d = cands[-1] if cands else None
        else:
            d = e4.find_run(root, "A", gen, "venv", ".venv")[0] if (root.exists()) else None
            if d is None:                                   # find_run needs evaluated_results; phase-6 runs are scored here
                cands = sorted(p.parent for p in root.glob("*/experiment_metadata.json") if read_json(p).get("status") == "completed"
                               and (read_json(p).get("method_params") or {}).get("generator") == gen)
                d = cands[-1] if cands else None
        if d is None:
            raise SystemExit(f"not evaluated: no completed {exp[k]} run (generator {gen})")
        m = read_json(d / "experiment_metadata.json")
        mp = m.get("method_params") or {}
        if mp.get("candidates_sha256") != cman["generators"][gen]["output"]["sha256"] or int(mp.get("top_k", 0)) != 5 or mp.get("knowledge") != "names":
            raise SystemExit(f"{k}: {rel_to_bench(d)} is not generator {gen}, top 5, names")
        if not a.allow_mixed and not p3.devices(m)["single_device"]:
            raise SystemExit(f"{k}: {rel_to_bench(d)} did not run on one GPU")
        runs[k], meta[k] = d, m
    if not a.allow_mixed:
        envs = {k: e4.run_env(m) for k, m in meta.items()}
        if len({(e["torch"], e["transformers"]) for e in envs.values()}) > 1:
            raise SystemExit(f"the runs use different library versions: {envs}")
        if len({m["prompt"]["sha256"] for m in meta.values()}) > 1 or len({json.dumps(m.get("generation"), sort_keys=True) for m in meta.values()}) > 1:
            raise SystemExit("the runs use different prompts or decoding")
    sc = {k: score_run(d, gt, resolve_path(a.aliases)) for k, d in runs.items()}

    def correct(k, s, lvl):
        r = sc[k][s]
        if lvl == "L2T":
            return bool(r["L2"]["correct"]) or norm((r.get("prediction") or {}).get("L2")) in names_of.get(gtt[s], set())
        if lvl == "HEM":
            return bool(r["hierarchical_exact"])
        if lvl == "L3":
            return bool(r["L3"]["strict"]) if r["l3_evaluable"] else None
        return bool(r[lvl]["correct"])

    # ---- direct top 1 (no VLM): the top-1 type rendered as the answer
    direct = {}
    for k, (_, gen) in F.items():
        direct[k] = {}
        for s in ids:
            t = kbt[rank[gen][s][0]]
            rec = {"status": "success", "raw_response": json.dumps({"L1": t["family_name"], "L2": t["canonical_name"], "L3": "Unknown"})}
            direct[k][s] = score_record(gt[s], rec, resolve_path(a.aliases), gt)

    def gt_rank(gen, s):
        return rank[gen][s].index(gtt[s]) + 1 if gtt[s] in rank[gen][s] else None

    res = {}
    for k, (_, gen) in F.items():
        cand5 = {s: rank[gen][s][:5] for s in ids}
        out = {"run": rel_to_bench(runs[k]), "generator": gen, "generator_name": cman["generators"][gen]["name"]}
        for subset, keep in (("records", ids), ("unique_pairs", uniq)):
            rk = [gt_rank(gen, s) for s in keep]
            m = {f"R@{x}": rate([r is not None and r <= x for r in rk]) for x in KS}
            m["MRR"] = rate([1 / r if r else 0.0 for r in rk])
            m["top1_type_R@1"] = m["R@1"]
            m["top1_strict_L2"] = rate([bool(direct[k][s]["L2"]["correct"]) for s in keep])
            m["top1_L2T"] = rate([bool(direct[k][s]["L2"]["correct"]) or rank[gen][s][0] == gtt[s] for s in keep])
            for lvl in ("L1", "L2", "L2T", "L3", "HEM"):
                m[f"vlm_{lvl}"] = rate([correct(k, s, lvl) for s in keep])
            inn = [s for s in keep if gtt[s] in cand5[s]]
            outs = [s for s in keep if gtt[s] not in cand5[s]]
            m.update({"vlm_L2_given_in": rate([correct(k, s, "L2") for s in inn]), "vlm_L2_given_out": rate([correct(k, s, "L2") for s in outs]),
                      "n_gt_in": len(inn), "vlm_correct_outside": sum(correct(k, s, "L2") and gtt[s] not in cand5[s] for s in keep),
                      "vlm_gain_over_top1_L2": round((m["vlm_L2"] or 0) - (m["top1_strict_L2"] or 0), 6)})
            if sum(correct(k, s, "L2") for s in inn) + sum(correct(k, s, "L2") for s in outs) != sum(correct(k, s, "L2") for s in keep):
                raise SystemExit(f"denominator check failed for {k}")
            out[subset] = m
        pf = defaultdict(lambda: [0, 0, 0])
        for s in ids:
            pf[gt[s]["L1"]][0] += 1
            pf[gt[s]["L1"]][1] += correct(k, s, "L2")
            pf[gt[s]["L1"]][2] += bool(direct[k][s]["L2"]["correct"])
        out["per_family"] = {f: {"n": x[0], "vlm_L2": x[1], "top1_L2": x[2]} for f, x in sorted(pf.items(), key=lambda kv: -kv[1][0])}
        res[k] = out

    def paired(vec_ref, vec_new):
        r0 = [bool(x) for x in vec_ref]
        r1 = [bool(x) for x in vec_new]
        g = sum(y and not x for x, y in zip(r0, r1))
        lo = sum(x and not y for x, y in zip(r0, r1))
        us = {ids.index(s) for s in uniq}
        gu = sum(y and not x for i, (x, y) in enumerate(zip(r0, r1)) if i in us)
        lu = sum(x and not y for i, (x, y) in enumerate(zip(r0, r1)) if i in us)
        return {"diff": round(float(np.mean(r1) - np.mean(r0)), 6), "gained": g, "lost": lo, "mcnemar_p_records": float(f"{mcnemar_exact(lo, g):.6g}"),
                "gained_unique": gu, "lost_unique": lu, "mcnemar_p_unique": float(f"{mcnemar_exact(lu, gu):.6g}"),
                **{u: (lambda b: [round(b["ci_low"], 4), round(b["ci_high"], 4)])(paired_bootstrap(r0, r1, [cluster_key(gt[s], u) for s in ids], n_resamples=a.n_resamples))
                   for u in ("duplicate_group", "class")}}

    comps, pvals = {}, {}
    for new, ref in list(PRIMARY) + [("F4", "F3")]:
        e = {"vlm_L2": paired([correct(ref, s, "L2") for s in ids], [correct(new, s, "L2") for s in ids]),
             "vlm_L2T": paired([correct(ref, s, "L2T") for s in ids], [correct(new, s, "L2T") for s in ids]),
             "top1_strict_L2": paired([direct[ref][s]["L2"]["correct"] for s in ids], [direct[new][s]["L2"]["correct"] for s in ids]),
             "R@5": paired([(gt_rank(F[ref][1], s) or 99) <= 5 for s in ids], [(gt_rank(F[new][1], s) or 99) <= 5 for s in ids])}
        comps[f"{new} - {ref}"] = e
        if (new, ref) in PRIMARY:
            pvals[f"{new} - {ref}"] = e["vlm_L2"]["mcnemar_p_unique"]
    vlm_gain = {k: paired([direct[k][s]["L2"]["correct"] for s in ids], [correct(k, s, "L2") for s in ids]) for k in F}
    rep = {"phase": "Next Generation phase 6A: fair retrieval baseline", "split": sl.get("name"), "exploratory": True, "created_at": utc_now(),
           "dev_gt": {"path": rel_to_bench(resolve_path(a.dev_gt)), "sha256": gman["sha256"]}, "n_records": len(ids), "n_unique_pairs": len(uniq),
           "runs": {k: rel_to_bench(d) for k, d in runs.items()}, "results": res, "comparisons": comps, "vlm_gain_over_top1": vlm_gain,
           "primary": {"p": pvals, "holm": ng5.holm(pvals), "test": "exact McNemar on the 94 unique pairs (strict L2, candidate-assisted run)"},
           "candidates_manifest_sha256": sha256_file(croot / "manifest.json"), "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"},
           "bootstrap": {"n_resamples": a.n_resamples, "seed": 0}}
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    return 0


def markdown(rep: dict) -> str:
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = [f"# {rep['phase']} ({rep['split']}, exploratory)", "", f"* runs: {json.dumps(rep['runs'])}", f"* dev GT: {rep['dev_gt']}", "",
         "| F | generator | set | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | top-1 L2 | top-1 L2T | VLM L1 | VLM L2 | VLM L2T | VLM HEM | L2 GT in | L2 GT out | right outside | VLM - top 1 |",
         "|---|---|---|" + "---|" * 16]
    for k, r in rep["results"].items():
        for unit in ("records", "unique_pairs"):
            m = r[unit]
            L.append(f"| {k} | {r['generator_name']} | {unit} | " + " | ".join(pct(m[f'R@{x}']) for x in KS) + f" | {m['MRR']:.3f} | {pct(m['top1_strict_L2'])} | "
                     f"{pct(m['top1_L2T'])} | {pct(m['vlm_L1'])} | {pct(m['vlm_L2'])} | {pct(m['vlm_L2T'])} | {pct(m['vlm_HEM'])} | {pct(m['vlm_L2_given_in'])} | "
                     f"{pct(m['vlm_L2_given_out'])} | {m['vlm_correct_outside']} | {m['vlm_gain_over_top1_L2'] * 100:+.1f} |")
    L += ["", "## Comparisons (primary: VLM L2 of F3 - F0 / F1 / F2, Holm over 3, McNemar on unique pairs)", "",
          "| comparison | measure | diff | +/- records (p) | +/- unique (p) | CI dup groups | CI classes | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for c, d in rep["comparisons"].items():
        for meas, x in d.items():
            hp = rep["primary"]["holm"].get(c) if meas == "vlm_L2" else None
            L.append(f"| {c} | {meas} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p_records']:.3g}) | +{x['gained_unique']}/-{x['lost_unique']} "
                     f"({x['mcnemar_p_unique']:.3g}) | [{x['duplicate_group'][0] * 100:+.1f}, {x['duplicate_group'][1] * 100:+.1f}] | "
                     f"[{x['class'][0] * 100:+.1f}, {x['class'][1] * 100:+.1f}] | {'-' if hp is None else format(hp, '.4g')} |")
    L += ["", f"* VLM gain over the direct top 1 (strict L2): {json.dumps({k: (v['diff'], v['gained'], v['lost'], v['duplicate_group']) for k, v in rep['vlm_gain_over_top1'].items()})}",
          f"* per family: {json.dumps({k: r['per_family'] for k, r in rep['results'].items()})}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
