#!/usr/bin/env python3
"""Phase 10A evaluation side (the only Phase 10A code that reads GT): metrics, comparisons, Holm, reranking and fusion
transitions, pairwise discrimination, subsets, views, families, reference forms, efficiency, RQ and gate rules.

  python scripts/phase10a_eval.py

Reads the dev_v2 GT file only (sha256 checked against its manifest; the full ground_truth.jsonl is never opened).
Committed reports (aggregate tables, no per-sample GT): ../reports/phase10a_*.md.
Local only: reports/phase10a_eval.json (per-sample ids), retrieval/phase10a_dev_v2/predictions.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key, paired_bootstrap  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402
from surgir_bench.local_visual_matching import evaluation as LE  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

ROOT_REPORTS = Path(__file__).resolve().parents[2] / "reports"
CONFIG = "configs/phase10a_local_matching.yaml"
PRIMARY = [("L03", "L04"), ("L04", "L05"), ("L03", "L06"), ("L05", "L07"), ("L06", "L07"), ("L00", "L08-F"), ("L01", "L08-F"), ("L02", "L08-F")]
GENS = {"R14": "L00", "F-T02": "L01", "F-A07": "L02", "K00": "K00"}
LOCALS = {"L04": "Uniform Patch", "L05": "Foreground Patch", "L07": "High-res Foreground Patch"}
NAMES = {"L00": "R14", "L01": "Name + Alias RRF (F-T02)", "L02": "F-A07", "L03": "Global I2I (R12b)", "L04": "Uniform Patch Matching",
         "L05": "Foreground Patch Matching", "L06": "High-resolution Global I2I", "L07": "High-resolution Foreground Patch",
         "R13": "R13 (I2T)", "K00": "SigLIP2 zero-shot", "L04-qr": "Uniform Patch, query-to-reference only (diag.)",
         "L07-U": "High-resolution Uniform Patch (diag.)", "L08-U": "R14 + Uniform Patch", "L08-F": "R14 + Foreground Patch",
         "L08-H": "R14 + High-res Foreground Patch"}
RES = {"L00": "Native", "L01": "Native", "L02": "Native", "L03": "Native", "L04": "Native", "L05": "Native", "L06": "768", "L07": "768",
       "R13": "Native", "K00": "Native", "L04-qr": "Native", "L07-U": "768"}
HIST = {"L00": 0.347, "L01": 0.387, "L02": 0.395, "L03": 0.218, "R13": 0.274, "K00": 0.185}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def mrr(x):
    return "-" if x is None else f"{x:.3f}"


def ci(c, key="dL2_ci_dup", scale=100, f="{:+.1f}"):
    lo, hi = c[key]
    return f"[{f.format(scale * lo)}, {f.format(scale * hi)}]"


def file_of(name: str) -> str:
    return name.replace("@", "__").replace("#", "_only_")


def load_dev_gt(bench: Path, ids: list[str], sl_sha: str) -> dict:
    man = read_json(bench / "dev_v2_ground_truth.manifest.json")
    path = bench / "dev_v2_ground_truth.jsonl"
    if sha256_file(path) != man["sha256"] or man["sample_list_sha256"] != sl_sha:
        raise SystemExit("dev_v2 GT does not match its manifest / the sample list - refusing to evaluate")
    gt = {r["sample_id"]: r for r in read_jsonl(path)}
    if set(gt) != set(ids):
        raise SystemExit("dev GT and the dev list disagree")
    return gt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="retrieval/phase10a_dev_v2")
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--n-resamples", type=int, default=None)
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(CONFIG))
    nres = a.n_resamples or int(cfg["evaluation"]["n_resamples"])
    d = resolve_path(a.dir)
    man = read_json(d / "rank_manifest.json")
    if not all(man["checks"].values()) or not man["kb_v1_hash"]["unchanged"]:
        raise SystemExit("the ranking run failed its checks")
    audit = read_json(d / "audit" / "audit.json")
    bench = resolve_path(a.benchmark_root)
    sl_path = resolve_path(cfg["sample_list"])
    ids, _ = IN.dev_ids(sl_path)
    gt = load_dev_gt(bench, ids, sha256_file(sl_path))
    tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
    gtl = {s: U.gt_labels(gt[s], tax) for s in ids}
    unit = bp1tax.unit_of
    names = list(man["rankings"])
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings" / f"{file_of(n)}.jsonl")} for n in names}
    PS = {n: EV.per_sample(rk[n], ids, gtl, tax) for n in names}
    SUM = {n: EV.summarize(PS[n], ids, gtl, gt, unit) for n in names}
    reps = [r["sample_id"] for r in U.representatives([gt[s] for s in ids], unit)]
    R = {"created_at": utc_now(), "n": len(ids), "unique_pairs": len(reps), "n_resamples": nres, "summaries": SUM, "comparisons": {}}

    def cmp(ref, new, idx=None):
        return EV.compare(PS[ref], PS[new], idx or ids, gt, nres)

    # ------------------------------------------------------------------ primary comparisons (Holm over 8)
    prim = {f"{n}-vs-{r}": cmp(r, n) for r, n in PRIMARY}
    hp = U.holm({k: (v["p_mcnemar"] if v.get("p_mcnemar") is not None else 1.0) for k, v in prim.items()})
    for (r, n) in PRIMARY:
        k = f"{n}-vs-{r}"
        c = prim[k]
        c["holm_p"] = hp[k]
        c["dF1"] = round(SUM[n]["L2_macro_f1"] - SUM[r]["L2_macro_f1"], 6)
        c["dL2_unique"] = round(SUM[n]["unique_pair_L2_acc"] - SUM[r]["unique_pair_L2_acc"], 6)
        c["level"] = LE.evidence(c, hp[k], primary=True)
    R["comparisons"]["primary"] = prim

    # ------------------------------------------------------------------ secondary comparisons
    sec = {}
    pairs2 = [("L03", "L05"), ("L03", "L07"), ("L04", "L04-qr"), ("L06", "L07-U"), ("L00", "L08-U"), ("L00", "L08-H"), ("L03", "L00")]
    for g, gk in GENS.items():
        for lm in LOCALS:
            pairs2.append((gk, f"RR-{g}-{lm}"))
    for r, n in pairs2:
        c = cmp(r, n)
        c["dF1"] = round(SUM[n]["L2_macro_f1"] - SUM[r]["L2_macro_f1"], 6)
        c["dL2_unique"] = round(SUM[n]["unique_pair_L2_acc"] - SUM[r]["unique_pair_L2_acc"], 6)
        c["level"] = LE.evidence(c, None, primary=False)
        sec[f"{n}-vs-{r}"] = c
    R["comparisons"]["secondary"] = sec

    # ------------------------------------------------------------------ transitions (reranking / fusion vs generator)
    trans = {}
    ev = tax["eval_type"]

    def gt_in_head(gk):                                   # GT inside the 10 KB-type candidates that are re-ordered
        return {s for s in ids if any(ev.get(t, t) == gtl[s]["type"] for t in rk[gk][s][:10])}
    for g, gk in GENS.items():
        in10 = gt_in_head(gk)
        for lm in LOCALS:
            n = f"RR-{g}-{lm}"
            trans[n] = {**LE.transitions(PS[gk], PS[n], ids, unit, gt), "conditional": LE.conditional_correction(PS[gk], PS[n], ids, in10),
                        "generator": gk, "candidate_R@10": SUM[gk]["R@10"], "R@10_after": SUM[n]["R@10"]}
            if abs(SUM[n]["R@10"] - SUM[gk]["R@10"]) > 1e-12:
                raise SystemExit(f"R@10 changed by reranking {n}: implementation error")
    in10 = gt_in_head("L00")
    for tag in ("U", "F", "H"):
        n = f"L08-{tag}"
        trans[n] = {**LE.transitions(PS["L00"], PS[n], ids, unit, gt), "conditional": LE.conditional_correction(PS["L00"], PS[n], ids, in10),
                    "generator": "L00", "candidate_R@10": SUM["L00"]["R@10"], "R@10_after": SUM[n]["R@10"]}
        if abs(SUM[n]["R@10"] - SUM["L00"]["R@10"]) > 1e-12:
            raise SystemExit(f"R@10 changed by fusion {n}: implementation error")
    for lm in ("L04", "L05", "L07", "L06"):
        trans[f"{lm}-vs-L03"] = LE.transitions(PS["L03"], PS[lm], ids, unit, gt)
    R["transitions"] = trans

    # ------------------------------------------------------------------ pairwise discrimination (inside R14 top 10)
    Z = np.load(d / "type_scores.npz")
    types = [str(t) for t in Z["types"]]
    if [str(x) for x in Z["ids"]] != ids:
        raise SystemExit("type-score order differs from the dev list")
    sc = {n: Z[f"{n}__dual"] for n in ("L03", "L04", "L05", "L06", "L07")}
    pw = LE.pairwise(rk["L00"], sc, types, ids, gtl, tax)
    dup = {s: cluster_key(gt[s], "duplicate_group") for s in ids}
    pair_res = {}
    for g_name, l_name in (("L03", "L04"), ("L03", "L05"), ("L03", "L07"), ("L06", "L07")):
        keys = sorted(pw["win"][g_name])
        gw = [pw["win"][g_name][s] for s in keys]
        lw = [pw["win"][l_name][s] for s in keys]
        bs = paired_bootstrap(gw, lw, [dup[s] for s in keys], n_resamples=nres)
        fc = LE.four_cell(pw["top1_ok"][g_name], pw["top1_ok"][l_name])
        pair_res[f"{l_name}-vs-{g_name}"] = {"n_gt_in_top10": len(keys), "win_global": round(float(np.mean(gw)), 6), "win_local": round(float(np.mean(lw)), 6),
                                             "diff": round(bs["diff"], 6), "ci_dup": [round(bs["ci_low"], 6), round(bs["ci_high"], 6)], "four_cell_r14_top1_wrong": fc}
    R["pairwise"] = pair_res

    # ------------------------------------------------------------------ subsets
    fam = {s: gtl[s]["L1"] for s in ids}
    kbfam = {t["type_id"]: t["kb_family"] for t in tax["types"]}
    hemo = [s for s in ids if kbfam.get(gtl[s]["kb_type"]) == "hemostatic_forceps"]
    caki = caki_subset(d, ids)
    subsets = {"all": ids, "unique_pairs": reps, "R14_correct": [s for s in ids if PS["L00"][s]["correct"]],
               "R14_wrong": [s for s in ids if not PS["L00"][s]["correct"]], "GT_in_R14_top10": sorted(in10, key=ids.index),
               "R14_wrong_same_family": [s for s in ids if not PS["L00"][s]["correct"] and PS["L00"][s]["pred_L1"] == gtl[s]["L1"]],
               "R14_wrong_cross_family": [s for s in ids if not PS["L00"][s]["correct"] and PS["L00"][s]["pred_L1"] != gtl[s]["L1"]],
               "CAKI_stable_but_wrong": caki, "hemostatic_forceps_kb_family": hemo,
               "other_kb_families": [s for s in ids if s not in set(hemo)]}
    sub_methods = ["L00", "L03", "L04", "L05", "L06", "L07", "L08-U", "L08-F", "L08-H", "RR-R14-L05"]
    R["subsets"] = {k: {"n": len(v), **{m: (round(float(np.mean([PS[m][s]["correct"] for s in v])), 6) if v else None) for m in sub_methods}}
                    for k, v in subsets.items()}
    for k in ("R14_wrong", "GT_in_R14_top10", "R14_wrong_same_family", "R14_wrong_cross_family", "CAKI_stable_but_wrong", "hemostatic_forceps_kb_family"):
        v = subsets[k]
        R["subsets"][k]["pairwise_win_L03_L05"] = ([round(float(np.mean([pw["win"]["L03"][s] for s in v if s in pw["win"]["L03"]])), 4),
                                                    round(float(np.mean([pw["win"]["L05"][s] for s in v if s in pw["win"]["L05"]])), 4)]
                                                   if any(s in pw["win"]["L03"] for s in v) else None)

    # ------------------------------------------------------------------ views, families, reference forms
    R["views"] = {m: {"top": SUM[f"{m}@top"]["L2_acc"], "side": SUM[f"{m}@side"]["L2_acc"], "dual": SUM[m]["L2_acc"]}
                  for m in ("L03", "L04", "L05", "L06", "L07")}
    famrows = defaultdict(list)
    for s in ids:
        famrows[fam[s]].append(s)
    R["families"] = {f: {"n": len(v), **{m: round(float(np.mean([PS[m][s]["correct"] for s in v])), 4) for m in ("L03", "L04", "L05", "L00", "L08-F")}}
                     for f, v in sorted(famrows.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    reps_kb = read_jsonl(resolve_path("knowledge/fineg_kb_v1/representatives.jsonl"))
    forms = defaultdict(set)
    for r in reps_kb:
        forms[r["type_id"]].add(r.get("modality"))
    both = [s for s in ids if {"photo", "illustration"} <= forms.get(gtl[s]["kb_type"], set())]
    app = {"n": len(both)}
    for m in ("L03", "L04", "L05"):
        ph = EV.per_sample(rk[f"{m}#photo"], both, gtl, tax)
        il = EV.per_sample(rk[f"{m}#illus"], both, gtl, tax)
        bs = paired_bootstrap([il[s]["correct"] for s in both], [ph[s]["correct"] for s in both], [dup[s] for s in both], n_resamples=nres)
        app[m] = {"photo_only": round(float(np.mean([ph[s]["correct"] for s in both])), 6), "illus_only": round(float(np.mean([il[s]["correct"] for s in both])), 6),
                  "all_refs": round(float(np.mean([PS[m][s]["correct"] for s in both])), 6), "gap_photo_minus_illus": round(bs["diff"], 6),
                  "gap_ci_dup": [round(bs["ci_low"], 6), round(bs["ci_high"], 6)],
                  "MRR_photo": round(float(np.mean([ph[s]["rr"] for s in both])), 6), "MRR_illus": round(float(np.mean([il[s]["rr"] for s in both])), 6)}
    R["reference_forms"] = app

    # ------------------------------------------------------------------ foreground and efficiency
    fgs = foreground_stats(d)
    R["foreground"] = fgs
    tm = read_json(d / "timing.json") if (d / "timing.json").exists() else {}
    mn = {r: read_json(d / r / "manifest.json") for r in ("native", "high")}
    R["efficiency"] = {"timing": tm, "manifests": {r: {k: mn[r][k] for k in ("timing", "memory_max", "reference_token_cache_GiB", "reference_tokens_stored",
                                                                             "foreground", "n_query_images", "n_reference_images")} for r in mn},
                       "audit_storage_estimate_GiB": audit["encoder"]["high_resolution"]["storage_estimate_GiB"]}

    # ------------------------------------------------------------------ RQ, gates, decision
    R["rq"], R["gates"], R["decision"] = decisions(R, SUM, PS, ids, gtl, fgs)
    R["per_sample"] = {n: {s: {"pred": PS[n][s]["pred"], "rank": PS[n][s]["rank"]} for s in ids} for n in
                       ("L00", "L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08-U", "L08-F", "L08-H", "RR-R14-L05")}
    R["subset_ids"] = {k: v for k, v in subsets.items() if k not in ("all",)}
    out_local = resolve_path("reports")
    out_local.mkdir(exist_ok=True)
    write_json(out_local / "phase10a_eval.json", R)
    with open(d / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        ms = list(R["per_sample"])
        w.writerow(["sample_id", "gt_eval_type", "gt_L1", *[f"{m}_{k}" for m in ms for k in ("top1", "gt_rank")]])
        for s in ids:
            w.writerow([s, gtl[s]["type"], gtl[s]["L1"], *[x for m in ms for x in (PS[m][s]["pred"], PS[m][s]["rank"])]])
    write_reports(R, SUM, man, audit)
    print({k: R["decision"][k] for k in ("final",)}, {k: v["verdict"] for k, v in R["rq"].items()})
    return 0


def caki_subset(d: Path, ids: list[str]) -> list[str]:
    p = d / "inputs" / "caki_stable_but_wrong.json"
    if not p.exists():
        return []
    x = read_json(p)
    if set(x["sample_ids"]) - set(ids):
        raise SystemExit("CAKI subset holds non-dev ids")
    return [s for s in ids if s in set(x["sample_ids"])]


def foreground_stats(d: Path) -> dict:
    out = {}
    reps = read_jsonl(resolve_path("knowledge/fineg_kb_v1/representatives.jsonl"))
    modal = np.repeat(np.array([r.get("modality") for r in reps]), 4)
    for res in ("native", "high"):
        z = np.load(d / res / "pairs.npz")
        qk, rk_ = z["query_keep"], z["ref_keep"]
        qkey = read_json(d / res / "manifest.json")["query_key"]
        qview = np.array([m["view"] for m in read_json(d / res / f"query_{qkey}.json")["images"]])
        o = {"grid_tokens": int(qk.shape[1])}
        for v in ("topCam", "sideView"):
            sel = qview == v
            o[f"query_{v}"] = {"images": int(sel.sum()), "kept_share_median": round(float(np.median(qk[sel].mean(1))), 4),
                               "kept_patches_median": float(np.median(qk[sel].sum(1))), "kept_patches_p10": float(np.percentile(qk[sel].sum(1), 10)),
                               "fallbacks": int(sum(str(s) != "ok" for s in z["query_status"][sel])),
                               "pixel_share_median": round(float(np.median(z["query_pixel_share"][sel])), 4)}
        for m in ("photo", "illustration"):
            sel = modal == m
            o[f"reference_{m}"] = {"images": int(sel.sum()), "kept_share_median": round(float(np.median(rk_[sel].mean(1))), 4),
                                   "kept_share_p10": round(float(np.percentile(rk_[sel].mean(1), 10)), 4),
                                   "fallbacks": int(sum(str(s) != "ok" for s in z["ref_status"][sel]))}
        o["fallback_share_all_images"] = round(float((sum(str(s) != "ok" for s in z["query_status"]) + sum(str(s) != "ok" for s in z["ref_status"]))
                                                     / (len(z["query_status"]) + len(z["ref_status"]))), 4)
        out[res] = o
    return out


def leave_top_class_out(ref: dict, new: dict, ids: list[str], gtl: dict) -> float | None:
    net = Counter()
    for s in ids:
        net[gtl[s]["type"]] += int(new[s]["correct"]) - int(ref[s]["correct"])
    if not net:
        return None
    top = max(net, key=lambda k: (net[k], k))
    keep = [s for s in ids if gtl[s]["type"] != top]
    return (sum(new[s]["correct"] for s in keep) - sum(ref[s]["correct"] for s in keep)) / len(keep) if keep else None


def decisions(R, SUM, PS, ids, gtl, fgs):
    P, S, T, PW = R["comparisons"]["primary"], R["comparisons"]["secondary"], R["transitions"], R["pairwise"]
    rq = {}

    def one(c):
        return LE.decide(c["level"], c["dF1"], c["dMRR"], c["dL2"])

    rq["RQ1"] = {"verdict": one(P["L04-vs-L03"]), "basis": "L04 vs L03", "also": {"L05-vs-L03": one(S["L05-vs-L03"])}}
    rq["RQ2"] = {"verdict": one(P["L05-vs-L04"]), "basis": "L05 vs L04"}
    v6, v7 = one(P["L06-vs-L03"]), one(P["L07-vs-L05"])
    pos = {"SUPPORTED", "PARTIALLY_SUPPORTED"}
    rq["RQ3"] = {"verdict": "SUPPORTED" if v6 == v7 == "SUPPORTED" else ("PARTIALLY_SUPPORTED" if (v6 in pos or v7 in pos) else
                                                                       ("NOT_SUPPORTED" if v6 == v7 == "NOT_SUPPORTED" else "INCONCLUSIVE")),
                 "basis": {"L06-vs-L03": v6, "L07-vs-L05": v7, "L07-vs-L06": one(P["L07-vs-L06"])}}
    p5 = PW["L05-vs-L03"]
    rq["RQ4"] = {"verdict": "SUPPORTED" if p5["ci_dup"][0] > 0 else ("PARTIALLY_SUPPORTED" if p5["diff"] > 0 else "NOT_SUPPORTED"),
                 "basis": "pairwise win rate L05 - L03 inside the R14 top 10"}
    rq["RQ5"] = {"verdict": one(S["RR-R14-L05-vs-L00"]), "basis": "R14 top-10 reranked by L05 vs R14",
                 "also": {k: one(S[f"RR-R14-{k}-vs-L00"]) for k in ("L04", "L07")}}
    c6 = [P["L08-F-vs-L00"], S["RR-F-T02-L05-vs-L01"], S["RR-F-A07-L05-vs-L02"]]
    if all(c["dL2"] <= 0 for c in c6):
        v = "NOT_SUPPORTED"
    elif all(c["dL2"] > 0 for c in c6) and any(c["level"] == "statistically_supported" for c in c6):
        v = "SUPPORTED"
    else:
        v = "PARTIALLY_SUPPORTED"
    rq["RQ6"] = {"verdict": v, "basis": "L08-F vs L00, L05 rerank of F-T02 / F-A07 vs the generator"}
    t = T["L08-F"]
    cr = t["corruption_rate"] or 0.0
    rq["RQ7"] = {"verdict": "SUPPORTED" if (t["net"] > 0 and cr <= 0.10) else ("PARTIALLY_SUPPORTED" if t["net"] > 0 else "NOT_SUPPORTED"),
                 "basis": "L08-F transitions vs R14", "also_RR-R14-L05": {k: T["RR-R14-L05"][k] for k in ("net", "corruption_rate")}}
    ap = R["reference_forms"]
    if ap["n"] < 20:
        v = "INCONCLUSIVE"
    elif ap["L05"]["gap_photo_minus_illus"] < ap["L03"]["gap_photo_minus_illus"] - 0.03 and ap["L05"]["illus_only"] >= ap["L03"]["illus_only"]:
        v = "PARTIALLY_SUPPORTED"
    else:
        v = "NOT_SUPPORTED"
    rq["RQ8"] = {"verdict": v, "basis": "photo-minus-illustration gap, L05 vs L03"}
    vw = R["views"]
    dt, ds = vw["L05"]["top"] - vw["L03"]["top"], vw["L05"]["side"] - vw["L03"]["side"]
    rq["RQ9"] = {"verdict": "SUPPORTED" if (dt * ds < 0 or abs(dt - ds) >= 0.05) else "NOT_SUPPORTED", "basis": {"delta_top": round(dt, 4), "delta_side": round(ds, 4)}}
    tm = R["efficiency"]["timing"]
    nat = tm.get("native", {})
    full = nat.get("full_94_match_s_per_record")
    cache = R["efficiency"]["manifests"]["native"]["reference_token_cache_GiB"]
    if full is None:
        v = "NOT_EVALUATED"
    elif full <= 1.0 and cache <= 5.0:
        v = "SUPPORTED"
    elif nat.get("top10_match_s_per_record", 99) <= 1.0:
        v = "PARTIALLY_SUPPORTED"
    else:
        v = "NOT_SUPPORTED"
    rq["RQ10"] = {"verdict": v, "basis": {"full_94_match_s_per_record": full, "native_reference_cache_GiB": cache}}

    # gates
    gates = {}
    a1 = {}
    for lm in ("L04", "L05"):
        c = P["L04-vs-L03"] if lm == "L04" else S["L05-vs-L03"]
        loo = leave_top_class_out(PS["L03"], PS[lm], ids, gtl)
        a1[lm] = {"dL2": c["dL2"], "dL2_unique": c["dL2_unique"], "dF1": c["dF1"], "dMRR": c["dMRR"], "leave_top_class_out_dL2": loo,
                  "pass": c["dL2"] >= 0.03 and c["dL2_unique"] > 0 and c["dF1"] >= -0.01 and c["dMRR"] >= -0.01 and (loo or 0) > 0}
    a2 = {}
    for lm in ("L04", "L05"):
        p = PW[f"{lm}-vs-L03"]
        fc = p["four_cell_r14_top1_wrong"]
        a2[lm] = {"win_diff": p["diff"], "ci_dup": p["ci_dup"], "gw_lc": fc["global_wrong_local_correct"], "gc_lw": fc["global_correct_local_wrong"],
                  "pass": p["ci_dup"][0] > 0 and fc["global_wrong_local_correct"] > fc["global_correct_local_wrong"]}
    gates["A"] = {"A1": a1, "A2": a2, "pass": any(x["pass"] for x in a1.values()) or any(x["pass"] for x in a2.values())}
    c = P["L08-F-vs-L00"]
    t = T["L08-F"]
    tu = t["unique"]
    b = {"dL2": c["dL2"], "unique_net": tu["net"], "corrected": t["corrected"], "corrupted": t["corrupted"], "dF1": c["dF1"], "dMRR": c["dMRR"],
         "L2": SUM["L08-F"]["L2_acc"], "min_L01_L02": min(SUM["L01"]["L2_acc"], SUM["L02"]["L2_acc"])}
    b["pass"] = (b["dL2"] >= 0.03 and b["unique_net"] > 0 and b["corrected"] >= 2 * b["corrupted"] and b["dF1"] >= -0.01 and b["dMRR"] >= -0.01
                 and b["L2"] >= b["min_L01_L02"] - 0.01)
    gates["B"] = b
    gained, lost = set(c["gained_ids"]), set(c["lost_ids"])
    netc = Counter()
    for s in gained:
        netc[gtl[s]["type"]] += 1
    for s in lost:
        netc[gtl[s]["type"]] -= 1
    net_total = len(gained) - len(lost)
    top_share = (max(netc.values()) / net_total) if net_total > 0 and netc else None
    vw = R["views"]
    view_ok = (vw["L05"]["top"] - vw["L03"]["top"] >= 0) and (vw["L05"]["side"] - vw["L03"]["side"] >= 0)
    form_ok = (ap["L05"]["photo_only"] - ap["L03"]["photo_only"] >= 0) and (ap["L05"]["illus_only"] - ap["L03"]["illus_only"] >= 0)
    fb = max(fgs["native"]["fallback_share_all_images"], fgs["high"]["fallback_share_all_images"])
    attrib = not (P["L07-vs-L06"]["dL2"] <= 0 and S["L05-vs-L03"]["dL2"] <= 0)
    gates["C"] = {"top_class_share_of_net": top_share, "net_total": net_total, "views_both_non_negative": view_ok, "forms_both_non_negative": form_ok,
                  "foreground_fallback_share": fb, "local_attribution": attrib, "rq10": rq["RQ10"]["verdict"],
                  "pass": (top_share is not None and top_share <= 0.5) and view_ok and form_ok and fb <= 0.05 and attrib and rq["RQ10"]["verdict"] != "NOT_SUPPORTED"}
    A, B, C = gates["A"]["pass"], gates["B"]["pass"], gates["C"]["pass"]
    if A and B and C:
        final = "GO"
    elif A or any(rq[k]["verdict"] == "SUPPORTED" for k in ("RQ4", "RQ5", "RQ6")):
        final = "CONDITIONAL GO"
    else:
        final = "NO-GO"
    return rq, gates, {"final": final, "A": A, "B": B, "C": C}


# ---------------------------------------------------------------------------------------------------- reports
def write_reports(R, SUM, man, audit):
    P, S, T = R["comparisons"]["primary"], R["comparisons"]["secondary"], R["transitions"]
    head = ("> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。"
            f"由 `SurgIR_Bench/scripts/phase10a_eval.py` 生成（{R['created_at'][:19]}Z，bootstrap {R['n_resamples']} 次）。\n")

    def row_a(m):
        s = SUM[m]
        return f"| {m} | {NAMES[m]} | {RES.get(m, '-')} | {pct(s['L1_acc'])} | {pct(s['L2_acc'])} | {pct(s['L2_macro_f1'])} | {mrr(s['MRR'])} | {pct(s['R@5'])} | {pct(s['R@20'])} | {pct(s['unique_pair_L2_acc'])} |"

    def crow(key, c):
        return (f"| {key} | {100 * c['dL2']:+.1f} {ci(c)} | {ci(c, 'dL2_ci_class')} | {100 * c['dL2_unique']:+.1f} | {100 * c['dF1']:+.1f} | "
                f"{c['dMRR']:+.3f} {ci(c, 'dMRR_ci_dup', 1, '{:+.3f}')} | {c['unique_gained']} / {c['unique_lost']} | "
                f"{c['p_mcnemar']:.3g} | {('%.3g' % c['holm_p']) if 'holm_p' in c else '-'} | {LEVEL[c['level']]} |")

    chead = ("| 比较 | ΔL2 [重复组 95% CI] | ΔL2 类别 CI | Δ唯一对 L2 | ΔMacro-F1 | ΔMRR [CI] | 唯一对 纠正 / 改错 | McNemar p | Holm p | 证据等级 |\n"
             "|---|---|---|---|---|---|---|---|---|---|")
    # ---- baseline reproduction
    lines = ["# Phase 10A：冻结基线复现", "", head, "## 1. 排序复现（审计与排序脚本）", "",
             "| 检查 | 结果 |", "|---|---|"]
    for k, v in audit["checks"].items():
        if k.endswith("_124") or k.startswith("phase8") or k.startswith("original") or k.startswith("patch_path"):
            lines.append(f"| {k} | {'通过' if v else '未通过'} |")
    for k, v in man["checks"].items():
        lines.append(f"| {k} | {'通过' if v else '未通过'} |")
    lines += ["", "## 2. 指标与历史冻结结果", "", "| ID | 方法 | 本轮 L2 | 历史 L2 | 一致 | Macro-F1 | MRR |", "|---|---|---|---|---|---|---|"]
    for m, h in HIST.items():
        s = SUM[m]
        lines.append(f"| {m} | {NAMES[m]} | {pct(s['L2_acc'])} | {pct(h)} | {'是' if abs(s['L2_acc'] - h) < 0.0005 else '否'} | {pct(s['L2_macro_f1'])} | {mrr(s['MRR'])} |")
    lines += ["", "历史值来自 Phase 8 报告（`reports/phase8_final_summary.md`）。本轮的数值由同一组冻结排序和同一评价器重新计算，不是抄录。"]
    (ROOT_REPORTS / "phase10a_baseline_reproduction.md").write_text("\n".join(lines) + "\n")

    # ---- direct recognition
    fg = R["foreground"]
    lines = ["# Phase 10A：94 类直接识别（表 A）、视角（表 E）与家族（表 F）", "", head, "## 表 A：直接识别", "",
             "| ID | 方法 | 分辨率 | L1 Acc | L2 Acc | L2 Macro-F1 | MRR | R@5 | R@20 | 唯一对 L2 |", "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [row_a(m) for m in ("L00", "L01", "L02", "L03", "L04", "L05", "L06", "L07")]
    lines += ["", "补充与诊断（不进入主要比较）：", "", "| ID | 方法 | 分辨率 | L1 Acc | L2 Acc | L2 Macro-F1 | MRR | R@5 | R@20 | 唯一对 L2 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [row_a(m) for m in ("R13", "K00", "L04-qr", "L07-U")]
    lines += ["", "R@1 / 3 / 10：", "", "| ID | R@1 | R@3 | R@10 |", "|---|---|---|---|"]
    lines += [f"| {m} | {pct(SUM[m]['R@1'])} | {pct(SUM[m]['R@3'])} | {pct(SUM[m]['R@10'])} |" for m in ("L03", "L04", "L05", "L06", "L07", "L04-qr", "L07-U")]
    lines += ["", "## 主要比较 1–5（Holm 校正覆盖全部 8 个主要比较）", "", chead]
    lines += [crow(f"{n} vs {r}", P[f"{n}-vs-{r}"]) for r, n in PRIMARY[:5]]
    lines += ["", "次要：", "", chead]
    lines += [crow(k.replace("-vs-", " vs "), S[k]) for k in ("L05-vs-L03", "L07-vs-L03", "L04-qr-vs-L04", "L07-U-vs-L06")]
    lines += ["", "**相对全局 I2I（L03）的逐条变化**（记录级；括号内为唯一图像对）", "", "| 方法 | 两者都对 | 两者都错 | 纠正 | 改错 | 净 |", "|---|---|---|---|---|---|"]
    for lm in ("L04", "L05", "L06", "L07"):
        t = T[f"{lm}-vs-L03"]
        lines.append(f"| {lm} | {t['both_correct']} | {t['both_wrong']} | {t['corrected']} ({t['unique']['corrected']}) | {t['corrupted']} ({t['unique']['corrupted']}) | {t['net']:+d} ({t['unique']['net']:+d}) |")
    lines += ["", "## 表 E：视角", "", "| 方法 | TopCam L2 | SideView L2 | 双视角 L2 |", "|---|---|---|---|"]
    for m in ("L03", "L04", "L05", "L06", "L07"):
        v = R["views"][m]
        lines.append(f"| {NAMES[m]} | {pct(v['top'])} | {pct(v['side'])} | {pct(v['dual'])} |")
    lines += ["", "单视角使用同一视角规则（topCam 用四个旋转角的参考图，sideView 用 0 度参考图），不重新选择视角聚合方式。", "",
              "## 表 F：按 GT 家族（L1）", "", "| 家族 | N | Global I2I | Uniform Patch | Foreground Patch | R14 | R14 + Local (L08-F) |", "|---|---|---|---|---|---|---|"]
    for f, v in R["families"].items():
        lines.append(f"| {f} | {v['n']} | {pct(v['L03'])} | {pct(v['L04'])} | {pct(v['L05'])} | {pct(v['L00'])} | {pct(v['L08-F'])} |")
    lines += ["", "## 前景提取（fgp_v2，修订 1）", "", "| 分辨率 | 对象 | 图像 | 保留 Patch 比例（中位） | 其他 | 回退 |", "|---|---|---|---|---|---|"]
    for res in ("native", "high"):
        o = fg[res]
        for v in ("topCam", "sideView"):
            q = o[f"query_{v}"]
            lines.append(f"| {res} | 查询 {v} | {q['images']} | {pct(q['kept_share_median'])}% | 保留 Patch 数中位 {q['kept_patches_median']:.0f}（第 10 百分位 {q['kept_patches_p10']:.0f}），前景像素中位 {pct(q['pixel_share_median'])}% | {q['fallbacks']} |")
        for m in ("photo", "illustration"):
            r = o[f"reference_{m}"]
            lines.append(f"| {res} | 参考图 {m}（含旋转） | {r['images']} | {pct(r['kept_share_median'])}% | 第 10 百分位 {pct(r['kept_share_p10'])}% | {r['fallbacks']} |")
        lines.append(f"| {res} | 全部图像回退比例 | | | | {pct(o['fallback_share_all_images'])}% |")
    (ROOT_REPORTS / "phase10a_direct_recognition_results.md").write_text("\n".join(lines) + "\n")

    # ---- candidate reranking
    lines = ["# Phase 10A：候选受控重排（表 B）", "", head,
             "每个候选生成器的 Top-10 内按局部类型分数重排，第 10 位之后保持原顺序。重排前后 R@10 逐条记录相同（评价脚本检查，不同即判实现错误）。", "",
             "## 表 B", "", "| 候选生成器 | 重排器 | 候选 R@10 | 重排前 L2 | 重排后 L2 | Δ [重复组 CI] | Macro-F1 | MRR | 纠正 / 改错 | 条件纠正率 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for g, gk in GENS.items():
        for lm, lname in LOCALS.items():
            n = f"RR-{g}-{lm}"
            c, t = S[f"{n}-vs-{gk}"], T[n]
            cc = t["conditional"]
            lines.append(f"| {g} | {lname} | {pct(SUM[gk]['R@10'])} | {pct(SUM[gk]['L2_acc'])} | {pct(SUM[n]['L2_acc'])} | {100 * c['dL2']:+.1f} {ci(c)} | "
                         f"{pct(SUM[n]['L2_macro_f1'])} | {mrr(SUM[n]['MRR'])} | {t['corrected']} / {t['corrupted']} | "
                         f"{cc['corrected']} / {cc['original_wrong_gt_in_top10']} |")
    lines += ["", "K00（SigLIP2 零样本）为补充候选来源。条件纠正率 = 纠正数 / 原始错误且 GT 在 Top-10 内的记录数。", "", "## 统计（次要比较，无 Holm）", "", chead]
    for g, gk in GENS.items():
        for lm in LOCALS:
            k = f"RR-{g}-{lm}-vs-{gk}"
            lines.append(crow(k.replace("-vs-", " vs "), S[k]))
    (ROOT_REPORTS / "phase10a_candidate_reranking_results.md").write_text("\n".join(lines) + "\n")

    # ---- fusion
    lines = ["# Phase 10A：全局–局部融合（表 C）", "", head,
             "L08：在 R14 Top-10 内，S = 1/(60 + R14 排名) + 1/(60 + 局部排名)，同分按 R14 顺序；第 10 位之后不变。L08-F 为预先指定的主要对照。", "",
             "## 表 C", "", "| 方法 | L2 Acc | Macro-F1 | MRR | 纠正 | 改错 | 净纠正 | 唯一对 纠正 / 改错 / 净 |", "|---|---|---|---|---|---|---|---|",
             f"| R14 | {pct(SUM['L00']['L2_acc'])} | {pct(SUM['L00']['L2_macro_f1'])} | {mrr(SUM['L00']['MRR'])} | — | — | — | — |"]
    for tag, lab in (("U", "R14 + Uniform Patch"), ("F", "R14 + Foreground Patch"), ("H", "R14 + High-res Foreground Patch")):
        n = f"L08-{tag}"
        t = T[n]
        lines.append(f"| {lab} | {pct(SUM[n]['L2_acc'])} | {pct(SUM[n]['L2_macro_f1'])} | {mrr(SUM[n]['MRR'])} | {t['corrected']} | {t['corrupted']} | {t['net']:+d} | "
                     f"{t['unique']['corrected']} / {t['unique']['corrupted']} / {t['unique']['net']:+d} |")
    lines += ["", "## 纠正率与改错率", "", "| 方法 | 两者都对 | 两者都错 | Correction rate | Corruption rate | Conditional correction rate |", "|---|---|---|---|---|---|"]
    for n in ("L08-U", "L08-F", "L08-H", "RR-R14-L04", "RR-R14-L05", "RR-R14-L07"):
        t = T[n]
        cc = t["conditional"]
        lines.append(f"| {n} | {t['both_correct']} | {t['both_wrong']} | {pct(t['correction_rate'])}% | {pct(t['corruption_rate'])}% | "
                     f"{pct(cc['rate'])}%（{cc['corrected']} / {cc['original_wrong_gt_in_top10']}） |")
    lines += ["", "Correction rate = 纠正 / R14 原始错误；Corruption rate = 改错 / R14 原始正确；Conditional = 纠正 / 原始错误且 GT 在 R14 Top-10 内。",
              "", "## 主要比较 6–8", "", chead]
    lines += [crow(f"{n} vs {r}", P[f"{n}-vs-{r}"]) for r, n in PRIMARY[5:]]
    lines += ["", "次要：", "", chead] + [crow(k.replace("-vs-", " vs "), S[k]) for k in ("L08-U-vs-L00", "L08-H-vs-L00")]
    lines += ["", "## 子集 L2（只由评价脚本按 GT 划分）", "", "| 子集 | N | R14 | Global I2I | Uniform | Foreground | 768 Global | 768 Fg | L08-U | L08-F | L08-H | R14 Top-10 Fg 重排 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in R["subsets"].items():
        lines.append(f"| {k} | {v['n']} | " + " | ".join(pct(v[m]) for m in ("L00", "L03", "L04", "L05", "L06", "L07", "L08-U", "L08-F", "L08-H", "RR-R14-L05")) + " |")
    lines += ["", "CAKI_stable_but_wrong：Phase 7A 失败分析中的 17 条记录（历史开发实验，仅作探索性诊断）。"]
    (ROOT_REPORTS / "phase10a_global_local_fusion.md").write_text("\n".join(lines) + "\n")

    # ---- pairwise
    PW = R["pairwise"]
    lines = ["# Phase 10A：配对判别诊断（表 D）", "", head,
             "对 GT 在 R14 Top-10 内的记录：胜率 = 平均_记录 平均_c [score(GT) > score(c)]，c 为 Top-10 中评价类型不同于 GT 的候选，同分记 0.5。全局用 R12b（或 768 全局）的类型分数，局部用对应局部方法的类型分数。只比较排序胜负，不比较原始 margin。",
             "", "## 表 D", "", "| 方法 | 对照 | GT 在候选内 N | 全局胜率 | 局部胜率 | 差 [重复组 95% CI] | R14 Top-1 错误时 N | Global wrong / Local correct | Global correct / Local wrong | 两者都对 | 两者都错 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, lab in (("L04-vs-L03", "Uniform Patch"), ("L05-vs-L03", "Foreground Patch"), ("L07-vs-L03", "High-res Foreground Patch"), ("L07-vs-L06", "High-res Foreground Patch")):
        p = PW[k]
        fc = p["four_cell_r14_top1_wrong"]
        lines.append(f"| {lab} | {NAMES[k.split('-vs-')[1]]} | {p['n_gt_in_top10']} | {pct(p['win_global'])} | {pct(p['win_local'])} | {100 * p['diff']:+.1f} "
                     f"[{100 * p['ci_dup'][0]:+.1f}, {100 * p['ci_dup'][1]:+.1f}] | {fc['n']} | {fc['global_wrong_local_correct']} | {fc['global_correct_local_wrong']} | "
                     f"{fc['both_correct']} | {fc['both_wrong']} |")
    lines += ["", "四格表的“对”指 GT 的分数高于 R14 Top-1 干扰项的分数（只在 R14 Top-1 错误且 GT 在 Top-10 内的记录上）。", "",
              "## 子集上的胜率（全局 L03 / 局部 L05）", "", "| 子集 | N | 全局胜率 | 局部胜率 |", "|---|---|---|---|"]
    for k, v in R["subsets"].items():
        if v.get("pairwise_win_L03_L05"):
            lines.append(f"| {k} | {v['n']} | {pct(v['pairwise_win_L03_L05'][0])} | {pct(v['pairwise_win_L03_L05'][1])} |")
    ap = R["reference_forms"]
    lines += ["", "## 参考图形式（GT 类型同时有照片和线图参考图的记录）", "", f"可比记录 {ap['n']} 条。", "",
              "| 方法 | 全部参考图 L2 | 只用照片 L2 | 只用线图 L2 | 差（照片 − 线图）[重复组 CI] | MRR 照片 / 线图 |", "|---|---|---|---|---|---|"]
    for m in ("L03", "L04", "L05"):
        x = ap[m]
        lines.append(f"| {NAMES[m]} | {pct(x['all_refs'])} | {pct(x['photo_only'])} | {pct(x['illus_only'])} | {100 * x['gap_photo_minus_illus']:+.1f} "
                     f"[{100 * x['gap_ci_dup'][0]:+.1f}, {100 * x['gap_ci_dup'][1]:+.1f}] | {x['MRR_photo']:.3f} / {x['MRR_illus']:.3f} |")
    lines += ["", "混杂因素：同一类型的照片与线图来自不同厂商、型号，数量也不同；不能把差距解释为单一原因。"]
    (ROOT_REPORTS / "phase10a_pairwise_discrimination.md").write_text("\n".join(lines) + "\n")

    # ---- efficiency
    E = R["efficiency"]
    mn = E["manifests"]
    tm = E["timing"]
    lines = ["# Phase 10A：计算效率（表 G）", "", head, "硬件：Apple M2 Max（MPS，32 GB 统一内存），fp32。时间为实测；768 的全类别匹配时间由正式运行的匹配吞吐量换算（参考 token 未缓存）。", "",
             "## 表 G", "", "| 方法 | 每张图 Patch 数 | 参考缓存 | 编码时间（每张图） | 全类别检索时间（每条记录） | Top-10 重排时间（每条记录） | 峰值内存 |", "|---|---|---|---|---|---|---|"]
    gnat, ghi = mn["native"], mn["high"]
    tn, th = tm.get("native", {}), tm.get("high", {})
    lines.append(f"| Global I2I（L03） | 1 个向量 | 1492 × 768 fp32 = 4.4 MiB | {gnat['timing'].get('ref_encode_s_per_image', '-')} s | 两个向量点积，毫秒以下 | — | — |")
    lines.append(f"| Uniform / Foreground Patch（L04 / L05，原生） | 576 | {gnat['reference_token_cache_GiB']} GiB（fp32，已缓存） | {gnat['timing'].get('ref_encode_s_per_image', '-')} s | "
                 f"{tn.get('full_94_match_s_per_record', '-')} s（匹配 1,865 对） | {tn.get('top10_match_s_per_record', '-')} s | "
                 f"RSS {gnat['memory_max'].get('rss_max_GiB')} GiB，MPS {gnat['memory_max'].get('mps_driver_GiB')} GiB |")
    lines.append(f"| High-res Global I2I（L06，768） | 1 个向量 | 4.4 MiB | {ghi['timing'].get('ref_encode_s_per_image', '-')} s | 毫秒以下 | — | — |")
    lines.append(f"| High-res Foreground Patch（L07，768） | 2,304 | 未落盘（需要 {E['audit_storage_estimate_GiB']['high_reference_tokens_fp32']} GiB） | "
                 f"{ghi['timing'].get('ref_encode_s_per_image', '-')} s | {th.get('full_94_match_s_per_record_from_run_throughput', '-')} s 匹配 "
                 f"+ {th.get('full_94_reference_encode_s_if_not_cached', '-')} s 参考图重编码（若不缓存） | {th.get('top10_match_s_per_record', '-')} s 匹配 + "
                 f"{th.get('top10_reference_encode_s_per_record', '-')} s 候选参考图编码 | RSS {ghi['memory_max'].get('rss_max_GiB')} GiB，MPS {ghi['memory_max'].get('mps_driver_GiB')} GiB |")
    lines += ["", "## 正式运行", "", "| 分辨率 | 查询图像 | 参考图像 | 匹配对数 | 匹配总时间 | 每对 | 参考编码总时间 |", "|---|---|---|---|---|---|---|"]
    for r, g in (("原生 384", gnat), ("768", ghi)):
        t = g["timing"]
        enc = t.get("ref_encode_total_s") or 0
        enc_txt = (f"{enc} s" if enc else f"约 {t.get('ref_encode_s_per_image', 0) * g['n_reference_images']:.1f} s（本次命中 token 缓存，按首次编码的每张时间换算）")
        lines.append(f"| {r} | {g['n_query_images']} | {g['n_reference_images']} | {t.get('pairs_matched', '-')} | {t.get('match_total_s', '-')} s | "
                     f"{t.get('match_ms_per_pair', '-')} ms | {enc_txt} |")
    lines += ["", "768 正式运行期间，同一台机器上并行跑了约 2 分钟的回归测试，768 的匹配与编码时间因此偏高（无负载时的 smoke 估计为每对约 1.5 ms、每张图 0.11 s）。原生运行没有并行负载。"]
    lines += ["", f"查询编码（每条记录两张图）：原生 {tn.get('query_encode_s_per_record', '-')} s，768 {th.get('query_encode_s_per_record', '-')} s；"
              f"前景 mask（两张图）约 {tn.get('query_mask_s_per_record', '-')} s。Top-10 重排平均匹配 {np.mean(tn.get('candidate_reference_images', [0])):.0f} 张候选参考图（含旋转）。",
              "", "实现要点：分块相似度计算（原生每块 8 × 32 张图，768 每块 2 × 8 张图），不构造完整的四维张量；分块不改变任何结果（测试）。全类别匹配对每个查询只计算一次，重排和融合直接复用保存的类型分数。"]
    (ROOT_REPORTS / "phase10a_efficiency_report.md").write_text("\n".join(lines) + "\n")


LEVEL = {"statistically_supported": "有统计支持", "consistent_positive_signal": "一致正向信号、证据不足", "no_substantive_improvement": "无实质改善",
         "clearly_negative": "明显负面", "NOT_EVALUATED": "未评价"}


if __name__ == "__main__":
    sys.exit(main())
