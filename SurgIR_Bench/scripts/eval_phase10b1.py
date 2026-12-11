#!/usr/bin/env python3
"""Phase 10B.1 evaluation side (the only Phase 10B.1 dev code that reads GT; docs/phase10b1_protocol.md). dev_v2 only.

  python scripts/eval_phase10b1.py stage0     # frozen baselines in every view + regression vs Phase 10A+ / 10B.0 + failure diagnostics
  python scripts/eval_phase10b1.py select     # Gate A per generic localizer -> Stage 4 selection (writes only method ids)
  python scripts/eval_phase10b1.py full       # all tables, primary comparisons (Holm), gates, decision -> reports/phase10b1_eval.json

Metrics: the Phase 8 / unified evaluator (knowledge_utilization.evaluation), duplicate-group and class bootstrap, exact
McNemar on unique image pairs, Holm over the evaluated primary comparisons. All results: development-set exploratory evidence.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402
from surgir_bench.local_visual_matching import evaluation as LE  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

CONFIG = "configs/phase10b1_localization.yaml"
GENERIC = ("R03", "R04", "R05")
ARMS = ("R00", "R01", "R02", "R03", "R04", "R05", "AMC-R03", "AMC-R04", "AMC-R05")
FOCUS = {"Crile / Kelly": ("type:crile_hemostatic_forceps", "type:kelly_hemostatic_forceps"),
         "Metzenbaum / Mayo": ("type:metzenbaum_scissors", "type:mayo_scissors"),
         "Allis / Babcock": ("type:allis_tissue_forceps", "type:babcock_tissue_forceps")}


def fname(n):
    return n.replace("@", "__").replace("#", "_only_")


class Ev:
    def __init__(self, a, with_ranking: bool = True):
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.nres = a.n_resamples or int(self.cfg["evaluation"]["n_resamples"])
        self.out = resolve_path(self.cfg["out_dir"])
        bench = resolve_path(a.benchmark_root)
        sl_path = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(sl_path)
        man = read_json(bench / "dev_v2_ground_truth.manifest.json")
        p = bench / "dev_v2_ground_truth.jsonl"
        if sha256_file(p) != man["sha256"] or man["sample_list_sha256"] != sha256_file(sl_path):
            raise SystemExit("dev GT does not match its manifest")
        self.gt = {r["sample_id"]: r for r in read_jsonl(p)}
        self.tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
        self.gtl = {s: U.gt_labels(self.gt[s], self.tax) for s in self.ids}
        self.unit = bp1tax.unit_of
        self.ev = self.tax["eval_type"]
        self.rk, self.dirs = {}, {}
        dirs = [self.out / "baselines"] + ([self.out / "ranking"] if with_ranking and (self.out / "ranking" / "rank_manifest.json").exists() else [])
        for d in dirs:
            m = read_json(d / "rank_manifest.json")
            bad = [k for k, v in m["checks"].items() if v is False]
            if bad or not m["kb_v1_hash"]["unchanged"] or m["ground_truth_read"]:
                raise SystemExit(f"{d.name}: ranking run failed its checks {bad}")
            for n, h in m["rankings"].items():
                f = d / "rankings" / f"{fname(n)}.jsonl"
                if sha256_file(f) != h:
                    raise SystemExit(f"ranking {n} changed after inference")
                self.rk[n] = {r["sample_id"]: r["ranking"] for r in read_jsonl(f)}
                self.dirs[n] = d
        self.PS = {n: EV.per_sample(self.rk[n], self.ids, self.gtl, self.tax) for n in self.rk}
        self.SUM = {n: EV.summarize(self.PS[n], self.ids, self.gtl, self.gt, self.unit) for n in self.rk}
        self.reps = [r["sample_id"] for r in U.representatives([self.gt[s] for s in self.ids], self.unit)]

    def has(self, *ns):
        return all(n in self.SUM for n in ns)

    def cmp(self, ref, new):
        c = EV.compare(self.PS[ref], self.PS[new], self.ids, self.gt, self.nres)
        c["dF1"] = round(self.SUM[new]["L2_macro_f1"] - self.SUM[ref]["L2_macro_f1"], 6)
        c["dL2_unique"] = round(self.SUM[new]["unique_pair_L2_acc"] - self.SUM[ref]["unique_pair_L2_acc"], 6)
        c.pop("gained_ids", None)
        c.pop("lost_ids", None)
        return c

    def type_net(self, ref, new):
        net = Counter()
        for s in self.ids:
            net[self.gtl[s]["type"]] += int(self.PS[new][s]["correct"]) - int(self.PS[ref][s]["correct"])
        return net

    def transitions(self, ref, new):
        t = LE.transitions(self.PS[ref], self.PS[new], self.ids, self.unit, self.gt)
        in10 = {s for s in self.ids if any(self.ev.get(x, x) == self.gtl[s]["type"] for x in self.rk[ref][s][:10])}
        t["conditional"] = LE.conditional_correction(self.PS[ref], self.PS[new], self.ids, in10)
        net = self.type_net(ref, new)
        pos = {k: v for k, v in net.items() if v > 0}
        tot = sum(pos.values())
        t["types_positive"], t["types_negative"] = len(pos), sum(v < 0 for v in net.values())
        t["max_type"] = max(pos, key=lambda k: (pos[k], k)) if pos else None
        t["max_type_share"] = round(pos[t["max_type"]] / tot, 6) if pos else None
        t["type_net"] = {k: v for k, v in sorted(net.items(), key=lambda kv: -kv[1]) if v}
        return t

    def row(self, n):
        x = self.SUM[n]
        return {k: x[k] for k in ("L1_acc", "L2_acc", "L2_macro_f1", "L1_macro_f1", "macro_recall", "MRR", "R@1", "R@3", "R@5", "R@10", "R@20", "unique_pair_L2_acc")}


# ---------------------------------------------------------------------------------------------------- stage 0
STAGE0 = ("B-R12b", "B-R13", "B-R14", "B-T02", "B-FT02", "B-P00L", "B-P02G", "B-P02L", "B-MGv1", "B-FT02+P00L", "B-FT02+P02G")


def stage0(E: Ev) -> dict:
    hist = read_json(resolve_path(E.cfg["phase10aplus_dir"]).resolve().parents[1] / "reports" / "phase10aplus_eval.json")["summaries"]
    b0 = read_json(resolve_path(E.cfg["phase10b0_dev_dir"]).resolve().parents[2] / "reports" / "phase10b0_dev_eval.json")
    R = {"created_at": utc_now(), "n": len(E.ids), "unique_pairs": len(E.reps), "metrics": {}, "checks": {}}
    for n in STAGE0:
        for tag in ("@top", "@side", ""):
            if f"{n}{tag}" in E.SUM:
                R["metrics"][f"{n}{tag}"] = E.row(f"{n}{tag}")
    for n, h in (("B-R14", "L00"), ("B-FT02", "L01"), ("B-P02L", "P02-U"), ("B-MGv1", "A05-FT02"), ("B-FT02+P00L", "C01-U")):
        R["checks"][f"{n}_equals_phase10aplus_{h}"] = all(abs(E.SUM[n][k] - hist[h][k]) < 1e-9 for k in ("L2_acc", "L2_macro_f1", "MRR", "L1_acc", "unique_pair_L2_acc"))
    for n, t in (("B-R12b@top", "T01@top"), ("B-R14@top", "T03@top"), ("B-FT02@top", "T05@top"), ("B-P02L@top", "T06@top"), ("B-MGv1@top", "T07@top"),
                 ("B-FT02@side", "T05@side"), ("B-MGv1@side", "T07@side")):
        R["checks"][f"{n}_L2_equals_phase10b0_dev_{t}"] = abs(E.SUM[n]["L2_acc"] - b0["single_view"][t]) < 1e-9
    t = E.transitions("B-FT02", "B-MGv1")
    R["checks"]["B-MGv1_vs_B-FT02_16_0"] = (t["corrected"], t["corrupted"]) == (16, 0)
    R["checks"]["B-MGv1_L2_51.6"] = abs(E.SUM["B-MGv1"]["L2_acc"] - 0.516129) < 1e-5
    R["transitions"] = {f"{n}-vs-{r}": {k: v for k, v in E.transitions(r, n).items() if k != "type_net"}
                        for r, n in (("B-FT02", "B-MGv1"), ("B-FT02@top", "B-MGv1@top"), ("B-FT02@side", "B-MGv1@side"),
                                     ("B-FT02@top", "B-FT02+P00L@top"), ("B-FT02@top", "B-FT02+P02G@top"), ("B-R12b@top", "B-P02L@top"))}
    R["diagnostics"] = failure_diagnostics(E)
    R["pass"] = all(R["checks"].values())
    return R


def failure_diagnostics(E: Ev) -> dict:
    """Protocol 4.3 (dev only): why the P02 local evidence corrupts TopCam-only F-T02. Aggregates only in the reports."""
    c_ = E.cfg
    p10p = resolve_path(c_["phase10aplus_dir"])
    info = read_json(p10p / "prep_P02" / "info.json")
    bench = resolve_path("benchmark")
    qidx = IN.query_index(bench / "questions.jsonl", E.ids)
    top_rows = qidx["top_rows"]
    ts = np.load(E.out / "baselines" / "type_scores.npz")
    types = list(ts["types"])
    col = {t: j for j, t in enumerate(types)}
    L = ts["B-P02L@top"]
    S = np.load(p10p / "prep_P02" / "match_S00.npz")["score"]
    from surgir_bench.retrieval import frozen_r14 as F  # noqa: PLC0415
    fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
    reps = fkb.reps
    n_ang = 4
    ref_types = [r["type_id"] for r in reps]
    best_ref_img = {}
    S3 = S.reshape(S.shape[0], len(reps), n_ang)
    topbest = np.nanmax(S3, axis=2)                                         # rotation max
    hub = Counter(int(np.nanargmax(topbest[q])) for q in sorted(set(top_rows)))
    ft, mg = "B-FT02@top", "B-MGv1@top"
    cats = {"corrupted": [], "corrected": [], "both_correct": [], "both_wrong": []}
    for i, s in enumerate(E.ids):
        a, b = E.PS[ft][s]["correct"], E.PS[mg][s]["correct"]
        cat = "corrupted" if a and not b else "corrected" if b and not a else "both_correct" if a else "both_wrong"
        q = top_rows[i]
        head = E.rk[ft][s][:10]
        loc_order = sorted(head, key=lambda t: (-L[i, col[t]], head.index(t)))
        pred = E.rk[mg][s][0]
        refs_pred = [j for j, t in enumerate(ref_types) if t == pred]
        bj = refs_pred[int(np.nanargmax(topbest[q, refs_pred]))]
        best_ref_img[s] = bj
        pl = info["queries"][q]["plan"]
        cats[cat].append({"crop_ok": pl["crop_status"] == "ok", "roi_area": (pl["box"][2] - pl["box"][0]) * (pl["box"][3] - pl["box"][1]) / float(pl["src_size"][0] * pl["src_size"][1]),
                          "local_top1_eq_global_top1": loc_order[0] == head[0], "global_rank_of_local_top1": head.index(loc_order[0]) + 1,
                          "best_ref_form": reps[bj].get("modality"), "best_ref_hub_count": hub.get(bj, 0),
                          "local_margin": float(np.sort(L[i, [col[t] for t in head]])[-1] - np.sort(L[i, [col[t] for t in head]])[-2])})
    out = {}
    for k, v in cats.items():
        if not v:
            out[k] = {"n": 0}
            continue
        out[k] = {"n": len(v), "p02_crop_ok_share": round(float(np.mean([x["crop_ok"] for x in v])), 4),
                  "roi_area_median": round(float(np.median([x["roi_area"] for x in v])), 4),
                  "local_top1_equals_global_top1_share": round(float(np.mean([x["local_top1_eq_global_top1"] for x in v])), 4),
                  "global_rank_of_local_top1_median": float(np.median([x["global_rank_of_local_top1"] for x in v])),
                  "best_ref_photo_share": round(float(np.mean([x["best_ref_form"] == "photo" for x in v])), 4),
                  "best_ref_hub_count_median": float(np.median([x["best_ref_hub_count"] for x in v])),
                  "local_margin_median": round(float(np.median([x["local_margin"] for x in v])), 5)}
    hv = np.array(sorted(hub.values(), reverse=True))
    out["reference_hubness_topCam_P02"] = {"query_images": int(hv.sum()), "distinct_best_refs": int(len(hv)), "top1_ref_share": round(float(hv[0] / hv.sum()), 4),
                                           "top5_refs_share": round(float(hv[:5].sum() / hv.sum()), 4)}
    return out


# ---------------------------------------------------------------------------------------------------- gates
def gate_a(E: Ev, arm: str, loc: dict) -> dict:
    ga = E.cfg["gates"]["A"]
    ref, new = "Q-R00-L@top", f"Q-{arm}-L@top"
    if not E.has(ref, new):
        return {"evaluated": False}
    c = E.cmp(ref, new)
    s = loc.get("summary", {})
    trunc = s.get("truncation_proxy_rate_topCam")
    out = {"evaluated": True, "A1_no_dataset_specific_rule": arm in GENERIC, "A2_no_labels_or_view_metadata": arm in GENERIC,
           "A3_local_gain_vs_full": c["dL2"] > 0, "A4_unique_net_positive": (c["unique_gained"] - c["unique_lost"]) > 0,
           "A5_no_numeric_or_coordinate_error": s.get("invalid_or_empty_roi", 1) == 0,
           "A6_no_systematic_truncation_proxy": trunc is not None and trunc <= ga["max_truncation_proxy_rate"],
           "dL2": c["dL2"], "unique_net": c["unique_gained"] - c["unique_lost"], "truncation_proxy_rate_topCam": trunc,
           "fallback_rate": s.get("fallback_rate"), "note": "localization completeness is preliminary: no annotated boxes or masks"}
    out["pass"] = all(out[k] for k in out if k.startswith("A") and k[1].isdigit())
    return out


def gate_b(E: Ev, arm: str) -> dict:
    gb = E.cfg["gates"]["B"]
    ref, new = "G0@top", f"G2-{arm}@top"
    if not E.has(ref, new):
        return {"evaluated": False}
    c = E.cmp(ref, new)
    t = E.transitions(ref, new)
    out = {"evaluated": True, "dL2": c["dL2"], "B1_dL2_ge_3pp": c["dL2"] >= gb["min_dL2"] - 1e-12,
           "B2_unique_net_positive": (c["unique_gained"] - c["unique_lost"]) >= gb["min_unique_net"], "B3_dF1_ok": c["dF1"] >= -gb["max_dF1_drop"],
           "B4_dMRR_ok": c["dMRR"] >= -gb["max_dMRR_drop"], "B5_corrected_ge_2x_corrupted": t["corrected"] >= gb["corrected_over_corrupted"] * t["corrupted"] and t["corrected"] > 0,
           "B6_corruption_rate_le_10pct": (t["corruption_rate"] or 0) <= gb["max_corruption_rate"],
           "B7_not_single_type": t["types_positive"] >= gb["min_positive_types"] and (t["max_type_share"] or 1) <= gb["max_type_share"],
           "corrected": t["corrected"], "corrupted": t["corrupted"], "corruption_rate": t["corruption_rate"], "dF1": c["dF1"], "dMRR": c["dMRR"],
           "unique_net": c["unique_gained"] - c["unique_lost"], "types_positive": t["types_positive"], "max_type_share": t["max_type_share"]}
    out["pass"] = all(out[k] for k in out if k.startswith("B") and k[1].isdigit())
    return out


def gate_c(E: Ev, arm: str, pw: dict) -> dict:
    gc = E.cfg["gates"]["C"]
    g1, g2 = f"G1-{arm}@top", f"G2-{arm}@top"
    if not E.has(g1, g2, "G0@top"):
        return {"evaluated": False}
    c = E.cmp(g1, g2)
    t1, t2 = E.transitions("G0@top", g1), E.transitions("G0@top", g2)
    wl, wg = pw.get(f"Q-{arm}-L@top", {}).get("all_mean"), pw.get(f"Q-{arm}-G@top", {}).get("all_mean")
    out = {"evaluated": True, "C1_local_fusion_gt_global_fusion": c["dL2"] > 0, "C2_unique_net_positive": (c["unique_gained"] - c["unique_lost"]) > 0,
           "C3_pairwise_local_gt_global": wl is not None and wg is not None and wl > wg,
           "C4_corruption_not_higher": (t2["corruption_rate"] or 0) <= (t1["corruption_rate"] or 0) + gc["max_corruption_rate_excess"],
           "dL2": c["dL2"], "unique_net": c["unique_gained"] - c["unique_lost"], "pairwise_local": wl, "pairwise_global": wg,
           "corruption_local": t2["corruption_rate"], "corruption_global": t1["corruption_rate"]}
    out["pass"] = all(out[k] for k in out if k.startswith("C") and k[1].isdigit())
    return out


def load_loc(E: Ev, arm: str) -> dict:
    p = E.out / "loc" / f"{arm}_queries.json"
    return read_json(p) if p.exists() else {}


def select(E: Ev) -> dict:
    """Pre-registered Stage 4 rule: eligible = Gate A; default the simplest eligible (R03 < R04 < R05); a more complex eligible
    localizer replaces it only with >= 3 pp more G2 TopCam L2 and a corruption rate (vs G0) not higher."""
    rule = E.cfg["stage4_selection"]
    ga = {a: gate_a(E, a, load_loc(E, a)) for a in rule["order"]}
    elig = [a for a in rule["order"] if ga[a].get("pass")]
    chosen = elig[0] if elig else None
    if chosen:
        for a in elig[1:]:
            d = E.SUM[f"G2-{a}@top"]["L2_acc"] - E.SUM[f"G2-{chosen}@top"]["L2_acc"]
            cr_a = E.transitions("G0@top", f"G2-{a}@top")["corruption_rate"] or 0
            cr_c = E.transitions("G0@top", f"G2-{chosen}@top")["corruption_rate"] or 0
            if d >= rule["override_min_dL2"] - 1e-12 and cr_a <= cr_c:
                chosen = a
    sel = {"created_at": utc_now(), "stage4_localizer": chosen, "eligible": elig, "gate_A": {a: {k: v for k, v in g.items() if k != "note"} for a, g in ga.items()},
           "status": "selected" if chosen else "GATE_NOT_PASSED", "rule": rule}
    write_json(E.out / "selection.json", {k: sel[k] for k in ("created_at", "stage4_localizer", "eligible", "status")})
    return sel


# ---------------------------------------------------------------------------------------------------- pairwise / oracle
def pairwise(E: Ev, names: list[str], gen: str = "G0@top") -> dict:
    ts = {}
    for d in {E.out / "baselines", E.out / "ranking"}:
        if (d / "type_scores.npz").exists():
            z = np.load(d / "type_scores.npz")
            ts.update({k: z[k] for k in z.files if k not in ("types", "ids")})
            types = list(z["types"])
    col = {t: j for j, t in enumerate(types)}
    fam = lambda t: E.tax["type_l1"].get(E.ev.get(t, t))  # noqa: E731
    out = {}
    for n in names:
        if n not in ts:
            continue
        S = ts[n]
        allw, top1, same, cross, hemo = [], [], [], [], []
        focus = {k: [] for k in FOCUS}
        nh = {"type:needle_holder_any": None}
        nhvh = []
        for i, s in enumerate(E.ids):
            head = E.rk[gen][s][:10]
            g = E.gtl[s]["type"]
            gts = [t for t in head if E.ev.get(t, t) == g]
            dis = [t for t in head if E.ev.get(t, t) != g]
            if not gts or not dis:
                continue
            sg = max(S[i, col[t]] for t in gts)
            w = {t: 1.0 if sg > S[i, col[t]] else (0.5 if sg == S[i, col[t]] else 0.0) for t in dis}
            allw.append(np.mean(list(w.values())))
            if E.ev.get(head[0], head[0]) != g:
                top1.append(w[head[0]])
            fg = fam(gts[0])
            sw = [w[t] for t in dis if fam(t) == fg]
            cw = [w[t] for t in dis if fam(t) != fg]
            if sw:
                same.append(np.mean(sw))
            if cw:
                cross.append(np.mean(cw))
            if "hemostatic" in gts[0]:
                hw = [w[t] for t in dis if "hemostatic" in t]
                if hw:
                    hemo.append(np.mean(hw))
            for k, (x, y) in FOCUS.items():
                if g in (x, y):
                    other = y if g == x else x
                    if other in dis:
                        focus[k].append(w[other])
            if "needle_holder" in gts[0] or "hemostatic" in gts[0]:
                oth = [w[t] for t in dis if ("hemostatic" in t if "needle_holder" in gts[0] else "needle_holder" in t)]
                if oth:
                    nhvh.append(np.mean(oth))
        m = lambda x: (round(float(np.mean(x)), 4), len(x)) if x else (None, 0)  # noqa: E731
        out[n] = {"all_mean": m(allw)[0], "n_all": m(allw)[1], "top1_distractor_win": m(top1)[0], "n_top1": m(top1)[1], "same_family": m(same)[0],
                  "n_same": m(same)[1], "cross_family": m(cross)[0], "n_cross": m(cross)[1], "hemostatic_family": m(hemo)[0], "n_hemostatic": m(hemo)[1],
                  "focus": {k: m(v) for k, v in focus.items()}, "needle_holder_vs_hemostatic": m(nhvh)}
        del nh
    return out


def oracle(E: Ev, arm: str) -> dict:
    g0 = "G0@top"
    out = {}
    for combo, names in (("F-T02 + ROI Global", [g0, f"Q-{arm}-G@top"]), ("F-T02 + ROI Local", [g0, f"Q-{arm}-L@top"]),
                         ("F-T02 + ROI Global + ROI Local", [g0, f"Q-{arm}-G@top", f"Q-{arm}-L@top"])):
        if not E.has(*names):
            continue
        o = EV.oracle({n: E.PS[n] for n in names}, names, E.ids, E.gtl)
        # candidate-restricted: an alternative only counts when its best-ranked candidate INSIDE the F-T02 Top-10 is the GT
        corr = []
        for s in E.ids:
            ok = E.PS[g0][s]["correct"]
            head = E.rk[g0][s][:10]
            for n in names[1:]:
                best = next((t for t in E.rk[n][s] if t in head), None)
                ok = ok or (best is not None and E.ev.get(best, best) == E.gtl[s]["type"])
            corr.append(ok)
        actual = f"G2-{arm}@top" if "Local" in combo and "Global" not in combo else (f"G1-{arm}@top" if "Global" in combo and "Local" not in combo else None)
        if actual is None and E.has(f"G1-{arm}@top", f"G2-{arm}@top"):
            actual = max((f"G1-{arm}@top", f"G2-{arm}@top"), key=lambda n: E.SUM[n]["L2_acc"])
        out[combo] = {"oracle_L2": o["oracle_L2_acc"], "oracle_L2_in_candidates": round(float(np.mean(corr)), 6), "actual": actual,
                      "actual_L2": E.SUM[actual]["L2_acc"] if actual else None, "baseline_L2": o["baseline_L2_acc"],
                      "remaining_gap": round(float(np.mean(corr)) - E.SUM[actual]["L2_acc"], 6) if actual else None, "table": o.get("table")}
    return out


# ---------------------------------------------------------------------------------------------------- full
def full(E: Ev) -> int:
    cfg = E.cfg
    R = {"created_at": utc_now(), "n": len(E.ids), "unique_pairs": len(E.reps), "n_resamples": E.nres, "label": "development-set exploratory evidence"}
    R["stage0"] = read_json(resolve_path("reports") / "phase10b1_stage0_eval.json")
    rman = read_json(E.out / "ranking" / "rank_manifest.json")
    R["rank_manifest"] = {k: rman[k] for k in ("created_at", "query_arms", "stage4_localizer", "stage4_arms", "checks", "rankings_sha256_of_manifest")}
    arms = [a for a in ARMS if f"Q-{a}-L@top" in E.SUM]
    R["arms"] = arms
    # Table A
    R["table_A"] = {}
    for a in arms:
        L = load_loc(E, a)
        if a == "R00":
            R["table_A"][a] = {"note": "full image"}
        elif L:
            R["table_A"][a] = {"summary": L["summary"], "encode": read_json(E.out / f"q_{a}" / "manifest.json")["timing"] if (E.out / f"q_{a}" / "manifest.json").exists() else None,
                               "model": L.get("model_fingerprint")}
    pert = {}
    for a in GENERIC:
        p = E.out / "perturb" / f"{a}.json"
        if p.exists():
            pert[a] = read_json(p)["results"]
    R["perturbation"] = pert
    # Tables B / C / E metrics
    R["metrics"] = {n: E.row(n) for n in E.SUM}
    # primary comparisons
    prim = {}
    for k in cfg["evaluation"]["primary"]:
        new, ref = k.split("-vs-")
        new, ref = f"{new}@top", f"{ref}@top"
        if E.has(new, ref):
            prim[k] = {"ref": ref, "new": new, **E.cmp(ref, new)}
    hp = U.holm({k: (v["p_mcnemar"] if v.get("p_mcnemar") is not None else 1.0) for k, v in prim.items()})
    for k, c in prim.items():
        c["holm_p"] = hp[k]
        c["level"] = LE.evidence(c, hp[k], primary=True)
    R["primary"] = prim
    R["primary_family"] = sorted(prim)
    # secondary comparisons
    sec = []
    for a in arms:
        if a == "R00":
            continue
        sec += [(f"Q-R00-L@top", f"Q-{a}-L@top"), (f"Q-{a}-G@top", f"Q-{a}-L@top"), ("G0@top", f"G1-{a}@top"), ("G0@top", f"G2-{a}@top"),
                (f"G1-{a}@top", f"G2-{a}@top"), ("G2-R00@top", f"G2-{a}@top"), ("G2-R01@top", f"G2-{a}@top"), ("G0@side", f"G2-{a}@side"), ("G0", f"G2-{a}"),
                ("B-MGv1", f"G2-{a}"), ("Q-R00-G@top", f"Q-{a}-G@top")]
    for a in GENERIC:
        sec.append((f"G2-AMC-{a}@top", f"G2-{a}@top"))
        sec.append((f"Q-AMC-{a}-L@top", f"Q-{a}-L@top"))
    sec += [("G0@top", "G2-R00@top"), ("B-R12b@top", "Q-R00-G@top"), ("B-MGv1@top", "G2-R02@top")]
    R["secondary"] = {}
    for r, n in sec:
        if E.has(r, n) and f"{n}-vs-{r}" not in R["secondary"]:
            c = E.cmp(r, n)
            c["level"] = LE.evidence(c, None, primary=False)
            R["secondary"][f"{n}-vs-{r}"] = c
    # Table F transitions
    trs = [("G0@top", f"G1-{a}@top") for a in arms] + [("G0@top", f"G2-{a}@top") for a in arms] + [("G0@side", f"G2-{a}@side") for a in arms] + \
          [("G0", f"G2-{a}") for a in arms] + [("G0@top", "B-MGv1@top"), ("G0", "B-MGv1")] + [(f"G1-{a}@top", f"G2-{a}@top") for a in arms] + \
          [("Q-R00-L@top", f"Q-{a}-L@top") for a in arms if a != "R00"]
    R["transitions"] = {f"{n}-vs-{r}": E.transitions(r, n) for r, n in trs if E.has(r, n)}
    # Table G pairwise
    names = [f"Q-{a}-{x}@top" for a in arms for x in ("G", "L")] + ["B-P02L@top", "B-P02G@top", "B-R12b@top"]
    R["pairwise"] = pairwise(E, names)
    # oracle
    R["oracle"] = {a: oracle(E, a) for a in arms}
    # gates + decision
    sel_file = E.out / "selection.json"
    R["selection"] = read_json(sel_file) if sel_file.exists() else None
    R["gates"] = {a: {"A": gate_a(E, a, load_loc(E, a)), "B": gate_b(E, a), "C": gate_c(E, a, R["pairwise"])} for a in GENERIC if f"G2-{a}@top" in E.SUM}
    for a in ("R01", "R02"):
        if f"G2-{a}@top" in E.SUM:
            R["gates"][a] = {"B": gate_b(E, a), "C": gate_c(E, a, R["pairwise"]), "note": "control (not a generic localizer)"}
    R["decision"] = decide(E, R)
    # Stage 4
    if R["selection"] and R["selection"].get("stage4_localizer"):
        R["stage4"] = {aid: {x: E.SUM.get(f"{aid}-{x}{t}", {}).get("L2_acc") for x in ("G", "L", "FG", "FL") for t in ("@top",)} |
                       {f"{x}_dual": E.SUM.get(f"{aid}-{x}", {}).get("L2_acc") for x in ("G", "L", "FG", "FL")} |
                       {f"{x}_side": E.SUM.get(f"{aid}-{x}@side", {}).get("L2_acc") for x in ("G", "L", "FG", "FL")}
                       for aid in ("A00", "A01", "A02", "A03", "A04")}
        s4 = []
        for r, n in (("A00-L@top", "A01-L@top"), ("A00-L@top", "A02-L@top"), ("A01-L@top", "A03-L@top"), ("A02-L@top", "A03-L@top"), ("A03-L@top", "A04-L@top"),
                     ("A00-FL@top", "A03-FL@top"), ("A01-FL@top", "A03-FL@top"), ("A03-FL@top", "A04-FL@top"), ("A03-G@top", "A03-L@top"), ("G0@top", "A03-FL@top"),
                     ("A03-FG@top", "A03-FL@top"), ("G0", "A03-FL"), ("A03-FL", "A04-FL")):
            if E.has(r, n):
                c = E.cmp(r, n)
                c["level"] = LE.evidence(c, None, primary=False)
                R["secondary"][f"{n}-vs-{r}"] = c
                s4.append(f"{n}-vs-{r}")
        R["stage4_comparisons"] = s4
        for r, n in (("G0@top", "A03-FL@top"), ("G0@top", "A04-FL@top"), ("G0@top", "A01-FL@top"), ("G0@top", "A02-FL@top")):
            if E.has(r, n):
                R["transitions"][f"{n}-vs-{r}"] = E.transitions(r, n)
        R["pairwise"].update(pairwise(E, [f"A0{i}-{x}@top" for i in range(5) for x in ("G", "L")]))
    else:
        R["stage4"] = "GATE_NOT_PASSED"
    # hubness of local scores (topCam, best reference after rotation max)
    R["hubness"] = hubness(E, arms)
    R["reliability"] = reliability(E, arms)
    # efficiency
    eff = {}
    for a in arms:
        p = E.out / "timing" / f"{a}.json"
        if p.exists():
            eff[a] = read_json(p)
        mf = E.out / "match" / f"S00__{a}__P00.json"
        if mf.exists():
            eff.setdefault(a, {})["match_all"] = {k: read_json(mf)[k] for k in ("pairs", "seconds", "ms_per_pair")}
        qd = E.out / f"q_{a}"
        if (qd / "manifest.json").exists():
            eff.setdefault(a, {})["disk_GiB"] = round(sum(f.stat().st_size for f in qd.glob("*.npy")) / (1 << 30), 3)
    if R["selection"] and R["selection"].get("stage4_localizer"):
        rd = E.out / f"ref_{R['selection']['stage4_localizer']}"
        if (rd / "manifest.json").exists():
            eff["reference_cache"] = {k: read_json(rd / "manifest.json")[k] for k in ("timing", "token_cache_GiB")}
    R["efficiency"] = eff
    # local outputs
    keep = [n for n in E.SUM if n.endswith("@top") and (n.startswith("G") or n.startswith("Q-") or n.startswith("A0"))] + ["G0", "B-MGv1"]
    R["per_sample"] = {n: {s: {"pred": E.PS[n][s]["pred"], "rank": E.PS[n][s]["rank"]} for s in E.ids} for n in keep if n in E.PS}
    R["case_labels"] = {s: {"gt_type": E.gtl[s]["type"], "gt_L1": E.gtl[s]["L1"]} for s in E.ids}
    write_json(resolve_path("reports") / "phase10b1_eval.json", R)
    with open(E.out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        ms = [n for n in ("G0@top", *[f"G2-{a}@top" for a in arms], *[f"Q-{a}-L@top" for a in arms]) if n in E.PS]
        w.writerow(["sample_id", "gt_eval_type", "gt_L1", *[f"{m}_{k}" for m in ms for k in ("top1", "gt_rank")]])
        for s in E.ids:
            w.writerow([s, E.gtl[s]["type"], E.gtl[s]["L1"], *[x for m in ms for x in (E.PS[m][s]["pred"], E.PS[m][s]["rank"])]])
    print("decision:", R["decision"]["decision"], {k: (round(100 * v["dL2"], 1), round(v["holm_p"], 4), v["level"]) for k, v in prim.items()})
    print({n: round(100 * E.SUM[n]["L2_acc"], 1) for n in ["G0@top"] + [f"G2-{a}@top" for a in arms] + [f"Q-{a}-L@top" for a in arms]})
    return 0


def hubness(E: Ev, arms) -> dict:
    """Per arm: how concentrated the best-matching reference (topCam, rotation max, all 373) is over the topCam query images."""
    out = {}
    bench = resolve_path("benchmark")
    qidx = IN.query_index(bench / "questions.jsonl", E.ids)
    tq = sorted({r for r in qidx["top_rows"]})
    for a in arms:
        f = E.out / "match" / f"S00__{a}__P00.npz"
        if not f.exists():
            continue
        S = np.load(f)["score"][tq]
        best = np.nanmax(S.reshape(len(tq), -1, 4), axis=2).argmax(1)
        hv = np.array(sorted(Counter(best.tolist()).values(), reverse=True))
        out[a] = {"distinct_best_refs": int(len(hv)), "top1_share": round(float(hv[0] / hv.sum()), 4), "top5_share": round(float(hv[:5].sum() / hv.sum()), 4),
                  "n": int(hv.sum())}
    sel = read_json(E.out / "selection.json") if (E.out / "selection.json").exists() else {}
    r = sel.get("stage4_localizer")
    if r and (E.out / "match" / f"S00__{r}__{r}.npz").exists():
        S = np.load(E.out / "match" / f"S00__{r}__{r}.npz")["score"][tq]
        best = np.nanmax(S.reshape(len(tq), -1, 4), axis=2).argmax(1)
        hv = np.array(sorted(Counter(best.tolist()).values(), reverse=True))
        out[f"A03({r})"] = {"distinct_best_refs": int(len(hv)), "top1_share": round(float(hv[0] / hv.sum()), 4), "top5_share": round(float(hv[:5].sum() / hv.sum()), 4),
                            "n": int(hv.sum())}
    return out


def reliability(E: Ev, arms) -> dict:
    """GT-free variables (descriptive only, nothing fitted): local margin among the F-T02 Top-10, local / global top-1 agreement,
    ROI fallback, ROI area; summarised by the G2 vs G0 transition category."""
    z = np.load(E.out / "ranking" / "type_scores.npz")
    types = list(z["types"])
    col = {t: j for j, t in enumerate(types)}
    bench = resolve_path("benchmark")
    qidx = IN.query_index(bench / "questions.jsonl", E.ids)
    out = {}
    for a in arms:
        k = f"Q-{a}-L@top"
        if k not in z.files or f"G2-{a}@top" not in E.PS:
            continue
        L = z[k]
        loc = load_loc(E, a).get("results") if a != "R00" else None
        cats = defaultdict(list)
        for i, s in enumerate(E.ids):
            head = E.rk["G0@top"][s][:10]
            v = np.array([L[i, col[t]] for t in head])
            order = np.argsort(-v, kind="stable")
            x = {"margin": float(v[order[0]] - v[order[1]]), "agree": order[0] == 0}
            if loc:
                r = loc[qidx["top_rows"][i]]
                x.update(fallback=r["fallback"], area=r["roi_area_ratio"])
            a0, b0 = E.PS["G0@top"][s]["correct"], E.PS[f"G2-{a}@top"][s]["correct"]
            cats["corrupted" if a0 and not b0 else "corrected" if b0 and not a0 else "both_correct" if a0 else "both_wrong"].append(x)
        out[a] = {c: {"n": len(v), "local_margin_median": round(float(np.median([x["margin"] for x in v])), 5),
                      "local_top1_eq_ft02_top1": round(float(np.mean([x["agree"] for x in v])), 4),
                      **({"fallback_share": round(float(np.mean([x["fallback"] for x in v])), 4), "roi_area_median": round(float(np.median([x["area"] for x in v])), 4)}
                         if v and "area" in v[0] else {})} for c, v in cats.items() if v}
    return out


def decide(E: Ev, R: dict) -> dict:
    g = R["gates"]
    gen = [a for a in GENERIC if a in g]
    a_pass = [a for a in gen if g[a]["A"].get("pass")]
    abc = [a for a in gen if g[a]["A"].get("pass") and g[a]["B"].get("pass") and g[a]["C"].get("pass")]
    beats_simple = [a for a in gen if E.has(f"G2-{a}@top", "G2-R00@top", "G2-R01@top")
                    and E.SUM[f"G2-{a}@top"]["L2_acc"] > max(E.SUM["G2-R00@top"]["L2_acc"], E.SUM["G2-R01@top"]["L2_acc"])]
    b_pass = [a for a in gen if g[a]["B"].get("pass")]
    c_pass = [a for a in gen if g[a]["C"].get("pass")]
    if abc:
        d = "GO"
    elif not a_pass or (not beats_simple and not b_pass):
        d = "NO-GO"
    else:
        d = "CONDITIONAL GO"
    return {"decision": d, "gate_A_pass": a_pass, "gate_B_pass": b_pass, "gate_C_pass": c_pass, "all_gates": abc, "beats_full_and_center": beats_simple,
            "rule": "GO: a generic localizer passes A, B and C; NO-GO: none passes A, or none beats both G2-R00 and G2-R01 and none passes B; else CONDITIONAL GO"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["stage0", "select", "full"])
    ap.add_argument("--n-resamples", type=int, default=None)
    ap.add_argument("--benchmark-root", default="benchmark")
    a = ap.parse_args()
    if a.mode == "stage0":
        E = Ev(a, with_ranking=False)
        R = stage0(E)
        write_json(resolve_path("reports") / "phase10b1_stage0_eval.json", R)
        print({k: v for k, v in R["checks"].items() if not v} or "stage 0: all checks pass")
        print({n: round(100 * E.SUM[n]["L2_acc"], 1) for n in E.SUM if n.split("@")[0] in STAGE0})
        return 0 if R["pass"] else 1
    E = Ev(a)
    if a.mode == "select":
        s = select(E)
        print(s["status"], s["stage4_localizer"], {k: v.get("pass") for k, v in s["gate_A"].items()})
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return full(E)


if __name__ == "__main__":
    sys.exit(main())
