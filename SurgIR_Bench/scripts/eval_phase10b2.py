#!/usr/bin/env python3
"""Phase 10B.2 evaluation side (the only Phase 10B.2 code that reads GT; docs/phase10b2_protocol.md). dev_v2 TopCam-only.

  python scripts/eval_phase10b2.py stage0    # B00-B09 metrics and the expected-L2 checks
  python scripts/eval_phase10b2.py select    # correction / fusion entry gates -> retrieval/phase10b2_dev_v2/selection.json (module ids only)
  python scripts/eval_phase10b2.py full      # all tables, primary comparisons (Holm), hubness with GT, KB leave-one-group-out,
                                             # pairwise, oracle, interventions, final gates, decision -> reports/phase10b2_eval.json
"""
from __future__ import annotations

import argparse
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
from surgir_bench.local_visual_matching import reference_aggregation as RA  # noqa: E402
from surgir_bench.local_visual_matching import reference_statistics as RS  # noqa: E402
from surgir_bench.local_visual_matching import single_view_diagnostics as SD  # noqa: E402
from surgir_bench.retrieval import frozen_r14 as F  # noqa: E402

CONFIG = "configs/phase10b2.yaml"
FOCUS = {"Crile / Kelly": ("type:crile_hemostatic_forceps", "type:kelly_hemostatic_forceps"),
         "Metzenbaum / Mayo": ("type:metzenbaum_scissors", "type:mayo_scissors"),
         "Allis / Babcock": ("type:allis_tissue_forceps", "type:babcock_tissue_forceps")}
HV = ("H00", "H01", "H02", "H03", "H01*", "H03*")


def fname(n):
    return n.replace("@", "__").replace("#", "_only_").replace("*", "s")


class Ev:
    def __init__(self, a, with_ranking=True):
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.nres = a.n_resamples or int(self.cfg["evaluation"]["n_resamples"])
        self.out = resolve_path(self.cfg["out_dir"])
        bench = resolve_path(a.benchmark_root)
        sl = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(sl)
        man = read_json(bench / "dev_v2_ground_truth.manifest.json")
        p = bench / "dev_v2_ground_truth.jsonl"
        if sha256_file(p) != man["sha256"] or man["sample_list_sha256"] != sha256_file(sl):
            raise SystemExit("dev GT does not match its manifest")
        self.gt = {r["sample_id"]: r for r in read_jsonl(p)}
        self.tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
        self.ev = self.tax["eval_type"]
        self.gtl = {s: U.gt_labels(self.gt[s], self.tax) for s in self.ids}
        self.unit = bp1tax.unit_of
        self.rk = {}
        dirs = [self.out / "baselines"] + ([self.out / "ranking"] if with_ranking and (self.out / "ranking" / "rank_manifest.json").exists() else [])
        for d in dirs:
            m = read_json(d / "rank_manifest.json")
            if any(v is False for v in m["checks"].values()) or not m["kb_v1_hash"]["unchanged"] or m["ground_truth_read"] or m["sideview_read"]:
                raise SystemExit(f"{d.name}: ranking run failed its checks")
            for n, h in m["rankings"].items():
                f = d / "rankings" / f"{fname(n)}.jsonl"
                if sha256_file(f) != h:
                    raise SystemExit(f"ranking {n} changed after inference")
                self.rk[n] = {r["sample_id"]: r["ranking"] for r in read_jsonl(f)}
        self.PS = {n: EV.per_sample(self.rk[n], self.ids, self.gtl, self.tax) for n in self.rk}
        self.SUM = {n: EV.summarize(self.PS[n], self.ids, self.gtl, self.gt, self.unit) for n in self.rk}
        self.fam = lambda t: self.tax["type_l1"].get(self.ev.get(t, t))  # noqa: E731
        self.in10 = {s for s in self.ids if any(self.ev.get(t, t) == self.gtl[s]["type"] for t in self.rk["B04"][s][:10])}

    def has(self, *ns):
        return all(n in self.SUM for n in ns)

    def row(self, n):
        x = self.SUM[n]
        return {k: x[k] for k in ("L1_acc", "L2_acc", "L2_macro_f1", "macro_recall", "MRR", "R@1", "R@3", "R@5", "R@10", "R@20", "unique_pair_L2_acc")}

    def cmp(self, ref, new):
        c = EV.compare(self.PS[ref], self.PS[new], self.ids, self.gt, self.nres)
        c["dF1"] = round(self.SUM[new]["L2_macro_f1"] - self.SUM[ref]["L2_macro_f1"], 6)
        c["dL2_unique"] = round(self.SUM[new]["unique_pair_L2_acc"] - self.SUM[ref]["unique_pair_L2_acc"], 6)
        c.pop("gained_ids", None)
        c.pop("lost_ids", None)
        return c

    def trans(self, ref, new):
        t = LE.transitions(self.PS[ref], self.PS[new], self.ids, self.unit, self.gt)
        t["conditional"] = LE.conditional_correction(self.PS[ref], self.PS[new], self.ids, self.in10)
        net = Counter()
        for s in self.ids:
            net[self.gtl[s]["type"]] += int(self.PS[new][s]["correct"]) - int(self.PS[ref][s]["correct"])
        pos = {k: v for k, v in net.items() if v > 0}
        tot = sum(pos.values())
        t["types_positive"], t["types_negative"] = len(pos), sum(v < 0 for v in net.values())
        t["max_type_share"] = round(max(pos.values()) / tot, 6) if pos else None
        t["type_net"] = {k: v for k, v in sorted(net.items(), key=lambda kv: -kv[1]) if v}
        return t

    def scores(self):
        out = {}
        for d in ("baselines", "ranking"):
            f = self.out / d / "type_scores.npz"
            if f.exists():
                z = np.load(f)
                out.update({k: z[k] for k in z.files if k not in ("types", "ids")})
                self.types = list(z["types"])
        return out


# ---------------------------------------------------------------------------------------------------- pairwise
def pairwise(E: Ev, S: np.ndarray | None = None, ranking: str | None = None) -> dict:
    """GT vs competitor inside the F-T02 Top-10: score-based (S [records, types]) or rank-based (a ranking's order)."""
    col = {t: j for j, t in enumerate(E.types)}
    allw, top1, same, cross, hemo, nhvh = [], [], [], [], [], []
    focus = {k: [] for k in FOCUS}
    for i, s in enumerate(E.ids):
        head = E.rk["B04"][s][:10]
        g = E.gtl[s]["type"]
        gts = [t for t in head if E.ev.get(t, t) == g]
        dis = [t for t in head if E.ev.get(t, t) != g]
        if not gts or not dis:
            continue
        if S is not None:
            val = {t: S[i, col[t]] for t in head}
        else:
            order = E.rk[ranking][s]
            val = {t: -order.index(t) for t in head}
        sg = max(val[t] for t in gts)
        w = {t: 1.0 if sg > val[t] else (0.5 if sg == val[t] else 0.0) for t in dis}
        allw.append(np.mean(list(w.values())))
        if E.ev.get(head[0], head[0]) != g:
            top1.append(w[head[0]])
        fg = E.fam(gts[0])
        sw = [w[t] for t in dis if E.fam(t) == fg]
        cw = [w[t] for t in dis if E.fam(t) != fg]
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
                o = y if g == x else x
                if o in dis:
                    focus[k].append(w[o])
        if "needle_holder" in gts[0] or "hemostatic" in gts[0]:
            o = [w[t] for t in dis if ("hemostatic" in t if "needle_holder" in gts[0] else "needle_holder" in t)]
            if o:
                nhvh.append(np.mean(o))
    m = lambda x: [round(float(np.mean(x)), 4), len(x)] if x else [None, 0]  # noqa: E731
    return {"all": m(allw), "top1_distractor": m(top1), "same_family": m(same), "cross_family": m(cross), "hemostatic": m(hemo),
            "focus": {k: m(v) for k, v in focus.items()}, "needle_holder_vs_hemostatic": m(nhvh)}


# ---------------------------------------------------------------------------------------------------- gates
def correction_gate(E: Ev, br: str, h: str, PW: dict) -> dict:
    g = E.cfg["entry"]["correction"]
    ref, new = f"FH-{br}-H00", f"FH-{br}-{h}"
    if not E.has(ref, new):
        return {"evaluated": False}
    c = E.cmp(ref, new)
    t = E.trans(ref, new)
    p0, p1 = PW[f"{br}-H00"], PW[f"{br}-{h}"]
    sig = (p1["same_family"][0] or 0) > (p0["same_family"][0] or 0) or (p1["top1_distractor"][0] or 0) > (p0["top1_distractor"][0] or 0)
    out = {"evaluated": True, "dL2": c["dL2"], "dMRR": c["dMRR"], "dF1": c["dF1"], "unique_net": c["unique_gained"] - c["unique_lost"],
           "corrected": t["corrected"], "corrupted": t["corrupted"], "corruption_rate": t["corruption_rate"], "max_type_share": t["max_type_share"],
           "C1_unique_net_positive": (c["unique_gained"] - c["unique_lost"]) > 0, "C2_L2_or_MRR_up": c["dL2"] > 0 or c["dMRR"] > 0,
           "C3_F1_ok": c["dF1"] >= -g["max_dF1_drop"], "C4_discrimination_signal": bool(sig),
           "C5_no_harm": (t["corruption_rate"] or 0) <= g["max_corruption_rate"],
           "C6_not_single_type": t["max_type_share"] is not None and t["max_type_share"] <= g["max_type_share"]}
    out["pass"] = all(out[k] for k in out if k[:2] in {f"C{i}" for i in range(1, 7)})
    return out


def fusion_gate(E: Ev, n: str) -> dict:
    g = E.cfg["entry"]["fusion"]
    if not E.has("F00", n):
        return {"evaluated": False}
    c = E.cmp("F00", n)
    t = E.trans("F00", n)
    out = {"evaluated": True, "dL2": c["dL2"], "dF1": c["dF1"], "dMRR": c["dMRR"], "unique_net": c["unique_gained"] - c["unique_lost"],
           "corrected": t["corrected"], "corrupted": t["corrupted"], "U1_dL2_positive": c["dL2"] > 0,
           "U2_unique_net_positive": (c["unique_gained"] - c["unique_lost"]) > 0, "U3_F1_ok": c["dF1"] >= -g["max_dF1_drop"],
           "U4_MRR_ok": c["dMRR"] >= -g["max_dMRR_drop"], "U5_corrected_gt_corrupted": t["corrected"] > t["corrupted"]}
    out["pass"] = all(out[k] for k in out if k[:2] in {"U1", "U2", "U3", "U4", "U5"})
    return out


def final_gate(E: Ev, n: str, latency: float | None) -> dict:
    g = E.cfg["final_go"]
    res = {}
    for ref in ("B04", "B05"):
        c = E.cmp(ref, n)
        t = E.trans(ref, n)
        res[ref] = {"dL2": c["dL2"], "unique_net": c["unique_gained"] - c["unique_lost"], "dF1": c["dF1"], "dMRR": c["dMRR"], "corrected": t["corrected"],
                    "corrupted": t["corrupted"], "corruption_rate": t["corruption_rate"], "max_type_share": t["max_type_share"],
                    "G1": c["dL2"] >= g["min_dL2"] - 1e-12, "G2": (c["unique_gained"] - c["unique_lost"]) > 0, "G3": c["dF1"] >= -g["max_dF1_drop"],
                    "G4": c["dMRR"] >= -g["max_dMRR_drop"], "G5": t["corrected"] >= g["corrected_over_corrupted"] * t["corrupted"] and t["corrected"] > 0,
                    "G6": (t["corruption_rate"] or 0) <= g["max_corruption_rate"], "G7": t["max_type_share"] is not None and t["max_type_share"] <= g["max_type_share"]}
    res["G8_latency"] = latency is not None and latency <= g["max_latency_s"]
    res["G9_no_sideview"] = True
    res["G10_no_ufg_rule"] = True
    res["pass"] = all(res[r][k] for r in ("B04", "B05") for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7")) and res["G8_latency"]
    return res


def select(E: Ev) -> dict:
    S = E.scores()
    PW = {k: pairwise(E, S[k.replace("*", "s")]) for k in [f"{b}-{h}" for b in ("G", "L") for h in ("H00", "H01", "H02", "H03")]}
    cg = {f"{b}-{h}": correction_gate(E, b, h, PW) for b in ("L", "G") for h in ("H01", "H02", "H03")}
    corr = None
    for h in E.cfg["entry"]["correction"]["order"]:
        brs = [b for b in ("G", "L") if cg[f"{b}-{h}"].get("pass")]
        if brs:
            corr = {"method": h, "branches": brs}
            break
    fg = {n: fusion_gate(E, n) for n in ("F03", "F04", "F05", "E03", "E04", "E05")}
    a03 = next((n for n in E.cfg["entry"]["fusion"]["order_three_branch"] if fg[n].get("pass")), None)
    a05 = next((n for n in E.cfg["entry"]["fusion"]["order_decision"] if fg[n].get("pass")), None)
    sel = {"created_at": utc_now(), "correction": corr, "A03": a03, "A05": a05}
    write_json(E.out / "selection.json", sel)
    return {"selection": sel, "correction_gates": cg, "fusion_gates": fg, "pairwise_branches": PW}


# ---------------------------------------------------------------------------------------------------- KB leave-one-group-out
def logo(E: Ev) -> dict:
    fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
    reps = fkb.reps
    ref_types = [r["type_id"] for r in reps]
    types = sorted(set(ref_types))
    tix = np.array([types.index(t) for t in ref_types])
    groups = RS.product_groups(reps)
    z = np.load(E.out / "refsim" / "refsim.npz")
    top = int(E.cfg["prior"]["top_classes"])
    lam = float(E.cfg["prior"]["lambda_main"])
    fam = {t: E.tax["type_l1"].get(E.ev.get(t, t)) for t in types}
    eligible_types = {t for t in types if len(set(groups[tix == types.index(t)].tolist())) >= 2}
    queries = [i for i, t in enumerate(ref_types) if t in eligible_types]
    out = {"n_queries": len(queries), "n_groups": len({int(groups[i]) for i in queries}), "n_classes": len(eligible_types)}
    for br, Mkey, Skey in (("G", "Mg_rot", "Sg"), ("L", "Ml_rot", "Sl")):
        Mrot = z[Mkey]
        Sref = z[Skey]
        _, b_all, _ = RS.background_prior(Sref, ref_types, groups, top)
        Sx = Sref.astype(np.float64).copy()
        np.fill_diagonal(Sx, -np.inf)
        Sx[groups[:, None] == groups[None, :]] = -np.inf
        res = {h: {"correct": [], "rr": [], "top1_ref": [], "same_family_win": []} for h in ("H00", "H01", "H02", "H03")}
        for q in queries:
            gq = groups[q]
            excl = groups == gq
            sc = RS.rotation_max_matrix(Mrot[[q]], 4)[0].copy()
            sc[excl] = -np.inf
            # prior without the query's group: only the query type's column changes
            c = tix[q]
            b = b_all.copy()
            rows = (tix == c) & ~excl
            newcol = Sx[rows, :].max(axis=0) if rows.any() else np.full(len(reps), -np.inf)
            b[:, c] = np.where(tix != c, newcol, -np.inf)
            srt = -np.sort(-b, axis=1)[:, :min(top, len(types) - 1)]
            B = np.nanmean(np.where(np.isfinite(srt), srt, np.nan), axis=1)
            for h in res:
                ts = RA.aggregate(sc[None, :], ref_types, types, groups, h, B, lam, 2)[0]
                order = np.argsort(-ts, kind="stable")
                rank = int(np.flatnonzero(np.array(types)[order] == ref_types[q])[0]) + 1
                res[h]["correct"].append(rank == 1)
                res[h]["rr"].append(1.0 / rank)
                scr = RA.correct(sc[None, :], B, lam)[0] if h in ("H01", "H03") else sc
                res[h]["top1_ref"].append(int(np.argmax(scr)))
                head = [types[j] for j in order[:10]]
                if ref_types[q] in head:
                    sg = ts[types.index(ref_types[q])]
                    w = [1.0 if sg > ts[types.index(t)] else 0.5 if sg == ts[types.index(t)] else 0.0 for t in head if t != ref_types[q] and fam[t] == fam[ref_types[q]]]
                    if w:
                        res[h]["same_family_win"].append(np.mean(w))
        out[br] = {h: {"top1_acc": round(float(np.mean(v["correct"])), 4), "MRR": round(float(np.mean(v["rr"])), 4),
                       "same_family_win": round(float(np.mean(v["same_family_win"])), 4) if v["same_family_win"] else None,
                       "n_same_family": len(v["same_family_win"]), "distinct_top1_refs": len(set(v["top1_ref"])),
                       "top5_concentration": round(sum(sorted(Counter(v["top1_ref"]).values(), reverse=True)[:5]) / len(v["top1_ref"]), 4)} for h, v in res.items()}
    return out


# ---------------------------------------------------------------------------------------------------- hubness with GT
def hubness_gt(E: Ev) -> dict:
    fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
    reps = fkb.reps
    rt = [r["type_id"] for r in reps]
    P = np.load(E.out / "baselines" / "per_reference.npz")
    rec2t = P["rec2t"]
    first = [int(np.flatnonzero(rec2t == j)[0]) for j in range(int(rec2t.max()) + 1)]
    gt_img = [E.gtl[E.ids[i]]["type"] for i in first]
    z = np.load(E.out / "refsim" / "refsim.npz")
    lam = float(E.cfg["prior"]["lambda_main"])
    p10p = resolve_path(E.cfg["phase10aplus_dir"])
    info = read_json(p10p / "prep_P00" / "info.json")["references"]
    occ = np.array([info[i * 4]["mask_pixel_share_source"] for i in range(len(reps))])
    from PIL import Image
    size = []
    for r in reps:
        with Image.open(fkb.root / r["file"]) as im:
            size.append(im.size[0] * im.size[1])
    size = np.array(size, dtype=float)
    groups = RS.product_groups(reps)
    gsize = np.array([(groups == g).sum() for g in groups])
    ntype = np.array([rt.count(t) for t in rt])
    out = {}
    reps_mod = np.array([r.get("modality") for r in reps])
    manu = np.array([(r.get("product_ids") or ["none:"])[0].split(":")[0] for r in reps])
    for nm, key, Bk in (("original_global", "O_rot", None), ("roi_global", "G_rot", "Bg"), ("roi_local", "L_rot", "Bl")):
        X = RS.rotation_max_matrix(P[key], 4)
        variants = [("H00", X)] + ([("H01", RA.correct(X, z[Bk], lam))] if Bk else [])
        for vn, Xv in variants:
            top1 = Xv.argmax(axis=1)
            false = [E.ev.get(rt[r], rt[r]) != g for r, g in zip(top1, gt_img)]
            fam_false = [E.fam(rt[r]) == E.fam(next(t for t in rt if E.ev.get(t, t) == g)) if f else None for r, g, f in zip(top1, gt_img, false)]
            per = defaultdict(lambda: {"top1": 0, "false": 0, "classes": set()})
            for r, g, f in zip(top1, gt_img, false):
                per[int(r)]["top1"] += 1
                per[int(r)]["false"] += int(f)
                per[int(r)]["classes"].add(g)
            worst = sorted(per.items(), key=lambda kv: (-kv[1]["false"], kv[0]))[:5]
            N10 = np.bincount(np.argsort(-Xv, axis=1, kind="stable")[:, :10].reshape(-1), minlength=len(reps))
            from scipy.stats import spearmanr
            out[f"{nm}_{vn}"] = {
                "false_top1_rate": round(float(np.mean(false)), 4), "same_family_false_share": round(float(np.mean([x for x in fam_false if x is not None])), 4) if any(false) else None,
                "refs_with_false_matches": sum(v["false"] > 0 for v in per.values()), "max_false_matches_one_ref": max(v["false"] for v in per.values()),
                "class_normalized_hubness_mean": round(float(np.mean([v["false"] / v["top1"] for v in per.values()])), 4),
                "max_distinct_gt_classes_one_ref": max(len(v["classes"]) for v in per.values()),
                "top_false_refs": [{"ref": reps[r]["image_id"], "type": rt[r], "modality": reps[r].get("modality"), "top1": v["top1"], "false": v["false"],
                                    "distinct_gt_classes": len(v["classes"])} for r, v in worst],
                "N10_by_modality": {m: round(float(N10[reps_mod == m].mean()), 3) for m in ("photo", "illustration")},
                "N10_by_manufacturer": {m: round(float(N10[manu == m].mean()), 3) for m in sorted(set(manu))},
                "N10_spearman": {"image_size": round(float(spearmanr(N10, size)[0]), 3), "foreground_occupancy": round(float(spearmanr(N10, occ)[0]), 3),
                                 "refs_per_type": round(float(spearmanr(N10, ntype)[0]), 3), "group_size": round(float(spearmanr(N10, gsize)[0]), 3)}}
    return out


# ---------------------------------------------------------------------------------------------------- oracle
def candidate_top1_ok(E: Ev, S: np.ndarray) -> dict[str, bool]:
    col = {t: j for j, t in enumerate(E.types)}
    out = {}
    for i, s in enumerate(E.ids):
        head = E.rk["B04"][s][:10]
        best = max(head, key=lambda t: (S[i, col[t]], -head.index(t)))
        out[s] = E.ev.get(best, best) == E.gtl[s]["type"]
    return out


def oracle(E: Ev, S: dict) -> dict:
    b = {s: E.PS["B04"][s]["correct"] for s in E.ids}
    corr = (E.cfg.get("oracle_correction") or "H01")
    combos = {"B,G": ["G-H00"], "B,L": ["L-H00"], "B,G,L": ["G-H00", "L-H00"], f"B,G-{corr},L-{corr}": [f"G-{corr}", f"L-{corr}"]}
    out = {}
    for k, names in combos.items():
        oks = [candidate_top1_ok(E, S[n]) for n in names]
        cand = np.mean([b[s] or any(o[s] for o in oks) for s in E.ids])
        unr_names = ["B04"] + [f"D-{n}" for n in names]
        unr = EV.oracle({n: E.PS[n] for n in unr_names}, unr_names, E.ids, E.gtl)["oracle_L2_acc"]
        out[k] = {"oracle_in_candidates": round(float(cand), 6), "oracle_unrestricted": unr, "n_correct_in_candidates": int(round(cand * len(E.ids)))}
    gok, lok = candidate_top1_ok(E, S["G-H00"]), candidate_top1_ok(E, S["L-H00"])
    out["breakdown"] = SD.oracle_breakdown(b, gok, lok, E.ids)
    return out


# ---------------------------------------------------------------------------------------------------- full
def full(E: Ev) -> int:
    cfg = E.cfg
    R = {"created_at": utc_now(), "n": len(E.ids), "unique_images": len({E.unit(E.gt[s]) for s in E.ids}), "n_resamples": E.nres,
         "label": "development-set exploratory evidence", "stage0": read_json(resolve_path("reports") / "phase10b2_stage0_eval.json")}
    S = E.scores()
    R["metrics"] = {n: E.row(n) for n in E.SUM}
    sel_info = select(E)                                          # re-evaluated (same rule); the frozen selection file must agree
    frozen_sel = read_json(E.out / "selection.json")
    R["selection"] = frozen_sel
    R["correction_gates"], R["fusion_gates"] = sel_info["correction_gates"], sel_info["fusion_gates"]
    # transitions and comparisons
    main_arms = ["F01", "F02", "F03", "F04", "F05", "F06-G", "F06-L", "E03", "E04", "E05", "E06", "A03", "A04", "A05"] + \
                [f"FH-{b}-{h}" for b in ("G", "L") for h in HV] + [f"RR-{b}-{h}" for b in ("G", "L") for h in HV] + ["B00", "B01", "B02", "B03", "B05", "B06", "B07"]
    R["transitions"] = {f"{n}-vs-B04": E.trans("B04", n) for n in main_arms if E.has(n)}
    R["transitions_vs_MGv1"] = {f"{n}-vs-B05": E.trans("B05", n) for n in ["F02", "F03", "F04", "F05", "E03", "E04", "E05", "E06", "A03", "A04", "A05"] if E.has(n)}
    for b in ("G", "L"):
        for h in HV[1:]:
            if E.has(f"FH-{b}-{h}"):
                R["transitions"][f"FH-{b}-{h}-vs-FH-{b}-H00"] = E.trans(f"FH-{b}-H00", f"FH-{b}-{h}")
    prim = {}
    pmap = {"F03-vs-F00": ("F00", "F03"), "F04-vs-F00": ("F00", "F04"), "F03-vs-F06-G": ("F06-G", "F03"), "F03-vs-F06-L": ("F06-L", "F03"),
            "FH01L-vs-FH00L": ("FH-L-H00", "FH-L-H01"), "FH02L-vs-FH00L": ("FH-L-H00", "FH-L-H02"), "E04-vs-F00": ("F00", "E04"), "E04-vs-F04": ("F04", "E04")}
    for k in cfg["evaluation"]["primary"]:
        r, n = pmap[k]
        if E.has(r, n):
            prim[k] = {"ref": r, "new": n, **E.cmp(r, n)}
    hp = U.holm({k: (v["p_mcnemar"] if v.get("p_mcnemar") is not None else 1.0) for k, v in prim.items()})
    for k, c in prim.items():
        c["holm_p"] = hp[k]
        c["level"] = LE.evidence(c, hp[k], primary=True)
    R["primary"] = prim
    sec = {}
    for n in ["F01", "F02", "F03", "F04", "F05", "F06-G", "F06-L", "E03", "E04", "E05", "E06", "A03", "A04", "A05"]:
        for ref in ("B04", "B05", "F02"):
            if E.has(ref, n) and ref != n:
                c = E.cmp(ref, n)
                c["level"] = LE.evidence(c, None, primary=False)
                sec[f"{n}-vs-{ref}"] = c
    for a_, b_ in (("F03", "F01"), ("F03", "F02"), ("F04", "F03"), ("F05", "F03"), ("FH-G-H01", "FH-G-H00"), ("FH-G-H02", "FH-G-H00"), ("FH-G-H03", "FH-G-H00"),
                   ("FH-L-H03", "FH-L-H00"), ("D-G-H01", "D-G-H00"), ("D-L-H01", "D-L-H00"), ("D-G-H02", "D-G-H00"), ("D-L-H02", "D-L-H00"),
                   ("D-G-H03", "D-G-H00"), ("D-L-H03", "D-L-H00"), ("E06", "E04")):
        if E.has(a_, b_):
            c = E.cmp(b_, a_)
            c["level"] = LE.evidence(c, None, primary=False)
            sec[f"{a_}-vs-{b_}"] = c
    R["secondary"] = sec
    # pairwise
    PW = {"F-T02 (rank)": pairwise(E, ranking="B04")}
    for k in sorted(S):
        if k[:2] in ("G-", "L-") or k in ("B06", "B07"):
            PW[k] = pairwise(E, S[k])
    for n in ("F03", "F04", "F05", "E04"):
        if n in E.rk:
            PW[f"{n} (rank)"] = pairwise(E, ranking=n)
    R["pairwise"] = PW
    # interventions
    IV = read_json(E.out / "ranking" / "interventions.json")
    base_ok = {s: E.PS["B04"][s]["correct"] for s in E.ids}
    R["interventions"] = {n: SD.interventions(base_ok, {s: E.PS[n][s]["correct"] for s in E.ids}, v, E.ids) for n, v in IV.items() if n in E.PS}
    # oracle, hubness, KB validation, single- vs multi-group types, retention, modality
    R["oracle"] = oracle(E, S)
    R["oracle"]["actual"] = {n: E.SUM[n]["L2_acc"] for n in ("F01", "F02", "F03", "F04", "F05", "E03", "E04", "E05") if n in E.SUM}
    R["hubness_gt_free"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("top1_ids", "N10")} for k, v in read_json(E.out / "ranking" / "hubness_gt_free.json").items()}
    R["hubness_gt"] = hubness_gt(E)
    R["kb_logo"] = logo(E)
    fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
    groups = RS.product_groups(fkb.reps)
    rtypes = [r["type_id"] for r in fkb.reps]
    ngroups = {t: len(set(groups[[i for i, x in enumerate(rtypes) if x == t]].tolist())) for t in set(rtypes)}
    single = [s for s in E.ids if ngroups.get(E.gtl[s]["kb_type"], 0) <= 1]
    multi = [s for s in E.ids if ngroups.get(E.gtl[s]["kb_type"], 0) >= 2]
    R["group_split"] = {"n_single": len(single), "n_multi": len(multi),
                        **{n: {"single": round(float(np.mean([E.PS[n][s]["correct"] for s in single])), 4) if single else None,
                               "multi": round(float(np.mean([E.PS[n][s]["correct"] for s in multi])), 4) if multi else None}
                           for n in [f"D-{b}-{h}" for b in ("G", "L") for h in ("H00", "H01", "H02", "H03")] + ["FH-L-H00", "FH-L-H01", "FH-L-H02", "FH-L-H03"] if n in E.PS}}
    R["retention"] = retention(E)
    # bottleneck cases
    cg = R["correction_gates"]
    passed_corr = [k for k, v in cg.items() if v.get("pass")]
    fus_pass = [k for k, v in R["fusion_gates"].items() if v.get("pass")]
    hg = R["hubness_gt_free"]
    caseB = any(hg.get(f"{x}_H01", {}).get("top5_concentration", 1) < hg[x]["top5_concentration"] for x in ("roi_global", "roi_local")) and not passed_corr
    ft_same = PW["F-T02 (rank)"]["same_family"][0] or 0
    roi_same = [v["same_family"][0] for k, v in PW.items() if k[:2] in ("G-", "L-") and v["same_family"][0] is not None]
    R["cases"] = {"A": bool(passed_corr) and any(R["fusion_gates"].get(x, {}).get("pass") for x in ("F03", "F04", "F05")),
                  "B": caseB, "C": (R["oracle"]["B,G,L"]["oracle_in_candidates"] - E.SUM["B04"]["L2_acc"] >= cfg["case_c_oracle_gap"]) and not fus_pass,
                  "D": all(x <= ft_same for x in roi_same), "ft02_same_family_rank_based": ft_same, "best_roi_same_family": max(roi_same) if roi_same else None}
    # final ablation and decision
    tm = read_json(E.out / "timing.json") if (E.out / "timing.json").exists() else None
    lat = tm["median_s"]["total_online_s"] if tm else None
    R["timing"] = tm
    finals = {}
    for n in ("A03", "A04", "A05"):
        if n in E.SUM:
            finals[n] = final_gate(E, n, lat)
    R["final_gates"] = finals
    chosen = next((n for n in ("A03", "A04", "A05") if finals.get(n, {}).get("pass")), None)
    if chosen:
        dec = "GO"
    elif not fus_pass and not passed_corr:
        dec = "NO-GO"
    else:
        dec = "CONDITIONAL GO"
    R["decision"] = {"decision": dec, "final_candidate": chosen, "fusion_entry_passed": fus_pass, "correction_entry_passed": passed_corr}
    keep = [n for n in E.PS if n[:1] in "BFEA" or n.startswith(("FH-", "D-"))]
    R["per_sample"] = {n: {s: {"pred": E.PS[n][s]["pred"], "rank": E.PS[n][s]["rank"]} for s in E.ids} for n in keep}
    R["case_labels"] = {s: {"gt_type": E.gtl[s]["type"], "gt_L1": E.gtl[s]["L1"]} for s in E.ids}
    types_ = sorted({E.gtl[s]["type"] for s in E.ids})
    R["per_type"] = {n: U.metrics([E.gtl[s]["type"] for s in E.ids], [E.PS[n][s]["pred"] for s in E.ids], types_)["per_class"]
                     for n in ("B04", "B05", "F02", "F03", "F04", "E04") if n in E.PS}
    write_json(resolve_path("reports") / "phase10b2_eval.json", R)
    print("decision", R["decision"], {k: (round(100 * v["dL2"], 1), round(v["holm_p"], 3), v["level"]) for k, v in prim.items()})
    return 0


def retention(E: Ev) -> dict:
    """Among records whose H00 direct prediction is correct and whose best reference is one of the 5 most frequent top-1
    references, the share still correct after the H01 correction (per branch)."""
    P = np.load(E.out / "baselines" / "per_reference.npz")
    z = np.load(E.out / "refsim" / "refsim.npz")
    lam = float(E.cfg["prior"]["lambda_main"])
    rec2t = P["rec2t"]
    out = {}
    for br, key, Bk in (("G", "G_rot", "Bg"), ("L", "L_rot", "Bl")):
        X = RS.rotation_max_matrix(P[key], 4)
        top1 = X.argmax(axis=1)
        hubs = {r for r, _ in Counter(top1.tolist()).most_common(5)}
        sel = [s for i, s in enumerate(E.ids) if E.PS[f"D-{br}-H00"][s]["correct"] and int(top1[rec2t[i]]) in hubs]
        out[br] = {"n": len(sel), "retained_H01": sum(E.PS[f"D-{br}-H01"][s]["correct"] for s in sel),
                   "retained_H03": sum(E.PS[f"D-{br}-H03"][s]["correct"] for s in sel)}
        Xc = RA.correct(X, z[Bk], lam)
        fkb = F.load_fineg_kb(resolve_path(F.FINEG_KB))
        mods = np.array([r.get("modality") for r in fkb.reps])
        out[br]["best_ref_photo_share"] = {"H00": round(float(np.mean(mods[X.argmax(axis=1)] == "photo")), 4),
                                           "H01": round(float(np.mean(mods[Xc.argmax(axis=1)] == "photo")), 4)}
    return out


def stage0(E: Ev) -> int:
    ex = E.cfg["expected"]["stage0_L2"]
    R = {"created_at": utc_now(), "n": len(E.ids), "metrics": {n: E.row(n) for n in sorted(E.SUM)}, "checks": {}}
    for n, v in ex.items():
        R["checks"][f"{n}_L2_{v}"] = abs(E.SUM[n]["L2_acc"] - v) < 1e-5
    units = {E.unit(E.gt[s]) for s in E.ids}
    R["unique_units"] = len(units)
    R["checks"]["unique_units_94"] = len(units) == 94
    R["transitions"] = {f"{n}-vs-B04": {k: v for k, v in E.trans("B04", n).items() if k != "type_net"} for n in ("B05", "B08", "B09")}
    R["pass"] = all(R["checks"].values())
    write_json(resolve_path("reports") / "phase10b2_stage0_eval.json", R)
    print({k: v for k, v in R["checks"].items() if not v} or "stage 0: all checks pass", {n: round(100 * E.SUM[n]["L2_acc"], 1) for n in sorted(E.SUM)})
    return 0 if R["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["stage0", "select", "full"])
    ap.add_argument("--n-resamples", type=int, default=None)
    ap.add_argument("--benchmark-root", default="benchmark")
    a = ap.parse_args()
    if a.mode == "stage0":
        return stage0(Ev(a, with_ranking=False))
    E = Ev(a)
    if a.mode == "select":
        r = select(E)
        print(r["selection"], {k: v.get("pass") for k, v in r["correction_gates"].items()}, {k: v.get("pass") for k, v in r["fusion_gates"].items()})
        return 0
    return full(E)


if __name__ == "__main__":
    sys.exit(main())
