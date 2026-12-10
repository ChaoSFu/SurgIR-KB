#!/usr/bin/env python3
"""Phase 10A+ evaluation side (the only Phase 10A+ code that reads GT): metrics, module entry / selection rules,
comparisons, Holm, transitions, pairwise discrimination, view diagnostics, subsets, reference forms, hubness, gates.

  python scripts/phase10aplus_eval.py            # evaluates every available arm, advances selection.json, writes reports

Reads the dev_v2 GT file only (sha256 checked against its manifest; the full ground_truth.jsonl is never opened).
selection.json (ranking side input) holds module ids and chain states only - no per-sample GT.
Committed reports: ../reports/phase10aplus_*.md (aggregate tables). Local only: reports/phase10aplus_eval.json,
retrieval/phase10aplus_dev_v2/predictions.csv.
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
from surgir_bench.local_visual_matching import diagnostics_v2 as DG  # noqa: E402
from surgir_bench.local_visual_matching import evaluation as LE  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

CONFIG = "configs/phase10aplus.yaml"
ROOT_REPORTS = Path(__file__).resolve().parents[2] / "reports"
PRIMARY = {"H1": ("L02", "C02-F"), "H2": ("C05", "C00-F"), "H3": ("L04", "P01-U"), "H4": ("L05", "M03"), "H5": ("L04", "S01"),
           "H6": ("L04", "S02"), "H7": ("RR-R14-L04", "D01-R14-L"), "H8": ("C00-F", "A05")}
GEN_OF = {"C00": "L00", "C01": "L01", "C02": "L02", "C03": "R13", "C04": "K00"}
GEN_NAME = {"L00": "R14", "L01": "Name + Alias RRF (F-T02)", "L02": "F-A07", "R13": "R13 (I2T)", "K00": "SigLIP2 zero-shot (K00)"}
GK = {"R14": "L00", "FT02": "L01", "FA07": "L02"}
CORR = {"S01": "mutual", "S02": "geo", "S03": "geomutual"}
FSCHEME = {"M02": ("dilated", False), "M03": ("soft", False), "M04": ("soft", True)}
NH_TISSUE = ["type:mayo_hegar_needle_holder", "type:allis_tissue_forceps", "type:backhaus_towel_clamp", "type:kelly_hemostatic_forceps",
             "type:mixter_right_angle_forceps", "type:webster_needle_holder"]


def fname(n: str) -> str:
    return n.replace("@", "__").replace("#", "_only_")


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def sgn(x, scale=100, d=1):
    return "-" if x is None else f"{scale * x:+.{d}f}"


def load_dev_gt(bench: Path, ids: list[str], sl_sha: str) -> dict:
    man = read_json(bench / "dev_v2_ground_truth.manifest.json")
    path = bench / "dev_v2_ground_truth.jsonl"
    if sha256_file(path) != man["sha256"] or man["sample_list_sha256"] != sl_sha:
        raise SystemExit("dev_v2 GT does not match its manifest / the sample list - refusing to evaluate")
    gt = {r["sample_id"]: r for r in read_jsonl(path)}
    if set(gt) != set(ids):
        raise SystemExit("dev GT and the dev list disagree")
    return gt


class Ev:
    def __init__(self, a):
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.nres = a.n_resamples or int(self.cfg["evaluation"]["n_resamples"])
        self.d = resolve_path(self.cfg["out_dir"])
        self.p10 = resolve_path(self.cfg["phase10a_dir"])
        self.man = read_json(self.d / "rank_manifest.json")
        if not all(self.man["checks"].values()) or not self.man["kb_v1_hash"]["unchanged"]:
            raise SystemExit("the ranking run failed its checks")
        self.bench = resolve_path(a.benchmark_root)
        sl_path = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(sl_path)
        self.gt = load_dev_gt(self.bench, self.ids, sha256_file(sl_path))
        self.tax = bp1tax.load(self.bench / "phase1_taxonomy_v1.json")
        self.gtl = {s: U.gt_labels(self.gt[s], self.tax) for s in self.ids}
        self.unit = bp1tax.unit_of
        self.rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(self.d / "rankings" / f"{fname(n)}.jsonl")} for n in self.man["rankings"]}
        self.PS = {n: EV.per_sample(self.rk[n], self.ids, self.gtl, self.tax) for n in self.rk}
        self.SUM = {n: EV.summarize(self.PS[n], self.ids, self.gtl, self.gt, self.unit) for n in self.rk}
        self.reps = [r["sample_id"] for r in U.representatives([self.gt[s] for s in self.ids], self.unit)]
        self.dup = {s: cluster_key(self.gt[s], "duplicate_group") for s in self.ids}
        self._cmp = {}
        Z = np.load(self.d / "type_scores.npz")
        self.types = [str(t) for t in Z["types"]]
        if [str(x) for x in Z["ids"]] != self.ids:
            raise SystemExit("type-score order differs from the dev list")
        self.TS = {k: Z[k] for k in Z.files if k not in ("types", "ids")}
        Z10 = np.load(self.p10 / "type_scores.npz")
        for n in ("L03", "L04", "L05"):
            for v in ("dual", "top", "side"):
                self.TS.setdefault(f"{n}__{v}", Z10[f"{n}__{v}"])
        self.cclm = read_json(self.d / "cclm_diagnostics.json") if (self.d / "cclm_diagnostics.json").exists() else {}
        self.rdiag = read_json(self.d / "rank_diagnostics.json") if (self.d / "rank_diagnostics.json").exists() else {}

    def chain_kept(self, step: str) -> bool:
        p = self.d / "selection.json"
        return bool(p.exists() and read_json(p).get("chain", {}).get(step, {}).get("kept") is True)

    def has(self, *names):
        return all(n in self.rk for n in names)

    def cmp(self, ref, new, idx=None):
        key = (ref, new, tuple(idx) if idx else None)
        if key not in self._cmp:
            c = EV.compare(self.PS[ref], self.PS[new], idx or self.ids, self.gt, self.nres)
            if c:
                S = self.SUM
                c["dF1"] = round(S[new]["L2_macro_f1"] - S[ref]["L2_macro_f1"], 6) if not idx else None
                c["dL2_unique"] = round(S[new]["unique_pair_L2_acc"] - S[ref]["unique_pair_L2_acc"], 6) if not idx else None
            self._cmp[key] = c
        return self._cmp[key]

    def type_net(self, ref, new, ids=None) -> Counter:
        net = Counter()
        for s in ids or self.ids:
            net[self.gtl[s]["type"]] += int(self.PS[new][s]["correct"]) - int(self.PS[ref][s]["correct"])
        return net

    def entry(self, ref, new) -> dict:
        """Protocol section 11, entry rule E."""
        if not self.has(ref, new):
            return {"status": "pending"}
        er = self.cfg["entry_rule"]
        c = self.cmp(ref, new)
        net_u = (c.get("unique_gained") or 0) - (c.get("unique_lost") or 0)
        net = self.type_net(ref, new)
        pos = sorted(t for t, v in net.items() if v > 0)
        valid = all(len(self.rk[new][s]) >= 10 for s in self.ids) and len(self.rk[new]) == len(self.ids)
        e = {"E1_unique_net": net_u >= er["min_unique_net"],
             "E2_gain": (c["dL2"] > 0 or c["dMRR"] >= er["min_dMRR_if_no_dL2"]) and c["dMRR"] >= -er["max_dMRR_drop"],
             "E3_f1": c["dF1"] >= -er["max_dF1_drop"], "E4_types": len(pos) >= er["min_positive_types"], "E5_valid": valid}
        return {"status": "evaluated", "ref": ref, "new": new, "pass": all(e.values()), **e, "dL2": c["dL2"], "dMRR": c["dMRR"], "dF1": c["dF1"],
                "unique_net": net_u, "positive_types": len(pos), "gained": c["gained"], "lost": c["lost"]}

    def select(self, cands: dict[str, dict], order: list[str], common: dict[str, dict] | None = None) -> str | None:
        """Protocol section 11 selection rule among passing candidates (common: entries vs a common parent for ranking)."""
        er = self.cfg["entry_rule"]["select_tolerance"]
        passing = [k for k in order if cands.get(k, {}).get("pass")]
        if not passing:
            return None
        ref = common or cands
        best = max(passing, key=lambda k: (ref[k]["dMRR"], -order.index(k)))
        simpler = [k for k in passing if order.index(k) < order.index(best) and ref[best]["dMRR"] - ref[k]["dMRR"] <= er["dMRR"] + 1e-12
                   and abs(ref[best]["dL2"] - ref[k]["dL2"]) <= er["dL2_records"] / len(self.ids) + 1e-12]
        return min(simpler, key=order.index) if simpler else best


# ---------------------------------------------------------------------------------------------------- selection
def advance_selection(E: Ev) -> tuple[dict, dict, list[str]]:
    cx = E.cfg["entry_rule"]["complexity"]
    ent, todo = {}, []
    sel = {"created_at": utc_now()}
    # Stage 3
    for p in cx["P"]:
        ent[f"{p}-U"] = E.entry("L04", f"{p}-U")
    sel["P_star"] = "pending" if any(ent[f"{p}-U"]["status"] == "pending" for p in cx["P"]) else \
        (lambda s: s[:3] if s else None)(E.select({k: v for k, v in ent.items() if k.endswith("-U")}, [f"{p}-U" for p in cx["P"]]))
    # Stage 4
    for m in cx["M"]:
        ent[m] = E.entry("L04", m)
    sel["F_star"] = "pending" if any(ent[m]["status"] == "pending" for m in cx["M"]) else E.select({m: ent[m] for m in cx["M"]}, cx["M"])
    # Stage 5
    for s in ("S01", "S02"):
        ent[s] = E.entry("L04", s)
    if any(ent[s]["status"] == "pending" for s in ("S01", "S02")):
        sel["S03_eligible"], sel["S_star"] = "pending", "pending"
    else:
        sel["S03_eligible"] = bool(ent["S01"]["pass"] and ent["S02"]["pass"])
        if sel["S03_eligible"]:
            ent["S03"] = E.entry("L04", "S03")
            if ent["S03"]["status"] == "pending":
                todo.append("match --prep P00 --names S03")
        if sel["S03_eligible"] and ent["S03"]["status"] == "pending":
            sel["S_star"] = "pending"
        else:
            sel["S_star"] = E.select({s: ent[s] for s in cx["S"] if s in ent}, cx["S"])
    # Stage 6 (fused inside the R14 top 10)
    ent["D01"] = E.entry("C00-U", "D01-R14-F")
    sel["D01_pass"] = "pending" if ent["D01"]["status"] == "pending" else ent["D01"]["pass"]
    F_star, S_star = sel["F_star"], sel["S_star"]
    if F_star not in (None, "pending"):
        ent["D02"] = E.entry("D01-R14-F", "D02-R14-F")
    if S_star not in (None, "pending"):
        ent["D03"] = E.entry("D01-R14-F", "D03-R14-F")
        if not E.has("D03-R14-F"):
            todo.append(f"supports --prep P00 --names {S_star}")
    d02 = ent.get("D02", {}).get("pass") if "D02" in ent else None
    d03 = ent.get("D03", {}).get("pass") if "D03" in ent else None
    pend = F_star == "pending" or S_star == "pending" or ent.get("D02", {}).get("status") == "pending" or ent.get("D03", {}).get("status") == "pending"
    sel["D04_eligible"] = "pending" if pend else bool(d02 and d03)
    if sel["D04_eligible"] is True:
        ent["D04"] = E.entry("D01-R14-F", "D04-R14-F")
    if sel["D01_pass"] == "pending" or pend or ent.get("D04", {}).get("status") == "pending":
        sel["D_star"] = "pending"
    elif not sel["D01_pass"]:
        sel["D_star"] = None
    else:
        cands = {"D01": ent["D01"]} | {k: ent[k] for k in ("D02", "D03", "D04") if k in ent}
        common = {k: E.entry("C00-U", f"{k}-R14-F") for k in cands}
        sel["D_star"] = E.select(cands, cx["D"], common)
    # Chain (protocol section 10)
    chain = {}
    P_star = sel["P_star"]
    blocked = any(sel[k] == "pending" for k in ("P_star", "F_star", "S_star", "D_star"))
    if not blocked:
        prep = P_star or "P00"
        last = "L04"
        chain["A01"] = {"compute": P_star is not None, "prep": prep, "spec": "S00", "kept": P_star is not None, "parent": "L04",
                        "reason": "P* entered (Stage 3)" if P_star else "no preprocessing entered"}
        if P_star:
            last = "A01"
        # A02
        if F_star is None:
            chain["A02"] = {"compute": False, "kept": False, "reason": "no foreground module entered (Stage 4)"}
        elif prep == "P00":
            chain["A02"] = {"compute": True, "prep": "P00", "spec": F_star, "kept": True, "parent": "L04", "reason": "F* entered (Stage 4)"}
            last = "A02"
        else:
            chain["A02"] = {"compute": True, "prep": prep, "spec": F_star, "parent": last}
            if E.has("A02"):
                e = E.entry(last, "A02")
                ent["A02"] = e
                chain["A02"].update(kept=e["pass"], reason="P* + F* entry rule vs A01")
                if e["pass"]:
                    last = "A02"
            else:
                chain["A02"]["kept"] = "pending"
                todo.append(f"match --prep {prep} --names {F_star}")
        a02_kept = chain["A02"].get("kept") is True
        # A03
        if chain["A02"].get("kept") == "pending":
            chain["A03"] = {"compute": False, "kept": "pending"}
        elif S_star is None:
            chain["A03"] = {"compute": False, "kept": False, "reason": "no correspondence module entered (Stage 5)"}
        else:
            if a02_kept:
                sch, bias = FSCHEME[F_star]
                spec = f"{sch}|{'bg' if bias else 'none'}|{CORR[S_star]}"
            else:
                spec = S_star
            chain["A03"] = {"compute": True, "prep": prep, "spec": spec, "parent": last}
            if prep == "P00" and spec == S_star and last == "L04":
                chain["A03"].update(kept=ent[S_star]["pass"], reason="S* entered (Stage 5)")
                last = "A03"
            elif E.has("A03"):
                e = E.entry(last, "A03")
                ent["A03"] = e
                chain["A03"].update(kept=e["pass"], reason="entry rule vs the chain parent")
                if e["pass"]:
                    last = "A03"
            else:
                chain["A03"]["kept"] = "pending"
                todo.append(f"match --prep {prep} --names {spec}")
        # A04
        D_star = sel["D_star"]
        if chain["A03"].get("kept") == "pending":
            chain["A04"] = {"compute": False, "kept": "pending"}
        elif D_star is None:
            chain["A04"] = {"compute": False, "kept": False, "reason": "CCLM did not enter (D01 vs L08-U failed)" if sel["D01_pass"] is False else "no CCLM arm entered"}
        else:
            sup_spec = S_star if D_star in ("D03", "D04") else "S00"
            scheme = FSCHEME[F_star][0] if D_star in ("D02", "D04") else "uniform"
            fparent = "C00-U" if last == "L04" else f"FUSE-{last}"
            chain["A04"] = {"compute": True, "prep": prep, "sup_spec": sup_spec, "scheme": scheme, "parent": fparent, "arm": D_star}
            if E.has("A04-R14-F", fparent):
                e = E.entry(fparent, "A04-R14-F")
                ent["A04"] = e
                chain["A04"].update(kept=e["pass"], reason="entry rule vs R14 + chain local")
            else:
                chain["A04"]["kept"] = "pending"
                if prep != "P00":
                    todo.append(f"supports --prep {prep} --names {sup_spec}")
        # A05
        if chain["A04"].get("kept") == "pending":
            chain["A05"] = {"compute": False}
        else:
            loc = "A04" if chain["A04"].get("kept") is True else last
            chain["A05"] = {"compute": True, "local": loc}
    sel["chain"] = chain
    sel["blocked_by_pending"] = blocked
    return sel, ent, todo


# ---------------------------------------------------------------------------------------------------- analyses
def contrast_scores(E: Ev, arm: str) -> np.ndarray | None:
    """S_contrast of an R14 CCLM arm as a [records, types] matrix (-inf outside the candidate head)."""
    dg = E.cclm.get(arm)
    if not dg:
        return None
    col = {t: j for j, t in enumerate(E.types)}
    M = np.full((len(E.ids), len(E.types)), -np.inf)
    for i, s in enumerate(E.ids):
        head = E.rk["L00"][s][:10]
        for t, v in zip(head, dg[s]["score"]):
            M[i, col[t]] = v
    return M


def pairwise_block(E: Ev, ref_name: str, ref_sc: np.ndarray, new_name: str, new_sc: np.ndarray, subset: list[str] | None = None) -> dict:
    pw = LE.pairwise(E.rk["L00"], {ref_name: ref_sc, new_name: new_sc}, E.types, E.ids, E.gtl, E.tax)
    keys = sorted(k for k in pw["win"][ref_name] if subset is None or k in set(subset))
    if not keys:
        return {"n": 0}
    a = [pw["win"][ref_name][s] for s in keys]
    b = [pw["win"][new_name][s] for s in keys]
    bs = paired_bootstrap(a, b, [E.dup[s] for s in keys], n_resamples=E.nres)
    return {"n": len(keys), "win_ref": round(float(np.mean(a)), 6), "win_new": round(float(np.mean(b)), 6), "diff": round(bs["diff"], 6),
            "ci_dup": [round(bs["ci_low"], 6), round(bs["ci_high"], 6)], "four_cell": LE.four_cell(pw["top1_ok"][ref_name], pw["top1_ok"][new_name])}


def transitions(E: Ev, gen: str, arm: str) -> dict:
    ev = E.tax["eval_type"]
    in10 = {s for s in E.ids if any(ev.get(t, t) == E.gtl[s]["type"] for t in E.rk[gen][s][:10])}
    t = LE.transitions(E.PS[gen], E.PS[arm], E.ids, E.unit, E.gt)
    t["conditional"] = LE.conditional_correction(E.PS[gen], E.PS[arm], E.ids, in10)
    net = E.type_net(gen, arm)
    posv = {k: v for k, v in net.items() if v > 0}
    tot = sum(posv.values())
    t["max_type_share"] = round(max(posv.values()) / tot, 6) if tot else None
    t["max_type"] = max(posv, key=lambda k: (posv[k], k)) if tot else None
    t["positive_types"] = len(posv)
    t["R@10_gen"], t["R@10_arm"] = E.SUM[gen]["R@10"], E.SUM[arm]["R@10"]
    if abs(t["R@10_gen"] - t["R@10_arm"]) > 1e-12 and not arm.startswith(("V0", "P0", "M0", "S0")):
        raise SystemExit(f"R@10 changed by {arm}: implementation error")
    return t


def view_analysis(E: Ev) -> dict:
    out = {}
    for tag, base in (("G", "L03"), ("U", "L04"), ("F", "L05")):
        top, side = E.PS[f"{base}@top"], E.PS[f"{base}@side"]
        o = {"four_cell": {"both_correct": 0, "top_only": 0, "side_only": 0, "both_wrong": 0}, "dual": {}}
        for s in E.ids:
            k = ("both_correct" if top[s]["correct"] and side[s]["correct"] else "top_only" if top[s]["correct"] else
                 "side_only" if side[s]["correct"] else "both_wrong")
            o["four_cell"][k] += 1
        for v in ("V00", "V01", "V02", "V03", "V04"):
            n = f"{v}-{tag}"
            if n not in E.PS:
                continue
            d = E.PS[n]
            o["dual"][v] = {"L2": E.SUM[n]["L2_acc"], "MRR": E.SUM[n]["MRR"], "F1": E.SUM[n]["L2_macro_f1"],
                            "both_single_wrong_dual_correct": sum(d[s]["correct"] and not top[s]["correct"] and not side[s]["correct"] for s in E.ids),
                            "dual_breaks_single_correct": sum(not d[s]["correct"] and (top[s]["correct"] or side[s]["correct"]) for s in E.ids),
                            "top_wrong_dual_correct": sum(d[s]["correct"] and not top[s]["correct"] for s in E.ids)}
        o["single"] = {"top": E.SUM[f"{base}@top"]["L2_acc"], "side": E.SUM[f"{base}@side"]["L2_acc"]}
        o["gt_rank"] = {v: {"median": float(np.median([E.PS[f"{base}@{v}"][s]["rank"] or 95 for s in E.ids])),
                            "top1": E.SUM[f"{base}@{v}"]["R@1"], "top5": E.SUM[f"{base}@{v}"]["R@5"], "top10": E.SUM[f"{base}@{v}"]["R@10"]}
                        for v in ("top", "side")}
        # sideView role where topCam is wrong and the V00 dual is right
        roles = Counter()
        sr_gt, sr_d = [], []
        for s in E.ids:
            if E.PS[f"V00-{tag}"][s]["correct"] and not top[s]["correct"]:
                gt_side = side[s]["rank"] or 95
                distract = top[s]["pred"]
                seq = U.as_eval_types(E.rk[f"{base}@side"][s], E.tax)
                d_side = seq.index(distract) + 1 if distract in seq else 95
                sr_gt.append(gt_side)
                sr_d.append(d_side)
                roles["positive_evidence" if gt_side == 1 else ("suppresses_distractor" if d_side > gt_side else "score_sum_only")] += 1
        o["side_role_when_top_wrong_dual_right"] = {**dict(roles), "side_rank_gt_median": float(np.median(sr_gt)) if sr_gt else None,
                                                    "side_rank_distractor_median": float(np.median(sr_d)) if sr_d else None, "n": len(sr_gt)}
        rd = E.rdiag.get(f"views_{tag}")
        if rd:
            col = {t: j for j, t in enumerate(E.types)}
            same_gt = [rd["best_ref_top"][i][col[E.gtl[s]["kb_type"]]] == rd["best_ref_side"][i][col[E.gtl[s]["kb_type"]]] for i, s in enumerate(E.ids)]
            o["label_free"] = {"var_top_median": float(np.median(rd["var_top"])), "var_side_median": float(np.median(rd["var_side"])),
                               "spearman_median": float(np.median(rd["spearman"])), "same_ref_dual_top1": float(np.mean(rd["same_ref_top1"])),
                               "same_product_dual_top1": float(np.mean(rd["same_product_top1"])), "same_vendor_dual_top1": float(np.mean(rd["same_vendor_top1"])),
                               "refs_per_type_vs_top_score": rd["refs_per_type_vs_mean_top_score_spearman"],
                               "refs_per_type_vs_side_score": rd["refs_per_type_vs_mean_side_score_spearman"]}
            o["same_ref_gt_type"] = float(np.mean(same_gt))
        out[tag] = o
    return out


def ref_forms(E: Ev, methods: list[str]) -> dict:
    reps = read_jsonl(resolve_path("knowledge/fineg_kb_v1/representatives.jsonl"))
    forms = defaultdict(set)
    for r in reps:
        forms[r["type_id"]].add(r.get("modality"))
    both = [s for s in E.ids if {"photo", "illustration"} <= forms.get(E.gtl[s]["kb_type"], set())]
    out = {"n": len(both)}
    for m in methods:
        if not E.has(f"{m}#photo_m"):
            continue
        row = {}
        for tag in ("photo", "illus", "photo_m", "illus_m"):
            ps = EV.per_sample(E.rk[f"{m}#{tag}"], both, E.gtl, E.tax)
            row[tag] = round(float(np.mean([ps[s]["correct"] for s in both])), 6)
            row[f"MRR_{tag}"] = round(float(np.mean([ps[s]["rr"] for s in both])), 6)
        m_all = m if m != "CHAIN" else next((st for st in ("A03", "A02", "A01") if E.has(st) and E.chain_kept(st)), "L04")
        row["all"] = round(float(np.mean([E.PS[m_all][s]["correct"] for s in both])), 6)
        row["all_from"] = m_all
        pm = EV.per_sample(E.rk[f"{m}#photo_m"], both, E.gtl, E.tax)
        im = EV.per_sample(E.rk[f"{m}#illus_m"], both, E.gtl, E.tax)
        bs = paired_bootstrap([im[s]["correct"] for s in both], [pm[s]["correct"] for s in both], [E.dup[s] for s in both], n_resamples=E.nres)
        row["gap_matched_photo_minus_illus"] = round(bs["diff"], 6)
        row["gap_matched_ci_dup"] = [round(bs["ci_low"], 6), round(bs["ci_high"], 6)]
        out[m] = row
    return out


def hub(E: Ev, name: str) -> dict:
    return DG.hubness(E.rk[name], E.ids)


def subset_ids(E: Ev) -> dict:
    kbfam = {t["type_id"]: t["kb_family"] for t in E.tax["types"]}
    hemo = [s for s in E.ids if kbfam.get(E.gtl[s]["kb_type"]) == "hemostatic_forceps"]
    nh = [s for s in E.ids if E.gtl[s]["kb_type"] in NH_TISSUE]
    ev = E.tax["eval_type"]
    in10 = [s for s in E.ids if any(ev.get(t, t) == E.gtl[s]["type"] for t in E.rk["L00"][s][:10])]
    caki = []
    p = E.p10 / "inputs" / "caki_stable_but_wrong.json"
    if p.exists():
        caki = [s for s in E.ids if s in set(read_json(p)["sample_ids"])]
    return {"all": E.ids, "unique_pairs": E.reps, "R14_wrong": [s for s in E.ids if not E.PS["L00"][s]["correct"]], "GT_in_R14_top10": in10,
            "hemostatic_forceps_kb_family": hemo, "needle_holder_tissue_group": nh, "CAKI_stable_but_wrong": caki}


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--n-resamples", type=int, default=None)
    ap.add_argument("--no-reports", action="store_true")
    a = ap.parse_args()
    E = Ev(a)
    R = {"created_at": utc_now(), "n": len(E.ids), "unique_pairs": len(E.reps), "n_resamples": E.nres, "summaries": E.SUM}

    # ---------------- Stage 0 metric reproduction
    e10 = read_json(E.p10.resolve().parents[1] / "reports" / "phase10a_eval.json")
    rep = {}
    for n10, n in (("L00", "L00"), ("L01", "L01"), ("L02", "L02"), ("L03", "L03"), ("L04", "L04"), ("L05", "L05"), ("L08-U", "C00-U"), ("L08-F", "C00-F"),
                   ("RR-R14-L04", "RR-R14-L04"), ("RR-R14-L05", "RR-R14-L05")):
        a10, b = e10["summaries"][n10], E.SUM[n]
        rep[n10] = {"phase10a": {k: a10[k] for k in ("L2_acc", "L2_macro_f1", "MRR")}, "now": {k: b[k] for k in ("L2_acc", "L2_macro_f1", "MRR")},
                    "equal": all(abs(a10[k] - b[k]) < 1e-9 for k in ("L2_acc", "L2_macro_f1", "MRR", "R@10", "L1_acc", "unique_pair_L2_acc"))}
    R["stage0_metric_reproduction"] = rep
    if not all(v["equal"] for v in rep.values()):
        raise SystemExit(f"Phase 10A metrics are not reproduced: {[k for k, v in rep.items() if not v['equal']]}")

    # ---------------- selection
    sel, ent, todo = advance_selection(E)
    write_json(E.d / "selection.json", sel)
    R["selection"], R["entries"], R["todo"] = sel, ent, todo

    # ---------------- primary comparisons
    prim = {}
    for h, (r, n) in PRIMARY.items():
        if E.has(r, n):
            prim[h] = {"ref": r, "new": n, **E.cmp(r, n)}
    if len(prim) == len(PRIMARY):
        hp = U.holm({h: (v["p_mcnemar"] if v.get("p_mcnemar") is not None else 1.0) for h, v in prim.items()})
    else:
        hp = {h: None for h in prim}
    for h, c in prim.items():
        c["holm_p"] = hp.get(h)
        c["level"] = LE.evidence(c, hp.get(h), primary=True) if hp.get(h) is not None else "PENDING_HOLM"
        c["verdict"] = LE.decide(c["level"], c["dF1"], c["dMRR"], c["dL2"]) if hp.get(h) is not None else "PENDING"
    R["primary"] = prim
    R["holm_complete"] = len(prim) == len(PRIMARY)

    # ---------------- secondary comparisons
    sec_pairs = []
    for cid, gen in GEN_OF.items():
        for t in ("U", "F"):
            sec_pairs.append((gen, f"{cid}-{t}"))
    sec_pairs += [("L00", "C05"), ("C05", "C00-U"), ("C07", "C06-U"), ("C07", "C06-F"), ("C00-U", "C06-U"), ("C00-F", "C06-F"), ("L00", "C07"),
                  ("L00", "C06-U"), ("L00", "C06-F")]
    for tag, base in (("G", "L03"), ("U", "L04"), ("F", "L05")):
        for v in ("V01", "V02", "V03", "V04"):
            sec_pairs.append((f"V00-{tag}", f"{v}-{tag}"))
    for p in ("P01", "P02", "P03"):
        sec_pairs += [("L03", f"{p}-G"), ("L04", f"{p}-U"), (f"{p}-G", f"{p}-U")]
    sec_pairs += [("P02-U", "P03-U"), ("P02-G", "P03-G"), ("L03", "L04")]
    for m in ("M02", "M03", "M04"):
        sec_pairs += [("L04", m), ("L05", m)]
    sec_pairs += [("L04", "S03"), ("S01", "S03"), ("S02", "S03")]
    for gk, gen in GK.items():
        for d in ("D00", "D01", "D02", "D03", "D04"):
            sec_pairs += [(gen, f"{d}-{gk}-F"), (gen, f"{d}-{gk}-L")]
    sec_pairs += [("RR-R14-L04", "D00-R14-L"), ("D00-R14-L", "D01-R14-L"), ("D00-R14-F", "D01-R14-F"), ("C00-U", "D01-R14-F"), ("C00-U", "D00-R14-F"),
                  ("D01-R14-F", "D01s-R14-F"), ("D01-R14-L", "D01s-R14-L"), ("D01-R14-F", "D02-R14-F"), ("D01-R14-F", "D03-R14-F"), ("D01-R14-F", "D04-R14-F"),
                  ("L01", "D01-FT02-F"), ("L02", "D01-FA07-F"), ("C01-U", "D01-FT02-F"), ("C02-U", "D01-FA07-F")]
    for step in ("A01", "A02", "A03"):
        st = sel.get("chain", {}).get(step, {})
        if st.get("parent"):
            sec_pairs.append((st["parent"], step))
    if sel.get("chain", {}).get("A04", {}).get("parent"):
        sec_pairs.append((sel["chain"]["A04"]["parent"], "A04-R14-F"))
    sec_pairs += [("L00", "A05"), ("C00-U", "A05"), ("L02", "A05-FA07"), ("L01", "A05-FT02"), ("C02-F", "A05-FA07")]
    sec = {}
    for r, n in sec_pairs:
        if E.has(r, n) and r != n:
            c = E.cmp(r, n)
            c["level"] = LE.evidence(c, None, primary=False)
            c["verdict"] = LE.decide(c["level"], c["dF1"], c["dMRR"], c["dL2"])
            sec[f"{n}-vs-{r}"] = c
    R["secondary"] = sec

    # ---------------- transitions vs generator (fusion / reranking arms)
    tr = {}
    for cid, gen in GEN_OF.items():
        for t in ("U", "F"):
            if E.has(f"{cid}-{t}"):
                tr[f"{cid}-{t}"] = transitions(E, gen, f"{cid}-{t}")
    for n in ("C05", "C06-U", "C06-F", "C07", "RR-R14-L04", "RR-R14-L05"):
        if E.has(n):
            tr[n] = transitions(E, "L00", n)
    for gk, gen in GK.items():
        for d in ("D00", "D01", "D01s", "D02", "D03", "D04", "A04"):
            for t in ("L", "F"):
                n = f"{d}-{gk}-{t}"
                if E.has(n):
                    tr[n] = transitions(E, gen, n)
    for n, gen in (("A05", "L00"), ("A05-FT02", "L01"), ("A05-FA07", "L02")):
        if E.has(n):
            tr[n] = transitions(E, gen, n)
    for tag in ("G", "U", "F"):
        for v in ("V00", "V01", "V02", "V03", "V04"):
            for pre in ("RR-R14", "RRF-R14"):
                n = f"{pre}-{v}-{tag}"
                if E.has(n):
                    tr[n] = transitions(E, "L00", n)
    R["transitions"] = tr

    # ---------------- pairwise discrimination inside the R14 top 10
    pw = {}
    sc = lambda n: E.TS.get(f"{n}__dual")  # noqa: E731
    for ref, new in (("L03", "L04"), ("L03", "L05"), ("L04", "M02"), ("L04", "M03"), ("L04", "M04"), ("L05", "M03"), ("L04", "S01"), ("L04", "S02"),
                     ("L04", "S03"), ("L03", "P01-U"), ("L04", "P01-U"), ("L04", "P02-U"), ("L04", "P03-U"), ("L03", "A03"), ("L04", "A03"), ("L04", "A02"),
                     ("L04", "A01")):
        if sc(ref) is not None and sc(new) is not None:
            pw[f"{new}-vs-{ref}"] = pairwise_block(E, ref, sc(ref), new, sc(new))
    for d in ("D00", "D01", "D01s", "D02", "D03", "D04", "A04"):
        M = contrast_scores(E, f"{d}-R14")
        if M is not None:
            pw[f"{d}-vs-L04"] = pairwise_block(E, "L04", sc("L04"), d, M)
            pw[f"{d}-vs-L03"] = pairwise_block(E, "L03", sc("L03"), d, M)
    sub = subset_ids(E)
    for k in ("hemostatic_forceps_kb_family", "needle_holder_tissue_group", "R14_wrong"):
        for ref, new in (("L03", "L05"), ("L03", "L04"), ("L04", "S01"), ("L04", "S02"), ("L04", "S03"), ("L04", "M03"), ("L04", "A01"), ("L04", "A02"),
                         ("L04", "A03"), ("L03", "A01"), ("L04", "P02-U")):
            if sc(ref) is not None and sc(new) is not None:
                pw[f"{new}-vs-{ref}@{k}"] = pairwise_block(E, ref, sc(ref), new, sc(new), sub[k])
        for d in ("D01", "D02", "D03", "D04", "A04"):
            M = contrast_scores(E, f"{d}-R14")
            if M is not None:
                pw[f"{d}-vs-L04@{k}"] = pairwise_block(E, "L04", sc("L04"), d, M, sub[k])
    R["pairwise"] = pw

    # ---------------- hubness
    hb = {n: hub(E, n) for n in ("L03", "L04", "L05", "M02", "M03", "M04", "S01", "S02", "S03", "P01-U", "P02-U", "P03-U", "A01", "A02", "A03",
                                 "RR-R14-L04", "D00-R14-L", "D01-R14-L", "D02-R14-L", "D03-R14-L", "D04-R14-L", "A04-R14-L", "L00", "C00-U", "C00-F", "A05")
          if E.has(n)}
    R["hubness"] = hb
    R["engine_diag"] = engine_diag(E)

    # ---------------- views, subsets, families, reference forms
    R["views"] = view_analysis(E) if E.has("V00-G", "L03@top") else {}
    views_tbl = {}
    for n in ("L03", "L04", "L05", "P01-G", "P01-U", "P02-G", "P02-U", "P03-G", "P03-U", "M02", "M03", "M04", "S01", "S02", "S03", "A01", "A02", "A03"):
        if E.has(n, f"{n}@top", f"{n}@side"):
            views_tbl[n] = {"top": E.SUM[f"{n}@top"]["L2_acc"], "side": E.SUM[f"{n}@side"]["L2_acc"], "dual": E.SUM[n]["L2_acc"],
                            "top_MRR": E.SUM[f"{n}@top"]["MRR"], "dual_MRR": E.SUM[n]["MRR"]}
    R["views_table"] = views_tbl
    sub_methods = [m for m in ("L00", "L01", "L02", "L03", "L04", "L05", "C00-U", "C00-F", "C02-F", "S01", "S02", "M03", "D01-R14-F", "A03", "A05") if E.has(m)]
    R["subsets"] = {k: {"n": len(v), **{m: (round(float(np.mean([E.PS[m][s]["correct"] for s in v])), 6) if v else None) for m in sub_methods}}
                    for k, v in sub.items()}
    for k, v in sub.items():
        if E.has("A05") and v:
            R["subsets"][k]["A05_vs_R14_net"] = sum(int(E.PS["A05"][s]["correct"]) - int(E.PS["L00"][s]["correct"]) for s in v)
            R["subsets"][k]["A05_vs_L08F_net"] = sum(int(E.PS["A05"][s]["correct"]) - int(E.PS["C00-F"][s]["correct"]) for s in v)
    nh_types = {}
    for t in NH_TISSUE:
        ids_t = [s for s in E.ids if E.gtl[s]["kb_type"] == t]
        if ids_t:
            nh_types[t] = {"n": len(ids_t), **{m: sum(E.PS[m][s]["correct"] for s in ids_t) for m in sub_methods}}
    R["nh_tissue_types"] = nh_types
    p10c = e10["comparisons"]["primary"]["L08-F-vs-L00"]
    R["phase10a_l08f_cases"] = {"corrected_ids_n": len(p10c["gained_ids"]), "corrupted_ids_n": len(p10c["lost_ids"])}
    if E.has("A05"):
        R["phase10a_l08f_cases"]["A05_keeps_corrected"] = sum(E.PS["A05"][s]["correct"] for s in p10c["gained_ids"])
        R["phase10a_l08f_cases"]["A05_recovers_corrupted"] = sum(E.PS["A05"][s]["correct"] for s in p10c["lost_ids"])
        net = E.type_net("C00-F", "A05")
        R["phase10a_l08f_cases"]["A05_vs_L08F_type_net"] = {k: v for k, v in net.items() if v}
        netr = E.type_net("L00", "A05")
        R["phase10a_l08f_cases"]["A05_vs_R14_type_net"] = {k: v for k, v in netr.items() if v}
        netl = E.type_net("L00", "C00-F")
        R["phase10a_l08f_cases"]["L08F_vs_R14_type_net"] = {k: v for k, v in netl.items() if v}
    fam = defaultdict(list)
    for s in E.ids:
        fam[E.gtl[s]["L1"]].append(s)
    R["families"] = {f: {"n": len(v), **{m: round(float(np.mean([E.PS[m][s]["correct"] for s in v])), 4) for m in sub_methods}}
                     for f, v in sorted(fam.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    R["reference_forms"] = ref_forms(E, ["L03", "L04", "L05", "CHAIN"])
    R["engine_diff_S00"] = E.rdiag.get("engine_S00_max_abs_diff")
    R["engine_diff_M01"] = E.rdiag.get("engine_M01_max_abs_diff")
    tj = E.d / "audit" / "tests.json"
    R["tests"] = read_json(tj) if tj.exists() else {}
    R["preprocessing_stats"] = prep_stats(E)
    R["foreground_quality"] = fg_quality(E)
    R["efficiency"] = efficiency(E)

    # ---------------- gates and decision
    R["gates"], R["decision"] = gates(E, R, sel, ent) if sel.get("chain", {}).get("A05", {}).get("compute") and E.has("A05") else ({}, {"final": "PENDING"})
    R["rq"] = rq_verdicts(E, R, sel) if R["holm_complete"] else {}
    keep = ("L00", "L01", "L02", "L03", "L04", "L05", "C00-U", "C00-F", "C02-F", "C05", "P01-U", "M03", "S01", "S02", "D01-R14-L", "D01-R14-F", "A03", "A05")
    R["per_sample"] = {n: {s: {"pred": E.PS[n][s]["pred"], "rank": E.PS[n][s]["rank"]} for s in E.ids} for n in keep if E.has(n)}
    R["case_labels"] = {s: {"gt_type": E.gtl[s]["type"], "gt_L1": E.gtl[s]["L1"]} for s in E.ids}      # local file only
    R["eval_type_of"] = E.tax["eval_type"]
    R["subset_ids"] = {k: v for k, v in sub.items() if k != "all"}
    out_local = resolve_path("reports")
    out_local.mkdir(exist_ok=True)
    write_json(out_local / "phase10aplus_eval.json", R)
    with open(E.d / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        ms = list(R["per_sample"])
        w.writerow(["sample_id", "gt_eval_type", "gt_L1", *[f"{m}_{k}" for m in ms for k in ("top1", "gt_rank")]])
        for s in E.ids:
            w.writerow([s, E.gtl[s]["type"], E.gtl[s]["L1"], *[x for m in ms for x in (E.PS[m][s]["pred"], E.PS[m][s]["rank"])]])
    if not a.no_reports and R["decision"].get("final") not in (None, "PENDING"):
        import phase10aplus_reports as REP
        REP.write_all(R, E, ROOT_REPORTS)
    print("selection:", {k: v for k, v in sel.items() if k != "chain"})
    print("chain:", {k: (v.get("kept"), v.get("reason", "")) for k, v in sel.get("chain", {}).items()})
    print("todo:", todo or "-", "| decision:", R["decision"].get("final"))
    return 0


def engine_diag(E: Ev) -> dict:
    """Mutual coverage, geometry activity, cross-region and NN-distinct shares (label-free) for record-relevant pairs."""
    out = {}
    d = E.d / "prep_P00"
    for n, keys in (("S00", ["nn_distinct_share"]), ("S01", ["coverage", "mutual_count", "mutual_only_mean"]),
                    ("S02", ["direction", "cross_region_plain", "cross_region_geo"]), ("S03", ["direction", "coverage"])):
        f = d / f"match_{n}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        o = {}
        for k in keys:
            if k not in z.files:
                continue
            x = z[k]
            fin = x[np.isfinite(x)]
            if k == "direction":
                o["geometry_active_share_topcam_pairs"] = round(float((fin >= 0).mean()), 6) if fin.size else None
                o["reverse_share_of_active"] = round(float((fin == 1).sum() / max((fin >= 0).sum(), 1)), 6)
            else:
                o[f"{k}_median"] = round(float(np.median(fin)), 6) if fin.size else None
                o[f"{k}_p10"] = round(float(np.percentile(fin, 10)), 6) if fin.size else None
        out[n] = o
    return out


def prep_stats(E: Ev) -> dict:
    out = {}
    for p in ("P00", "P01", "P02", "P03"):
        f = E.d / f"prep_{p}" / "info.json"
        if not f.exists():
            continue
        info = read_json(f)
        o = {}
        for side, rows in (("query_topCam", [q for q in info["queries"] if q["view"] == "topCam"]),
                           ("query_sideView", [q for q in info["queries"] if q["view"] == "sideView"]), ("reference", info["references"])):
            ad = np.array([r["plan"]["aspect_distortion"] for r in rows])
            o[side] = {"images": len(rows), "aspect_distortion_median": round(float(np.median(ad)), 4), "aspect_distortion_p90": round(float(np.percentile(ad, 90)), 4),
                       "share_distortion_gt_2": round(float((ad > 2).mean()), 4),
                       "fg_share_input_median": round(float(np.median([r["mask_pixel_share_input"] for r in rows])), 4),
                       "fg_share_source_median": round(float(np.median([r["mask_pixel_share_source"] for r in rows])), 4),
                       "valid_patches_median": float(np.median([r["valid_patches"] for r in rows])),
                       "padding_patches_median": float(np.median([r["padding_patches"] for r in rows])),
                       "crop_fallback_rate": round(float(np.mean([r["plan"]["crop_status"].startswith("fallback") for r in rows])), 4) if p in ("P02", "P03") else None,
                       "fg_unreliable_rate": round(float(np.mean([r["fg_reason"] != "ok" for r in rows])), 4),
                       "axis_reliable_rate": round(float(np.mean([r["axis"]["reliable"] for r in rows])), 4)}
        out[p] = o
        m = read_json(E.d / f"prep_{p}" / "manifest.json")
        out[p]["timing"] = m["timing"]
        out[p]["token_cache_GiB"] = m["token_cache_GiB"]
    return out


def fg_quality(E: Ev) -> dict:
    f = E.d / "prep_P00" / "info.json"
    if not f.exists():
        return {}
    info = read_json(f)
    z = np.load(E.d / "prep_P00" / "info.npz")
    out = {}
    for side, rows, pre in (("query_topCam", [i for i, q in enumerate(info["queries"]) if q["view"] == "topCam"], "q"),
                            ("query_sideView", [i for i, q in enumerate(info["queries"]) if q["view"] == "sideView"], "q"),
                            ("reference", list(range(len(info["references"]))), "r")):
        meta = [info["queries"][i] if pre == "q" else info["references"][i] for i in rows]
        f_ = z[f"{pre}_f"][rows]
        out[side] = {"images": len(rows), "fg_pixel_share_median": round(float(np.median([m["mask_pixel_share_source"] for m in meta])), 4),
                     "fg_patch_share_median": round(float(np.median((f_ >= 0.25).mean(1))), 4),
                     "kept_hard_median": float(np.median([m["kept_hard"] for m in meta])),
                     "effective_weight_median": round(float(np.median([m["effective_weight"] for m in meta])), 2),
                     "effective_weight_share_median": round(float(np.median(z[f"{pre}_w_soft"][rows].sum(1) / 576)), 4),
                     "components_median": float(np.median([m["components"] for m in meta])),
                     "axis_extent_over_diag_median": round(float(np.median([m["axis_extent_over_diag"] or 0 for m in meta])), 4),
                     "very_few_patches_le5": int(sum(m["kept_hard"] <= 5 for m in meta)),
                     "unreliable": dict(Counter(m["fg_reason"] for m in meta if m["fg_reason"] != "ok")),
                     "axis": dict(Counter(m["axis"]["reason"] for m in meta))}
    return out


def efficiency(E: Ev) -> dict:
    out = {}
    if (E.d / "timing.json").exists():
        out["timing"] = read_json(E.d / "timing.json")
    for p in ("P00", "P01", "P02", "P03"):
        d = E.d / f"prep_{p}"
        if (d / "match_manifest.json").exists():
            out[f"match_{p}"] = read_json(d / "match_manifest.json")["runs"]
        if (d / "supports_manifest.json").exists():
            out[f"supports_{p}"] = read_json(d / "supports_manifest.json")["runs"]
        if (d / "manifest.json").exists():
            m = read_json(d / "manifest.json")
            out[f"prepare_{p}"] = {k: m.get(k) for k in ("timing", "memory", "token_cache_GiB")}
        if d.exists():
            out[f"disk_{p}_GiB"] = round(sum(f.stat().st_size for f in d.glob("*") if f.is_file()) / (1 << 30), 3)
    return out


def gates(E: Ev, R: dict, sel: dict, ent: dict) -> tuple[dict, dict]:
    g = E.cfg["gates"]
    S = E.SUM
    chain = sel["chain"]
    G = {}
    # Gate A
    rep_mods = []
    if sel["P_star"]:
        rep_mods.append((f"{sel['P_star']}-U", "L04"))
    if sel["F_star"]:
        rep_mods.append((sel["F_star"], "L04"))
    a = []
    for m, parent in rep_mods:
        top_ok = S[f"{m}@top"]["L2_acc"] >= S[f"{parent}@top"]["L2_acc"] - g["topcam_tolerance"]
        a.append({"module": m, "A1_entered": True, "A2_topcam_ok": top_ok, "topcam": S[f"{m}@top"]["L2_acc"], "parent_topcam": S[f"{parent}@top"]["L2_acc"]})
    G["A"] = {"pass": any(x["A2_topcam_ok"] for x in a), "modules": a,
              "local_minus_global": {p: round(S[f"{p}-U"]["L2_acc"] - S[f"{p}-G"]["L2_acc"], 6) for p in ("P01", "P02", "P03") if E.has(f"{p}-U", f"{p}-G")}
              | {"P00": round(S["L04"]["L2_acc"] - S["L03"]["L2_acc"], 6)}}
    # Gate B
    b = []
    hem = "hemostatic_forceps_kb_family"
    for arm, kind in (("S01", "S"), ("S02", "S"), ("S03", "S"), ("D01", "D"), ("D02", "D"), ("D03", "D"), ("D04", "D")):
        pk = f"{arm}-vs-L04"
        if pk not in R["pairwise"]:
            continue
        p = R["pairwise"][pk]
        ph = R["pairwise"].get(f"{pk}@{hem}", {})
        if kind == "S":
            ref_h, new_h, refn, newn = R["hubness"]["L04"], R["hubness"].get(arm), "L04", arm
            neutral_ok, neutral = True, None
        else:
            ref_h, new_h, refn, newn = R["hubness"]["RR-R14-L04"], R["hubness"].get(f"{arm}-R14-L"), "RR-R14-L04", f"{arm}-R14-L"
            dg = E.cclm.get(f"{arm}-R14", {})
            neutral = float(np.mean([dg[s]["neutral_share"] for s in E.ids])) if dg else None
            neutral_ok = neutral is not None and neutral <= g["b4_max_neutral_share"]
        net = E.type_net(refn, newn)
        x = {"arm": arm, "B1_pairwise": p["diff"] > 0 and p["ci_dup"][0] > 0, "pairwise_diff": p["diff"], "pairwise_ci": p["ci_dup"],
             "B2_hubness": new_h is not None and new_h["max_share"] <= ref_h["max_share"], "max_share": new_h["max_share"] if new_h else None,
             "ref_max_share": ref_h["max_share"], "B3_hemostatic": bool(ph) and ph["win_new"] >= ph["win_ref"],
             "hemostatic": [ph.get("win_ref"), ph.get("win_new")], "B4_neutral": neutral_ok, "neutral_share": neutral,
             "B5_types": sum(v > 0 for v in net.values()) >= 2, "positive_types": sum(v > 0 for v in net.values())}
        x["pass"] = all(x[k] for k in ("B1_pairwise", "B2_hubness", "B3_hemostatic", "B4_neutral", "B5_types"))
        b.append(x)
    G["B"] = {"pass": any(x["pass"] for x in b), "arms": b}
    # Gate C
    t = R["transitions"]["A05"]
    c = E.cmp("C00-F", "A05")
    stage1 = {n: S[n]["L2_acc"] for n in ("C00-U", "C00-F", "C01-U", "C01-F", "C02-U", "C02-F", "C03-U", "C03-F", "C04-U", "C04-F", "C05", "C06-U", "C06-F", "C07")}
    best1 = max(stage1, key=stage1.get)
    tm = R["efficiency"].get("timing", {})
    full_s = max([v for k, v in tm.items() if k.startswith("full_94_") and isinstance(v, float)] or [None]) if tm else None
    top_s = max([v for k, v in tm.items() if k.startswith("top10_") and isinstance(v, float)] or [None]) if tm else None
    loc = chain["A05"]["local"]
    chain_local = next((s for s in ("A03", "A02", "A01") if chain.get(s, {}).get("kept") is True), "L04")
    cc = {"C1_gain": S["A05"]["L2_acc"] - S["C00-F"]["L2_acc"] >= g["c1_min_gain"] - 1e-12,
          "C2_beats_stage1": S["A05"]["L2_acc"] > stage1[best1],
          "C3_unique_net_vs_L08F": (c.get("unique_gained") or 0) - (c.get("unique_lost") or 0) > 0,
          "C4_f1_mrr": c["dF1"] >= -0.01 and c["dMRR"] >= -0.01,
          "C5_ratio": t["corrected"] >= g["c5_ratio"] * t["corrupted"],
          "C6_corruption": (t["corruption_rate"] or 0) <= g["c6_max_corruption"],
          "C7_type_share": t["max_type_share"] is not None and t["max_type_share"] <= g["c7_max_type_share"],
          "C8_topcam": S[f"{chain_local}@top"]["L2_acc"] >= S["L04@top"]["L2_acc"] - g["topcam_tolerance"],
          "C9_cost": full_s is not None and top_s is not None and full_s <= g["c9_full_vocab_s_per_record"] and top_s <= g["c9_top10_s_per_record"]}
    G["C"] = {"pass": all(cc.values()), **cc, "values": {"A05_L2": S["A05"]["L2_acc"], "L08F_L2": S["C00-F"]["L2_acc"], "best_stage1": [best1, stage1[best1]],
                                                          "unique_net_vs_L08F": (c.get("unique_gained") or 0) - (c.get("unique_lost") or 0), "dF1": c["dF1"],
                                                          "dMRR": c["dMRR"], "corrected": t["corrected"], "corrupted": t["corrupted"],
                                                          "corruption_rate": t["corruption_rate"], "max_type": t["max_type"], "max_type_share": t["max_type_share"],
                                                          "chain_local": chain_local, "chain_local_topcam": S[f"{chain_local}@top"]["L2_acc"],
                                                          "L04_topcam": S["L04@top"]["L2_acc"], "full_vocab_s": full_s, "top10_s": top_s}}
    if G["C"]["pass"]:
        final = "GO"
    elif G["A"]["pass"] or G["B"]["pass"] or (S["A05"]["L2_acc"] > S["C00-F"]["L2_acc"] and all(cc[k] for k in ("C3_unique_net_vs_L08F", "C4_f1_mrr", "C5_ratio",
                                                                                                                   "C6_corruption", "C7_type_share"))):
        final = "CONDITIONAL GO"
    else:
        final = "NO-GO"
    simple = chain["A04"].get("kept") is not True
    return G, {"final": final, "A05_local": loc, "gain_from_simple_modules_only": simple}


def rq_verdicts(E: Ev, R: dict, sel: dict) -> dict:
    P, S = R["primary"], R["secondary"]

    def v(c):
        return LE.decide(c["level"], c["dF1"], c["dMRR"], c["dL2"]) if c else "NOT_EVALUATED"

    def s(k):
        return S.get(k)

    rq = {"RQ1": {"verdict": P["H1"]["verdict"], "basis": "H1 C02-F vs F-A07",
                  "also": {k: v(s(k)) for k in ("C01-U-vs-L01", "C01-F-vs-L01", "C02-U-vs-L02", "C03-U-vs-R13", "C03-F-vs-R13", "C04-U-vs-K00", "C04-F-vs-K00") if s(k)}},
          "RQ3": {"verdict": P["H3"]["verdict"], "basis": "H3 P01-U vs L04", "also": {k: v(s(k)) for k in ("P03-U-vs-P02-U", "P01-G-vs-L03", "P02-U-vs-L04", "P03-U-vs-L04") if s(k)}},
          "RQ4": {"verdict": P["H4"]["verdict"], "basis": "H4 M03 vs M01 (L05)", "also": {k: v(s(k)) for k in ("M03-vs-L04", "M02-vs-L04", "M04-vs-L04") if s(k)}},
          "RQ5": {"verdict": P["H5"]["verdict"], "basis": "H5 S01 vs S00 (L04) + hubness"},
          "RQ6": {"verdict": P["H6"]["verdict"], "basis": "H6 S02 vs S00 (L04) + pairwise / cross-region"},
          "RQ7": {"verdict": P["H7"]["verdict"], "basis": "H7 D01 local-only vs RR-R14-L04",
                  "also": {k: v(s(k)) for k in ("D01-R14-L-vs-D00-R14-L", "D01-R14-F-vs-C00-U") if s(k)}}}
    return rq


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
