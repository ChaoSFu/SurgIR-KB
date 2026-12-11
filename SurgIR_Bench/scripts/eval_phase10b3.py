#!/usr/bin/env python3
"""Phase 10B.3 evaluation side (the only Phase 10B.3 code that reads GT; docs/phase10b3_protocol.md). dev_v2 TopCam-only.
Reads the frozen inference outputs (SHA256-checked) and only then the dev GT.

  python scripts/eval_phase10b3.py stage0    # baseline L2 reproduction and historical pairwise values (10B.2 definition)
  python scripts/eval_phase10b3.py full      # coverage, pairwise mechanism tables, primary comparisons (Holm), gates, decision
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
from surgir_bench.kdver import matching as M  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

CONFIG = "configs/phase10b3.yaml"
METHODS = ("M00", "M01", "M02", "M03", "M04", "M05", "M06")
HIST = ("F-T02 rank", "R03 Global", "R03 Local", "H01 Local")


class Ev:
    def __init__(self, a):
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.nres = a.n_resamples or int(self.cfg["evaluation"]["n_resamples"])
        self.seed = int(self.cfg["evaluation"]["seed"])
        self.out = resolve_path(self.cfg["out_dir"])
        self.p10b2 = resolve_path(self.cfg["phase10b2_dir"])
        bench = resolve_path(a.benchmark_root)
        sl = resolve_path(self.cfg["sample_list"])
        self.ids, _ = IN.dev_ids(sl)
        # frozen rankings (10B.2 baselines), checked before any GT is read
        man = read_json(self.p10b2 / "baselines" / "rank_manifest.json")
        self.rk = {}
        for n, pre in self.cfg["expected"]["frozen_rankings_sha256_prefix"].items():
            f = self.p10b2 / "baselines" / "rankings" / f"{n}.jsonl"
            if not sha256_file(f).startswith(pre) or man["rankings"][n] != sha256_file(f):
                raise SystemExit(f"frozen ranking {n} changed")
            self.rk[n] = {r["sample_id"]: r["ranking"] for r in read_jsonl(f)}
        z = np.load(self.p10b2 / "ranking" / "type_scores.npz")
        self.types = z["types"].tolist()
        self.hist_scores = {"R03 Global": z["G-H00"], "R03 Local": z["L-H00"], "H01 Local": z["L-H01"]}
        self.rid = {s: i for i, s in enumerate(z["ids"].tolist())}
        qidx = IN.query_index(bench / "questions.jsonl", self.ids)
        top = qidx["top_rows"]
        self.image_of = {s: top[i] for i, s in enumerate(self.ids)}
        # GT (dev-only file, manifest-checked)
        gman = read_json(bench / "dev_v2_ground_truth.manifest.json")
        p = bench / "dev_v2_ground_truth.jsonl"
        if sha256_file(p) != gman["sha256"] or gman["sample_list_sha256"] != sha256_file(sl):
            raise SystemExit("dev GT does not match its manifest")
        self.gt = {r["sample_id"]: r for r in read_jsonl(p)}
        self.tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
        self.ev = self.tax["eval_type"]
        self.gtl = {s: U.gt_labels(self.gt[s], self.tax) for s in self.ids}
        self.fam = lambda t: self.tax["type_l1"].get(self.ev.get(t, t))  # noqa: E731
        self.PS = {n: EV.per_sample(self.rk[n], self.ids, self.gtl, self.tax) for n in self.rk}
        self.SUM = {n: EV.summarize(self.PS[n], self.ids, self.gtl, self.gt, bp1tax.unit_of) for n in self.rk}
        first = {}
        for s in self.ids:
            first.setdefault(self.image_of[s], s)
        self.unique_ids = list(first.values())


# ---------------------------------------------------------------------------------------------------- stage 0
def hist_pairwise(E: Ev) -> dict:
    """Phase 10B.2 pairwise definition (GT score = max over GT KB types in the Top-10; records)."""
    out = {}
    col = {t: j for j, t in enumerate(E.types)}
    for name in HIST:
        same, top1 = [], []
        for s in E.ids:
            head = E.rk["B04"][s][:10]
            g = E.gtl[s]["type"]
            gts = [t for t in head if E.ev.get(t, t) == g]
            dis = [t for t in head if E.ev.get(t, t) != g]
            if not gts or not dis:
                continue
            if name == "F-T02 rank":
                val = {t: -head.index(t) for t in head}
            else:
                val = {t: E.hist_scores[name][E.rid[s], col[t]] for t in head}
            sg = max(val[t] for t in gts)
            w = {t: 1.0 if sg > val[t] else (0.5 if sg == val[t] else 0.0) for t in dis}
            if E.ev.get(head[0], head[0]) != g:
                top1.append(w[head[0]])
            sw = [w[t] for t in dis if E.fam(t) == E.fam(gts[0])]
            if sw:
                same.append(np.mean(sw))
        out[name] = {"same_family": round(float(np.mean(same)), 4), "top1_distractor": round(float(np.mean(top1)), 4) if top1 else None}
    return out


def stage0(a) -> int:
    E = Ev(a)
    ex = E.cfg["expected"]["stage0_L2"]
    rows = {n: {k: E.SUM[n][k] for k in ("L1_acc", "L2_acc", "L2_macro_f1", "MRR", "unique_pair_L2_acc")} for n in E.rk}
    checks = {f"{n}_L2": abs(E.SUM[n]["L2_acc"] - v) < 1e-5 for n, v in ex.items()}
    hp = hist_pairwise(E)
    ref = {"F-T02 rank": (0.803, None), "R03 Global": (0.791, 0.373), "R03 Local": (0.757, 0.373), "H01 Local": (0.763, 0.593)}
    for n, (sf, t1) in ref.items():
        checks[f"{n}_same_family"] = abs(hp[n]["same_family"] - sf) < 0.0015
        if t1 is not None:
            checks[f"{n}_top1"] = abs(hp[n]["top1_distractor"] - t1) < 0.0015
    write_json(E.out / "stage0_eval.json", {"created_at": utc_now(), "rows": rows, "historical_pairwise": hp, "checks": checks})
    print({n: round(r["L2_acc"] * 100, 1) for n, r in rows.items()}, hp, {k: v for k, v in checks.items() if not v} or "all stage-0 checks pass")
    return 0 if all(checks.values()) else 1


# ---------------------------------------------------------------------------------------------------- pairs with GT
def gt_pairs(E: Ev, rows: list[dict], tok: dict | None = None) -> dict[str, list[dict]]:
    """record -> GT-vs-other pair entries (values oriented as 'GT wins'; GT representative = best-ranked GT KB type)."""
    col = {t: j for j, t in enumerate(E.types)}
    by = defaultdict(list)
    for r in rows:
        by[r["sample_id"]].append(r)
    out = {}
    for s in E.ids:
        head = E.rk["B04"][s][:10]
        g = E.gtl[s]["type"]
        reps = [t for t in head if E.ev.get(t, t) == g]
        if not reps:
            out[s] = []
            continue
        gr = reps[0]
        ents = []
        for r in by[s]:
            if gr not in (r["a"], r["b"]):
                continue
            other = r["b"] if r["a"] == gr else r["a"]
            if E.ev.get(other, other) == g:
                continue
            flip = r["a"] != gr
            vals = {}
            for m in METHODS + ("M06-shuffled",):
                v = M.method_value(m, r)
                vals[m] = None if v is None else (1.0 - v if flip else v)
            mr = {"parts": r["parts_matched_ref"], "knowledge": r["knowledge"]}
            for m in ("M03", "M04", "M05", "M06"):
                v = M.method_value(m, mr)
                vals[f"{m}-matched"] = None if v is None else (1.0 - v if flip else v)
            if tok is not None:
                tr = tok[(s, r["a"], r["b"])]
                for m in ("M03", "M04"):
                    v = M.method_value(m, {"parts": tr["parts"], "knowledge": tr["knowledge"]})
                    vals[f"{m}-S00"] = None if v is None else (1.0 - v if flip else v)
            vals["F-T02 rank"] = 1.0 if head.index(gr) < head.index(other) else 0.0
            for h in ("R03 Global", "R03 Local", "H01 Local"):
                sg, so = E.hist_scores[h][E.rid[s], col[gr]], E.hist_scores[h][E.rid[s], col[other]]
                vals[h] = 1.0 if sg > so else (0.5 if sg == so else 0.0)
            ents.append({"other": other, "gt": gr, "top1": E.ev.get(head[0], head[0]) != g and other == head[0],
                         "same_family": E.fam(other) == E.fam(gr), "n_avail": sum(v is not None for v in r["parts"].values()),
                         "knowledge": r["knowledge"]["status"], "region": r["knowledge"]["region"], "vals": vals, "image": E.image_of[s]})
        out[s] = ents
    return out


def agg(E: Ev, P: dict, m: str, pred=lambda e: True, unique=True, need=()) -> dict:
    """Mean over units (unique images or records) of the per-unit mean over the selected pairs with evidence for m."""
    ids = E.unique_ids if unique else E.ids
    per = []
    npairs = 0
    for s in ids:
        v = [e["vals"][m] for e in P[s] if pred(e) and e["vals"][m] is not None and all(e["vals"][x] is not None for x in need)]
        if v:
            per.append(float(np.mean(v)))
            npairs += len(v)
    return {"win": round(float(np.mean(per)), 4) if per else None, "units": len(per), "pairs": npairs}


def compare(E: Ev, P: dict, ma: str, mb: str, pred=lambda e: True) -> dict:
    """Clustered (unique image) bootstrap of mean_i[ mean over pairs (v_a - v_b) ] on pairs where both have evidence."""
    diffs = []
    for s in E.unique_ids:
        d = [e["vals"][ma] - e["vals"][mb] for e in P[s] if pred(e) and e["vals"][ma] is not None and e["vals"][mb] is not None]
        if d:
            diffs.append(float(np.mean(d)))
    rec = []
    for s in E.ids:
        d = [e["vals"][ma] - e["vals"][mb] for e in P[s] if pred(e) and e["vals"][ma] is not None and e["vals"][mb] is not None]
        if d:
            rec.append(float(np.mean(d)))
    if not diffs:
        return {"evaluated": False, "units": 0}
    x = np.array(diffs)
    rng = np.random.default_rng(E.seed)
    bs = x[rng.integers(0, len(x), size=(E.nres, len(x)))].mean(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return {"evaluated": True, "diff": round(float(x.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
            "p": max(p, 1.0 / E.nres), "units": len(x), "record_level_diff": round(float(np.mean(rec)), 4), "record_units": len(rec)}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, prev = {}, 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = round(prev, 6)
    return out


# ---------------------------------------------------------------------------------------------------- full
def full(a) -> int:
    E = Ev(a)
    d = E.out / "evidence"
    man = read_json(d / "manifest.json")
    if sha256_file(d / "pairs.jsonl") != man["pairs_sha256"] or man["ground_truth_read"] or not all(man["checks"].values()):
        raise SystemExit("evidence changed after inference or failed its checks")
    rows = read_jsonl(d / "pairs.jsonl")
    Q = read_json(E.out / "parts" / "query_parts.json")
    R = read_json(E.out / "parts" / "reference_parts.json")
    kidx = read_jsonl(E.out / "knowledge" / "attribute_index.jsonl")
    kpairs = read_json(E.out / "knowledge" / "pairs.json")
    tok = None
    tm = d / "tokens_manifest.json"
    if tm.exists():
        tmm = read_json(tm)
        if sha256_file(d / "pairs_tokens.jsonl") != tmm["pairs_sha256"] or tmm["ground_truth_read"]:
            raise SystemExit("token evidence changed after inference")
        tok = {(r["sample_id"], r["a"], r["b"]): r for r in read_jsonl(d / "pairs_tokens.jsonl")}
    P = gt_pairs(E, rows, tok)
    TOKM = ("M03-S00", "M04-S00") if tok is not None else ()
    allp = [e for s in E.unique_ids for e in P[s]]
    res: dict = {"created_at": utc_now(), "exploratory": True, "n_records": len(E.ids), "n_unique_images": len(E.unique_ids)}

    # ---- knowledge audit (GT-free parts first)
    types = E.types
    usable_types = {e["type_id"] for e in kidx if e["usable"]}
    fam_pairs = [(x, y) for i, x in enumerate(types) for y in types[i + 1:] if E.fam(x) == E.fam(y)]
    top10_pairs = Counter(r["knowledge"]["status"] for r in rows)
    reg = Counter(r["knowledge"]["region"] for r in rows if r["knowledge"]["status"] == "SELECTED")
    res["knowledge_audit"] = {
        "attribute_entries": len(kidx), "usable_entries": sum(e["usable"] for e in kidx),
        "exclusions": dict(Counter(e["exclusion"] for e in kidx if not e["usable"])),
        "types_with_usable_attributes": [len(usable_types), len(types)],
        "usable_by_region": dict(Counter(e["region"] for e in kidx if e["usable"])),
        "usable_by_attribute": dict(Counter(e["attribute"] for e in kidx if e["usable"])),
        "usable_by_scope": dict(Counter(e["scope"] for e in kidx if e["usable"])),
        "all_type_pairs": [len(kpairs), len(types) * (len(types) - 1) // 2],
        "same_family_type_pairs": [sum(1 for x, y in fam_pairs if f"{x}|{y}" in kpairs or f"{y}|{x}" in kpairs), len(fam_pairs)],
        "pairs_regions": dict(Counter(rg for v in kpairs.values() for rg in {dd["region"] for dd in v.values()})),
        "dimension_counts": dict(Counter(dd for v in kpairs.values() for dd in v)),
        "top10_pair_status": dict(top10_pairs), "top10_selected_region": dict(reg),
        "top10_pairs_ge2_parts": sum(1 for r in rows if sum(v is not None for v in r["parts"].values()) >= 2),
        "top10_selected_not_working_end": sum(1 for r in rows if r["knowledge"]["status"] == "SELECTED" and r["knowledge"]["region"] != "WORKING_END"),
        "agreement_with_working_end": round(reg.get("WORKING_END", 0) / max(1, sum(reg.values())), 4),
        "gt_pairs_status": dict(Counter(e["knowledge"] for e in allp)), "gt_pairs": len(allp),
        "kb_cross_check": read_json(E.out / "knowledge" / "manifest.json")["kb_cross_check"]}

    # ---- localization audit
    def loc(items, key):
        n = len(items)
        ax = Counter(x["axial"]["status"] for x in items)
        ro = Counter(x["role"]["status"] for x in items)
        rc = Counter(str(x["rotation_consistent"]) for x in items)
        valid_sem = sum(1 for x in items if x["axial"]["status"] == "OK" and x["role"]["status"] == "OK")
        return {"n": n, "axis": dict(ax), "role": dict(ro), "valid_semantic_parts_rate": round(valid_sem / n, 4),
                "role_ambiguity_rate": round(ro.get("PART_ROLE_AMBIGUOUS", 0) / max(1, ax.get("OK", 0)), 4), "rotation_consistency": dict(rc),
                "eig_ratio_median": round(float(np.median([x["axial"]["eig_ratio"] for x in items if "eig_ratio" in x["axial"]])), 4) if any("eig_ratio" in x["axial"] for x in items) else None,
                "working_end_side": dict(Counter(x["role"].get("working_end") for x in items if x["role"]["status"] == "OK"))}
    res["localization"] = {"queries": loc(Q, "q"), "references": loc(R, "r"),
                           "references_by_modality": {m: loc([x for x in R if x["modality"] == m], "r") for m in ("photo", "illustration")},
                           "query_r03_status": dict(Counter(q["r03_status"] for q in Q)),
                           "semantic_grounding": "NOT INDEPENDENTLY VALIDATED (no human part review available); template agreement is not localization accuracy"}
    refs_per_type = Counter(x["type_id"] for x in R if x["axial"]["status"] == "OK" and x["role"]["status"] == "OK")
    res["localization"]["types_without_valid_semantic_reference"] = sum(1 for t in types if refs_per_type.get(t, 0) == 0)

    # ---- coverage (GT-vs-other pairs, unique images)
    res["coverage"] = {m: round(sum(e["vals"][m] is not None for e in allp) / max(1, len(allp)), 4) for m in METHODS}

    # ---- mechanism tables: four subsets x metrics x methods (+ historical controls on the same pairs)
    subsets = {
        "S1_all_own_coverage": (lambda e: True, ()),
        "S2_common_all_methods": (lambda e: True, METHODS),
        "S3_ge2_parts": (lambda e: e["n_avail"] >= 2, ()),
        "S4_knowledge_not_working_end": (lambda e: e["knowledge"] == "SELECTED" and e["region"] != "WORKING_END", ()),
    }
    metrics = {"gt_vs_other": lambda e: True, "gt_vs_wrong_top1": lambda e: e["top1"], "same_family": lambda e: e["same_family"]}
    tab = {}
    for sn, (sp, need) in subsets.items():
        tab[sn] = {}
        for mn, mp in metrics.items():
            tab[sn][mn] = {}
            for m in METHODS + ("M06-shuffled",) + HIST + ("M03-matched", "M04-matched", "M05-matched", "M06-matched") + TOKM:
                nd = need if sn == "S2_common_all_methods" else ((m,) if m in METHODS else ())
                tab[sn][mn][m] = {"unique": agg(E, P, m, lambda e: sp(e) and mp(e), True, nd), "records": agg(E, P, m, lambda e: sp(e) and mp(e), False, nd)}
    res["tables"] = tab

    # ---- primary comparisons (GT vs other, unique images; Holm over the evaluated ones)
    prim = {}
    for c in E.cfg["evaluation"]["primary"]:
        x, y = c.split("-vs-")
        prim[c] = compare(E, P, x, y)
    ev = {k: v["p"] for k, v in prim.items() if v["evaluated"]}
    hp = holm(ev)
    for k in prim:
        prim[k]["holm_p"] = hp.get(k)
    res["primary"] = prim
    res["secondary"] = {f"{m}-vs-M00": compare(E, P, m, "M00") for m in ("M01", "M02", "M03", "M04", "M05")}
    res["secondary"].update({f"{m}-vs-F-T02 rank": compare(E, P, m, "F-T02 rank") for m in ("M00", "M03", "M04")})
    res["secondary"]["M04-vs-M04-matched"] = compare(E, P, "M04", "M04-matched")
    for m in TOKM:
        res["secondary"][f"{m}-vs-{m[:3]}"] = compare(E, P, m, m[:3])
        res["secondary"][f"{m}-vs-M00"] = compare(E, P, m, "M00")
        res["secondary"][f"{m}-vs-F-T02 rank"] = compare(E, P, m, "F-T02 rank")

    # ---- gates
    g = E.gtl
    feas, var = [], []
    for s in E.unique_ids:
        head = E.rk["B04"][s][:10]
        gt = g[s]["type"]
        if E.ev.get(head[0], head[0]) == gt or not any(E.ev.get(t, t) == gt for t in head):
            continue
        e = next((x for x in P[s] if x["top1"]), None)
        if e and e["n_avail"] >= 2 and e["knowledge"] == "SELECTED":
            feas.append(s)
            if e["region"] != "WORKING_END":
                var.append(s)
    mi, mv = int(E.cfg["evaluation"]["feasibility_min_images"]), int(E.cfg["evaluation"]["knowledge_variation_min_images"])
    wrong_in10 = sum(1 for s in E.unique_ids if E.ev.get(E.rk["B04"][s][0], E.rk["B04"][s][0]) != g[s]["type"] and any(E.ev.get(t, t) == g[s]["type"] for t in E.rk["B04"][s][:10]))
    res["feasibility"] = {"eligible_images": len(feas), "knowledge_varying_images": len(var), "baseline_wrong_gt_in_top10_images": wrong_in10,
                          "min_images": mi, "feasibility_pass": len(feas) >= mi, "knowledge_variation_pass": len(var) >= mv}
    t2 = tab["S2_common_all_methods"]
    u = lambda sn, mn, m: tab[sn][mn][m]["unique"]["win"]  # noqa: E731
    r_ = lambda sn, mn, m: tab[sn][mn][m]["records"]["win"]  # noqa: E731
    gt0 = lambda x, y: x is not None and y is not None and x > y  # noqa: E731
    net = Counter()
    for s in E.unique_ids:
        for e in P[s]:
            if e["vals"]["M06"] is not None and e["vals"]["M04"] is not None:
                net[g[s]["type"]] += e["vals"]["M06"] - e["vals"]["M04"]
    pos = {k: v for k, v in net.items() if v > 0}
    share = max(pos.values()) / sum(pos.values()) if pos else None
    cov = res["coverage"]
    ec = E.cfg["evaluation"]["evidence_gate"]
    gate = {"1_M06_gt_M04_and_M05_unique": gt0(u("S2_common_all_methods", "gt_vs_other", "M06"), u("S2_common_all_methods", "gt_vs_other", "M04"))
            and gt0(u("S2_common_all_methods", "gt_vs_other", "M06"), u("S2_common_all_methods", "gt_vs_other", "M05")),
            "2_records_positive": gt0(r_("S2_common_all_methods", "gt_vs_other", "M06"), r_("S2_common_all_methods", "gt_vs_other", "M04"))
            and gt0(r_("S2_common_all_methods", "gt_vs_other", "M06"), r_("S2_common_all_methods", "gt_vs_other", "M05")),
            "3_same_family_improves": gt0(u("S2_common_all_methods", "same_family", "M06"), u("S2_common_all_methods", "same_family", "M04"))
            and gt0(u("S2_common_all_methods", "same_family", "M06"), u("S2_common_all_methods", "same_family", "M05")),
            "4_class_share": share is not None and share <= float(ec["max_class_share"]),
            "5_coverage": cov["M04"] > 0 and cov["M06"] >= float(ec["min_coverage_ratio_vs_M04"]) * cov["M04"]}
    res["evidence_gate"] = {**gate, "max_class_share": share, "pass": all(gate.values())}
    # ---- bottleneck (descriptive)
    bc = E.cfg["evaluation"]["bottleneck"]
    sel = [r for r in rows if r["knowledge"]["status"] == "SELECTED"]
    any_avail = [r for r in rows if any(v is not None for v in r["parts"].values())]
    non_we = sum(1 for r in sel if r["knowledge"]["region"] != "WORKING_END") / max(1, len(any_avail))
    lq, lr = res["localization"]["queries"], res["localization"]["references"]
    m00sf = agg(E, P, "M00", lambda e: e["same_family"], True, ("M00", "M03", "M04"))["win"]
    m03sf = agg(E, P, "M03", lambda e: e["same_family"], True, ("M00", "M03", "M04"))["win"]
    m04sf = agg(E, P, "M04", lambda e: e["same_family"], True, ("M00", "M03", "M04"))["win"]
    res["bottleneck"] = {"knowledge": non_we < float(bc["knowledge_non_we_share"]) or not (res["feasibility"]["feasibility_pass"] and res["feasibility"]["knowledge_variation_pass"]),
                         "knowledge_non_working_end_share": round(non_we, 4),
                         "localization": min(lq["valid_semantic_parts_rate"], lr["valid_semantic_parts_rate"]) < float(bc["min_part_valid_rate"])
                         or max(lq["role_ambiguity_rate"], lr["role_ambiguity_rate"]) > float(bc["max_role_ambiguity"]),
                         "visual_representation": m00sf is not None and (m03sf is None or m03sf <= m00sf) and (m04sf is None or m04sf <= m00sf),
                         "same_family_on_M00_M03_M04_pairs": {"M00": m00sf, "M03": m03sf, "M04": m04sf}}
    # ---- pre-registered token-control trigger
    w04 = u("S2_common_all_methods", "same_family", "M04")
    w00 = u("S2_common_all_methods", "same_family", "M00")
    res["token_control"] = {"triggered": w04 is not None and w00 is not None and w04 <= w00, "M04_same_family": w04, "M00_same_family": w00,
                            "run": tok is not None}
    if tok is not None:
        nd = ("M00", "M03", "M04", "M03-S00", "M04-S00")
        res["token_control"]["same_pairs"] = {m: {mn: agg(E, P, m, mp, True, nd) for mn, mp in metrics.items()} for m in nd + ("F-T02 rank",)}
    # ---- reference-count confounder
    nref = Counter(x["type_id"] for x in R if x["axial"]["status"] == "OK" and x["role"]["status"] == "OK")
    conf = {"gt_more_refs": [], "gt_fewer_or_equal_refs": []}
    for e in allp:
        if e["vals"]["M04"] is None:
            continue
        conf["gt_more_refs" if nref[e["gt"]] > nref[e["other"]] else "gt_fewer_or_equal_refs"].append(e["vals"]["M04"])
    res["reference_count_confounder"] = {k: [round(float(np.mean(v)), 4) if v else None, len(v)] for k, v in conf.items()}
    # ---- decision
    f = res["feasibility"]
    if not (f["feasibility_pass"] and f["knowledge_variation_pass"]):
        dec = "INCONCLUSIVE"
    elif not res["evidence_gate"]["pass"]:
        dec = "NO-GO"
    else:
        dec = "CONDITIONAL GO"          # final recognition is run only after the evidence gate passes (section 8)
    res["final_recognition"] = "not run: the evidence gate did not pass (protocol section 8)" if not res["evidence_gate"]["pass"] else "pending"
    res["decision"] = dec
    # per-pair GT entries for the case page (local)
    res["gt_pairs"] = {s: P[s] for s in E.ids}
    out = resolve_path("reports/phase10b3_eval.json")
    write_json(out, res)
    print("decision", dec, "| feasibility", f, "| coverage", res["coverage"])
    print("primary", {k: (v.get("diff"), v.get("ci95"), v.get("holm_p"), v.get("units")) for k, v in prim.items()})
    print("token control", res["token_control"], "| bottleneck", {k: v for k, v in res["bottleneck"].items() if isinstance(v, bool)})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stage0", "full"])
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--n-resamples", type=int, default=None)
    a = ap.parse_args()
    return {"stage0": stage0, "full": full}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
