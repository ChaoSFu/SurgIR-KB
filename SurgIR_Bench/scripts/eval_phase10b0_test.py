#!/usr/bin/env python3
"""Phase 10B.0 evaluation side (the only Phase 10B.0 code that reads GT; docs/phase10b0_frozen_test_protocol.md).

  python scripts/eval_phase10b0_test.py --split dev     # regression gate: A05-FT02 must reproduce 51.6 / 45.6 / 0.630, 16 / 0
  python scripts/eval_phase10b0_test.py --split test    # unified evaluation, primary comparisons (Holm over 4), reports

dev reads dev_v2_ground_truth.jsonl (sha256 vs its manifest); test reads the test records of benchmark/ground_truth.jsonl
(sha256 vs benchmark_manifest.json). Metrics: the Phase 8 / Phase 10A+ evaluator (= the benchmark phase 1 unified
evaluation: macro-F1 over the GT labels of the split). Committed reports: ../reports/phase10b0_*.md (aggregate tables only);
local: reports/phase10b0_{dev,test}_eval.json, retrieval/phase10b0_test_v2/test/predictions.csv.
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
from surgir_bench.evaluation.paired import cluster_key  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402
from surgir_bench.local_visual_matching import evaluation as LE  # noqa: E402

CONFIG = "configs/phase10b0_frozen_test.yaml"
ROOT_REPORTS = Path(__file__).resolve().parents[2] / "reports"
NAMES = {"T00": "SigLIP2 zero-shot（B06）", "T01": "R12b Global I2I", "T02": "R13 I2T（原始）", "T03": "R14 / SurgIR-R", "T04": "Name + Alias I2T（T02）",
         "T05": "F-T02（Name + Alias RRF）", "T06": "P02 Uniform Patch（直接识别）", "T07": "SurgIR-MG-v1（F-T02 + P02 Uniform）",
         "T08": "F-T02 + P00 Uniform（无裁剪）", "T09": "F-T02 + P02 裁剪图全局特征"}
PRIMARY = {"T07-vs-T03": ("T03", "T07"), "T07-vs-T05": ("T05", "T07"), "T07-vs-T08": ("T08", "T07"), "T07-vs-T09": ("T09", "T07")}
HIST = {"T01": "B13", "T02": "B14", "T03": "B15"}


def fname(n):
    return n.replace("@", "__").replace("#", "_only_")


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def pfmt(x):
    return "-" if x is None else (f"{x:.1e}" if x < 0.001 else f"{x:.3f}")


def sgn(x, scale=100, d=1):
    return "-" if x is None else f"{scale * x:+.{d}f}"


def load_gt(cfg, split, ids, bench):
    if split == "dev":
        man = read_json(bench / "dev_v2_ground_truth.manifest.json")
        p = bench / "dev_v2_ground_truth.jsonl"
        if sha256_file(p) != man["sha256"] or man["sample_list_sha256"] != sha256_file(resolve_path(cfg["splits"]["dev"]["path"])):
            raise SystemExit("dev GT does not match its manifest")
        gt = {r["sample_id"]: r for r in read_jsonl(p)}
    else:
        bm = read_json(bench / "benchmark_manifest.json")
        p = bench / "ground_truth.jsonl"
        want = bm["files"]["ground_truth.jsonl"]["sha256"]
        if sha256_file(p) != want:
            raise SystemExit("ground_truth.jsonl differs from the benchmark manifest")
        allgt = {r["sample_id"]: r for r in read_jsonl(p)}
        gt = {s: allgt[s] for s in ids}
    if set(gt) != set(ids):
        raise SystemExit("GT and the sample list disagree")
    return gt


class Ev:
    def __init__(self, a):
        self.cfg = load_yaml(resolve_path(CONFIG))
        self.split = a.split
        self.nres = a.n_resamples or int(self.cfg["evaluation"]["n_resamples"])
        self.d = resolve_path(self.cfg["out_dir"]) / self.split
        self.man = read_json(self.d / "rank_manifest.json")
        if not all(self.man["checks"].values()) or not self.man["kb_v1_hash"]["unchanged"] or self.man["ground_truth_read"]:
            raise SystemExit("the ranking run failed its checks")
        bench = resolve_path(a.benchmark_root)
        sl = read_json(resolve_path(self.cfg["splits"][self.split]["path"]))
        self.ids = list(sl["sample_ids"])
        self.gt = load_gt(self.cfg, self.split, self.ids, bench)
        self.tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
        self.gtl = {s: U.gt_labels(self.gt[s], self.tax) for s in self.ids}
        self.unit = bp1tax.unit_of
        # rankings are hashed again and compared with the frozen manifest before anything is scored
        for n, h in self.man["rankings"].items():
            if sha256_file(self.d / "rankings" / f"{fname(n)}.jsonl") != h:
                raise SystemExit(f"ranking {n} changed after inference")
        self.rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(self.d / "rankings" / f"{fname(n)}.jsonl")} for n in self.man["rankings"]}
        self.PS = {n: EV.per_sample(self.rk[n], self.ids, self.gtl, self.tax) for n in self.rk}
        self.SUM = {n: EV.summarize(self.PS[n], self.ids, self.gtl, self.gt, self.unit) for n in self.rk}
        self.reps = [r["sample_id"] for r in U.representatives([self.gt[s] for s in self.ids], self.unit)]
        self.dup = {s: cluster_key(self.gt[s], "duplicate_group") for s in self.ids}

    def cmp(self, ref, new):
        c = EV.compare(self.PS[ref], self.PS[new], self.ids, self.gt, self.nres)
        c["dF1"] = round(self.SUM[new]["L2_macro_f1"] - self.SUM[ref]["L2_macro_f1"], 6)
        c["dL2_unique"] = round(self.SUM[new]["unique_pair_L2_acc"] - self.SUM[ref]["unique_pair_L2_acc"], 6)
        return c

    def type_net(self, ref, new):
        net = Counter()
        for s in self.ids:
            net[self.gtl[s]["type"]] += int(self.PS[new][s]["correct"]) - int(self.PS[ref][s]["correct"])
        return net

    def transitions(self, ref, new):
        ev = self.tax["eval_type"]
        in10 = {s for s in self.ids if any(ev.get(t, t) == self.gtl[s]["type"] for t in self.rk[ref][s][:10])}
        t = LE.transitions(self.PS[ref], self.PS[new], self.ids, self.unit, self.gt)
        t["conditional"] = LE.conditional_correction(self.PS[ref], self.PS[new], self.ids, in10)
        net = self.type_net(ref, new)
        pos = {k: v for k, v in net.items() if v > 0}
        neg = {k: v for k, v in net.items() if v < 0}
        tot = sum(pos.values())
        t["types_positive"], t["types_negative"] = len(pos), len(neg)
        t["max_type"] = max(pos, key=lambda k: (pos[k], k)) if pos else None
        t["max_type_share"] = round(pos[t["max_type"]] / tot, 6) if pos else None
        t["type_net"] = {k: v for k, v in sorted(net.items(), key=lambda kv: -kv[1]) if v}
        return t

    def metrics_row(self, n):
        x = self.SUM[n]
        m1 = U.metrics([self.gtl[s]["L1"] for s in self.ids], [self.PS[n][s]["pred_L1"] for s in self.ids])
        return {"L1_acc": x["L1_acc"], "L2_acc": x["L2_acc"], "L2_macro_f1": x["L2_macro_f1"], "L1_macro_f1": m1["macro_f1"], "macro_recall": x["macro_recall"],
                "MRR": x["MRR"], **{f"R@{k}": x[f"R@{k}"] for k in (1, 3, 5, 10, 20)}, "unique_pair_L2_acc": x["unique_pair_L2_acc"]}


# ---------------------------------------------------------------------------------------------------- dev regression
def dev_regression(E: Ev) -> int:
    p10p = resolve_path(E.cfg["phase10aplus_dir"]).resolve().parents[1] / "reports" / "phase10aplus_eval.json"
    hist = read_json(p10p)["summaries"]
    out = {"created_at": utc_now(), "split": "dev", "n": len(E.ids), "checks": dict(E.man["checks"]), "metrics": {}}
    for n, h in (("T03", "L00"), ("T05", "L01"), ("T06", "P02-U"), ("T07", "A05-FT02"), ("T08", "C01-U")):
        a, b = E.SUM[n], hist[h]
        same = all(abs(a[k] - b[k]) < 1e-9 for k in ("L2_acc", "L2_macro_f1", "MRR", "L1_acc", "R@10", "unique_pair_L2_acc"))
        out["metrics"][n] = {"phase10aplus_arm": h, "now": {k: a[k] for k in ("L2_acc", "L2_macro_f1", "MRR")},
                             "phase10aplus": {k: b[k] for k in ("L2_acc", "L2_macro_f1", "MRR")}, "equal": same}
        out["checks"][f"{n}_metrics_equal_{h}"] = same
    t = E.transitions("T05", "T07")
    out["T07_vs_T05"] = {k: t[k] for k in ("corrected", "corrupted", "net")} | {"unique": t["unique"]}
    exp = E.cfg["expected_dev"]
    out["checks"]["T07_L2_51.6"] = abs(E.SUM["T07"]["L2_acc"] - exp["L2_acc"]) < 1e-5
    out["checks"]["T07_F1_45.6"] = round(E.SUM["T07"]["L2_macro_f1"], 3) == exp["L2_macro_f1"]
    out["checks"]["T07_MRR_0.630"] = round(E.SUM["T07"]["MRR"], 3) == exp["MRR"]
    out["checks"]["T07_vs_T05_16_0"] = t["corrected"] == exp["corrected_vs_FT02"] and t["corrupted"] == exp["corrupted_vs_FT02"]
    out["single_view"] = {n: E.SUM[n]["L2_acc"] for n in E.SUM if "@" in n}
    out["T09_dev"] = {k: E.SUM["T09"][k] for k in ("L2_acc", "L2_macro_f1", "MRR")} if "T09" in E.SUM else None
    out["pass"] = all(out["checks"].values())
    write_json(resolve_path("reports") / "phase10b0_dev_eval.json", out)
    print({k: v for k, v in out["checks"].items() if not v} or "dev regression: all checks pass", {n: round(100 * E.SUM[n]["L2_acc"], 1) for n in ("T05", "T07", "T08", "T09")})
    return 0 if out["pass"] else 1


# ---------------------------------------------------------------------------------------------------- test
def bp1_methods(cfg) -> dict:
    R = read_json(resolve_path(cfg["historical"]["bp1_results"]))
    out = {}
    for mid, m in R["methods"].items():
        arms = m["arms"]
        if m["kind"] == "supervised":
            vals = [a for a in arms.values()]
            def ms(f):
                x = [f(a) for a in vals]
                return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
            row = {"L1": ms(lambda a: a["all"]["L1"]["accuracy"]), "L2": ms(lambda a: a["all"]["L2"]["accuracy"]),
                   "F1": ms(lambda a: a["all"]["L2"]["macro_f1"]), "L1F1": ms(lambda a: a["all"]["L1"]["macro_f1"]),
                   "U": ms(lambda a: a["unique_pairs"]["L2"]["accuracy"]), "seeds": len(vals)}
        else:
            main = "controlled" if "controlled" in arms else ("main" if "main" in arms else list(arms)[0])
            a = arms[main]
            row = {"L1": (a["all"]["L1"]["accuracy"], None), "L2": (a["all"]["L2"]["accuracy"], None), "F1": (a["all"]["L2"]["macro_f1"], None),
                   "L1F1": (a["all"]["L1"]["macro_f1"], None), "U": (a["unique_pairs"]["L2"]["accuracy"], None), "arm": main,
                   "retrieval": a.get("retrieval", {}).get("all", {}).get("eval_type"), "per_class": a["all"]["L2"]["per_class"],
                   "macro_recall": float(np.mean([v["recall"] for v in a["all"]["L2"]["per_class"].values() if v["support"]]))}
        out[mid] = {"name": m["name"], "kind": m["kind"], "external_kb": m["external_kb"], "training": m["training"], **row}
    return out


def test_eval(E: Ev) -> int:
    cfg = E.cfg
    R = {"created_at": utc_now(), "split": "test", "n": len(E.ids), "unique_pairs": len(E.reps), "n_resamples": E.nres,
         "n_eval_types": len({E.gtl[s]["type"] for s in E.ids}), "rank_manifest": {k: E.man[k] for k in ("created_at", "checks", "rankings_sha256_of_manifest",
                                                                                                       "n_query_images", "n_unique_image_pairs", "t02")}}
    hist = bp1_methods(cfg)
    R["historical"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_class"} for k, v in hist.items()}
    # ---- reproduction of the historical B13 / B14 / B15 metrics
    rep = {}
    for t, b in HIST.items():
        h = hist[b]
        now = E.SUM[t]
        rep[t] = {"historical": b, "L2": [h["L2"][0], now["L2_acc"]], "F1": [h["F1"][0], now["L2_macro_f1"]], "L1": [h["L1"][0], now["L1_acc"]],
                  "MRR": [h["retrieval"]["MRR"] if h.get("retrieval") else None, now["MRR"]],
                  "equal": abs(h["L2"][0] - now["L2_acc"]) < 1e-5 and abs(h["F1"][0] - now["L2_macro_f1"]) < 1e-5 and abs(h["L1"][0] - now["L1_acc"]) < 1e-5}
    R["historical_reproduction"] = rep
    if not all(v["equal"] for v in rep.values()):
        raise SystemExit(f"historical test metrics not reproduced: {rep}")
    # ---- Table A
    arms = ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T06-P00", "T06-P02G"]
    R["table_A"] = {n: E.metrics_row(n) for n in arms if n in E.SUM}
    b6 = hist["B06"]
    R["table_A"]["T00"] = {"L1_acc": b6["L1"][0], "L2_acc": b6["L2"][0], "L2_macro_f1": b6["F1"][0], "L1_macro_f1": b6["L1F1"][0], "macro_recall": b6["macro_recall"],
                           "MRR": None, "unique_pair_L2_acc": b6["U"][0], "note": "historical B06 evaluation (classifier output, no ranking)"}
    # ---- primary comparisons
    prim = {k: {"ref": r, "new": n, **E.cmp(r, n)} for k, (r, n) in PRIMARY.items()}
    hp = U.holm({k: (v["p_mcnemar"] if v.get("p_mcnemar") is not None else 1.0) for k, v in prim.items()})
    for k, c in prim.items():
        c["holm_p"] = hp[k]
        c["level"] = LE.evidence(c, hp[k], primary=True)
        c["verdict"] = LE.decide(c["level"], c["dF1"], c["dMRR"], c["dL2"])
    R["primary"] = prim
    sec_pairs = [("T03", "T05"), ("T02", "T04"), ("T05", "T08"), ("T05", "T09"), ("T01", "T06"), ("T06", "T07"), ("T01", "T07"), ("T06-P00", "T06"),
                 ("T06-P02G", "T06"), ("T01", "T06-P02G"), ("T08", "T09")]
    for v in ("top", "side"):
        sec_pairs += [(f"T05@{v}", f"T07@{v}"), (f"T03@{v}", f"T07@{v}"), (f"T01@{v}", f"T06@{v}")]
    R["secondary"] = {}
    for r, n in sec_pairs:
        if r in E.SUM and n in E.SUM:
            c = E.cmp(r, n)
            c["level"] = LE.evidence(c, None, primary=False)
            R["secondary"][f"{n}-vs-{r}"] = c
    # ---- corrections
    R["transitions"] = {f"{n}-vs-{r}": E.transitions(r, n) for r, n in (("T03", "T07"), ("T05", "T07"), ("T08", "T07"), ("T09", "T07"), ("T05", "T08"),
                                                                       ("T05", "T09"), ("T05@top", "T07@top"), ("T05@side", "T07@side"))}
    # ---- candidate ceiling
    ev = E.tax["eval_type"]
    same_head = all(set(E.rk["T07"][s][:10]) == set(E.rk["T05"][s][:10]) for s in E.ids)
    same_tail = all(E.rk["T07"][s][10:] == E.rk["T05"][s][10:] for s in E.ids)
    in10 = [s for s in E.ids if any(ev.get(t, t) == E.gtl[s]["type"] for t in E.rk["T05"][s][:10])]
    wrong_in10 = [s for s in in10 if not E.PS["T05"][s]["correct"]]
    R["candidate_ceiling"] = {"top10_sets_identical": same_head, "tails_identical": same_tail,
                              "R@10": [E.SUM["T05"]["R@10"], E.SUM["T07"]["R@10"]], "R@20": [E.SUM["T05"]["R@20"], E.SUM["T07"]["R@20"]],
                              "gt_in_top10": len(in10), "ft02_wrong_gt_in_top10": len(wrong_in10),
                              "t07_corrected_in_top10": sum(E.PS["T07"][s]["correct"] for s in wrong_in10),
                              "t07_corrupted": sum(E.PS["T05"][s]["correct"] and not E.PS["T07"][s]["correct"] for s in E.ids),
                              "remaining_in_candidate_errors": sum(not E.PS["T07"][s]["correct"] for s in in10),
                              "unrecoverable_gt_outside_top10": len(E.ids) - len(in10)}
    if not (same_head and same_tail) or abs(E.SUM["T05"]["R@10"] - E.SUM["T07"]["R@10"]) > 1e-12 or abs(E.SUM["T05"]["R@20"] - E.SUM["T07"]["R@20"]) > 1e-12:
        raise SystemExit("candidate set / tail / R@10 / R@20 changed: implementation error")
    # ---- per type, per family, confusion
    types_ = sorted({E.gtl[s]["type"] for s in E.ids})
    per = {}
    for n in ("T03", "T05", "T06", "T07"):
        m = U.metrics([E.gtl[s]["type"] for s in E.ids], [E.PS[n][s]["pred"] for s in E.ids], types_)
        per[n] = m["per_class"]
    per["T00"] = hist["B06"]["per_class"]
    R["per_type"] = {t: {"n": sum(E.gtl[s]["type"] == t for s in E.ids), **{n: per[n].get(t) for n in per}} for t in types_}
    fam = defaultdict(list)
    for s in E.ids:
        fam[E.gtl[s]["L1"]].append(s)
    R["per_family"] = {f: {"n": len(v), **{n: round(float(np.mean([E.PS[n][s]["correct"] for s in v])), 6) for n in ("T03", "T05", "T06", "T07", "T08", "T09")}}
                       for f, v in sorted(fam.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    R["confusion_T07_L2"] = U.confusion([E.gtl[s]["type"] for s in E.ids], [E.PS["T07"][s]["pred"] for s in E.ids], types_)
    R["confusion_T07_L1"] = U.confusion([E.gtl[s]["L1"] for s in E.ids], [E.PS["T07"][s]["pred_L1"] for s in E.ids], sorted(fam))
    conf = Counter((E.gtl[s]["type"], E.PS["T07"][s]["pred"]) for s in E.ids if not E.PS["T07"][s]["correct"])
    R["top_confusions_T07"] = [[g, p, n] for (g, p), n in conf.most_common(12)]
    # ---- single view
    R["single_view"] = {n: {v: (E.SUM.get(f"{n}@{v}") or {}).get("L2_acc") for v in ("top", "side")} | {"dual": E.SUM[n]["L2_acc"]}
                        for n in ("T01", "T02", "T03", "T04", "T05", "T06", "T07")}
    R["single_view_mrr"] = {n: {v: (E.SUM.get(f"{n}@{v}") or {}).get("MRR") for v in ("top", "side")} | {"dual": E.SUM[n]["MRR"]}
                            for n in ("T03", "T05", "T06", "T07")}
    # ---- dev vs test
    dev = read_json(resolve_path(cfg["phase10aplus_dir"]).resolve().parents[1] / "reports" / "phase10aplus_eval.json")["summaries"]
    R["dev_vs_test"] = {n: {"dev": {k: dev[h][k] for k in ("L2_acc", "L2_macro_f1", "MRR")}, "test": {k: E.SUM[n][k] for k in ("L2_acc", "L2_macro_f1", "MRR")}}
                        for n, h in (("T03", "L00"), ("T05", "L01"), ("T06", "P02-U"), ("T07", "A05-FT02"), ("T08", "C01-U"))}
    # ---- efficiency
    out_root = resolve_path(cfg["out_dir"])
    eff = {"timing": read_json(out_root / "timing.json") if (out_root / "timing.json").exists() else None}
    for p in ("P02", "P00"):
        d = E.d / f"prep_{p}"
        if (d / "manifest.json").exists():
            eff[f"encode_{p}"] = {k: read_json(d / "manifest.json")[k] for k in ("timing", "n_query_images", "crop_fallbacks", "memory")}
        if (d / "match_manifest.json").exists():
            eff[f"match_{p}"] = {k: read_json(d / "match_manifest.json")[k] for k in ("pairs", "seconds", "ms_per_pair", "memory")}
        eff[f"disk_{p}_GiB"] = round(sum(f.stat().st_size for f in d.glob("*") if f.is_file()) / (1 << 30), 3) if d.exists() else None
    R["efficiency"] = eff
    # ---- local outputs
    R["per_sample"] = {n: {s: {"pred": E.PS[n][s]["pred"], "rank": E.PS[n][s]["rank"]} for s in E.ids} for n in ("T03", "T05", "T06", "T07", "T08", "T09")}
    R["case_labels"] = {s: {"gt_type": E.gtl[s]["type"], "gt_L1": E.gtl[s]["L1"]} for s in E.ids}
    R["eval_type_of"] = E.tax["eval_type"]
    write_json(resolve_path("reports") / "phase10b0_test_eval.json", R)
    with open(E.d / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        ms = ["T03", "T05", "T06", "T07", "T08", "T09"]
        w.writerow(["sample_id", "gt_eval_type", "gt_L1", *[f"{m}_{k}" for m in ms for k in ("top1", "gt_rank")]])
        for s in E.ids:
            w.writerow([s, E.gtl[s]["type"], E.gtl[s]["L1"], *[x for m in ms for x in (E.PS[m][s]["pred"], E.PS[m][s]["rank"])]])
    write_reports(R)
    print({k: (round(100 * v["dL2"], 1), v["holm_p"], v["level"]) for k, v in prim.items()})
    print({n: round(100 * E.SUM[n]["L2_acc"], 1) for n in arms if n in E.SUM})
    return 0


# ---------------------------------------------------------------------------------------------------- reports
def head(R, title, extra=""):
    return (f"# {title}\n\n> UFG-SIC test_v2（{R['n']} 条记录，{R['unique_pairs']} 个唯一图像对，{R['n_eval_types']} 个评价类型，94 类候选空间）。"
            f"**Retrospective evaluation of a frozen development-selected method**：test_v2 已在历史 benchmark 中使用，被评价的方法在 dev_v2 上经多轮研发选出，"
            f"不是首次盲测或独立确认。由 `SurgIR_Bench/scripts/eval_phase10b0_test.py` 生成（{R['created_at'][:19]}Z，bootstrap {R['n_resamples']} 次）。"
            f"协议：`SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md`。{extra}\n")


def cmp_rows(R, keys, primary=True):
    L = ["| 比较 | ΔL2 [95% CI 重复组] | ΔL2 [CI 类别] | ΔMRR [CI] | ΔF1 | 唯一对 ΔL2 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    src = R["primary"] if primary else R["secondary"]
    for k in keys:
        c = src.get(k)
        if not c:
            continue
        lo, hi = c["dL2_ci_dup"]
        clo, chi = c["dL2_ci_class"]
        mlo, mhi = c["dMRR_ci_dup"]
        L.append(f"| {k} | {sgn(c['dL2'])} [{100 * lo:+.1f}, {100 * hi:+.1f}] | [{100 * clo:+.1f}, {100 * chi:+.1f}] | {c['dMRR']:+.3f} [{mlo:+.3f}, {mhi:+.3f}] | "
                 f"{sgn(c['dF1'])} | {sgn(c['dL2_unique'])} | {c['gained']} / {c['lost']} | {c['unique_gained']} / {c['unique_lost']} | {pfmt(c['p_mcnemar'])} | "
                 f"{pfmt(c.get('holm_p')) if primary else '-'} | {c['level']} |")
    return "\n".join(L) + "\n"


def write_reports(R):
    ROOT_REPORTS.mkdir(exist_ok=True)
    A = R["table_A"]
    # ---------------- baseline reproduction
    dev = read_json(resolve_path("reports") / "phase10b0_dev_eval.json")
    au = read_json(resolve_path(load_yaml(resolve_path(CONFIG))["out_dir"]) / "audit" / "audit.json")
    L = [head(R, "Phase 10B.0：审计与基线复现")]
    L.append("## 1. 冻结资产与 test_v2 清单\n")
    L.append("| 检查 | 结果 |\n|---|---|")
    for k, v in au["checks"].items():
        L.append(f"| `{k}` | {v} |")
    t = au["test"]
    L.append(f"\n- test_v2：{t['records']} 条记录，{t['unique_image_pairs']} 个唯一图像对，{t['query_images']} 张去重查询图像（topCam {t['topCam_images']}、sideView {t['sideView_images']}）；评价类型 {R['n_eval_types']} 个（评价器从 GT 核实）。")
    L.append(f"- P02 参考缓存：token sha256 `{au['p02_reference_cache']['ref_tokens_sha256'][:12]}…`；抽取 {au['p02_reference_reencode']['images']} 张（8 张裁剪、8 张未裁剪）重新编码，"
             f"token 最大差 {au['p02_reference_reencode']['max_abs_token_diff']:.1e}，pooled 最大差 {au['p02_reference_reencode']['max_abs_pooled_diff']:.1e}。")
    L.append(f"- KB v1：`{au['kb_v1_hash']['before']['sha256'][:12]}…`，前后一致；FineG KB v1 `{au['fineg_kb']['content_hash'][:12]}…`。\n")
    L.append("## 2. dev_v2 回归（正式运行的前提）\n")
    L.append("| 检查 | 结果 |\n|---|---|")
    for k, v in dev["checks"].items():
        L.append(f"| `{k}` | {v} |")
    L.append("\n| 方法 | 本轮 L2 / F1 / MRR | Phase 10A+ 对应臂 | Phase 10A+ L2 / F1 / MRR |\n|---|---|---|---|")
    for n, v in dev["metrics"].items():
        a, b = v["now"], v["phase10aplus"]
        L.append(f"| {n} {NAMES[n]} | {pct(a['L2_acc'])} / {pct(a['L2_macro_f1'])} / {f3(a['MRR'])} | {v['phase10aplus_arm']} | {pct(b['L2_acc'])} / {pct(b['L2_macro_f1'])} / {f3(b['MRR'])} |")
    L.append(f"\nT07 相对 T05（dev）：纠正 {dev['T07_vs_T05']['corrected']}、破坏 {dev['T07_vs_T05']['corrupted']}；唯一对纠正 {dev['T07_vs_T05']['unique']['corrected']}、破坏 {dev['T07_vs_T05']['unique']['corrupted']}。"
             f"T09 在 dev 上首次计算（Phase 10A+ 没有这个臂）：L2 {pct((dev.get('T09_dev') or {}).get('L2_acc'))}。\n")
    L.append("## 3. test_v2 上的历史排名复现\n")
    L.append("| 方法 | 历史 | 历史 L2 / F1 / L1 | 本轮 L2 / F1 / L1 | 一致 |\n|---|---|---|---|---|")
    for n, v in R["historical_reproduction"].items():
        L.append(f"| {n} {NAMES[n]} | {v['historical']} | {pct(v['L2'][0])} / {pct(v['F1'][0])} / {pct(v['L1'][0])} | {pct(v['L2'][1])} / {pct(v['F1'][1])} / {pct(v['L1'][1])} | {v['equal']} |")
    rm = R["rank_manifest"]
    L.append(f"\n排名逐样本与历史文件一致的检查：{ {k: v for k, v in rm['checks'].items()} }。全部排名的 sha256 清单摘要 `{rm['rankings_sha256_of_manifest'][:16]}…`；评价前重新哈希，与推理时一致。\n")
    (ROOT_REPORTS / "phase10b0_baseline_reproduction.md").write_text("\n".join(L) + "\n")

    # ---------------- main results
    L = [head(R, "Phase 10B.0：UFG-SIC test_v2 主结果")]
    L.append("## 表 A：完整 test_v2 benchmark（94 类候选）\n")
    L.append("| ID | 方法 | L1 Acc | L2 Acc | L2 Macro-F1 | L1 Macro-F1 | Macro Recall | MRR | R@1 | R@3 | R@5 | R@10 | R@20 | 唯一对 L2 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ("T00", "T01", "T02", "T03", "T04", "T05", "T06", "T07"):
        x = A[n]
        L.append(f"| {n} | {NAMES[n]} | {pct(x['L1_acc'])} | {pct(x['L2_acc'])} | {pct(x['L2_macro_f1'])} | {pct(x['L1_macro_f1'])} | {pct(x['macro_recall'])} | {f3(x['MRR'])} | "
                 f"{pct(x.get('R@1'))} | {pct(x.get('R@3'))} | {pct(x.get('R@5'))} | {pct(x.get('R@10'))} | {pct(x.get('R@20'))} | {pct(x['unique_pair_L2_acc'])} |")
    L.append("\nT00 取自历史 B06 评价（分类器输出，没有排名，因此没有 MRR / R@k）。T01–T03 由本 runner 重算，与历史 B13–B15 排名逐样本一致。\n")
    L.append("## 主要比较（Holm 校正，共 4 个）\n")
    L.append(cmp_rows(R, list(PRIMARY)))
    L.append("## 表 C：dev_v2 与 test_v2\n")
    L.append("| 方法 | dev L2 | test L2 | dev F1 | test F1 | dev MRR | test MRR |\n|---|---|---|---|---|---|---|")
    for n, v in R["dev_vs_test"].items():
        L.append(f"| {NAMES[n]} | {pct(v['dev']['L2_acc'])} | {pct(v['test']['L2_acc'])} | {pct(v['dev']['L2_macro_f1'])} | {pct(v['test']['L2_macro_f1'])} | "
                 f"{f3(v['dev']['MRR'])} | {f3(v['test']['MRR'])} |")
    L.append("\n## 表 F：逐类型（L2 召回，test_v2）\n")
    L.append("| 类型 | N | Zero-shot | R14 | F-T02 | P02 Local | SurgIR-MG-v1 | Δ vs R14 |\n|---|---|---|---|---|---|---|---|")
    for t_, v in sorted(R["per_type"].items(), key=lambda kv: -kv[1]["n"]):
        rec = {n: (v[n] or {}).get("recall") for n in ("T00", "T03", "T05", "T06", "T07")}
        L.append(f"| {t_.replace('type:', '')} | {v['n']} | {pct(rec['T00'])} | {pct(rec['T03'])} | {pct(rec['T05'])} | {pct(rec['T06'])} | {pct(rec['T07'])} | "
                 f"{sgn((rec['T07'] or 0) - (rec['T03'] or 0))} |")
    L.append("\n## 逐家族 L2\n")
    L.append("| 家族 | n | R14 | F-T02 | P02 Local | SurgIR-MG-v1 | T08 | T09 |\n|---|---|---|---|---|---|---|---|")
    for f_, v in R["per_family"].items():
        L.append(f"| {f_} | {v['n']} | {pct(v['T03'])} | {pct(v['T05'])} | {pct(v['T06'])} | {pct(v['T07'])} | {pct(v['T08'])} | {pct(v['T09'])} |")
    L.append("\n## SurgIR-MG-v1 最常见的错误（GT → 预测，记录数）\n")
    L.append("| GT | 预测 | n |\n|---|---|---|")
    for g, p, n in R["top_confusions_T07"]:
        L.append(f"| {g.replace('type:', '')} | {(p or '-').replace('type:', '')} | {n} |")
    (ROOT_REPORTS / "phase10b0_ufgsic_test_results.md").write_text("\n".join(L) + "\n")

    # ---------------- ablation
    L = [head(R, "Phase 10B.0：消融（T05 / T08 / T09 / T07）", "T07 / T08 / T09 使用同一个 F-T02 Top-10、同一个第二阶段 RRF 和同一组参考图。")]
    L.append("## 表 B\n")
    L.append("| 方法 | Name/Alias | Global I2I | Safe Crop | Local Patch | L2 | F1 | MRR | 唯一对 L2 |\n|---|---|---|---|---|---|---|---|---|")
    for n, flags in (("T05", "✓ | ✓ |  |  "), ("T08", "✓ | ✓ |  | ✓"), ("T09", "✓ | ✓ | ✓ |  "), ("T07", "✓ | ✓ | ✓ | ✓")):
        x = A[n]
        L.append(f"| {NAMES[n]} | {flags} | {pct(x['L2_acc'])} | {pct(x['L2_macro_f1'])} | {f3(x['MRR'])} | {pct(x['unique_pair_L2_acc'])} |")
    L.append("\n第二阶段分支单独做 94 类直接识别：\n")
    L.append("| 分支 | L2 | F1 | MRR |\n|---|---|---|---|")
    for n, lab in (("T01", "原图全局 I2I（R12b）"), ("T06-P02G", "P02 裁剪图全局 I2I"), ("T06-P00", "P00 Uniform Patch"), ("T06", "P02 Uniform Patch")):
        x = A.get(n)
        if x:
            L.append(f"| {lab} | {pct(x['L2_acc'])} | {pct(x['L2_macro_f1'])} | {f3(x['MRR'])} |")
    L.append("\n## 比较\n")
    L.append(cmp_rows(R, ["T07-vs-T08", "T07-vs-T09"]))
    L.append(cmp_rows(R, ["T08-vs-T05", "T09-vs-T05", "T09-vs-T08", "T06-vs-T06-P00", "T06-vs-T06-P02G", "T06-P02G-vs-T01", "T06-vs-T01"], primary=False))
    (ROOT_REPORTS / "phase10b0_ablation_results.md").write_text("\n".join(L) + "\n")

    # ---------------- corrections
    L = [head(R, "Phase 10B.0：纠正与候选上限分析")]
    L.append("## 表 D\n")
    L.append("| 比较 | 都对 | 都错 | 纠正 | 破坏 | 净 | 唯一对净 | 纠正率 | 破坏率 | 条件纠正 | 正 / 负净类型数 | 最大单类型（占正净） |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, t_ in R["transitions"].items():
        u = t_["unique"]
        L.append(f"| {k} | {t_['both_correct']} | {t_['both_wrong']} | {t_['corrected']} | {t_['corrupted']} | {t_['net']:+d} | {u['net']:+d} | {pct(t_['correction_rate'])} | "
                 f"{pct(t_['corruption_rate'])} | {t_['conditional']['corrected']}/{t_['conditional']['original_wrong_gt_in_top10']} | {t_['types_positive']} / {t_['types_negative']} | "
                 f"{(t_['max_type'] or '-').replace('type:', '')}（{pct(t_['max_type_share'])}） |")
    L.append("\n## 主要比较的效应量\n")
    L.append(cmp_rows(R, list(PRIMARY)))
    cc = R["candidate_ceiling"]
    L.append("## 候选上限（F-T02 → SurgIR-MG-v1）\n")
    L.append(f"- Top-10 集合完全相同：{cc['top10_sets_identical']}；Top-10 之外完全相同：{cc['tails_identical']}；R@10 {pct(cc['R@10'][0])} → {pct(cc['R@10'][1])}，R@20 {pct(cc['R@20'][0])} → {pct(cc['R@20'][1])}。")
    L.append(f"- GT 在 F-T02 Top-10 内：{cc['gt_in_top10']} / {R['n']}；其中 F-T02 错：{cc['ft02_wrong_gt_in_top10']}；SurgIR-MG-v1 纠正了 {cc['t07_corrected_in_top10']}，破坏 {cc['t07_corrupted']}。")
    L.append(f"- 剩余候选内错误：{cc['remaining_in_candidate_errors']}；GT 不在 Top-10 的不可恢复错误：{cc['unrecoverable_gt_outside_top10']}。\n")
    L.append("## 逐类型净纠正（相对 F-T02 / R14）\n")
    for k in ("T07-vs-T05", "T07-vs-T03"):
        L.append(f"- {k}：" + "，".join(f"{t.replace('type:', '')} {v:+d}" for t, v in R["transitions"][k]["type_net"].items()))
    (ROOT_REPORTS / "phase10b0_correction_analysis.md").write_text("\n".join(L) + "\n")

    # ---------------- single view
    L = [head(R, "Phase 10B.0：单视角诊断（次要）", "单视角的每一步都从第一阶段重算，候选集合来自单视角 F-T02。")]
    L.append("## 表 E：L2\n")
    L.append("| 方法 | TopCam-only | SideView-only | 双视角 |\n|---|---|---|---|")
    for n, v in R["single_view"].items():
        L.append(f"| {NAMES[n]} | {pct(v['top'])} | {pct(v['side'])} | {pct(v['dual'])} |")
    L.append("\n## MRR\n")
    L.append("| 方法 | TopCam-only | SideView-only | 双视角 |\n|---|---|---|---|")
    for n, v in R["single_view_mrr"].items():
        L.append(f"| {NAMES[n]} | {f3(v['top'])} | {f3(v['side'])} | {f3(v['dual'])} |")
    L.append("\n## 比较（次要）\n")
    L.append(cmp_rows(R, ["T07@top-vs-T05@top", "T07@top-vs-T03@top", "T06@top-vs-T01@top", "T07@side-vs-T05@side", "T07@side-vs-T03@side", "T06@side-vs-T01@side"], primary=False))
    L.append("## 单视角纠正\n")
    L.append("| 比较 | 纠正 | 破坏 | 净 | 破坏率 |\n|---|---|---|---|---|")
    for k in ("T07@top-vs-T05@top", "T07@side-vs-T05@side"):
        t_ = R["transitions"][k]
        L.append(f"| {k} | {t_['corrected']} | {t_['corrupted']} | {t_['net']:+d} | {pct(t_['corruption_rate'])} |")
    (ROOT_REPORTS / "phase10b0_single_view_results.md").write_text("\n".join(L) + "\n")

    # ---------------- full benchmark comparison
    H = R["historical"]
    cond = {"supervised": "监督闭集（24 类训练头，dev_v2 训练）", "zero_shot_classifier": "零样本，94 类名称", "generative": "生成式 VLM，自由文本映射到 94 类",
            "direct_retrieval": "免训练检索，94 类", "retrieval_vlm": "检索 + VLM，94 类"}
    L = [head(R, "Phase 10B.0：与历史 17 组方法的比较（UFG-SIC test_v2）", "历史数字取自 `reports/benchmark_phase1_results.json`，没有重跑；SurgIR-MG-v1 用同一评价器口径计算。")]
    L.append("| ID | 方法 | 条件 | 任务训练样本 | 外部 KB | 输入 | L1 Acc | L2 Acc | L2 Macro-F1 | L1 Macro-F1 | 唯一对 L2 |\n|---|---|---|---|---|---|---|---|---|---|---|")

    def ms(v):
        m, sd = v
        return pct(m) if sd is None else f"{100 * m:.1f} ± {100 * sd:.1f}"
    for mid, h in H.items():
        L.append(f"| {mid} | {h['name']} | {cond.get(h['kind'], h['kind'])} | {"0" if h["training"] in (None, "none") else h["training"]} | {"是" if h["external_kb"] else "否"} | 双视角 | {ms(h['L1'])} | {ms(h['L2'])} | "
                 f"{ms(h['F1'])} | {ms(h['L1F1'])} | {ms(h['U'])} |")
    x = A["T07"]
    L.append(f"| **T07** | **SurgIR-MG-v1** | 免训练检索 + 局部匹配，94 类 | 0 | 是 | 双视角 | {pct(x['L1_acc'])} | **{pct(x['L2_acc'])}** | {pct(x['L2_macro_f1'])} | "
             f"{pct(x['L1_macro_f1'])} | {pct(x['unique_pair_L2_acc'])} |")
    L.append("\n- 监督方法（B01–B04）在 dev_v2 上用任务标签训练，分类头只有 24 个类型，是闭集条件；与 94 类免训练检索不是相同的识别条件，数字不能直接等同比较。")
    L.append("- B08 取受控设置（主协议）；Provider Default 只作描述性参照，未列入。B16S / B17S 是补充 3 的探索性臂。")
    L.append("- SurgIR-MG-v1 的方法是在 dev_v2 上研发选择的；test_v2 此前已用于历史评价，本表是回顾性比较。\n")
    (ROOT_REPORTS / "phase10b0_full_benchmark_comparison.md").write_text("\n".join(L) + "\n")

    # ---------------- efficiency
    ef = R["efficiency"]
    tm = ef.get("timing") or {}
    L = [head(R, "Phase 10B.0：计算成本", "Mac（Apple Silicon，MPS），float32；与历史在其他硬件上的速度不直接比较。")]
    L.append("## 表 G（每条记录，前 10 条 test 记录的中位数）\n")
    L.append("| 步骤 | 时间 |\n|---|---|")
    for k, lab in (("p02_preprocess_s", "P02 掩膜 + 裁剪（2 张查询图）"), ("p02_encode_s", "P02 编码（2 张）"), ("stage1_s", "Stage 1：R12b + T02 + F-T02（全局特征来自缓存）"),
                   ("local_top10_only_s", "局部匹配：只匹配 Top-10 候选的参考图"), ("local_full_94_s", "局部匹配：完整 94 类"), ("final_rrf_s", "最终 RRF"),
                   ("total_top10_path_s", "合计（Top-10 路径，不含原图全局编码）")):
        L.append(f"| {lab} | {tm.get(k, '-')} s |")
    L.append(f"\n峰值内存：{(tm.get('memory') or {}).get('rss_max_GiB', '-')} GiB RSS。原图全局查询特征来自冻结缓存，此处未计时。\n")
    L.append("## 整轮运行\n")
    L.append("| 运行 | 量 | 时间 |\n|---|---|---|")
    for p in ("P02", "P00"):
        e = ef.get(f"encode_{p}")
        m = ef.get(f"match_{p}")
        if e:
            L.append(f"| 编码 {p} | {e['n_query_images']} 张查询图（裁剪回退 {e['crop_fallbacks']}） | 预处理 {e['timing']['prep_s_per_image']} s / 图，编码 {e['timing']['encode_s_per_image']} s / 图 |")
        if m:
            L.append(f"| 匹配 {p}（S00，完整 94 类） | {m['pairs']} 对 | {m['seconds']} s（{m['ms_per_pair']} ms / 对） |")
        L.append(f"| 磁盘 {p} | - | {ef.get(f'disk_{p}_GiB')} GiB |")
    L.append("\n参考图 token 全部复用冻结缓存（P00：Phase 10A，P02：Phase 10A+），本轮没有重新编码参考图。\n")
    (ROOT_REPORTS / "phase10b0_efficiency.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--n-resamples", type=int, default=None)
    a = ap.parse_args()
    E = Ev(a)
    return dev_regression(E) if a.split == "dev" else test_eval(E)


if __name__ == "__main__":
    sys.exit(main())
