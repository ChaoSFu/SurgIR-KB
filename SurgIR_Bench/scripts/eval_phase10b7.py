#!/usr/bin/env python3
"""Phase 10B.7 evaluation side (the only Phase 10B.7 code that reads class GT; docs/phase10b7_protocol.md sections 5-8).

  python scripts/eval_phase10b7.py --split test    # Stage 3: after run_phase10b7.py features / rank / testcheck on test
  python scripts/eval_phase10b7.py --split dev     # descriptive dev numbers, refused until the test evaluation exists

test reads the test records of benchmark/ground_truth.jsonl (sha256 vs benchmark_manifest.json); dev reads dev_v2_ground_truth.jsonl
(sha256 vs its manifest). Cluster bootstrap over unique TopCam images (10,000 resamples, seed 0); sensitivity: duplicate group,
class, near-duplicate group (= unique image when the audit finds none) and the exclusion of the test records whose TopCam image
also occurs in dev_v2 (amendment A1). Primary: C10 - C07, C11 - C07 (L2; Holm over 2; practical target +3 pp).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.evaluation.paired import cluster_key  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402

CONFIG = "configs/phase10b7.yaml"
RUN = __import__("run_phase10b7")
METHODS = RUN.METHODS
EA = __import__("eval_phase10b6_trackA")              # cluster_bootstrap, corr_counts, holm (Phase 10B.6, tested)


# ---------------------------------------------------------------------------------------------------- pure helpers (tested)
def verdict(diff: float, ci: list[float], holm_p: float, target: float) -> str:
    """Protocol section 6: statistical establishment and practical size judged separately."""
    est = ci[0] > 0 and holm_p < 0.05
    if diff >= target and est:
        return "established, practically meaningful"
    if est:
        return "established, small effect"
    if diff >= target:
        return "practically meaningful trend, not established"
    if diff > 0:
        return "small positive trend, not established"
    return "no improvement"


def first_rank(ranking: list[str], gt: str, ev: dict) -> int | None:
    return next((i + 1 for i, t in enumerate(ranking) if ev.get(t, t) == gt), None)


def union_recall(ra: list[str], rb: list[str], gt: str, ev: dict, k: int) -> tuple[bool, int]:
    u = list(dict.fromkeys(ra[:k] + rb[:k]))
    return any(ev.get(t, t) == gt for t in u), len(u)


def concentration(preds: list[str]) -> dict:
    c = Counter(preds)
    p = np.array(list(c.values()), dtype=float) / len(preds)
    H = float(-(p * np.log(p)).sum())
    return {"distinct_predicted": len(c), "normalized_entropy": round(H / np.log(len(c)), 4) if len(c) > 1 else 0.0,
            "top5_share": round(float(sum(sorted(p, reverse=True)[:5])), 4), "top5": [[t, n] for t, n in c.most_common(5)]}


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--kb-root", default="..")
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(CONFIG))
    if a.split == "dev" and not resolve_path("reports/phase10b7_test_eval.json").exists():
        raise SystemExit("dev accuracy of the Phase 10B.7 methods is reported only after the test evaluation (protocol section 3)")
    if a.split == "test":
        tc = resolve_path("reports/phase10b7_testcheck.json")
        if not tc.exists() or not all(read_json(tc)["checks"].values()):
            raise SystemExit("run run_phase10b7.py testcheck first; every GT-free test check must pass before GT is read")
    out = resolve_path(cfg["out_dir"]) / a.split
    rm = read_json(out / "rank_manifest.json")
    for n, h in rm["rankings"].items():
        if sha256_file(out / "rankings" / f"{n}.jsonl") != h:
            raise SystemExit(f"ranking {n} changed after inference")
    fm = read_json(out / "features_manifest.json")
    bench = resolve_path(a.benchmark_root)
    ids = RUN.load_split(cfg, a.split)
    # ---- GT (dev-only file, or the test records of the full GT file, both sha256-checked)
    if a.split == "dev":
        gman = read_json(bench / "dev_v2_ground_truth.manifest.json")
        p = bench / "dev_v2_ground_truth.jsonl"
        if sha256_file(p) != gman["sha256"]:
            raise SystemExit("dev GT does not match its manifest")
    else:
        p = bench / "ground_truth.jsonl"
        if sha256_file(p) != read_json(bench / "benchmark_manifest.json")["files"]["ground_truth.jsonl"]["sha256"]:
            raise SystemExit("ground_truth.jsonl differs from the benchmark manifest")
    want = set(ids)
    gt = {r["sample_id"]: r for r in read_jsonl(p) if r["sample_id"] in want}
    if set(gt) != want:
        raise SystemExit("GT does not cover the split")
    tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
    ev = tax["eval_type"]
    fam = lambda t: tax["type_l1"].get(ev.get(t, t))  # noqa: E731
    gtl = {s: U.gt_labels(gt[s], tax) for s in ids}
    # ---- clusters
    from surgir_bench.local_visual_matching import inputs as IN
    q = IN.query_index(bench / "questions.jsonl", ids)
    tsha = [q["images"][r]["sha256"] for r in q["top_rows"]]
    by = {"unique_image": tsha, "duplicate_group": [cluster_key(gt[s], "duplicate_group") for s in ids], "class": [gt[s]["class_id"] for s in ids]}
    clusters = {u: defaultdict(list) for u in by}
    for unit, keys in by.items():
        for s, k in zip(ids, keys):
            clusters[unit][k].append(s)
    unique = list({k: v[0] for k, v in clusters["unique_image"].items()}.values())
    dev_ids = RUN.load_split(cfg, "dev")
    qd = IN.query_index(bench / "questions.jsonl", dev_ids)
    dev_top = {qd["images"][r]["sha256"] for r in qd["top_rows"]}
    shared = [s for s, h in zip(ids, tsha) if h in dev_top] if a.split == "test" else []
    # ---- metrics
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(out / "rankings" / f"{n}.jsonl")} for n in METHODS}
    PS = {n: EV.per_sample(rk[n], ids, gtl, tax) for n in METHODS}
    res = {"created_at": utc_now(), "split": a.split, "n_records": len(ids), "n_unique_topcam_images": len(unique),
           "records_per_image": dict(Counter(len(v) for v in clusters["unique_image"].values())),
           "n_duplicate_groups": len(clusters["duplicate_group"]), "n_classes": len(clusters["class"]), "shared_with_dev_topcam_records": shared,
           "grounding": {k: fm[k] for k in ("qwen_fallback", "qwen_fallback_rate")} | {"coverage": round(1 - fm["qwen_fallback_rate"], 4)},
           "methods": {}, "per_class": {}, "confusion": {}}
    for n in METHODS:
        sm = EV.summarize(PS[n], ids, gtl, gt, bp1tax.unit_of)
        sm["unique_image_L2_acc"] = round(float(np.mean([PS[n][s]["correct"] for s in unique])), 6)
        res["methods"][n] = sm
        m2 = U.metrics([gtl[s]["type"] for s in ids], [PS[n][s]["pred"] for s in ids])
        res["per_class"][n] = m2["per_class"]
        res["confusion"][n] = [[g, pr, c] for (g, pr), c in sorted(Counter((gtl[s]["type"], PS[n][s]["pred"]) for s in ids).items())]
    E = cfg["evaluation"]
    nres, seed, target = int(E["n_resamples"]), int(E["seed"]), float(E["practical_target_pp"]) / 100

    def comp(x: str, y: str, unit: str = "unique_image", drop: list[str] = ()) -> dict:
        keep = [s for s in ids if s not in set(drop)]
        cl = {k: [s for s in v if s in set(keep)] for k, v in clusters[unit].items()}
        cl = {k: v for k, v in cl.items() if v}
        L = EA.cluster_bootstrap({s: float(PS[x][s]["correct"]) for s in keep}, {s: float(PS[y][s]["correct"]) for s in keep}, cl, nres, seed)
        M = EA.cluster_bootstrap({s: PS[x][s]["rr"] for s in keep}, {s: PS[y][s]["rr"] for s in keep}, cl, nres, seed)
        uq = [v[0] for v in {k: v for k, v in clusters["unique_image"].items()}.values() if v[0] in set(keep)]
        return {"dL2": L, "dMRR": M, "records": EA.corr_counts({s: PS[x][s]["correct"] for s in keep}, {s: PS[y][s]["correct"] for s in keep}, keep),
                "unique_images": EA.corr_counts({s: PS[x][s]["correct"] for s in uq}, {s: PS[y][s]["correct"] for s in uq}, uq),
                "dL2_unique": round(float(np.mean([PS[x][s]["correct"] for s in uq]) - np.mean([PS[y][s]["correct"] for s in uq])), 6), "n": len(keep)}
    prim = {c: comp(*c.split("-vs-")) for c in E["primary"]}
    hp = EA.holm({k: v["dL2"]["p"] for k, v in prim.items()})
    for k in prim:
        prim[k]["holm_p"] = hp[k]
        prim[k]["verdict"] = verdict(prim[k]["dL2"]["diff"], prim[k]["dL2"]["ci95"], hp[k], target)
        prim[k]["sensitivity"] = {u: comp(*k.split("-vs-"), unit=u)["dL2"] for u in ("duplicate_group", "class")}
        prim[k]["sensitivity"]["near_duplicate_group"] = "identical to unique_image (no test near-duplicate group, Stage-0 audit)"
        if shared:
            prim[k]["sensitivity"]["exclude_shared_with_dev"] = comp(*k.split("-vs-"), drop=shared)["dL2"]
    sec = {c: comp(*c.split("-vs-")) for c in E["secondary"]}
    hs = EA.holm({k: v["dL2"]["p"] for k, v in sec.items()})
    for k in sec:
        sec[k]["holm_p_over_5"] = hs[k]
        sec[k]["verdict"] = verdict(sec[k]["dL2"]["diff"], sec[k]["dL2"]["ci95"], hs[k], target)
    res["primary"], res["secondary"] = prim, sec
    # ---- complementarity (C07 F-T02 vs C05 A04; diagnostic, no new rule)
    g = {s: gtl[s]["type"] for s in ids}
    c7 = {s: PS["C07"][s]["correct"] for s in ids}
    c5 = {s: PS["C05"][s]["correct"] for s in ids}
    comp_ = {"top1_both": sum(c7[s] and c5[s] for s in ids), "top1_only_F-T02": sum(c7[s] and not c5[s] for s in ids),
             "top1_only_A04": sum(c5[s] and not c7[s] for s in ids), "top1_neither": sum(not c7[s] and not c5[s] for s in ids),
             "oracle_top1_either_correct_DIAGNOSTIC": round(float(np.mean([c7[s] or c5[s] for s in ids])), 4)}
    for k in (5, 10):
        u = [union_recall(rk["C07"][s], rk["C05"][s], g[s], ev, k) for s in ids]
        comp_[f"union_top{k}_recall"] = round(float(np.mean([x for x, _ in u])), 4)
        comp_[f"union_top{k}_mean_size"] = round(float(np.mean([n for _, n in u])), 2)
        comp_[f"F-T02_top{k}_recall"] = res["methods"]["C07"][f"R@{k}"]
        comp_[f"A04_top{k}_recall"] = res["methods"]["C05"][f"R@{k}"]
    comp_["gt_missing_in_F-T02_top10_but_in_A04_top10"] = sum((first_rank(rk["C07"][s], g[s], ev) or 99) > 10 and (first_rank(rk["C05"][s], g[s], ev) or 99) <= 10 for s in ids)
    comp_["gt_in_A04_top10_but_missing_in_F-T02_top10_reverse"] = sum((first_rank(rk["C05"][s], g[s], ev) or 99) > 10 and (first_rank(rk["C07"][s], g[s], ev) or 99) <= 10 for s in ids)
    Z = np.load(out / "type_scores.npz")
    tpos = {t: j for j, t in enumerate(Z["types"].tolist())}
    r2u = RUN.unique_images([q["images"][r] for r in q["top_rows"]])[1]
    wins, top1_in10 = [], []
    for i, s in enumerate(ids):
        head = rk["C07"][s][:10]
        gts = [t for t in head if ev.get(t, t) == g[s]]
        if not gts:
            continue
        sc = Z["A04"][r2u[i]]
        gr = gts[0]
        others = [t for t in head if ev.get(t, t) != g[s]]
        wins.append(np.mean([1.0 if sc[tpos[gr]] > sc[tpos[t]] else (0.5 if sc[tpos[gr]] == sc[tpos[t]] else 0.0) for t in others]) if others else 1.0)
        top1_in10.append(max(head, key=lambda t: sc[tpos[t]]) in gts)
    comp_["A04_within_F-T02_top10"] = {"records_with_gt_in_top10": len(wins), "gt_vs_other_win_rate": round(float(np.mean(wins)), 4),
                                       "A04_top1_within_top10_accuracy": round(float(np.mean(top1_in10)), 4)}
    errs = {}
    for n in METHODS:
        wrong = [s for s in ids if not PS[n][s]["correct"]]
        errs[n] = {"wrong": len(wrong), "same_family": sum(fam(PS[n][s]["pred"]) == tax["type_l1"].get(g[s]) for s in wrong),
                   "cross_family": sum(fam(PS[n][s]["pred"]) != tax["type_l1"].get(g[s]) for s in wrong)}
    comp_["errors_by_family"] = errs
    comp_["prediction_concentration"] = {n: concentration([PS[n][s]["pred"] for s in ids]) for n in METHODS} | {"GT": concentration([g[s] for s in ids])}
    f1d = lambda x, y: sorted(((c, round(res["per_class"][x][c]["f1"] - res["per_class"][y][c]["f1"], 4)) for c in res["per_class"][x]), key=lambda z: -z[1])  # noqa: E731
    comp_["macro_f1_sources"] = {k: {"gains": d[:8], "losses": d[-8:][::-1]} for k, d in (("C05-vs-C02", f1d("C05", "C02")), ("C10-vs-C07", f1d("C10", "C07")),
                                                                                          ("C11-vs-C07", f1d("C11", "C07")))}
    res["complementarity"] = comp_
    # ---- latency (online per query: Qwen grounding on the server + Mac R03 / encode; offline: 10B.6 reference grounding)
    rows = fm["rows"]
    new = [x["qwen_latency_ms"] for x in rows if not x["qwen_cache_hit"] and x["qwen_latency_ms"]]
    ref = read_json(resolve_path(cfg["reference_grounding"]["references_manifest"]["path"]))["latency"]
    res["latency"] = {"online_qwen_ms_median": round(float(np.median(new)), 1) if new else None, "online_qwen_new_calls": len(new),
                      "online_mac_encode_ms_median": round(float(np.median([x["mac_encode3_ms"] for x in rows])), 1),
                      "online_mac_r03_ms_median": round(float(np.median([x["mac_r03_ms"] for x in rows])), 1),
                      "offline_reference_grounding": {"calls": ref["qwen_new_calls"] + ref["cache_hits"], "qwen_ms_median": round(ref["qwen_ms_median"], 1)}}
    res["per_image"] = {s: {"rank": {n: PS[n][s]["rank"] for n in METHODS}, "gt": g[s]} for s in unique}
    write_json(resolve_path(f"reports/phase10b7_{a.split}_eval.json"), res)
    print({n: (res["methods"][n]["L2_acc"], res["methods"][n]["L2_macro_f1"], res["methods"][n]["MRR"]) for n in METHODS})
    print({k: (v["dL2"]["diff"], v["dL2"]["ci95"], v["holm_p"], v["verdict"]) for k, v in prim.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
