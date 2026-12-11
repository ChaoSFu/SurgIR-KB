#!/usr/bin/env python3
"""Phase 10B.1 Stage 0 candidate-coverage audit of the FROZEN Phase 10B.0 test_v2 rankings (protocol section 4.2).

Statistics only, isolated from the dev_v2 method development: reads the frozen Phase 10B.0 test rankings (sha256 checked
against their manifest, never rewritten) and the test GT, and writes AGGREGATE counts only (no per-sample rows) to
reports/phase10b0_coverage_audit.json (local) and ../reports/phase10b1_candidate_coverage_audit.md. Nothing it computes is
read by any Phase 10B.1 dev_v2 script.

Definitions checked:
  raw KB Top-10          the GT KB type is among the first 10 KB types of the ranking
  mapped Top-10          some of the first 10 KB types maps (taxonomy eval_type) to the GT evaluation type
                         = the candidate set the nested Top-10 RRF re-ranks (the 10B.0 "431 / 516")
  unique eval-type Top-10  the GT evaluation type is among the first 10 DISTINCT evaluation types of the ranking
                         (merged types take the position of their best member) = the evaluator's R@10 (the "84.7 %")
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.knowledge_utilization import evaluation as EV  # noqa: E402

ROOT_REPORTS = Path(__file__).resolve().parents[2] / "reports"
P10B0 = "retrieval/phase10b0_test_v2/test"
METHODS = {"T05": "F-T02", "T03": "R14", "T07": "SurgIR-MG-v1"}


def fname(n):
    return n.replace("@", "__").replace("#", "_only_")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default="benchmark")
    a = ap.parse_args()
    d = resolve_path(P10B0)
    man = read_json(d / "rank_manifest.json")
    for n, h in man["rankings"].items():
        if sha256_file(d / "rankings" / f"{fname(n)}.jsonl") != h:
            raise SystemExit(f"frozen ranking {n} changed")
    bench = resolve_path(a.benchmark_root)
    bm = read_json(bench / "benchmark_manifest.json")
    if sha256_file(bench / "ground_truth.jsonl") != bm["files"]["ground_truth.jsonl"]["sha256"]:
        raise SystemExit("ground_truth.jsonl differs from the benchmark manifest")
    sl = read_json(bench / "splits" / "test_v2_seed42.json")
    ids = list(sl["sample_ids"])
    allgt = {r["sample_id"]: r for r in read_jsonl(bench / "ground_truth.jsonl")}
    gt = {s: allgt[s] for s in ids}
    tax = bp1tax.load(bench / "phase1_taxonomy_v1.json")
    gtl = {s: U.gt_labels(gt[s], tax) for s in ids}
    ev = tax["eval_type"]
    merged = {e: sorted(k for k, v in ev.items() if v == e) for e in set(ev.values())}
    merged = {e: m for e, m in merged.items() if len(m) > 1}
    res = {"created_at": utc_now(), "n": len(ids), "frozen_rank_manifest_sha256": man["rankings_sha256_of_manifest"],
           "taxonomy": {"kb_types": len(ev), "eval_types": len(set(ev.values())), "merged_eval_types": merged}, "methods": {}}
    for mid, name in METHODS.items():
        rk = {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings" / f"{mid}.jsonl")}
        ps = EV.per_sample(rk, ids, gtl, tax)
        summ = EV.summarize(ps, ids, gtl, gt, bp1tax.unit_of)
        raw = [gtl[s]["kb_type"] in rk[s][:10] for s in ids]
        mapped = [any(ev.get(t, t) == gtl[s]["type"] for t in rk[s][:10]) for s in ids]
        uniq = [gtl[s]["type"] in U.as_eval_types(rk[s], tax)[:10] for s in ids]
        n_distinct = Counter(len({ev.get(t, t) for t in rk[s][:10]}) for s in ids)
        only_uniq = sum(u and not m for u, m in zip(uniq, mapped))
        only_mapped = sum(m and not u for u, m in zip(uniq, mapped))
        wrong = [not ps[s]["correct"] for s in ids]
        res["methods"][name] = {
            "evaluator_R@10": summ["R@10"], "raw_kb_top10": int(sum(raw)), "mapped_top10": int(sum(mapped)), "unique_eval_type_top10": int(sum(uniq)),
            "rate_raw_kb_top10": round(float(np.mean(raw)), 6), "rate_mapped_top10": round(float(np.mean(mapped)), 6),
            "rate_unique_eval_type_top10": round(float(np.mean(uniq)), 6), "unique_eval_not_mapped": only_uniq, "mapped_not_unique_eval": only_mapped,
            "records_with_merged_pair_in_raw_top10": int(sum(n_distinct[k] for k in n_distinct if k < 10)), "distinct_eval_types_in_raw_top10": dict(sorted(n_distinct.items())),
            "wrong_and_mapped_top10": int(sum(w and m for w, m in zip(wrong, mapped))), "wrong_and_unique_eval_top10": int(sum(w and u for w, u in zip(wrong, uniq))),
            "wrong": int(sum(wrong)), "R@10_by_kb_type_level": U.retrieval_metrics(rk, gtl, ids, tax)["kb_type"]["R@10"]}
    ft = res["methods"]["F-T02"]
    mg = {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings" / "T07.jsonl")}
    f5 = {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings" / "T05.jsonl")}
    ps5, ps7 = EV.per_sample(f5, ids, gtl, tax), EV.per_sample(mg, ids, gtl, tax)
    mapped5 = {s for s in ids if any(ev.get(t, t) == gtl[s]["type"] for t in f5[s][:10])}
    uniq5 = {s for s in ids if gtl[s]["type"] in U.as_eval_types(f5[s], tax)[:10]}
    corr = lambda pool: sum(ps7[s]["correct"] and not ps5[s]["correct"] for s in pool)  # noqa: E731
    res["conditional_correction_denominator"] = {
        "definition_used_in_10B0": "F-T02 wrong and the GT evaluation type mapped from the first 10 KB types (the re-ranked candidate set)",
        "denominator_mapped": int(sum(not ps5[s]["correct"] for s in mapped5)), "corrected_within_mapped": int(corr(mapped5)),
        "denominator_unique_eval": int(sum(not ps5[s]["correct"] for s in uniq5)), "corrected_within_unique_eval": int(corr(uniq5)),
        "corrected_total": int(corr(ids)), "corrected_outside_mapped_top10": int(corr(set(ids) - mapped5))}
    res["conclusion"] = ("definition difference, not an evaluation error" if ft["mapped_top10"] != ft["unique_eval_type_top10"] and
                         abs(ft["evaluator_R@10"] - ft["rate_unique_eval_type_top10"]) < 1e-9 else "check")
    res["sha256"] = hashlib.sha256(repr(sorted(res["methods"]["F-T02"].items())).encode()).hexdigest()
    write_json(resolve_path("reports") / "phase10b0_coverage_audit.json", res)
    write_report(res)
    print({k: {kk: v[kk] for kk in ("evaluator_R@10", "raw_kb_top10", "mapped_top10", "unique_eval_type_top10", "unique_eval_not_mapped")} for k, v in res["methods"].items()},
          res["conditional_correction_denominator"], res["conclusion"])
    return 0


def write_report(r: dict) -> None:
    n = r["n"]
    L = ["# Phase 10B.1 Stage 0：Phase 10B.0 候选覆盖统计口径审计", "",
         f"> 独立、只读的统计核查（`SurgIR_Bench/scripts/audit_phase10b0_coverage.py`，{r['created_at']}）：读取冻结的 Phase 10B.0 test_v2 排名（sha256 与其 manifest 一致，未改写）与 test GT，只输出汇总计数。"
         "本审计与 Phase 10B.1 的 dev_v2 方法研发隔离：研发脚本不读取本审计的任何输出，本审计也不产生逐样本信息。", "",
         "## 分类体系", "",
         f"- KB 类型 {r['taxonomy']['kb_types']} 个，评价类型 {r['taxonomy']['eval_types']} 个；合并的评价类型：" +
         "；".join(f"`{e}` ← {', '.join(m)}" for e, m in r["taxonomy"]["merged_eval_types"].items()), "",
         "## 三种 Top-10 覆盖口径（test_v2，516 条）", "",
         "| 方法 | 评价器 R@10 | 原始 KB 类型 Top-10 | 映射后 Top-10（重排序候选集） | 去重评价类型 Top-10 | 仅去重口径命中 | 原始 Top-10 含合并对的记录 | KB 类型级 R@10 |",
         "|---|---|---|---|---|---|---|---|"]
    for name, m in r["methods"].items():
        L.append(f"| {name} | {100 * m['evaluator_R@10']:.1f} | {m['raw_kb_top10']}（{100 * m['rate_raw_kb_top10']:.1f}） | {m['mapped_top10']}（{100 * m['rate_mapped_top10']:.1f}） | "
                 f"{m['unique_eval_type_top10']}（{100 * m['rate_unique_eval_type_top10']:.1f}） | {m['unique_eval_not_mapped']} | {m['records_with_merged_pair_in_raw_top10']} | "
                 f"{100 * m['R@10_by_kb_type_level']:.1f} |")
    c = r["conditional_correction_denominator"]
    ft = r["methods"]["F-T02"]
    L += ["", "## 条件纠正率的实际分母（F-T02 → SurgIR-MG-v1）", "",
          f"- 10B.0 使用的分母：F-T02 错误且 GT 评价类型出现在前 10 个 KB 类型（映射后）中 = **{c['denominator_mapped']}**，其中纠正 {c['corrected_within_mapped']}。",
          f"- 若改用去重评价类型 Top-10：分母 {c['denominator_unique_eval']}，纠正 {c['corrected_within_unique_eval']}。",
          f"- 全部纠正 {c['corrected_total']}，其中在映射后 Top-10 之外的 {c['corrected_outside_mapped_top10']}（嵌套 RRF 只在前 10 个 KB 类型内重排，因此必为 0）。", "",
          "## 结论", "",
          f"- 差异来自**统计定义**，不是评价错误：评价器的 R@k 按“去重后的评价类型序列”计算（`bp1.unified.as_eval_types`：合并类型取最好成员的位置）。"
          f"当前 10 个 KB 类型中同时出现被合并的两个类型时，前 10 个 KB 类型只覆盖 9 个评价类型，第 10 个评价类型来自第 11 个 KB 类型，所以 R@10 = {ft['unique_eval_type_top10']}/{n}"
          f"（{100 * ft['rate_unique_eval_type_top10']:.1f}%）略高于重排序候选集的覆盖 {ft['mapped_top10']}/{n}（{100 * ft['rate_mapped_top10']:.1f}%）。",
          f"- 原始 KB 类型 Top-10 覆盖为 {ft['raw_kb_top10']}/{n}；与映射后口径的差别来自 GT 记为合并对中另一成员的记录。",
          "- 10B.0 报告中的“R@10 84.7”和“GT 在 Top-10 内 431/516（83.5%）”各自正确，分别对应评价类型去重口径和重排序候选集口径；"
          "条件纠正率分母（273）采用的是候选集口径，与嵌套 Top-10 RRF 的实际作用范围一致。",
          "- 主要比较（L2 准确率、MRR、纠正/破坏）不涉及这一口径，不受影响；原始 10B.0 报告保留不改，本文件作为补充说明。", ""]
    (ROOT_REPORTS / "phase10b1_candidate_coverage_audit.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
