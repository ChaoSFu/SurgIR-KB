#!/usr/bin/env python3
"""Phase 10B.7 per-class report (tables generated from the frozen test evaluation) -> ../reports/phase10b7_per_class_analysis.md

  python scripts/phase10b7_reports.py     # after eval_phase10b7.py --split test
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, resolve_path  # noqa: E402

SHOW = ("C02", "C04", "C05", "C07", "C10", "C11")
NAMES = {"C02": "A00 原始 I2I", "C04": "A03 Qwen 查询", "C05": "A04 Qwen 双端", "C07": "F-T02", "C10": "C10 F-Qwen-QR", "C11": "C11 T10-Qwen-QR"}


def short(t: str) -> str:
    return t.replace("type:", "").replace("merged:", "merged:")


def main() -> int:
    R = read_json(resolve_path("reports/phase10b7_test_eval.json"))
    pc = R["per_class"]
    classes = sorted((c for c in pc["C07"] if pc["C07"][c]["support"]), key=lambda c: -pc["C07"][c]["support"])
    L = ["# Phase 10B.7：逐类分析（test_v2 TopCam-only，516 条记录）", "",
         f"> 由 `SurgIR_Bench/scripts/phase10b7_reports.py` 从冻结评价的输出生成。评价类型 {len(classes)} 个，按 GT 支持数排序。",
         "> 这些是描述性分析；逐类的数字支持数小，不做逐类的显著性检验。", "",
         "## 1. 逐类 F1（括号内为 C07 F-T02 与 C11 的 Precision / Recall）", "",
         "| 评价类型 | Support | " + " | ".join(NAMES[m] for m in SHOW) + " | C07 P / R | C11 P / R |",
         "|---|---|" + "---|" * len(SHOW) + "---|---|"]
    for c in classes:
        f = " | ".join(f"{pc[m][c]['f1']:.2f}" for m in SHOW)
        L.append(f"| {short(c)} | {pc['C07'][c]['support']} | {f} | {pc['C07'][c]['precision']:.2f} / {pc['C07'][c]['recall']:.2f} | "
                 f"{pc['C11'][c]['precision']:.2f} / {pc['C11'][c]['recall']:.2f} |")
    mf = {m: R["methods"][m]["L2_macro_f1"] for m in SHOW}
    L += ["| **Macro-F1** | 516 | " + " | ".join(f"**{mf[m]:.3f}**" for m in SHOW) + " | | |", "",
          "## 2. 预测的类别集中度", "",
          "| 方法 | 不同的预测类型数 | 归一化熵 | 前 5 个预测类型的占比 | 预测最多的类型（次数） |", "|---|---|---|---|---|"]
    conc = R["complementarity"]["prediction_concentration"]
    for m in ("GT",) + SHOW:
        x = conc[m]
        lab = "GT 分布" if m == "GT" else NAMES[m]
        L.append(f"| {lab} | {x['distinct_predicted']} | {x['normalized_entropy']:.3f} | {x['top5_share']:.3f} | "
                 + "；".join(f"{short(t)} {n}" for t, n in x["top5"][:3]) + " |")
    L += ["", "## 3. 最常见的混淆（GT → 预测，错误记录数）", ""]
    for m in ("C07", "C11", "C05", "C10"):
        conf = [(g, p, n) for g, p, n in R["confusion"][m] if g != p]
        top = sorted(conf, key=lambda z: -z[2])[:6]
        L.append(f"- **{NAMES[m]}：** " + "；".join(f"{short(g)} → {short(p)}（{n}）" for g, p, n in top))
    L += ["", "## 4. 错误的家族结构", "", "| 方法 | 错误数 | 同家族错误 | 跨家族错误 | L1 准确率 |", "|---|---|---|---|---|"]
    for m in SHOW:
        e = R["complementarity"]["errors_by_family"][m]
        L.append(f"| {NAMES[m]} | {e['wrong']} | {e['same_family']} | {e['cross_family']} | {R['methods'][m]['L1_acc']:.3f} |")
    L += ["", "## 5. Macro-F1 变化来自哪些类（F1 差，最大的增加与减少）", ""]
    for k, v in R["complementarity"]["macro_f1_sources"].items():
        gains = [x for x in v["gains"] if x[1] > 0][:5]
        losses = [x for x in v["losses"] if x[1] < 0][:5]
        L.append(f"- **{k}：** 增加 " + "；".join(f"{short(c)} {d:+.2f}" for c, d in gains) + "。减少 " + ("；".join(f"{short(c)} {d:+.2f}" for c, d in losses) or "无") + "。")
    out = Path(__file__).resolve().parents[2] / "reports" / "phase10b7_per_class_analysis.md"
    out.write_text("\n".join(L) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
