#!/usr/bin/env python3
"""Phase 10B.3 report tables (markdown) from reports/phase10b3_eval.json and the GT-free manifests; prose is written by hand
around these tables. Prints the tables; `--write DIR` also writes them as phase10b3_tables.md there.

  python scripts/phase10b3_reports.py [--write ../reports]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path  # noqa: E402

NAMES = {"M00": "M00 Whole ROI", "M01": "M01 固定网格", "M02": "M02 轴向几何", "M03": "M03 均匀语义部件", "M04": "M04 固定工作端",
         "M05": "M05 随机部件（精确期望）", "M06": "M06 知识引导", "F-T02 rank": "F-T02 排名", "R03 Global": "R03 Global（历史）",
         "R03 Local": "R03 Local（历史）", "H01 Local": "H01 Local（历史）", "M03-S00": "M03 + S00 token", "M04-S00": "M04 + S00 token",
         "M04-matched": "M04，每类 1 张参考图", "M03-matched": "M03，每类 1 张参考图"}


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}"


def table(E: dict, subset: str, methods: list[str]) -> str:
    t = E["tables"][subset]
    L = ["| 方法 | GT vs other（图像 / 对） | GT vs 错误 Top-1（图像 / 对） | 同家族（图像 / 对） | GT vs other，记录层面 |", "|---|---|---|---|---|"]
    for m in methods:
        if m not in t["gt_vs_other"]:
            continue
        cell = lambda mn: f"{pct(t[mn][m]['unique']['win'])}（{t[mn][m]['unique']['units']} / {t[mn][m]['unique']['pairs']}）"  # noqa: E731
        L.append(f"| {NAMES.get(m, m)} | {cell('gt_vs_other')} | {cell('gt_vs_wrong_top1')} | {cell('same_family')} | {pct(t['gt_vs_other'][m]['records']['win'])} |")
    return "\n".join(L)


def comp(E: dict, block: str) -> str:
    L = ["| 比较 | 差值（pp） | 95% CI | p | Holm p | 图像数 | 记录层面差值 |", "|---|---:|---|---:|---:|---:|---:|"]
    for k, v in E[block].items():
        if not v.get("evaluated"):
            L.append(f"| {k} | 未评价（无共同候选对） | | | | 0 | |")
            continue
        ci = f"[{v['ci95'][0] * 100:+.1f}, {v['ci95'][1] * 100:+.1f}]"
        L.append(f"| {k} | {v['diff'] * 100:+.1f} | {ci} | {v['p']:.3g} | {v.get('holm_p') if v.get('holm_p') is not None else '-'} | {v['units']} | {v['record_level_diff'] * 100:+.1f} |")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", default=None)
    a = ap.parse_args()
    E = read_json(resolve_path("reports/phase10b3_eval.json"))
    cfg = load_yaml(resolve_path("configs/phase10b3.yaml"))
    out = resolve_path(cfg["out_dir"])
    parts = read_json(out / "parts" / "manifest.json")
    tim = read_json(out / "timing.json") if (out / "timing.json").exists() else None
    methods = ["M00", "M01", "M02", "M03", "M04", "M05", "M06", "F-T02 rank", "R03 Global", "R03 Local", "H01 Local", "M03-S00", "M04-S00",
               "M04-matched"]
    s = ["## S1 各方法自身覆盖", table(E, "S1_all_own_coverage", methods), "", "## S2 全部主要方法共同可评价", table(E, "S2_common_all_methods", methods), "",
         "## S3 ≥ 2 个可用部件", table(E, "S3_ge2_parts", methods), "", "## S4 知识选择 ≠ WORKING_END", table(E, "S4_knowledge_not_working_end", methods), "",
         "## 主要比较", comp(E, "primary"), "", "## 次要比较", comp(E, "secondary"), "", f"coverage: {E['coverage']}", f"feasibility: {E['feasibility']}",
         f"evidence gate: {E['evidence_gate']}", f"bottleneck: {E['bottleneck']}", f"token control: { {k: v for k, v in E['token_control'].items() if k != 'same_pairs'} }",
         f"reference count: {E['reference_count_confounder']}", f"parts timing: {parts['timing_s']}, crops {parts['n_crops_encoded']}", f"online timing: {tim}",
         f"decision: {E['decision']}"]
    if "same_pairs" in E["token_control"]:
        sp = E["token_control"]["same_pairs"]
        s += ["", "## Token 对照（M00 / M03 / M04 / S00 都有证据的候选对）", "| 方法 | GT vs other | GT vs 错误 Top-1 | 同家族 |", "|---|---|---|---|"]
        for m, v in sp.items():
            s.append(f"| {NAMES.get(m, m)} | {pct(v['gt_vs_other']['win'])}（{v['gt_vs_other']['units']} / {v['gt_vs_other']['pairs']}） | "
                     f"{pct(v['gt_vs_wrong_top1']['win'])}（{v['gt_vs_wrong_top1']['units']}） | {pct(v['same_family']['win'])}（{v['same_family']['units']}） |")
    txt = "\n".join(s)
    print(txt)
    if a.write:
        Path(a.write, "phase10b3_tables.md").write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
