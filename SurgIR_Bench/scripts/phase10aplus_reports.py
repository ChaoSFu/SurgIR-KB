"""Phase 10A+ committed reports (aggregate tables only, no per-sample GT): ../reports/phase10aplus_*.md.
Called by phase10aplus_eval.py once the chain is complete; the final summary is written by hand from these tables."""
from __future__ import annotations

from pathlib import Path

from surgir_bench.common import read_json

STATUS_NA = "GATE_NOT_PASSED"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def sgn(x, scale=100, d=1):
    return "-" if x is None else f"{scale * x:+.{d}f}"


def ci(c, key="dL2_ci_dup", scale=100):
    lo, hi = c[key]
    return f"[{scale * lo:+.1f}, {scale * hi:+.1f}]"


def head(R, title, extra=""):
    return (f"# {title}\n\n> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。"
            f"由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（{R['created_at'][:19]}Z，bootstrap {R['n_resamples']} 次）。"
            f"协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。{extra}\n")


def s(R, n, k="L2_acc"):
    x = R["summaries"].get(n)
    return None if x is None else x[k]


def tr_cells(R, n):
    t = R["transitions"].get(n)
    if not t:
        return "- | - | - | - | -"
    u = t.get("unique", {})
    return (f"{t['corrected']} | {t['corrupted']} | {t['net']:+d} | {u.get('net', 0):+d} | {pct(t['corruption_rate'])} | "
            f"{t['conditional']['corrected']}/{t['conditional']['original_wrong_gt_in_top10']}")


def write_all(R: dict, E, root: Path) -> None:
    root.mkdir(exist_ok=True)
    w = {"baseline_audit": audit_md, "fusion_results": fusion_md, "view_analysis": views_md, "preprocessing_results": prep_md,
         "foreground_results": fg_md, "correspondence_results": corr_md, "candidate_contrast_results": cclm_md, "final_ablation": ablation_md,
         "efficiency": eff_md}
    for name, fn in w.items():
        (root / f"phase10aplus_{name}.md").write_text(fn(R, E))


# ---------------------------------------------------------------------------------------------------- audit
def audit_md(R, E):
    d = E.d
    st0 = read_json(d / "audit" / "stage0.json")
    fin = d / "audit" / "stage0_final.json"
    stf = read_json(fin) if fin.exists() else None
    rm = read_json(d / "rank_manifest.json")
    p0 = read_json(d / "prep_P00" / "manifest.json")
    L = [head(R, "Phase 10A+ Stage 0：审计与冻结基线复现")]
    fp = st0["fingerprints"]
    L.append("## 1. 冻结资产\n")
    L.append("| 资产 | 指纹 | 与 Phase 10A 审计一致 |\n|---|---|---|")
    L.append(f"| KB v1 | `{fp['kb_v1']['sha256'][:12]}…`（{fp['kb_v1']['n_files']} 个文件） | {st0['checks']['kb_v1_equals_phase10a']} |")
    L.append(f"| FineG KB v1 | `{fp['fineg_kb_v1']['content_hash'][:12]}…`，{fp['fineg_kb_v1']['n_refs']} 张参考图，{fp['fineg_kb_v1']['n_types']} 个类型 | {st0['checks']['fineg_kb_v1_equals_phase10a']} |")
    L.append(f"| R12b 参考缓存 | key `{fp['r12b_reference_cache']['key']}`，npz `{fp['r12b_reference_cache']['npz_sha256'][:12]}…` | {st0['checks']['r12b_cache_equals_phase10a']} |")
    L.append(f"| R13 文本缓存 | key `{fp['r13_text_cache']['key']}`，npz `{fp['r13_text_cache']['npz_sha256'][:12]}…` | {st0['checks']['r13_cache_equals_phase10a']} |")
    L.append(f"| dev_v2 列表 | `{fp['dev_v2_list']['sha256'][:12]}…`，{fp['dev_v2_list']['n']} 条 | {st0['checks']['dev_list_equals_phase10a']} |")
    L.append(f"| Phase 10A pair 分数 | `{fp['phase10a']['pairs_sha256'][:12]}…`（与其 manifest 一致：{st0['checks']['phase10a_pairs_match_manifest']}） | - |")
    L.append(f"| Phase 10A 类型分数 | `{fp['phase10a']['type_scores_sha256'][:12]}…` | - |\n")
    L.append("## 2. 排序复现（推理侧，不读 GT）\n")
    L.append("| 检查 | 结果 |\n|---|---|")
    for k, v in st0["checks"].items():
        L.append(f"| `{k}` | {v} |")
    for k, v in rm["checks"].items():
        L.append(f"| `rank:{k}` | {v} |")
    for k, v in p0["checks"].items():
        L.append(f"| `prepare P00:{k}` | {v} |")
    L.append("")
    L.append("- 新引擎用 P00 原生缓存重算 S00（Uniform）和 M01（冻结 Hard Mask）：与 `pairs.npz` 的最大绝对差分别为 "
             f"{R['engine_diff_S00']:.2e} 与 {R['engine_diff_M01']:.2e}，排序完全一致。正式结果中 M00 / M01 使用冻结的 `pairs.npz`。")
    L.append("- 修订 A1（评分前）：Phase 10A 在 15 张参考图上存在恰好 0.25 的 Patch 前景比例。新的通用面积公式与 Phase 10A 函数的浮点舍入不同，"
             "使这些 Patch 落在阈值另一侧。无 Padding 时改为直接调用 Phase 10A 的 `patch_ratio`，P00 的 keep 因此逐位一致。\n")
    L.append("## 3. 指标复现（评价侧）\n")
    L.append("| 方法 | Phase 10A L2 / F1 / MRR | 本轮 L2 / F1 / MRR | 一致 |\n|---|---|---|---|")
    for n, v in R["stage0_metric_reproduction"].items():
        a, b = v["phase10a"], v["now"]
        L.append(f"| {n} | {pct(a['L2_acc'])} / {pct(a['L2_macro_f1'])} / {f3(a['MRR'])} | {pct(b['L2_acc'])} / {pct(b['L2_macro_f1'])} / {f3(b['MRR'])} | {v['equal']} |")
    L.append("")
    L.append("## 4. 缓存完整性与测试\n")
    if stf:
        L.append(f"- 结束时重新计算 Phase 10A 缓存（{stf['phase10a_cache_files']['now']} 个文件）与 Phase 8 缓存（{stf['phase8_cache_files']['now']} 个文件）的 sha256："
                 f"与开始前的快照{'完全一致' if stf['checks']['phase10a_cache_unchanged'] and stf['checks']['phase8_cache_unchanged'] else '**不一致**'}。")
    L.append(f"- 新增测试 `tests/test_phase10aplus.py`：{R.get('tests', {}).get('new', '见最终总结')}。")
    L.append(f"- Phase 10A 测试与全量回归：{R.get('tests', {}).get('regression', '见最终总结')}。")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- Stage 1
def fusion_md(R, E):
    L = [head(R, "Phase 10A+ Stage 1：强基线上的局部融合", "融合规则与 Phase 10A L08 相同（候选 Top-10 内 RRF，k = 60）。")]
    L.append("## 表 A：强基线融合\n")
    L.append("| 生成器 | 原始 L2 | R@10（GT 覆盖） | Uniform RRF | Foreground RRF | Δ U / F | Macro-F1 原 / U / F | MRR 原 / U / F |\n|---|---|---|---|---|---|---|---|")
    for cid, gen in (("C00", "L00"), ("C01", "L01"), ("C02", "L02"), ("C03", "R13"), ("C04", "K00")):
        u, f = f"{cid}-U", f"{cid}-F"
        L.append(f"| {GEN_NAME[gen]} | {pct(s(R, gen))} | {pct(s(R, gen, 'R@10'))} | {pct(s(R, u))} | {pct(s(R, f))} | "
                 f"{sgn(s(R, u) - s(R, gen))} / {sgn(s(R, f) - s(R, gen))} | {pct(s(R, gen, 'L2_macro_f1'))} / {pct(s(R, u, 'L2_macro_f1'))} / {pct(s(R, f, 'L2_macro_f1'))} | "
                 f"{f3(s(R, gen, 'MRR'))} / {f3(s(R, u, 'MRR'))} / {f3(s(R, f, 'MRR'))} |")
    L.append("\n## 转移统计（相对各自生成器）\n")
    L.append("| 方法 | 纠正 | 破坏 | 净 | 唯一对净 | 破坏率 | 条件纠正 | 最大单类型占比 |\n|---|---|---|---|---|---|---|---|")
    for n in ("C00-U", "C00-F", "C01-U", "C01-F", "C02-U", "C02-F", "C03-U", "C03-F", "C04-U", "C04-F", "C05", "C06-U", "C06-F", "C07"):
        t = R["transitions"].get(n, {})
        L.append(f"| {n} | {tr_cells(R, n)} | {pct(t.get('max_type_share'))}（{t.get('max_type') or '-'}） |")
    L.append("\n## 重复视觉证据控制\n")
    L.append("| 方法 | L2 | Macro-F1 | MRR | R@1 / 3 / 5 / 10 |\n|---|---|---|---|---|")
    for n, lab in (("L00", "R14"), ("C05", "C05 R14 + Global I2I（嵌套）"), ("C00-U", "C00-U R14 + Uniform"), ("C00-F", "C00-F R14 + Foreground"),
                   ("C06-U", "C06-U 直接三分支 I2I + I2T + Uniform"), ("C06-F", "C06-F 直接三分支 I2I + I2T + Foreground"), ("C07", "C07 I2I + I2T + I2I（控制）")):
        L.append(f"| {lab} | {pct(s(R, n))} | {pct(s(R, n, 'L2_macro_f1'))} | {f3(s(R, n, 'MRR'))} | "
                 f"{pct(s(R, n, 'R@1'))} / {pct(s(R, n, 'R@3'))} / {pct(s(R, n, 'R@5'))} / {pct(s(R, n, 'R@10'))} |")
    L.append("\n## 比较\n")
    L.append(cmp_table(R, ["H1", "H2"], ["C01-U-vs-L01", "C01-F-vs-L01", "C02-U-vs-L02", "C03-U-vs-R13", "C03-F-vs-R13", "C04-U-vs-K00", "C04-F-vs-K00",
                                         "C05-vs-L00", "C00-U-vs-C05", "C06-U-vs-C07", "C06-F-vs-C07", "C06-U-vs-C00-U", "C06-F-vs-C00-F", "C07-vs-L00"]))
    return "\n".join(L) + "\n"


GEN_NAME = {"L00": "R14", "L01": "Name + Alias RRF（F-T02）", "L02": "F-A07", "R13": "R13（I2T）", "K00": "SigLIP2 zero-shot（K00）"}


def cmp_table(R, prim: list[str], sec: list[str]) -> str:
    L = ["| 比较 | 类型 | ΔL2 [95% CI dup] | ΔMRR [CI] | ΔF1 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for h in prim:
        c = R["primary"].get(h)
        if not c:
            L.append(f"| {h} | primary | NOT_EVALUATED | | | | | | | |")
            continue
        L.append(f"| {h}: {c['new']} vs {c['ref']} | primary | {sgn(c['dL2'])} {ci(c)} | {sgn(c['dMRR'], 1, 3)} [{c['dMRR_ci_dup'][0]:+.3f}, {c['dMRR_ci_dup'][1]:+.3f}] | "
                 f"{sgn(c['dF1'])} | {c['gained']} / {c['lost']} | {c['unique_gained']} / {c['unique_lost']} | {f3(c['p_mcnemar'])} | {f3(c['holm_p'])} | {c['level']} |")
    for k in sec:
        c = R["secondary"].get(k)
        if not c:
            continue
        L.append(f"| {k} | secondary | {sgn(c['dL2'])} {ci(c)} | {sgn(c['dMRR'], 1, 3)} [{c['dMRR_ci_dup'][0]:+.3f}, {c['dMRR_ci_dup'][1]:+.3f}] | {sgn(c['dF1'])} | {c['gained']} / {c['lost']} | "
                 f"{c['unique_gained']} / {c['unique_lost']} | {f3(c['p_mcnemar'])} | - | {c['level']} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- Stage 2
def views_md(R, E):
    V = R["views"]
    L = [head(R, "Phase 10A+ Stage 2：双视角聚合诊断")]
    L.append("## 表 B：视角聚合（完整 94 类）\n")
    L.append("| 表示 | 聚合 | TopCam | SideView | 双视角 L2 | MRR | Macro-F1 | 两个单视角都错但双视角对 | 双视角破坏单视角正确 |\n|---|---|---|---|---|---|---|---|---|")
    for tag, lab in (("G", "Global I2I"), ("U", "Uniform Patch"), ("F", "Foreground Patch")):
        o = V[tag]
        for v, x in o["dual"].items():
            L.append(f"| {lab} | {v} | {pct(o['single']['top'])} | {pct(o['single']['side'])} | {pct(x['L2'])} | {f3(x['MRR'])} | {pct(x['F1'])} | "
                     f"{x['both_single_wrong_dual_correct']} | {x['dual_breaks_single_correct']} |")
    L.append("\n## 单视角四格表与 GT 名次\n")
    L.append("| 表示 | 两视角都对 | 仅 TopCam 对 | 仅 SideView 对 | 都错 | GT 名次中位数 Top / Side | R@10 Top / Side |\n|---|---|---|---|---|---|---|")
    for tag, lab in (("G", "Global I2I"), ("U", "Uniform Patch"), ("F", "Foreground Patch")):
        o = V[tag]
        fc = o["four_cell"]
        L.append(f"| {lab} | {fc['both_correct']} | {fc['top_only']} | {fc['side_only']} | {fc['both_wrong']} | "
                 f"{o['gt_rank']['top']['median']:.0f} / {o['gt_rank']['side']['median']:.0f} | {pct(o['gt_rank']['top']['top10'])} / {pct(o['gt_rank']['side']['top10'])} |")
    L.append("\n## SideView 的作用（TopCam 错、V00 双视角对的记录）\n")
    L.append("| 表示 | n | SideView 自身排第 1（正向证据） | SideView 把 TopCam 干扰项排在 GT 之后（抑制） | 仅分数叠加 | SideView 中 GT 名次中位数 | 干扰项名次中位数 |\n|---|---|---|---|---|---|---|")
    for tag, lab in (("G", "Global I2I"), ("U", "Uniform Patch"), ("F", "Foreground Patch")):
        r = V[tag]["side_role_when_top_wrong_dual_right"]
        L.append(f"| {lab} | {r['n']} | {r.get('positive_evidence', 0)} | {r.get('suppresses_distractor', 0)} | {r.get('score_sum_only', 0)} | "
                 f"{r['side_rank_gt_median']} | {r['side_rank_distractor_median']} |")
    L.append("\n## 无标签统计\n")
    L.append("| 表示 | 类型分数方差中位数 Top / Side | 两视角 Spearman 中位数 | 双视角 Top-1 同一参考图 / 产品 / 厂商 | GT 类型同一参考图（评价侧） | 参考图数量与平均分数的 Spearman Top / Side |\n|---|---|---|---|---|---|")
    for tag, lab in (("G", "Global I2I"), ("U", "Uniform Patch"), ("F", "Foreground Patch")):
        x = V[tag].get("label_free")
        if not x:
            continue
        L.append(f"| {lab} | {x['var_top_median']:.2e} / {x['var_side_median']:.2e} | {x['spearman_median']:.3f} | {pct(x['same_ref_dual_top1'])} / "
                 f"{pct(x['same_product_dual_top1'])} / {pct(x['same_vendor_dual_top1'])} | {pct(V[tag]['same_ref_gt_type'])} | "
                 f"{x['refs_per_type_vs_top_score']:+.3f} / {x['refs_per_type_vs_side_score']:+.3f} |")
    L.append("\n## R14 Top-10 内的次要诊断\n")
    L.append("| 表示 | 聚合 | 局部单独重排 L2 | R14 + V RRF L2 | 融合 纠正 / 破坏 |\n|---|---|---|---|---|")
    for tag, lab in (("G", "Global I2I"), ("U", "Uniform Patch"), ("F", "Foreground Patch")):
        for v in ("V00", "V01", "V02", "V03", "V04"):
            t = R["transitions"].get(f"RRF-R14-{v}-{tag}", {})
            L.append(f"| {lab} | {v} | {pct(s(R, f'RR-R14-{v}-{tag}'))} | {pct(s(R, f'RRF-R14-{v}-{tag}'))} | {t.get('corrected', '-')} / {t.get('corrupted', '-')} |")
    L.append("\n## 比较（相对 V00，次要）\n")
    L.append(cmp_table(R, [], [f"{v}-{t}-vs-V00-{t}" for t in ("G", "U", "F") for v in ("V01", "V02", "V03", "V04")]))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- Stage 3
def prep_md(R, E):
    L = [head(R, "Phase 10A+ Stage 3：保持几何形态的预处理")]
    L.append("查询图像均为 1000 × 1000，因此 P01 只改变参考图；P02 / P03 的裁剪才改变查询图像。\n")
    L.append("## 表 C：预处理\n")
    L.append("| 预处理 | Global L2 | Local L2 | Local − Global | Local Macro-F1 | Local MRR | Global TopCam / Side | Local TopCam / Side |\n|---|---|---|---|---|---|---|---|")
    for p, g, u in (("P00", "L03", "L04"), ("P01", "P01-G", "P01-U"), ("P02", "P02-G", "P02-U"), ("P03", "P03-G", "P03-U")):
        if s(R, u) is None:
            L.append(f"| {p} | NOT_EVALUATED | | | | | | |")
            continue
        L.append(f"| {p} | {pct(s(R, g))} | {pct(s(R, u))} | {sgn(s(R, u) - s(R, g))} | {pct(s(R, u, 'L2_macro_f1'))} | {f3(s(R, u, 'MRR'))} | "
                 f"{pct(s(R, g + '@top'))} / {pct(s(R, g + '@side'))} | {pct(s(R, u + '@top'))} / {pct(s(R, u + '@side'))} |")
    L.append("\n## 模块进入规则（相对 P00 Uniform = L04）\n")
    L.append(entry_table(R, ["P01-U", "P02-U", "P03-U"]))
    L.append(f"选择结果：P* = **{R['selection']['P_star']}**。\n")
    L.append("## 预处理统计（无标签）\n")
    L.append("| 预处理 | 图像 | 长宽比失真中位数 / P90 | 失真 > 2:1 | 输入中前景占比中位数 | 有效 Patch 中位数 | Padding Patch 中位数 | 裁剪回退率 |\n|---|---|---|---|---|---|---|---|")
    for p, o in R["preprocessing_stats"].items():
        for side in ("query_topCam", "query_sideView", "reference"):
            x = o[side]
            L.append(f"| {p} | {side} | {x['aspect_distortion_median']:.2f} / {x['aspect_distortion_p90']:.2f} | {pct(x['share_distortion_gt_2'])} | "
                     f"{pct(x['fg_share_input_median'])} | {x['valid_patches_median']:.0f} | {x['padding_patches_median']:.0f} | {pct(x['crop_fallback_rate'])} |")
    L.append("\n## 比较\n")
    L.append(cmp_table(R, ["H3"], ["P01-G-vs-L03", "P02-G-vs-L03", "P03-G-vs-L03", "P02-U-vs-L04", "P03-U-vs-L04", "P03-U-vs-P02-U", "P03-G-vs-P02-G",
                                   "P01-U-vs-P01-G", "P02-U-vs-P02-G", "P03-U-vs-P03-G", "L04-vs-L03"]))
    L.append("前景与 Safe ROI 属于 UFG-SIC 专用的预处理（蓝色托盘、亮度阈值），不代表 HOSPI 跨域能力；保持长宽比是通用的几何预处理。"
             "固定尺寸 SigLIP2 的 Transformer 与 pooling 仍然能感知 Padding，排除 Padding token 不等于模型内部不受 Padding 影响。\n")
    return "\n".join(L) + "\n"


def entry_table(R, names: list[str]) -> str:
    L = ["| 候选 | 父方法 | ΔL2 | ΔMRR | ΔF1 | 唯一对净 | 净纠正类型数 | E1 | E2 | E3 | E4 | E5 | 通过 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        e = R["entries"].get(n)
        if not e or e.get("status") != "evaluated":
            L.append(f"| {n} | - | {e.get('status', STATUS_NA) if e else STATUS_NA} | | | | | | | | | | |")
            continue
        L.append(f"| {n} | {e['ref']} | {sgn(e['dL2'])} | {sgn(e['dMRR'], 1, 3)} | {sgn(e['dF1'])} | {e['unique_net']:+d} | {e['positive_types']} | "
                 f"{e['E1_unique_net']} | {e['E2_gain']} | {e['E3_f1']} | {e['E4_types']} | {e['E5_valid']} | **{e['pass']}** |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- Stage 4
def table_d(R, names):
    L = ["| 方法 | L2 | Macro-F1 | MRR | TopCam / SideView | 成对胜率（R14 Top-10，参照 → 方法） | 有效 Patch 覆盖 |", "|---|---|---|---|---|---|---|"]
    ed = R.get("engine_diag", {})
    fq = R.get("foreground_quality", {})
    cov = {"L04": "576 / 576（均匀）", "L05": f"TopCam 中位数 {fq.get('query_topCam', {}).get('kept_hard_median', '-')} 个 Patch",
           "M02": "扩展一格的 hard mask", "M03": f"软权重和中位数 TopCam {fq.get('query_topCam', {}).get('effective_weight_median', '-')}",
           "M04": "同 M03（目标端减背景）", "S01": f"互匹配覆盖率中位数 {ed.get('S01', {}).get('coverage_median', '-')}",
           "S02": f"TopCam 配对启用几何 {pct(ed.get('S02', {}).get('geometry_active_share_topcam_pairs'))}", "S03": f"覆盖率中位数 {ed.get('S03', {}).get('coverage_median', '-')}"}
    lab = {"L04": "M00 / S00 Uniform（L04）", "L05": "M01 Hard（L05）"}
    for n in names:
        if s(R, n) is None:
            L.append(f"| {n} | {STATUS_NA} | | | | | |")
            continue
        p = R["pairwise"].get(f"{n}-vs-L04") or R["pairwise"].get(f"{n}-vs-L03")
        pws = f"{pct(p['win_ref'])} → {pct(p['win_new'])}（{sgn(p['diff'])} [{100 * p['ci_dup'][0]:+.1f}, {100 * p['ci_dup'][1]:+.1f}]）" if p else "-"
        L.append(f"| {lab.get(n, n)} | {pct(s(R, n))} | {pct(s(R, n, 'L2_macro_f1'))} | {f3(s(R, n, 'MRR'))} | {pct(s(R, n + '@top'))} / {pct(s(R, n + '@side'))} | {pws} | {cov.get(n, '-')} |")
    return "\n".join(L) + "\n"


def fg_md(R, E):
    L = [head(R, "Phase 10A+ Stage 4：Soft Foreground", "ε = 0.1、λ_bg = 0.1 在评分前固定，未搜索。")]
    L.append("## 表 D（前景部分）\n")
    L.append(table_d(R, ["L04", "L05", "M02", "M03", "M04"]))
    L.append("## 模块进入规则（相对 M00 = L04）\n")
    L.append(entry_table(R, ["M02", "M03", "M04"]))
    L.append(f"选择结果：F* = **{R['selection']['F_star']}**。\n")
    ch = R["selection"].get("chain", {}).get("A02", {})
    L.append(f"组合 7.4（P* + F*）：{ch.get('reason', '-')}；保留 = {ch.get('kept')}。\n")
    L.append("## 前景质量审计（P00，无标签）\n")
    L.append("| 图像 | 数量 | 前景像素占比中位数 | 前景 Patch 占比中位数 | hard keep 中位数 | 软权重和中位数（占比） | 连通分量中位数 | 主轴范围 / 对角线 | keep ≤ 5 | 不可靠 | 主轴状态 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for side, x in R["foreground_quality"].items():
        L.append(f"| {side} | {x['images']} | {pct(x['fg_pixel_share_median'])} | {pct(x['fg_patch_share_median'])} | {x['kept_hard_median']:.0f} | "
                 f"{x['effective_weight_median']}（{pct(x['effective_weight_share_median'])}） | {x['components_median']:.0f} | {x['axis_extent_over_diag_median']:.2f} | "
                 f"{x['very_few_patches_le5']} | {x['unreliable'] or '-'} | {x['axis']} |")
    L.append("\n是否遗漏端部和环柄无法在无标签条件下自动判定，需在本地 `phase10aplus_cases.html` 中人工检查。\n")
    L.append("## 比较\n")
    L.append(cmp_table(R, ["H4"], ["M03-vs-L04", "M02-vs-L04", "M04-vs-L04", "M02-vs-L05", "M04-vs-L05"]))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- Stage 5
def corr_md(R, E):
    L = [head(R, "Phase 10A+ Stage 5：结构感知匹配", "λ_geo = 0.1，中性值 ν = 0，在评分前固定。")]
    L.append("## 表 D（对应部分）\n")
    L.append(table_d(R, ["L04", "S01", "S02", "S03"]))
    L.append("## 模块进入规则（相对 S00 = L04）\n")
    L.append(entry_table(R, ["S01", "S02", "S03"]))
    L.append(f"S03 资格：{R['selection']['S03_eligible']}；选择结果：S* = **{R['selection']['S_star']}**。\n")
    ed = R.get("engine_diag", {})
    L.append("## 对应关系诊断（无标签，所有计算过的配对）\n")
    L.append("| 量 | 值 |\n|---|---|")
    for n, o in ed.items():
        for k, v in o.items():
            L.append(f"| {n}.{k} | {v} |")
    L.append("\n## Hubness\n")
    L.append("| 方法 | 不同 Top-1 类型数 | 最大单类型占比 | 熵（bit） |\n|---|---|---|---|")
    for n, h in R["hubness"].items():
        if n.startswith(("L0", "M0", "S0", "P0", "A0")) and "R14" not in n:
            L.append(f"| {n} | {h['distinct_top1']} | {pct(h['max_share'])}（{h['max_type']}） | {h['entropy_bits']:.2f} |")
    L.append("\n## 比较\n")
    L.append(cmp_table(R, ["H5", "H6"], ["S03-vs-L04", "S03-vs-S01", "S03-vs-S02"]))
    L.append("长轴位置 u 只是沿前景主轴的相对位置，不是已识别的器械部件。\n")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- Stage 6
def cclm_md(R, E):
    L = [head(R, "Phase 10A+ Stage 6：Candidate-Contrastive Local Matching（CCLM，暂定名）",
              "不声称算法原创；后续需要与 CDPS、RGCT 等方法比较。")]
    L.append("## 表 E：CCLM\n")
    L.append("| 方法 | 候选生成器 | 局部单独 L2 | 全局-局部 L2 | 纠正 | 破坏 | 破坏率 | 中性比较占比 | 三元环（每条记录） |\n|---|---|---|---|---|---|---|---|---|")
    import numpy as np
    for d in ("D00", "D01", "D01s", "D02", "D03", "D04"):
        for gk, gen in (("R14", "L00"), ("FT02", "L01"), ("FA07", "L02")):
            lo, fu = f"{d}-{gk}-L", f"{d}-{gk}-F"
            if s(R, fu) is None:
                if gk == "R14":
                    L.append(f"| {d} | {GEN_NAME[gen]} | {STATUS_NA} | | | | | | |")
                continue
            t = R["transitions"].get(fu, {})
            dg = E.cclm.get(f"{d}-{gk}", {})
            ns = np.mean([dg[x]["neutral_share"] for x in E.ids]) if dg else None
            cy = np.mean([dg[x]["cycles"] for x in E.ids]) if dg else None
            L.append(f"| {d} | {GEN_NAME[gen]} | {pct(s(R, lo))} | {pct(s(R, fu))} | {t.get('corrected', '-')} | {t.get('corrupted', '-')} | {pct(t.get('corruption_rate'))} | "
                     f"{pct(ns)} | {'-' if cy is None else f'{cy:.2f}'} |")
    L.append("\n参照：R14 局部单独重排（RR-R14-L04）L2 = " + pct(s(R, "RR-R14-L04")) + "，R14 + Uniform（L08-U）= " + pct(s(R, "C00-U")) +
             "，R14 + Foreground（L08-F）= " + pct(s(R, "C00-F")) + "。D00 等价于按单向 q→r 平均支持度排序，是等价性控制。D01s 为固定 3 张参考图的敏感性分析。\n")
    L.append("## 模块进入规则\n")
    L.append(entry_table(R, ["D01", "D02", "D03", "D04"]))
    L.append(f"D01 通过（相对 L08-U）：{R['selection']['D01_pass']}；D04 资格：{R['selection']['D04_eligible']}；选择结果：D* = **{R['selection']['D_star']}**。\n")
    L.append("## 成对判别（R14 Top-10 内 GT 与其他候选的胜率）\n")
    L.append("| 方法 | 参照 | n | 参照胜率 | 方法胜率 | 差 [95% CI dup] | R14 Top-1 错时：仅方法对 / 仅参照对 |\n|---|---|---|---|---|---|---|")
    for k, p in R["pairwise"].items():
        if "@" in k or not k.startswith(("D0", "A04")):
            continue
        fc = p.get("four_cell", {})
        L.append(f"| {k.split('-vs-')[0]} | {k.split('-vs-')[1]} | {p['n']} | {pct(p['win_ref'])} | {pct(p['win_new'])} | {sgn(p['diff'])} "
                 f"[{100 * p['ci_dup'][0]:+.1f}, {100 * p['ci_dup'][1]:+.1f}] | {fc.get('global_wrong_local_correct', '-')} / {fc.get('global_correct_local_wrong', '-')} |")
    L.append("\n## 比较\n")
    L.append(cmp_table(R, ["H7"], ["D00-R14-L-vs-RR-R14-L04", "D01-R14-L-vs-D00-R14-L", "D01-R14-F-vs-D00-R14-F", "D01-R14-F-vs-C00-U", "D00-R14-F-vs-C00-U",
                                   "D01s-R14-F-vs-D01-R14-F", "D02-R14-F-vs-D01-R14-F", "D03-R14-F-vs-D01-R14-F", "D04-R14-F-vs-D01-R14-F",
                                   "D01-FT02-F-vs-L01", "D01-FA07-F-vs-L02", "D01-FT02-F-vs-C01-U", "D01-FA07-F-vs-C02-U"]))
    L.append("Patch 相似度和候选差值不等于器械部件识别。热图只在本地 HTML 中查看，不能据此声称识别出钳口锯齿或尖端。\n")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- Stage 7
def ablation_md(R, E):
    sel = R["selection"]
    ch = sel["chain"]
    L = [head(R, "Phase 10A+ Stage 7：受控组合、最终消融与失败诊断")]
    L.append("## 链条决策\n")
    L.append("| 步骤 | 计算 | 保留 | 预处理 / 规格 | 父方法 | 理由 |\n|---|---|---|---|---|---|")
    for k, v in ch.items():
        L.append(f"| {k} | {v.get('compute')} | {v.get('kept', '-')} | {v.get('prep', '-')} / {v.get('spec') or v.get('sup_spec') or v.get('local') or '-'} | "
                 f"{v.get('parent', '-')} | {v.get('reason', '-')} |")
    L.append("\n## 表 F：最终消融\n")
    L.append("| 方法 | 保持几何 | Soft FG | 结构感知 | 候选对比 | L2 | F1 | MRR |\n|---|---|---|---|---|---|---|---|")
    rows = [("A00 局部：L04（P00 S00）", "L04", "-", "-", "-", "-"), ("A00 融合：L08-F（R14 + Foreground）", "C00-F", "-", "Hard", "-", "-"),
            ("L08-U（R14 + Uniform）", "C00-U", "-", "-", "-", "-")]
    P_, F_, S_, D_ = sel["P_star"], sel["F_star"], sel["S_star"], sel["D_star"]
    if ch.get("A01", {}).get("compute"):
        rows.append(("A01", "A01", P_, "-", "-", "-"))
    if ch.get("A02", {}).get("compute"):
        rows.append(("A02", "A02", P_ or "-", F_, "-", "-"))
    if ch.get("A03", {}).get("compute"):
        rows.append(("A03", "A03", P_ or "-", F_ if ch.get("A02", {}).get("kept") is True else "-", S_, "-"))
    if ch.get("A04", {}).get("compute"):
        rows.append(("A04（R14 + CCLM）", "A04-R14-F", P_ or "-", "-", S_ if D_ in ("D03", "D04") else "-", D_))
    rows.append(("A05（R14 + 链条局部）", "A05", P_ or "-", F_ if ch.get("A02", {}).get("kept") is True else "-",
                 S_ if ch.get("A03", {}).get("kept") is True else "-", D_ if ch.get("A04", {}).get("kept") is True else "-"))
    for lab, n, *flags in rows:
        L.append(f"| {lab} | {' | '.join(str(f) for f in flags)} | {pct(s(R, n))} | {pct(s(R, n, 'L2_macro_f1'))} | {f3(s(R, n, 'MRR'))} |")
    L.append("\n## 最终方法的比较\n")
    L.append(cmp_table(R, ["H8"], ["A05-vs-L00", "A05-vs-C00-U", "A05-FA07-vs-L02", "A05-FT02-vs-L01", "A05-FA07-vs-C02-F"] +
                       [f"{st}-vs-{ch[st]['parent']}" for st in ("A01", "A02", "A03") if ch.get(st, {}).get("parent")] +
                       ([f"A04-R14-F-vs-{ch['A04']['parent']}"] if ch.get("A04", {}).get("parent") else [])))
    G = R.get("gates", {})
    if G:
        L.append("## Gate\n")
        L.append(f"- Gate A：{G['A']['pass']}，模块 {G['A']['modules']}；同预处理 Local − Global：{ {k: round(100 * v, 1) for k, v in G['A']['local_minus_global'].items()} }。")
        L.append(f"- Gate B：{G['B']['pass']}。")
        L.append("\n| 臂 | B1 成对胜率 | B2 hubness | B3 止血钳 | B4 中性 | B5 类型 | 通过 |\n|---|---|---|---|---|---|---|")
        for x in G["B"]["arms"]:
            L.append(f"| {x['arm']} | {x['B1_pairwise']}（{sgn(x['pairwise_diff'])} [{100 * x['pairwise_ci'][0]:+.1f}, {100 * x['pairwise_ci'][1]:+.1f}]） | "
                     f"{x['B2_hubness']}（{pct(x['ref_max_share'])} → {pct(x['max_share'])}） | {x['B3_hemostatic']}（{pct(x['hemostatic'][0])} → {pct(x['hemostatic'][1])}） | "
                     f"{x['B4_neutral']}（{pct(x['neutral_share'])}） | {x['B5_types']}（{x['positive_types']}） | **{x['pass']}** |")
        c = G["C"]
        L.append(f"\n- Gate C：{c['pass']}。")
        L.append("\n| 条件 | 结果 |\n|---|---|")
        for k in ("C1_gain", "C2_beats_stage1", "C3_unique_net_vs_L08F", "C4_f1_mrr", "C5_ratio", "C6_corruption", "C7_type_share", "C8_topcam", "C9_cost"):
            L.append(f"| {k} | {c[k]} |")
        v = c["values"]
        L.append(f"\n数值：A05 L2 {pct(v['A05_L2'])} vs L08-F {pct(v['L08F_L2'])}；Stage 1 最强简单融合 {v['best_stage1'][0]} {pct(v['best_stage1'][1])}；"
                 f"相对 L08-F 唯一对净 {v['unique_net_vs_L08F']:+d}、ΔF1 {sgn(v['dF1'])}、ΔMRR {v['dMRR']:+.3f}；相对 R14 纠正 {v['corrected']} / 破坏 {v['corrupted']}，"
                 f"破坏率 {pct(v['corruption_rate'])}，最大单类型 {v['max_type']} 占 {pct(v['max_type_share'])}；链条局部 {v['chain_local']} TopCam {pct(v['chain_local_topcam'])}"
                 f"（L04 {pct(v['L04_topcam'])}）；完整 94 类 {v['full_vocab_s']} s / 记录，Top-10 {v['top10_s']} s / 记录（各变体中的最大值）。\n")
        L.append(f"**判定：{R['decision']['final']}**（A05 的局部来源：{R['decision']['A05_local']}；仅来自简单模块：{R['decision']['gain_from_simple_modules_only']}）。\n")
    L.append("## 表 G：失败子集\n")
    L.append("| 子集 | N | R14 | F-A07 | L08-F | A05 | 成对胜率 L04 → 链条局部 |\n|---|---|---|---|---|---|---|")
    chain_local = next((st for st in ("A03", "A02", "A01") if ch.get(st, {}).get("kept") is True), None)
    for k, v in R["subsets"].items():
        p = R["pairwise"].get(f"{chain_local}-vs-L04@{k}") if chain_local else None
        L.append(f"| {k} | {v['n']} | {pct(v.get('L00'))} | {pct(v.get('L02'))} | {pct(v.get('C00-F'))} | {pct(v.get('A05'))} | "
                 f"{(pct(p['win_ref']) + ' → ' + pct(p['win_new'])) if p and p.get('n') else '-'} |")
    L.append("\n## 针持与组织钳（逐类型正确数）\n")
    ms = [m for m in ("L00", "L02", "C00-F", "A05") if m in next(iter(R["nh_tissue_types"].values()), {})]
    L.append("| 类型 | n | " + " | ".join(ms) + " |\n|---|---|" + "---|" * len(ms))
    for t, v in R["nh_tissue_types"].items():
        L.append(f"| {t} | {v['n']} | " + " | ".join(str(v[m]) for m in ms) + " |")
    L.append(f"\nPhase 10A L08-F 相对 R14 的 {R['phase10a_l08f_cases']['corrected_ids_n']} 个纠正、{R['phase10a_l08f_cases']['corrupted_ids_n']} 个破坏："
             f"A05 保留其中 {R['phase10a_l08f_cases'].get('A05_keeps_corrected', '-')} 个纠正，恢复 {R['phase10a_l08f_cases'].get('A05_recovers_corrupted', '-')} 个破坏。")
    L.append(f"\nA05 相对 R14 的逐类型净纠正：{R['phase10a_l08f_cases'].get('A05_vs_R14_type_net')}；L08-F 相对 R14：{R['phase10a_l08f_cases'].get('L08F_vs_R14_type_net')}。\n")
    L.append("## 单视角（TopCam-only / SideView-only / 双视角，完整 94 类 L2）\n")
    L.append("| 方法 | TopCam | SideView | 双视角 |\n|---|---|---|---|")
    for n, v in R["views_table"].items():
        L.append(f"| {n} | {pct(v['top'])} | {pct(v['side'])} | {pct(v['dual'])} |")
    L.append("\n## 参考图形式（共同覆盖类型，数量对齐）\n")
    rf = R["reference_forms"]
    L.append(f"共同覆盖记录 n = {rf['n']}。数量对齐：每个类型两种形式各取 min(照片数, 线图数) 张（按 KB 的 rank_in_type）。\n")
    L.append("| 方法 | 照片 | 线图 | 照片（对齐） | 线图（对齐） | 全部 | 对齐后差 照片 − 线图 [95% CI] |\n|---|---|---|---|---|---|---|")
    for m, x in rf.items():
        if m == "n":
            continue
        L.append(f"| {m} | {pct(x['photo'])} | {pct(x['illus'])} | {pct(x['photo_m'])} | {pct(x['illus_m'])} | {pct(x['all'])} | "
                 f"{sgn(x['gap_matched_photo_minus_illus'])} [{100 * x['gap_matched_ci_dup'][0]:+.1f}, {100 * x['gap_matched_ci_dup'][1]:+.1f}] |")
    L.append("\n照片与线图来自不同厂商和型号，参考图数量也不同；差异不能解释为单一因果效应。\n")
    L.append("## 逐家族 L2\n")
    ms2 = [m for m in ("L00", "L03", "L04", "C00-F", "A05") if m in next(iter(R["families"].values()), {})]
    L.append("| 家族 | n | " + " | ".join(ms2) + " |\n|---|---|" + "---|" * len(ms2))
    for f, v in R["families"].items():
        L.append(f"| {f} | {v['n']} | " + " | ".join(pct(v[m]) for m in ms2) + " |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------- efficiency
def eff_md(R, E):
    ef = R["efficiency"]
    tm = ef.get("timing", {})
    L = [head(R, "Phase 10A+ 效率", "Mac（Apple Silicon，MPS），float32。")]
    L.append("## 表 H\n")
    L.append("| 方法 | 缓存大小 | 编码时间 | 检索时间（完整 94 类 / 记录） | 重排时间（Top-10 / 记录） | 峰值内存 |\n|---|---|---|---|---|---|")
    p0 = ef.get("prepare_P00", {})
    for p in ("P00", "P01", "P02", "P03"):
        pr = ef.get(f"prepare_{p}", {})
        cache = "2.5 GiB（Phase 10A 原生缓存，复用）" if p == "P00" else f"{pr.get('token_cache_GiB', '-')} GiB"
        enc = (pr.get("timing") or {}).get("encode_s_per_image")
        mm = ef.get(f"match_{p}", [{}])[-1] if ef.get(f"match_{p}") else {}
        L.append(f"| {p} Uniform | {cache} | {'0.021 s / 图（Phase 10A）' if p == 'P00' else f'{enc} s / 图'} | "
                 f"{str(tm.get('full_94_S00_s_per_record', '-')) + ' s' if p == 'P00' else '同 P00（token 形状相同）'} | {str(tm.get('top10_S00_s_per_record', '-')) + ' s' if p == 'P00' else '同 P00'} | "
                 f"{(mm.get('memory') or {}).get('rss_max_GiB', '-')} GiB RSS |")
    for n in ("M03", "S01", "S02"):
        L.append(f"| {n}（P00） | 复用 | - | {tm.get(f'full_94_{n}_s_per_record', '-')} s | {tm.get(f'top10_{n}_s_per_record', '-')} s | {(tm.get('memory') or {}).get('rss_max_GiB', '-')} GiB RSS |")
    L.append(f"| CCLM（R14 Top-10） | 支持度缓存 | - | - | 支持度 {tm.get('cclm_support_s_per_record', '-')} s + 候选对比 {tm.get('cclm_pairwise_s_per_record_from_supports', '-')} s | - |")
    L.append("\n## 整轮运行\n")
    L.append("| 运行 | 配对 | 时间 | 每对（所有变体） | 内存 |\n|---|---|---|---|---|")
    for p in ("P00", "P01", "P02", "P03"):
        for r in ef.get(f"match_{p}", []):
            L.append(f"| match {p} {','.join(r['names'])} | {r['pairs']} | {r['top_s'] + r['side_s']:.0f} s | {r['ms_per_pair_all_variants']} ms | {r['memory']} |")
        for r in ef.get(f"supports_{p}", []):
            L.append(f"| supports {p} {r['name']} | {r['pairs_top']} + {r['pairs_side']} | {r['seconds']} s | - | {r['memory']} |")
    L.append("\n## 磁盘\n")
    for k, v in ef.items():
        if k.startswith("disk_"):
            L.append(f"- {k[5:]}：{v} GiB")
    L.append("\n计时为单次运行的墙钟时间，未与其他重负载并行；完整 94 类打分从已缓存的参考图 token 开始，不含参考图编码。\n")
    return "\n".join(L) + "\n"
