#!/usr/bin/env python3
"""Phase 10B.2 committed reports (aggregate tables only; ../reports/phase10b2_*.md) from reports/phase10b2_eval.json and the
GT-free manifests. The final summary is written separately. No per-sample GT detail."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path  # noqa: E402

ROOT_REPORTS = Path(__file__).resolve().parents[2] / "reports"
CFG = load_yaml(resolve_path("configs/phase10b2.yaml"))
OUT = resolve_path(CFG["out_dir"])
NAMES = {"B00": "SigLIP2 zero-shot（K00 模板）", "B01": "R12b Global I2I", "B02": "R13 I2T", "B03": "R14 / SurgIR-R", "B04": "F-T02", "B05": "SurgIR-MG-v1（TopCam）",
         "B06": "R03 ROI Global", "B07": "R03 ROI Local", "B08": "F-T02 + R03 Global", "B09": "F-T02 + R03 Local",
         "F00": "F-T02", "F01": "RRF(B, G)", "F02": "RRF(B, L)", "F03": "RRF(B, G, L)", "F04": "RRF(B, RRF(G, L))", "F05": "B + 0.5 G + 0.5 L", "F06-G": "RRF(B, G, G)",
         "F06-L": "RRF(B, L, L)", "E03": "ROI 一致（g = l ≠ b）", "E04": "F04 候选的双分支一致", "E05": "E04 + 家族条件"}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def sg(x, s=100, d=1):
    return "-" if x is None else f"{s * x:+.{d}f}"


def pf(x):
    return "-" if x is None else (f"{x:.1e}" if x < 0.001 else f"{x:.3f}")


def head(R, title, extra=""):
    return (f"# {title}\n\n> UFG-SIC dev_v2 **TopCam-only**（{R['n']} 条记录，{R['unique_images']} 张唯一 TopCam 图像，94 类候选）。**development-set exploratory evidence**："
            f"dev_v2 已被反复使用，统计显著性不代表独立确认。主要终点为 TopCam-only L2。由 `SurgIR_Bench/scripts/eval_phase10b2.py` / `phase10b2_reports.py` 生成"
            f"（{R['created_at'][:19]}Z，bootstrap {R['n_resamples']} 次）。协议：`SurgIR_Bench/docs/phase10b2_protocol.md`。{extra}\n")


def cmp_table(rows, holm=False):
    L = ["| 比较 | ΔL2 [95% CI 重复组] | ΔL2 [CI 类别] | ΔMRR [CI] | ΔF1 | 唯一图像 ΔL2 | 纠正 / 破坏 | 唯一图像 +/- | McNemar p |" + (" Holm p |" if holm else "") + " 证据等级 |",
         "|---|---|---|---|---|---|---|---|---|" + ("---|" if holm else "") + "---|"]
    for k, c in rows:
        lo, hi = c["dL2_ci_dup"]
        clo, chi = c["dL2_ci_class"]
        mlo, mhi = c["dMRR_ci_dup"]
        L.append(f"| {k} | {sg(c['dL2'])} [{100 * lo:+.1f}, {100 * hi:+.1f}] | [{100 * clo:+.1f}, {100 * chi:+.1f}] | {c['dMRR']:+.3f} [{mlo:+.3f}, {mhi:+.3f}] | "
                 f"{sg(c['dF1'])} | {sg(c['dL2_unique'])} | {c['gained']} / {c['lost']} | {c['unique_gained']} / {c['unique_lost']} | {pf(c['p_mcnemar'])} |" +
                 (f" {pf(c.get('holm_p'))} |" if holm else "") + f" {c['level']} |")
    return "\n".join(L) + "\n"


def mline(R, n, label=None, vs="B04"):
    m = R["metrics"].get(n)
    if not m:
        return None
    t = R["transitions"].get(f"{n}-vs-{vs}") if n != vs else None
    pw = R["pairwise"].get(n) or R["pairwise"].get(f"{n} (rank)") or {}
    sf = pw.get("same_family", [None])[0]
    cc = (t or {}).get("conditional", {})
    return (f"| {label or NAMES.get(n, n)} | {pct(m['L1_acc'])} | {pct(m['L2_acc'])} | {pct(m['L2_macro_f1'])} | {f3(m['MRR'])} | {pct(m['unique_pair_L2_acc'])} | "
            f"{t['corrected'] if t else '-'} | {t['corrupted'] if t else '-'} | {(t['unique']['net'] if t else 0):+d} | "
            f"{(str(cc.get('corrected')) + '/' + str(cc.get('original_wrong_gt_in_top10'))) if t else '-'} | {pct(t['corruption_rate']) if t else '-'} | {f3(sf)} |")


HDR = ("| 方法 | L1 | L2 | F1 | MRR | 唯一图像 L2 | 纠正 | 破坏 | 唯一图像净 | 条件纠正 | 破坏率 | 同家族胜率 |", "|---|---|---|---|---|---|---|---|---|---|---|---|")


def baseline_audit(R):
    au = read_json(OUT / "audit" / "audit.json")
    bm = read_json(OUT / "baselines" / "rank_manifest.json")
    S0 = R["stage0"]
    meta = au["reference_metadata"]
    L = [head(R, "Phase 10B.2 Stage 0：审计与单视角基线复现"), "## 冻结资产与隔离", "", "| 检查 | 结果 |", "|---|---|"]
    L += [f"| {k} | {'通过' if v else '**未通过**'} |" for k, v in au["checks"].items()]
    L += ["", f"- KB v1 `{au['kb_v1_hash']['before']['sha256'][:16]}…`（前后一致）；FineG KB v1 `{au['fineg_kb']['content_hash'][:16]}…`；参考图 {au['fineg_kb']['n_refs']} 张，{au['fineg_kb']['n_types']} 类。",
          f"- TopCam-only：{au['topcam']['records']} 条记录对应 {au['topcam']['images']} 张唯一 TopCam 图像；唯一评价单元 {S0['unique_units']} 个（与唯一 TopCam 图像一一对应）。"
          "新 worktree 未链接 test 列表、全量 GT 和任何 test 输出；runner 只按内存映射读取冻结缓存中的 TopCam 行，不读取 SideView 的像素、特征、分数或排名。",
          f"- 参考图元数据：modality {meta['modality']}；来源 {meta['source_type']}；厂商 {meta['manufacturer']}；sha256 全部唯一：{meta['sha256_unique']}；"
          f"每类参考图数 {meta['refs_per_type']}；图像尺寸中位数 {meta['image_size_median']}。",
          f"- 独立参考组（同类型共享产品号的连通分量）：{meta['groups']} 个，其中多成员组 {meta['multi_member_groups']} 个，组大小分布 {meta['group_sizes']}；"
          f"≥ 2 个独立组的类型 {meta['types_with_ge2_groups']} 个。KB 没有显式的重复组字段。", "", "## 缓存审计", ""]
    L += [f"- {k}：{v}" for k, v in au["cache_audit"].items()]
    L += ["", "## 表 A：冻结基线（TopCam-only）", "", *HDR]
    for n in ("B00", "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09"):
        L.append(mline(R, n) or f"| {n} | - |")
    L += ["", f"- 回归：B01–B09 与 Phase 10B.1 的 TopCam 排名逐条一致，B06 / B07 的类型分数与 10B.1 完全相同，H00 与 `diag.type_max` 完全相同（{sum(bm['checks'].values())}/{len(bm['checks'])} 项检查通过）。",
          f"- 预期值检查：{sum(S0['checks'].values())}/{len(S0['checks'])} 通过（F-T02 41.9、SurgIR-MG-v1 41.9、R03 Global 27.4、R03 Local 29.8、F-T02 + R03 Global 40.3、F-T02 + R03 Local 41.9）。",
          "- B00 的 TopCam 版本没有历史排名可比对，它与 Phase 8 K00 使用同一冻结文本嵌入和同一打分函数（agg = single）。",
          "- 原始与校正后的参考图级分数（每张 TopCam 图像 × 373 × 4 旋转）全部从冻结特征重算；10B.1 的 188 行矩阵含 SideView 行，未被读取。", ""]
    (ROOT_REPORTS / "phase10b2_baseline_audit.md").write_text("\n".join(L), encoding="utf-8")


def multi_branch(R):
    L = [head(R, "Phase 10B.2 Stage 1：多分支融合（固定 F-T02 Top-10，k = 60）"), "## 表 B", "",
         "| 方法 | F-T02 | ROI Global | ROI Local | 融合方式 | L2 | F1 | MRR | 纠正 / 破坏（vs F-T02） | 唯一图像净 |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("F00", "1", "-", "-", "冻结"), ("F01", "1", "1", "-", "平面 RRF"), ("F02", "1", "-", "1", "平面 RRF"), ("F03", "1", "1", "1", "平面 RRF"),
            ("F04", "1", "组 1", "组 1", "分层 RRF"), ("F05", "1", "0.5", "0.5", "加权平面 RRF"), ("F06-G", "1", "2", "-", "重复全局"), ("F06-L", "1", "-", "2", "重复局部")]
    for n, b, g, l_, kind in rows:
        m = R["metrics"][n]
        t = R["transitions"].get(f"{n}-vs-B04")
        L.append(f"| {n} {NAMES[n]} | {b} | {g} | {l_} | {kind} | {pct(m['L2_acc'])} | {pct(m['L2_macro_f1'])} | {f3(m['MRR'])} | "
                 f"{(str(t['corrected']) + ' / ' + str(t['corrupted'])) if t else '-'} | {(t['unique']['net'] if t else 0):+d} |")
    L += ["", "## 全部指标", "", *HDR]
    for n in ("F00", "F01", "F02", "F03", "F04", "F05", "F06-G", "F06-L"):
        L.append(mline(R, n, vs="B04") if n != "F00" else mline(R, "B04", "F00 F-T02"))
    L += ["", "## 相对 SurgIR-MG-v1（TopCam）", "", "| 方法 | 纠正 | 破坏 | 净 | 唯一图像净 |", "|---|---|---|---|---|"]
    for k, t in R["transitions_vs_MGv1"].items():
        if k.split("-vs-")[0] in ("F02", "F03", "F04", "F05"):
            L.append(f"| {k} | {t['corrected']} | {t['corrupted']} | {t['net']:+d} | {t['unique']['net']:+d} |")
    L += ["", "## 主要比较 1–4（Holm 校正在全部 8 项主要比较上进行）", "", cmp_table([(k, R["primary"][k]) for k in ("F03-vs-F00", "F04-vs-F00", "F03-vs-F06-G", "F03-vs-F06-L") if k in R["primary"]], holm=True),
          "## 融合进入规则（相对 F-T02）", "", "| 方法 | ΔL2 | 唯一图像净 | ΔF1 | ΔMRR | 纠正 / 破坏 | 通过 |", "|---|---|---|---|---|---|---|"]
    for n in ("F03", "F04", "F05"):
        g = R["fusion_gates"][n]
        L.append(f"| {n} | {sg(g['dL2'])} | {g['unique_net']:+d} | {sg(g['dF1'])} | {g['dMRR']:+.3f} | {g['corrected']} / {g['corrupted']} | {'是' if g['pass'] else '否'} |")
    L.append("")
    (ROOT_REPORTS / "phase10b2_multi_branch_fusion.md").write_text("\n".join(L), encoding="utf-8")


def hubness(R):
    H, G = R["hubness_gt_free"], R["hubness_gt"]
    L = [head(R, "Phase 10B.2 Stage 2：参考图 hubness 审计"), "## 表 C：无 GT 的集中度（94 张唯一 TopCam 图像；原始参考图身份，旋转先取最大）", "",
         "| 表示 | 不同 top-1 参考图 | 最频繁 top-1 占比 | 前 5 集中度 | 前 10 集中度 | top-1 熵（bit） | N10 Gini | N10 最大 | N10 = 0 的参考图 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in H.items():
        L.append(f"| {k} | {v['distinct_top1']} | {pct(v['top1_share_max'])} | {pct(v['top5_concentration'])} | {pct(v['top10_concentration'])} | {v['top1_entropy_bits']:.2f} | "
                 f"{v['N10_gini']:.3f} | {v['N10_max']} | {v['N10_zero_refs']} |")
    L += ["", "H01 / H01* 为 λ = 0.5 / 1.0 的 KB-only 背景校正。", "", "## 与 GT 的关系（evaluator）", "",
          "| 表示 | top-1 参考图类型错误率 | 其中同家族 | 有错误匹配的参考图数 | 单张参考图最多错误匹配 | 单张参考图被几个 GT 类别选中（最多） | 类别归一化 hubness（均值） |", "|---|---|---|---|---|---|---|"]
    for k, v in G.items():
        L.append(f"| {k} | {pct(v['false_top1_rate'])} | {pct(v['same_family_false_share'])} | {v['refs_with_false_matches']} | {v['max_false_matches_one_ref']} | "
                 f"{v['max_distinct_gt_classes_one_ref']} | {v['class_normalized_hubness_mean']:.3f} |")
    L += ["", "## 最频繁的错误参考图（参考图身份来自 KB，非样本 GT）", "", "| 表示 | 参考图 | 类型 | modality | top-1 次数 | 错误次数 | 不同 GT 类别 |", "|---|---|---|---|---|---|---|"]
    for k, v in G.items():
        for x in v["top_false_refs"][:3]:
            L.append(f"| {k} | `{x['ref']}` | {x['type'].replace('type:', '')} | {x['modality']} | {x['top1']} | {x['false']} | {x['distinct_gt_classes']} |")
    L += ["", "## 混杂因素（N10 = 出现在多少张查询图像的前 10 个参考图中）", "", "| 表示 | 照片 / 线图（N10 均值） | 厂商（N10 均值） | Spearman：图像尺寸 | 前景占比 | 每类参考图数 | 组大小 |", "|---|---|---|---|---|---|---|"]
    for k, v in G.items():
        sp = v["N10_spearman"]
        L.append(f"| {k} | {v['N10_by_modality']['photo']:.2f} / {v['N10_by_modality']['illustration']:.2f} | "
                 f"{', '.join(f'{a} {b:.2f}' for a, b in v['N10_by_manufacturer'].items())} | {sp['image_size']:+.3f} | {sp['foreground_occupancy']:+.3f} | {sp['refs_per_type']:+.3f} | {sp['group_size']:+.3f} |")
    L += ["", "- 高频参考图不等于错误知识：本轮不删除任何参考图，也不根据 dev 查询的错误频率设定推理惩罚。", ""]
    (ROOT_REPORTS / "phase10b2_reference_hubness.md").write_text("\n".join(L), encoding="utf-8")


def discriminability(R):
    rs = read_json(OUT / "refsim" / "manifest.json")
    M, P = R["metrics"], R["pairwise"]
    L = [head(R, "Phase 10B.2 Stage 3 / 4：KB-only 参考图判别性"), "## 参考图之间的相似度与 prior（只用 KB）", "",
         f"- 两个 373 × 373 矩阵：Global（pooled 余弦）与 Local（S00，373 × 1492 = {rs['timing_offline']['local_pairs']} 对，MPS 用时 {rs['timing_offline']['local_s']} s）；"
         f"旋转取最大后对称化；排除自身、同组、同类型。",
         f"- 背景 prior B(r)（其他类别逐类最大值的前 5 均值）分位数 P10 / P50 / P90：Global {rs['prior_summary']['Bg']}，Local {rs['prior_summary']['Bl']}。",
         f"- 视觉近重复（同类型、不同产品组、upright pooled 余弦 ≥ 0.97）：{rs['near_duplicate_pairs']} 对，只作诊断，未并组。", "",
         "## 模态诊断（跨类别参考图对）", "", "| 分数空间 | 照片–照片 中位数 | 线图–线图 中位数 | 照片–线图 中位数 | B 中位数（照片 / 线图） | B 的 MAD | 触发模态 prior |", "|---|---|---|---|---|---|---|"]
    for k, v in rs["modality_diagnostics"].items():
        L.append(f"| {k} | {v['photo-photo']['median']:.4f} | {v['illustration-illustration']['median']:.4f} | {v['photo-illustration']['median']:.4f} | "
                 f"{v['B_median_photo']:.4f} / {v['B_median_illustration']:.4f} | {v['B_MAD']:.4f} | {'是' if v['modality_prior_triggered'] else '否'} |")
    L += ["", "## 表 D：参考图判别性（TopCam；直接识别为 94 类全空间；胜率在 F-T02 Top-10 内）", "",
          "| 方法 | Global L2 | Local L2 | 同家族胜率 G / L | GT vs F-T02 Top-1 干扰项 G / L | 跨家族胜率 G / L | 前 5 集中度 G / L |", "|---|---|---|---|---|---|---|"]
    H = R["hubness_gt_free"]
    for h in ("H00", "H01", "H02", "H03", "H01*", "H03*"):
        g, l_ = P.get(f"G-{h.replace('*', 's')}"), P.get(f"L-{h.replace('*', 's')}")
        hk = {"H00": ("roi_global", "roi_local"), "H01": ("roi_global_H01", "roi_local_H01"), "H01*": ("roi_global_H01*", "roi_local_H01*")}.get(h)
        conc = f"{pct(H[hk[0]]['top5_concentration'])} / {pct(H[hk[1]]['top5_concentration'])}" if hk else "同 H00 / H01（聚合不改变最佳参考图）"
        L.append(f"| {h} | {pct(M[f'D-G-{h}']['L2_acc'])} | {pct(M[f'D-L-{h}']['L2_acc'])} | {f3(g['same_family'][0])} / {f3(l_['same_family'][0])} | "
                 f"{f3(g['top1_distractor'][0])} / {f3(l_['top1_distractor'][0])} | {f3(g['cross_family'][0])} / {f3(l_['cross_family'][0])} | {conc} |")
    ft = P["F-T02 (rank)"]
    L += ["", f"F-T02 自身以排名为分数时：全部候选对胜率 {f3(ft['all'][0])}，同家族 {f3(ft['same_family'][0])}，跨家族 {f3(ft['cross_family'][0])}（分母：同家族 {ft['same_family'][1]} 条记录，"
          f"干扰项 {ft['top1_distractor'][1]} 条）。", "", "## 单 / 多参考组类型", ""]
    gs = R["group_split"]
    L.append(f"dev 中 GT 类型只有 1 个独立参考组的记录只有 {gs['n_single']} 条（多组 {gs['n_multi']} 条），单组类型的结果没有解释力。")
    L += ["", "| 方法 | 单组类型 L2 | 多组类型 L2 |", "|---|---|---|"]
    for n, v in gs.items():
        if isinstance(v, dict):
            L.append(f"| {n} | {pct(v['single'])} | {pct(v['multi'])} |")
    rt = R["retention"]
    L += ["", "## 校正是否损害原本正确的高频参考图匹配", "",
          f"- ROI Global：H00 判对、且最佳参考图属于前 5 高频参考图的 {rt['G']['n']} 条记录，H01 后仍判对 {rt['G']['retained_H01']} 条，H03 后 {rt['G']['retained_H03']} 条。",
          f"- ROI Local：同样条件下 {rt['L']['n']} 条，H01 后仍判对 {rt['L']['retained_H01']} 条，H03 后 {rt['L']['retained_H03']} 条。",
          f"- 最佳参考图为照片的比例：Global {pct(rt['G']['best_ref_photo_share']['H00'])}% → {pct(rt['G']['best_ref_photo_share']['H01'])}%；"
          f"Local {pct(rt['L']['best_ref_photo_share']['H00'])}% → {pct(rt['L']['best_ref_photo_share']['H01'])}%（照片与线图受到的影响不同）。", "",
          "## KB 内部留一组检索（知识库内部一致性诊断，不是外部泛化验证）", ""]
    lg = R["kb_logo"]
    L += [f"- 参与：{lg['n_classes']} 个类别，{lg['n_groups']} 个独立组，{lg['n_queries']} 张参考图作为 upright 伪查询；图库排除查询所在整组；prior 对每个查询排除其组后重算。", "",
          "| 分支 | 聚合 | top-1 准确率（KB 类型） | MRR | 同家族胜率（Top-10 内） | 不同 top-1 参考图 | 前 5 集中度 |", "|---|---|---|---|---|---|---|"]
    for br in ("G", "L"):
        for h, v in lg[br].items():
            L.append(f"| {br} | {h} | {pct(v['top1_acc'])} | {v['MRR']:.3f} | {f3(v['same_family_win'])}（{v['n_same_family']}） | {v['distinct_top1_refs']} | {pct(v['top5_concentration'])} |")
    L.append("")
    (ROOT_REPORTS / "phase10b2_reference_discriminability.md").write_text("\n".join(L), encoding="utf-8")


def correction(R):
    L = [head(R, "Phase 10B.2：参考图校正的识别结果"), "## 表 E：F-T02 + 校正分支（Top-10 内 RRF）与仅视觉重排", "",
         "| 方法 | 参考图校正 | 聚合 | L2 | F1 | MRR | 唯一图像 L2 | 纠正 / 破坏（vs F-T02） | 唯一图像 +/-（vs F-T02） |", "|---|---|---|---|---|---|---|---|---|"]
    lab = {"H00": ("无", "Max"), "H01": ("λ = 0.5", "Max"), "H02": ("无", "Top-2 独立组均值"), "H03": ("λ = 0.5", "Top-2 独立组均值"), "H01*": ("λ = 1.0（敏感性）", "Max"),
           "H03*": ("λ = 1.0（敏感性）", "Top-2 独立组均值")}
    for pre, nm in (("FH", "F-T02 +"), ("RR", "仅视觉重排")):
        for br in ("G", "L"):
            for h in ("H00", "H01", "H02", "H03", "H01*", "H03*"):
                n = f"{pre}-{br}-{h}"
                m = R["metrics"].get(n)
                if not m:
                    continue
                t = R["transitions"].get(f"{n}-vs-B04")
                L.append(f"| {nm} {'Global' if br == 'G' else 'Local'} {h} | {lab[h][0]} | {lab[h][1]} | {pct(m['L2_acc'])} | {pct(m['L2_macro_f1'])} | {f3(m['MRR'])} | "
                         f"{pct(m['unique_pair_L2_acc'])} | {t['corrected']} / {t['corrupted']} | {t['unique']['corrected']} / {t['unique']['corrupted']} |")
    L += ["", f"参照：F-T02 L2 {pct(R['metrics']['B04']['L2_acc'])}，唯一图像 L2 {pct(R['metrics']['B04']['unique_pair_L2_acc'])}；SurgIR-MG-v1 {pct(R['metrics']['B05']['L2_acc'])}。", "",
          "## 参考图校正进入规则（相对同分支的 F-T02 + H00 融合）", "",
          "| 分支-方法 | ΔL2 | ΔMRR | ΔF1 | 唯一图像净 | 纠正 / 破坏 | 破坏率 | 最大单类型占比 | C1 | C2 | C3 | C4 | C5 | C6 | 通过 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, g in R["correction_gates"].items():
        b = lambda x: "✓" if g[x] else "✗"  # noqa: E731
        L.append(f"| {k} | {sg(g['dL2'])} | {g['dMRR']:+.3f} | {sg(g['dF1'])} | {g['unique_net']:+d} | {g['corrected']} / {g['corrupted']} | {pct(g['corruption_rate'])} | "
                 f"{pct(g['max_type_share'])} | {b('C1_unique_net_positive')} | {b('C2_L2_or_MRR_up')} | {b('C3_F1_ok')} | {b('C4_discrimination_signal')} | {b('C5_no_harm')} | "
                 f"{b('C6_not_single_type')} | {'是' if g['pass'] else '否'} |")
    sel = R["selection"]
    L += ["", f"选择（简单性 H02 → H01 → H03）：**{(sel['correction'] or {}).get('method', '无')}**，作用分支 {(sel['correction'] or {}).get('branches', '-')}。", "",
          "## 主要比较 5–6", "", cmp_table([(k, R["primary"][k]) for k in ("FH01L-vs-FH00L", "FH02L-vs-FH00L") if k in R["primary"]], holm=True),
          "## 预先登记的次要比较（校正）", "", cmp_table([(k, R["secondary"][k]) for k in R["secondary"] if k.startswith(("FH-", "D-"))])]
    (ROOT_REPORTS / "phase10b2_reference_correction_results.md").write_text("\n".join(L), encoding="utf-8")


def conservative(R):
    I = R["interventions"]
    L = [head(R, "Phase 10B.2 Stage 5：保守的证据感知融合"), "## 表 F", "",
         "| 方法 | 干预率 | 干预数 | 正确干预（错→对） | 有害干预（对→错） | 错→错 | 净 | 干预精度 | L2 | F1 | MRR |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in ("E03", "E04", "E05", "E06"):
        if n in I:
            x, m = I[n], R["metrics"][n]
            L.append(f"| {n} {NAMES.get(n, n)} | {pct(x['intervention_rate'])} | {x['interventions']} | {x['correct_intervention']} | {x['harmful_intervention']} | {x['wrong_to_wrong']} | "
                     f"{x['correct_intervention'] - x['harmful_intervention']:+d} | {pct(x['intervention_precision'])} | {pct(m['L2_acc'])} | {pct(m['L2_macro_f1'])} | {f3(m['MRR'])} |")
    L += ["", "参照：E00 = F-T02（41.9）；E01 = F02（41.9，纠正 4 / 破坏 4）；E02 = F03。E06 只有在某个参考图校正通过、且有 E 规则通过时才运行。", "",
          "## 融合进入规则（相对 F-T02）", "", "| 方法 | ΔL2 | 唯一图像净 | ΔF1 | ΔMRR | 纠正 / 破坏 | 通过 |", "|---|---|---|---|---|---|---|"]
    for n in ("E03", "E04", "E05"):
        g = R["fusion_gates"][n]
        L.append(f"| {n} | {sg(g['dL2'])} | {g['unique_net']:+d} | {sg(g['dF1'])} | {g['dMRR']:+.3f} | {g['corrected']} / {g['corrupted']} | {'是' if g['pass'] else '否'} |")
    L += ["", "## 主要比较 7–8", "", cmp_table([(k, R["primary"][k]) for k in ("E04-vs-F00", "E04-vs-F04") if k in R["primary"]], holm=True),
          "- ROI Global 与 ROI Local 来自同一编码器，一致不代表两份独立证据；本轮未使用任何 margin、阈值或置信度。", ""]
    (ROOT_REPORTS / "phase10b2_conservative_fusion.md").write_text("\n".join(L), encoding="utf-8")


def oracle(R):
    O = R["oracle"]
    L = [head(R, "Phase 10B.2：Oracle 与瓶颈"), "## 表 G（Oracle 只用于诊断，不是可部署算法，也不是任意融合的严格上限）", "",
         "| 组合 | 候选集内 Oracle | 无限制 Oracle | 对应正确记录 | 实际融合（最佳） | 剩余差距 |", "|---|---|---|---|---|---|"]
    act = O["actual"]
    best = {"B,G": ("F01", act.get("F01")), "B,L": ("F02", act.get("F02")),
            "B,G,L": max((("F03", act.get("F03")), ("F04", act.get("F04")), ("F05", act.get("F05")), ("E04", act.get("E04"))), key=lambda x: x[1] or 0)}
    for k, v in O.items():
        if k in ("breakdown", "actual"):
            continue
        b = best.get(k, (None, None))
        L.append(f"| {k} | {pct(v['oracle_in_candidates'])} | {pct(v['oracle_unrestricted'])} | {v['n_correct_in_candidates']} | {b[0] or '-'} {pct(b[1])} | "
                 f"{sg(v['oracle_in_candidates'] - b[1]) if b[1] is not None else '-'} |")
    bd = O["breakdown"]
    L += ["", "## 分支正确性分解（候选集内 Top-1；124 条记录）", "", "| 只有 B 对（= B 对而两个 ROI 都错） | 只有 G 对 | 只有 L 对 | G 与 L 都对而 B 错 | 全对 | 全错 |", "|---|---|---|---|---|---|",
          f"| {bd['only_B']} | {bd['only_G']} | {bd['only_L']} | {bd['G_and_L_while_B_wrong']} | {bd['all_correct']} | {bd['all_wrong']} |", "",
          "## 成对候选判别（F-T02 Top-10 内；括号内为记录数）", "",
          "| 分数 / 排名 | 全部候选对 | GT vs F-T02 Top-1 干扰项 | 同家族 | 跨家族 | 止血钳子集 | Crile / Kelly | Metzenbaum / Mayo | Allis / Babcock | 持针器 / 止血钳 |", "|---|---|---|---|---|---|---|---|---|---|"]

    def cell(v):
        return "-" if v[0] is None else f"{v[0]:.3f}（{v[1]}）"
    for k, v in R["pairwise"].items():
        if k in ("B06", "B07"):
            continue
        L.append(f"| {k} | {cell(v['all'])} | {cell(v['top1_distractor'])} | {cell(v['same_family'])} | {cell(v['cross_family'])} | {cell(v['hemostatic'])} | " +
                 " | ".join(cell(v["focus"][x]) for x in ("Crile / Kelly", "Metzenbaum / Mayo", "Allis / Babcock")) + f" | {cell(v['needle_holder_vs_hemostatic'])} |")
    C = R["cases"]
    L += ["", "- 以排名为分数时，F-T02 的 Top-1 干扰项胜率按定义为 0（F-T02 错时 GT 一定排在干扰项之后）；焦点类别对只作事后诊断，不用于设计。", "",
          "## 瓶颈判别（预先登记，可同时成立）", "", "| 情形 | 成立 | 说明 |", "|---|---|---|",
          f"| A：参考图校正改善判别且融合改善 | {'是' if C['A'] else '否'} | 校正通过但没有融合通过进入规则 |",
          f"| B：校正降低 top-5 集中度但无识别价值 | {'是' if C['B'] else '否'} | H01 没有降低 top-5 集中度（Global 略升，Local 明显上升） |",
          f"| C：Oracle 高而实际融合 / 决策无收益 | {'是' if C['C'] else '否'} | 候选集内 Oracle(B, G, L) 比 F-T02 高 ≥ 8 pp，没有融合或决策通过进入规则 |",
          f"| D：同家族判别不足 | {'是' if C['D'] else '否'} | 所有 ROI 表示（含校正）的同家族胜率最高 {f3(C['best_roi_same_family'])}，不高于 F-T02 以排名为分数的 {f3(C['ft02_same_family_rank_based'])} |", ""]
    (ROOT_REPORTS / "phase10b2_oracle_analysis.md").write_text("\n".join(L), encoding="utf-8")


def ablation(R):
    sel, FG = R["selection"], R["final_gates"]
    L = [head(R, "Phase 10B.2 Stage 7：受控组合与决策"), "## 表 H", "",
         "| ID | 方法 | R03 | ROI Global | ROI Local | 参考图校正 | 保守决策 | L2 | F1 | MRR | 状态 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("A00", "B04", "F-T02", "-", "-", "-", "-", "-"), ("A01", "B05", "SurgIR-MG-v1（两端 P02）", "-", "-", "P02", "-", "-"),
            ("A02", "F02", "F-T02 + R03 Local", "是", "-", "是", "-", "-")]
    for aid, n, nm, r3, g, l_, c, d in rows:
        m = R["metrics"][n]
        L.append(f"| {aid} | {nm} | {r3} | {g} | {l_} | {c} | {d} | {pct(m['L2_acc'])} | {pct(m['L2_macro_f1'])} | {f3(m['MRR'])} | 运行 |")
    corr = sel.get("correction")
    for aid, desc in (("A03", "选中的简单三分支融合"), ("A04", "A03 + 选中的参考图校正"), ("A05", "保守决策（有校正时为 E06）")):
        if aid in R["metrics"]:
            m = R["metrics"][aid]
            L.append(f"| {aid} | {desc} | 是 | 是 | 是 | {corr['method'] if corr else '-'} | - | {pct(m['L2_acc'])} | {pct(m['L2_macro_f1'])} | {f3(m['MRR'])} | 运行 |")
        else:
            why = {"A03": "F03 / F05 / F04 都没有通过融合进入规则", "A04": "依赖的 A03 未通过（参考图校正 H01 只在 Global 分支通过进入规则）",
                   "A05": "E03 / E04 / E05 都没有通过融合进入规则"}[aid]
            L.append(f"| {aid} | {desc} | - | - | - | - | - | - | - | - | GATE_NOT_PASSED（{why}） |")
    d = R["decision"]
    L += ["", f"## 决策：**{d['decision']}**", "",
          f"- 通过融合进入规则的方法：{', '.join(d['fusion_entry_passed']) or '无'}；通过参考图校正进入规则的：{', '.join(d['correction_entry_passed']) or '无'}；最终候选：{d['final_candidate'] or '无'}。",
          "- 规则：GO = 某最终候选（A03–A05）通过全部最终门槛；NO-GO = 没有融合 / 决策通过、且没有校正通过；其余为 CONDITIONAL GO。"]
    if FG:
        L += ["", "## 最终门槛", ""] + [f"- {k}：{v}" for k, v in FG.items()]
    L += ["", "## 描述性补充：未进入最终组合、但单独看有记录级收益的校正分支（不是预先登记的最终候选）", "",
          "| 方法 | L2 | 相对 F-T02 纠正 / 破坏 | 唯一图像 +/- | 破坏率 | 正向类型数 / 最大单类型占比 |", "|---|---|---|---|---|---|"]
    for n in ("FH-G-H01", "FH-L-H01", "FH-G-H03", "FH-L-H03"):
        t = R["transitions"][f"{n}-vs-B04"]
        L.append(f"| {n} | {pct(R['metrics'][n]['L2_acc'])} | {t['corrected']} / {t['corrupted']} | {t['unique']['corrected']} / {t['unique']['corrupted']} | {pct(t['corruption_rate'])} | "
                 f"{t['types_positive']} / {pct(t['max_type_share'])} |")
    L += ["", "这些记录级收益在唯一图像层面只剩 +1 张图像：收益主要来自重复记录，不满足最终门槛的稳健性要求（唯一图像净纠正、破坏率 ≤ 10%）。", ""]
    (ROOT_REPORTS / "phase10b2_final_ablation.md").write_text("\n".join(L), encoding="utf-8")


def efficiency(R):
    tm = R["timing"]
    rs = read_json(OUT / "refsim" / "manifest.json")
    L = [head(R, "Phase 10B.2：计算成本（Mac MPS）"), "## 表 I", "", "| 方法 | 离线成本 | 在线延迟 / 张 | 峰值内存 | 额外存储 |", "|---|---|---|---|---|"]
    t = tm["median_s"]
    L.append(f"| KB-only 参考图 prior（Global + Local） | Global {rs['timing_offline']['global_s']} s；Local {rs['timing_offline']['local_s']} s（{rs['timing_offline']['local_pairs']} 对 S00） | "
             f"约 0.001 s（查表 + 减法） | {rs['memory'].get('rss_max_GiB')} GiB RSS / {rs['memory'].get('mps_driver_GiB', '-')} GiB MPS | 两个 373 × 1492 矩阵 + prior（本地缓存） |")
    L.append(f"| 完整在线路径（原图编码 + F-T02 + R03 + ROI 编码 + ROI Global + Top-10 S00 + 校正 / 融合 / 规则） | - | {t['total_online_s']:.3f} s | "
             f"{tm['memory'].get('rss_max_GiB')} GiB RSS / {tm['memory'].get('mps_driver_GiB')} GiB MPS | 无新增查询缓存 |")
    L += ["", "## 在线分项（前 10 张 dev TopCam 图像的中位数）", "", "| 步骤 | 秒 |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in t.items()]
    L += ["", "- 本阶段没有重新编码任何查询图像或参考图：识别实验复用冻结的 pooled / token 缓存（TopCam 行），计时单独对 10 张图像从像素重算完整路径。",
          "- 融合、校正和一致性规则本身每张图约 1 ms；在线延迟主要来自 R03 定位（CPU）与 Top-10 局部匹配。",
          "- Phase 10B.1 的效率记录已在其结果提交 71f80e4 中补齐（单张 TopCam：R00 0.15 s、R03 0.33 s、R04 0.20 s、R05 SAM 5.29 s），本阶段未修改其历史结果。", ""]
    (ROOT_REPORTS / "phase10b2_efficiency.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    R = read_json(resolve_path("reports") / "phase10b2_eval.json")
    for f in (baseline_audit, multi_branch, hubness, discriminability, correction, conservative, oracle, ablation, efficiency):
        f(R)
    print("reports written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
