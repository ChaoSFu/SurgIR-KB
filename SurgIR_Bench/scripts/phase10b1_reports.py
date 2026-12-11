#!/usr/bin/env python3
"""Phase 10B.1 committed reports (aggregate tables only; ../reports/phase10b1_*.md) from reports/phase10b1_eval.json,
reports/phase10b1_stage0_eval.json and the GT-free run manifests. The final summary is written separately (its answers need
the tables). No per-sample GT detail is written."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path  # noqa: E402

ROOT_REPORTS = Path(__file__).resolve().parents[2] / "reports"
CFG = load_yaml(resolve_path("configs/phase10b1_localization.yaml"))
OUT = resolve_path(CFG["out_dir"])
NAME = {"R00": "R00 整图", "R01": "R01 固定中心裁剪", "R02": "R02 冻结 P02（仅查询侧，UFG 专用）", "R03": "R03 通用前景（gfg_v2）",
        "R04": "R04 SigLIP2 边界对比显著性", "R05": "R05 SAM ViT-B 非背景并集", "AMC-R03": "AMC-R03 面积匹配中心裁剪", "AMC-R04": "AMC-R04 面积匹配中心裁剪",
        "AMC-R05": "AMC-R05 面积匹配中心裁剪"}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def sg(x, s=100, d=1):
    return "-" if x is None else f"{s * x:+.{d}f}"


def pf(x):
    return "-" if x is None else (f"{x:.1e}" if x < 0.001 else f"{x:.3f}")


def head(R, title, extra=""):
    return (f"# {title}\n\n> UFG-SIC dev_v2（{R['n']} 条记录，{R['unique_pairs']} 个唯一图像对，188 张查询图像，94 类候选空间）。**development-set exploratory evidence**："
            f"dev_v2 已被反复使用，统计显著性不代表独立确认。主要终点为 TopCam-only L2。由 `SurgIR_Bench/scripts/eval_phase10b1.py` / `phase10b1_reports.py` 生成"
            f"（{R['created_at'][:19]}Z，bootstrap {R.get('n_resamples', 10000)} 次）。协议：`SurgIR_Bench/docs/phase10b1_protocol.md`。{extra}\n")


def cmp_table(rows: list[tuple[str, dict]], holm=False):
    L = ["| 比较 | ΔL2 [95% CI 重复组] | ΔL2 [CI 类别] | ΔMRR [CI] | ΔF1 | 唯一对 ΔL2 | 纠正 / 破坏 | 唯一对 +/- | McNemar p |" + (" Holm p |" if holm else "") + " 证据等级 |",
         "|---|---|---|---|---|---|---|---|---|" + ("---|" if holm else "") + "---|"]
    for k, c in rows:
        lo, hi = c["dL2_ci_dup"]
        clo, chi = c["dL2_ci_class"]
        mlo, mhi = c["dMRR_ci_dup"]
        L.append(f"| {k} | {sg(c['dL2'])} [{100 * lo:+.1f}, {100 * hi:+.1f}] | [{100 * clo:+.1f}, {100 * chi:+.1f}] | {c['dMRR']:+.3f} [{mlo:+.3f}, {mhi:+.3f}] | "
                 f"{sg(c['dF1'])} | {sg(c['dL2_unique'])} | {c['gained']} / {c['lost']} | {c['unique_gained']} / {c['unique_lost']} | {pf(c['p_mcnemar'])} |" +
                 (f" {pf(c.get('holm_p'))} |" if holm else "") + f" {c['level']} |")
    return "\n".join(L) + "\n"


def mrow(R, n, label=None):
    m = R["metrics"].get(n)
    if not m:
        return None
    return f"| {label or n} | {pct(m['L1_acc'])} | {pct(m['L2_acc'])} | {pct(m['L2_macro_f1'])} | {f3(m['MRR'])} | {pct(m['R@10'])} | {pct(m['unique_pair_L2_acc'])} |"


# ---------------------------------------------------------------------------------------------------- 1 baseline audit
def baseline_audit(R):
    S0 = R["stage0"]
    au = read_json(OUT / "audit" / "audit.json")
    L = [head(R, "Phase 10B.1 Stage 0：冻结资产审计、基线复现与单视角失败诊断"), "## 冻结资产", "",
         "| 检查 | 结果 |", "|---|---|"]
    for k, v in au["checks"].items():
        L.append(f"| {k} | {'通过' if v else '**未通过**'} |")
    si = au["siglip2_interface"]
    L += ["", f"- KB v1 sha256 `{au['kb_v1_hash']['before']['sha256'][:16]}…`（运行前后一致），FineG KB v1 `{au['fineg_kb']['content_hash'][:16]}…`，"
          f"参考图 {au['fineg_kb']['n_refs']} 张（照片 {au['reference_modality'].get('photo')}，线图 {au['reference_modality'].get('illustration')}），{au['fineg_kb']['n_types']} 类。",
          f"- Phase 10B.0 的 dev / test 冻结排名逐文件 sha256 未变（dev {au['frozen_phase10b0']['dev']['rankings']} 个，test {au['frozen_phase10b0']['test']['rankings']} 个）。",
          f"- SigLIP2 接口审计：`last_hidden_state` {si['last_hidden_state']}，`pooler_output` {si['pooler_output']}，池化头 `{si['pooling_head']}`"
          f"（内部 `{si['pooling_head_attention']}`），attn 实现 `{si['attn_implementation']}`，encoder attentions：{si['encoder_attentions']}。R04 只用 576 个 token，不用注意力图。",
          f"- R05 模型：`{au['sam']['config']['model_id']}` @ `{au['sam']['config']['revision'][:12]}`，权重 sha256 `{au['sam'].get('weights_sha256', '')[:16]}…`，"
          f"{au['sam'].get('weights_bytes', 0) / 1e6:.0f} MB，许可 {au['sam'].get('license')}；`{au['sam'].get('automatic_mask_proposal')}`。", "",
          "## 基线复现（dev_v2，所有视角）", "",
          "每个排名都与冻结排名逐条一致（`diag_dev_v2`、Phase 8、Phase 10A+、Phase 10B.0 dev）："
          f"{sum(read_json(OUT / 'baselines' / 'rank_manifest.json')['checks'].values())} 项检查全部通过；指标检查 {sum(S0['checks'].values())}/{len(S0['checks'])} 通过。", "",
          "| 方法 | TopCam L2 | SideView L2 | Dual L2 | TopCam MRR | Dual MRR | TopCam F1 |", "|---|---|---|---|---|---|---|"]
    names = {"B-R12b": "R12b Global I2I", "B-R13": "R13 I2T", "B-R14": "R14 / SurgIR-R", "B-T02": "T02 Name + Alias I2T", "B-FT02": "F-T02",
             "B-P00L": "P00 Uniform（整图局部）", "B-P02G": "P02 Global（裁剪图全局）", "B-P02L": "P02 Uniform（裁剪图局部）", "B-MGv1": "SurgIR-MG-v1",
             "B-FT02+P00L": "F-T02 + P00 Local", "B-FT02+P02G": "F-T02 + P02 Global"}
    M = S0["metrics"]
    for k, nm in names.items():
        t, s, d = M.get(f"{k}@top"), M.get(f"{k}@side"), M.get(k)
        L.append(f"| {nm} | {pct(t and t['L2_acc'])} | {pct(s and s['L2_acc'])} | {pct(d and d['L2_acc'])} | {f3(t and t['MRR'])} | {f3(d and d['MRR'])} | {pct(t and t['L2_macro_f1'])} |")
    L += ["", "## SurgIR-MG-v1 相对 F-T02 的纠正与破坏（dev）", "", "| 比较 | 纠正 | 破坏 | 净 | 破坏率 | 唯一对净 |", "|---|---|---|---|---|---|"]
    for k, t in S0["transitions"].items():
        L.append(f"| {k} | {t['corrected']} | {t['corrupted']} | {t['net']:+d} | {pct(t['corruption_rate'])} | {t['unique']['net']:+d} |")
    D = S0["diagnostics"]
    L += ["", "## 单视角失败诊断（TopCam，SurgIR-MG-v1 vs F-T02，dev；只做诊断）", "",
          "| 类别 | n | P02 裁剪成功 | ROI 面积中位数 | 局部 Top-1 = 全局 Top-1 | 局部 Top-1 的全局排名（中位数） | 最佳参考图为照片 | 最佳参考图 hub 次数（中位数） | 局部分数 margin（中位数） |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in ("corrected", "corrupted", "both_correct", "both_wrong"):
        x = D[k]
        if not x.get("n"):
            L.append(f"| {k} | 0 | - | - | - | - | - | - | - |")
            continue
        L.append(f"| {k} | {x['n']} | {pct(x['p02_crop_ok_share'])} | {x['roi_area_median']:.2f} | {pct(x['local_top1_equals_global_top1_share'])} | "
                 f"{x['global_rank_of_local_top1_median']:.1f} | {pct(x['best_ref_photo_share'])} | {x['best_ref_hub_count_median']:.1f} | {x['local_margin_median']:.4f} |")
    h = D["reference_hubness_topCam_P02"]
    L += ["", f"- 参考图 hubness（P02 局部，TopCam）：{h['query_images']} 张查询图像的最佳参考图只有 {h['distinct_best_refs']} 张不同的图，"
          f"最集中的一张占 {pct(h['top1_ref_share'])}%，前 5 张占 {pct(h['top5_refs_share'])}%。",
          "- 被破坏的记录中，局部 Top-1 从不等于 F-T02 Top-1，并且局部分数的 margin 与正确记录相当：局部证据在这些记录上“有把握地选错”，不是低置信度的噪声。",
          "- 纠正与破坏数量都很小（dev TopCam 各 4 条），这些描述只作诊断，不用于设计规则。", ""]
    (ROOT_REPORTS / "phase10b1_baseline_audit.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- 2 localization
def localization(R):
    A = R["table_A"]
    L = [head(R, "Phase 10B.1：定位质量（无标签工程诊断）", "**Localization quality is assessed using engineering diagnostics, not annotated segmentation ground truth.**"),
         "## 表 A：定位质量（188 张查询图像；TopCam / SideView 分列见下）", "",
         "| 方法 | 成功裁剪 | 回退 | ROI 面积中位数（全部 / 仅裁剪） | 自身 mask 前景占比中位数 | 截断代理（TopCam） | 与 P02 框 IoU 中位数 | 定位耗时 / 图 | ROI 编码耗时 / 图 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a in R["arms"]:
        if a == "R00":
            L.append("| R00 整图 | - | - | 1.00 | NOT_AVAILABLE | 0.0 | - | 0 | 复用 P00 |")
            continue
        x = A.get(a, {})
        s = x.get("summary")
        if not s:
            continue
        enc = x.get("encode") or {}
        L.append(f"| {NAME.get(a, a)} | {s['successful_crop']} | {s['fallback']}（{pct(s['fallback_rate'])}%） | {s['roi_area_q10_25_50_75_90'][2]:.2f} / "
                 f"{s['roi_area_median_cropped'] if s['roi_area_median_cropped'] is not None else '-'} | {s['occupancy_median']} | "
                 f"{pct(s.get('truncation_proxy_rate_topCam'))} | {s.get('proxy_iou_with_p02_median') if s.get('proxy_iou_with_p02_median') is not None else '-'} | "
                 f"{s['localize_s_per_image_median']:.3f} s | {enc.get('encode_s_per_image', '复用') if a != 'R02' else '复用 P02'} |")
    L += ["", "## 分视角", "", "| 方法 | TopCam 回退 | TopCam ROI 面积中位数 | SideView 回退 | SideView ROI 面积中位数 | 回退原因 |", "|---|---|---|---|---|---|"]
    for a in R["arms"]:
        s = (A.get(a) or {}).get("summary")
        if not s:
            continue
        L.append(f"| {NAME.get(a, a)} | {s['topCam']['fallback']}/94 | {s['topCam']['roi_area_q10_25_50_75_90'][2]:.2f} | {s['sideView']['fallback']}/94 | "
                 f"{s['sideView']['roi_area_q10_25_50_75_90'][2]:.2f} | {', '.join(f'{k.split(':')[-1]} {v}' for k, v in s['fallback_reasons'].items()) or '-'} |")
    L += ["", "注：", "- 截断代理 = TopCam 图像中“UFG fgp_v2 前景 mask 有 > 10% 落在 ROI 外”的比例；fgp_v2 是 UFG 专用规则，只作代理诊断，不是 GT，也不是任何定位器的输入。",
          "- 与 P02 框的 IoU 是与 UFG 专用框的一致性，不是定位正确率，也没有被当作优化目标。",
          "- R04 不新增编码：显著性直接用全局检索本来就需要的整图 token；R05 是额外的 SAM ViT-B 前向（约 93.7 M 参数）。", "",
          "## 无标签检查与修订", "",
          "- R03 v1（`gfg_v1`）的颜色阈值落在托盘自身颜色变化之内，113/188 回退（TopCam 81/94）；按协议修订 A1 改为 `gfg_v2`（Otsu 自适应颜色阈值 + 3 × 3 去噪），"
          "在任何识别准确率之前完成，只试了一个方案。",
          "- R04 的显著 token 很少且分散，大多数 ROI 过大或过小而回退；按协议 4.5 保持冻结，作为“显著性未能稳定定位器械”的结果报告。",
          "- 面积匹配中心裁剪（AMC）与对应自动 ROI 尺寸相同，但截断代理显著更高：放大本身会裁掉器械，ROI 的位置是有信息的。"]
    P = R.get("perturbation") or {}
    if P:
        L += ["", "## Stage 6：颜色扰动下的 ROI 稳定性（TopCam 94 张，只看定位，不做识别；合成扰动，不是临床跨域数据）", "",
              "| 方法 | 扰动 | IoU 中位数 | IoU P10 | IoU ≥ 0.8 的比例 | 回退翻转 | 面积变化中位数 |", "|---|---|---|---|---|---|---|"]
        for a, rr in P.items():
            for k, v in rr.items():
                L.append(f"| {a} | {k} | {v['iou_median']:.3f} | {v['iou_q10']:.3f} | {pct(v['share_iou_ge_0.8'])} | {v['fallback_flips']} | {v['area_change_median']:+.3f} |")
    L.append("")
    (ROOT_REPORTS / "phase10b1_localization_results.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- 3 query ROI
def query_roi(R):
    M = R["metrics"]
    L = [head(R, "Phase 10B.1：查询侧定位对照（参考侧固定为冻结整图表示）"), "## 表 B：查询 ROI 的直接识别（TopCam-only，94 类全空间）", "",
         "| 定位 | Global L2 | Local L2 | Local − Global | Global F1 | Local F1 | Global MRR | Local MRR |", "|---|---|---|---|---|---|---|---|"]
    for a in R["arms"]:
        g, l_ = M.get(f"Q-{a}-G@top"), M.get(f"Q-{a}-L@top")
        if g and l_:
            L.append(f"| {NAME.get(a, a)} | {pct(g['L2_acc'])} | {pct(l_['L2_acc'])} | {sg(l_['L2_acc'] - g['L2_acc'])} | {pct(g['L2_macro_f1'])} | {pct(l_['L2_macro_f1'])} | "
                     f"{f3(g['MRR'])} | {f3(l_['MRR'])} |")
    L += ["", "## 表 C：TopCam-only 融合（候选生成器统一为原图冻结 F-T02 Top-10，k = 60）", "",
          "| 方法 | L1 | L2 | F1 | MRR | 纠正 | 破坏 | 破坏率 |", "|---|---|---|---|---|---|---|---|"]
    T = R["transitions"]
    m0 = M["G0@top"]
    L.append(f"| G0 冻结 F-T02 | {pct(m0['L1_acc'])} | {pct(m0['L2_acc'])} | {pct(m0['L2_macro_f1'])} | {f3(m0['MRR'])} | - | - | - |")
    for a in R["arms"]:
        for g in ("G1", "G2"):
            n = f"{g}-{a}@top"
            if n in M:
                t = T.get(f"{n}-vs-G0@top", {})
                L.append(f"| {g}-{a}（F-T02 + {'ROI Global' if g == 'G1' else 'ROI Local'}） | {pct(M[n]['L1_acc'])} | {pct(M[n]['L2_acc'])} | {pct(M[n]['L2_macro_f1'])} | "
                         f"{f3(M[n]['MRR'])} | {t.get('corrected', '-')} | {t.get('corrupted', '-')} | {pct(t.get('corruption_rate'))} |")
    if "B-MGv1@top" in M:
        t = T.get("B-MGv1@top-vs-G0@top", {})
        L.append(f"| SurgIR-MG-v1（两端 P02） | {pct(M['B-MGv1@top']['L1_acc'])} | {pct(M['B-MGv1@top']['L2_acc'])} | {pct(M['B-MGv1@top']['L2_macro_f1'])} | "
                 f"{f3(M['B-MGv1@top']['MRR'])} | {t.get('corrected', '-')} | {t.get('corrupted', '-')} | {pct(t.get('corruption_rate'))} |")
    L += ["", "## 主要比较（TopCam，Holm 校正，只对实际评价的比较）", "", cmp_table([(k, R["primary"][k]) for k in R["primary_family"]], holm=True),
          "## 预先登记的次要比较（TopCam）", ""]
    keys = [k for k in R["secondary"] if k.endswith("@top") and not k.startswith("A0")]
    L.append(cmp_table([(k, R["secondary"][k]) for k in keys]))
    (ROOT_REPORTS / "phase10b1_query_roi_results.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- 4 reference ablation
def reference(R):
    L = [head(R, "Phase 10B.1 Stage 4：参考侧定位消融")]
    sel = R.get("selection") or {}
    L += ["## 进入规则", "", f"- 预先登记：通过 Gate A 的通用定位器中取最简单的（R03 → R04 → R05），更复杂者需 G2 TopCam L2 至少高 3 pp 且破坏率不更高才替换。",
          f"- 合格：{', '.join(sel.get('eligible') or []) or '无'}；选中：**{sel.get('stage4_localizer') or 'GATE_NOT_PASSED'}**。", ""]
    if R.get("stage4") == "GATE_NOT_PASSED" or not isinstance(R.get("stage4"), dict):
        L.append("没有通用定位器通过 Gate A，Stage 4 记为 **GATE_NOT_PASSED**。\n")
    else:
        S4 = R["stage4"]
        lab = {"A00": "整图 | 整图", "A01": f"{sel['stage4_localizer']} | 整图", "A02": f"整图 | {sel['stage4_localizer']}", "A03": f"{sel['stage4_localizer']} | {sel['stage4_localizer']}",
               "A04": "P02 | P02（= SurgIR-MG-v1 的两端处理）"}
        L += ["## 表 D：TopCam-only L2", "", "| ID | 查询 ROI | 参考 ROI | Global L2 | Local L2 | F-T02 + Global | F-T02 + Local |", "|---|---|---|---|---|---|---|"]
        for aid, v in S4.items():
            q, r = lab[aid].split(" | ")
            L.append(f"| {aid} | {q} | {r} | {pct(v['G'])} | {pct(v['L'])} | {pct(v['FG'])} | {pct(v['FL'])} |")
        L += ["", "## 表 D（次要）：SideView-only 与 Dual-view L2", "", "| ID | Side Global | Side Local | Side F+L | Dual Global | Dual Local | Dual F+G | Dual F+L |", "|---|---|---|---|---|---|---|---|"]
        for aid, v in S4.items():
            L.append(f"| {aid} | {pct(v['G_side'])} | {pct(v['L_side'])} | {pct(v['FL_side'])} | {pct(v['G_dual'])} | {pct(v['L_dual'])} | {pct(v['FG_dual'])} | {pct(v['FL_dual'])} |")
        L += ["", "## 比较（次要，预先登记）", "", cmp_table([(k, R["secondary"][k]) for k in R.get("stage4_comparisons", [])])]
        T = R["transitions"]
        L += ["## 纠正 / 破坏（相对 TopCam F-T02）", "", "| 方法 | 纠正 | 破坏 | 净 | 唯一对净 | 破坏率 |", "|---|---|---|---|---|---|"]
        for k in ("A01-FL@top", "A02-FL@top", "A03-FL@top", "A04-FL@top"):
            t = T.get(f"{k}-vs-G0@top")
            if t:
                L.append(f"| {k} | {t['corrected']} | {t['corrupted']} | {t['net']:+d} | {t['unique']['net']:+d} | {pct(t['corruption_rate'])} |")
        L.append("")
    (ROOT_REPORTS / "phase10b1_reference_roi_ablation.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- 5 single view
def single_view(R):
    M = R["metrics"]
    L = [head(R, "Phase 10B.1：单视角与双视角"), "## 表 E：L2（单视角流程每一步都从单一视角重算；融合的候选集来自同一视角的 F-T02）", "",
         "| 方法 | TopCam-only | SideView-only | Dual-view |", "|---|---|---|---|"]
    rows = [("B-R12b", "R12b Global I2I"), ("B-R14", "R14"), ("B-FT02", "F-T02（G0）"), ("B-P02L", "P02 Local（两端 P02）"), ("B-MGv1", "SurgIR-MG-v1")]
    rows += [(f"Q-{a}-L", f"{a} Local（直接）") for a in R["arms"]] + [(f"G2-{a}", f"F-T02 + {a} Local") for a in R["arms"]]
    for n, lab in rows:
        t, s, d = M.get(f"{n}@top"), M.get(f"{n}@side"), M.get(n)
        if t or d:
            L.append(f"| {lab} | {pct(t and t['L2_acc'])} | {pct(s and s['L2_acc'])} | {pct(d and d['L2_acc'])} |")
    T = R["transitions"]
    L += ["", "## 融合的纠正 / 破坏（同一视角的 F-T02 为参照）", "", "| 方法 | TopCam 纠正/破坏 | SideView 纠正/破坏 | Dual 纠正/破坏 |", "|---|---|---|---|"]
    for a in R["arms"]:
        cells = []
        for k in (f"G2-{a}@top-vs-G0@top", f"G2-{a}@side-vs-G0@side", f"G2-{a}-vs-G0"):
            t = T.get(k)
            cells.append(f"{t['corrected']} / {t['corrupted']}" if t else "-")
        L.append(f"| G2-{a} | {' | '.join(cells)} |")
    t = T.get("B-MGv1-vs-G0")
    if t:
        L.append(f"| SurgIR-MG-v1 | {T['B-MGv1@top-vs-G0@top']['corrected']} / {T['B-MGv1@top-vs-G0@top']['corrupted']} | - | {t['corrected']} / {t['corrupted']} |")
    L += ["", "## Dual-view 与 SideView 的次要比较", "", cmp_table([(k, R["secondary"][k]) for k in R["secondary"] if not k.endswith("@top")])]
    (ROOT_REPORTS / "phase10b1_single_view_results.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- 6 corrections
def corrections(R):
    T = R["transitions"]
    L = [head(R, "Phase 10B.1：纠正分析、候选判别与可靠性诊断"), "## 表 F：纠正分析", "",
         "| 比较 | 都对 | 都错 | 纠正 | 破坏 | 净 | 唯一对净 | 破坏率 | 条件纠正（F-T02 错且 GT 在 Top-10） | 正 / 负类型 | 最大单类型占比 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, t in T.items():
        c = t.get("conditional", {})
        L.append(f"| {k} | {t['both_correct']} | {t['both_wrong']} | {t['corrected']} | {t['corrupted']} | {t['net']:+d} | {t['unique']['net']:+d} | {pct(t['corruption_rate'])} | "
                 f"{c.get('corrected', '-')}/{c.get('original_wrong_gt_in_top10', '-')} | {t['types_positive']} / {t['types_negative']} | {pct(t['max_type_share'])} |")
    P = R["pairwise"]
    L += ["", "## 表 G：候选判别（F-T02 TopCam Top-10 内，GT 对竞争者的胜率；平分记 0.5）", "",
          "| 分数 | 全部竞争者 | Top-1 干扰项 | 同家族 | 跨家族 | 止血钳家族 | Crile / Kelly | Metzenbaum / Mayo | Allis / Babcock | 持针器 / 止血钳 |", "|---|---|---|---|---|---|---|---|---|---|"]

    def cell(v, n):
        return "-" if v is None else f"{v:.3f}（{n}）"
    for n, x in P.items():
        fo = x["focus"]
        L.append(f"| {n} | {cell(x['all_mean'], x['n_all'])} | {cell(x['top1_distractor_win'], x['n_top1'])} | {cell(x['same_family'], x['n_same'])} | "
                 f"{cell(x['cross_family'], x['n_cross'])} | {cell(x['hemostatic_family'], x['n_hemostatic'])} | " +
                 " | ".join(cell(*fo[k]) for k in ("Crile / Kelly", "Metzenbaum / Mayo", "Allis / Babcock")) + f" | {cell(*x['needle_holder_vs_hemostatic'])} |")
    L += ["", "括号内为记录数；焦点类别对只作事后探索，不用于类别专用设计。", "", "## 参考图 hubness（TopCam，S00 最佳参考图，旋转取最大）", "",
          "| 查询表示 | 不同最佳参考图数 | 最集中一张的占比 | 前 5 张占比 |", "|---|---|---|---|"]
    for a, h in R["hubness"].items():
        L.append(f"| {a} | {h['distinct_best_refs']} / {h['n']} | {pct(h['top1_share'])} | {pct(h['top5_share'])} |")
    L += ["", "## 可靠性变量（无需 GT 的诊断变量，按 G2 相对 G0 的转移类别描述；未拟合任何模型）", "",
          "| 方法 | 类别 | n | 局部 margin 中位数 | 局部 Top-1 = F-T02 Top-1 | ROI 回退比例 | ROI 面积中位数 |", "|---|---|---|---|---|---|---|"]
    for a, cats in R["reliability"].items():
        for k in ("corrected", "corrupted", "both_correct", "both_wrong"):
            x = cats.get(k)
            if x:
                L.append(f"| {a} | {k} | {x['n']} | {x['local_margin_median']:.4f} | {pct(x['local_top1_eq_ft02_top1'])} | {pct(x.get('fallback_share'))} | "
                         f"{x.get('roi_area_median', '-') if x.get('roi_area_median') is not None else '-'} |")
    L.append("")
    (ROOT_REPORTS / "phase10b1_correction_analysis.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- 7 oracle
def oracle(R):
    L = [head(R, "Phase 10B.1：Oracle 分析（仅诊断，不是可部署算法）"), "## 表 H（TopCam）", "",
         "| ROI | 组合 | Oracle L2（无限制） | Oracle L2（候选集内） | 实际融合 | 实际 L2 | 剩余差距（候选集内 − 实际） |", "|---|---|---|---|---|---|---|"]
    for a, o in R["oracle"].items():
        for k, v in o.items():
            L.append(f"| {a} | {k} | {pct(v['oracle_L2'])} | {pct(v['oracle_L2_in_candidates'])} | {v['actual'] or '-'} | {pct(v['actual_L2'])} | {sg(v['remaining_gap'])} |")
    L += ["", "- 无限制口径：任一方法 Top-1 正确即算对（备选方法可能选到 F-T02 Top-10 之外的类型，融合不可能做到）。",
          "- 候选集内口径：备选方法在 F-T02 Top-10 内排名最高的候选是 GT 才算对，是嵌套 Top-10 融合可达到的上限。", ""]
    (ROOT_REPORTS / "phase10b1_oracle_analysis.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- 8 efficiency
def efficiency(R):
    E = R["efficiency"]
    L = [head(R, "Phase 10B.1：效率（Mac MPS）"), "## 表 I：每张 TopCam 查询图像（前 10 张 dev TopCam 图像的中位数）", "",
         "| 方法 | 额外模型 | 定位 | 原图编码 | ROI 编码 | 全局检索 | 局部匹配（94 类全部） | 局部匹配（F-T02 Top-10） | Top-10 路径合计 | 峰值内存 |", "|---|---|---|---|---|---|---|---|---|---|"]
    extra = {"R05": "SAM ViT-B（93.7 M）", "R04": "无（复用整图 token）"}
    for a in R["arms"]:
        t = (E.get(a) or {}).get("median_s")
        if not t:
            continue
        mm = E[a].get("memory", {})
        L.append(f"| {NAME.get(a, a)} | {extra.get(a, '无')} | {t['localize']:.3f} s | {t['encode_original']:.3f} s | {t['encode_roi']:.3f} s | {t['global']:.4f} s | "
                 f"{t['local_full94']:.3f} s | {t['local_top10']:.3f} s | {t['total_top10_path_s']:.3f} s | {mm.get('rss_max_GiB', '-')} GiB RSS / {mm.get('mps_driver_GiB', '-')} GiB MPS |")
    L += ["", "## 批量运行（188 张查询图像，全部参考图）", "", "| 方法 | S00 对数 | 匹配耗时 | 每对 ms | 查询 token 缓存 |", "|---|---|---|---|---|"]
    for a in R["arms"]:
        x = E.get(a) or {}
        m = x.get("match_all")
        if m:
            L.append(f"| {NAME.get(a, a)} | {m['pairs']} | {m['seconds']} s | {m['ms_per_pair']} | {str(x['disk_GiB']) + ' GiB' if x.get('disk_GiB') is not None else '复用冻结缓存'} |")
    L += ["", "- 批量匹配时间受同时运行的任务影响：R00-R04 与 AMC-R03/R04 的匹配与 SAM 定位同时占用 MPS，R05 / AMC-R05 是之后单独运行的，"
          "因此每对耗时更低；方法之间的比较以上面的单张计时为准（同一台机器、依次单独运行）。"]
    if E.get("reference_cache"):
        rc = E["reference_cache"]
        L += ["", f"- Stage 4 参考 ROI 缓存：{rc['token_cache_GiB']} GiB；编码 {rc['timing']['encode_s_per_image']} s / 张（373 × 4），定位 {rc['timing']['localize_s_per_original']} s / 原始参考图。"]
    L += ["", "- “原图编码”是 F-T02 的全局检索本来就需要的整图前向；R04 的显著性直接用它的 token，因此 R04 只增加 ROI 编码。",
          "- 全局检索时间不含 F-T02 第一阶段的文本打分与 RRF（它们与定位方法无关）；缓存命中后的重排序时间没有被当作端到端时间。", ""]
    (ROOT_REPORTS / "phase10b1_efficiency.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    R = read_json(resolve_path("reports") / "phase10b1_eval.json")
    for f in (baseline_audit, localization, query_roi, reference, single_view, corrections, oracle, efficiency):
        f(R)
    print("reports written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
