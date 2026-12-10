# Phase 10A+ Stage 7：受控组合、最终消融与失败诊断

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。

## 链条决策

| 步骤 | 计算 | 保留 | 预处理 / 规格 | 父方法 | 理由 |
|---|---|---|---|---|---|
| A01 | True | True | P02 / S00 | L04 | P* entered (Stage 3) |
| A02 | False | False | - / - | - | no foreground module entered (Stage 4) |
| A03 | False | False | - / - | - | no correspondence module entered (Stage 5) |
| A04 | False | False | - / - | - | CCLM did not enter (D01 vs L08-U failed) |
| A05 | True | - | - / A01 | - | - |

## 表 F：最终消融

| 方法 | 保持几何 | Soft FG | 结构感知 | 候选对比 | L2 | F1 | MRR |
|---|---|---|---|---|---|---|---|
| A00 局部：L04（P00 S00） | - | - | - | - | 33.1 | 24.3 | 0.460 |
| A00 融合：L08-F（R14 + Foreground） | - | Hard | - | - | 41.1 | 31.0 | 0.561 |
| L08-U（R14 + Uniform） | - | - | - | - | 41.1 | 34.4 | 0.551 |
| A01 | P02 | - | - | - | 37.1 | 29.0 | 0.525 |
| A05（R14 + 链条局部） | P02 | - | - | - | 45.2 | 37.3 | 0.585 |

## 最终方法的比较

| 比较 | 类型 | ΔL2 [95% CI dup] | ΔMRR [CI] | ΔF1 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|
| H8: A05 vs C00-F | primary | +4.0 [-5.0, +13.1] | +0.024 [-0.033, +0.081] | +6.3 | 13 / 8 | 9 / 6 | 0.607 | 1.000 | consistent_positive_signal |
| A05-vs-L00 | secondary | +10.5 [+2.5, +18.8] | +0.074 [+0.030, +0.121] | +13.2 | 15 / 2 | 10 / 1 | 0.012 | - | statistically_supported |
| A05-vs-C00-U | secondary | +4.0 [-0.8, +9.5] | +0.034 [+0.004, +0.069] | +3.0 | 7 / 2 | 6 / 2 | 0.289 | - | statistically_supported |
| A05-FA07-vs-L02 | secondary | +6.5 [-0.9, +14.4] | +0.049 [+0.006, +0.095] | +6.4 | 12 / 4 | 8 / 3 | 0.227 | - | statistically_supported |
| A05-FT02-vs-L01 | secondary | +12.9 [+5.5, +20.9] | +0.096 [+0.050, +0.144] | +10.9 | 16 / 0 | 10 / 0 | 0.002 | - | statistically_supported |
| A05-FA07-vs-C02-F | secondary | +3.2 [-7.1, +13.3] | +0.018 [-0.043, +0.081] | +5.0 | 15 / 11 | 10 / 8 | 0.815 | - | consistent_positive_signal |
| A01-vs-L04 | secondary | +4.0 [-4.3, +12.6] | +0.065 [+0.013, +0.121] | +4.7 | 12 / 7 | 10 / 4 | 0.180 | - | statistically_supported |

## Gate

- Gate A：True，模块 [{'module': 'P02-U', 'A1_entered': True, 'A2_topcam_ok': True, 'topcam': 0.298387, 'parent_topcam': 0.153226}]；同预处理 Local − Global：{'P01': -7.3, 'P02': 9.7, 'P03': -4.8, 'P00': 11.3}。
- Gate B：False。

| 臂 | B1 成对胜率 | B2 hubness | B3 止血钳 | B4 中性 | B5 类型 | 通过 |
|---|---|---|---|---|---|---|
| S01 | False（-8.8 [-16.1, -1.2]） | False（20.2 → 21.0） | False（70.1 → 67.4） | True（-） | True（4） | **False** |
| S02 | True（+1.7 [+0.2, +3.3]） | False（20.2 → 21.8） | True（70.1 → 73.6） | True（-） | True（4） | **False** |
| D01 | False（-8.6 [-14.7, -2.9]） | False（18.5 → 19.4） | True（70.1 → 72.2） | True（0.0） | False（1） | **False** |

- Gate C：True。

| 条件 | 结果 |
|---|---|
| C1_gain | True |
| C2_beats_stage1 | True |
| C3_unique_net_vs_L08F | True |
| C4_f1_mrr | True |
| C5_ratio | True |
| C6_corruption | True |
| C7_type_share | True |
| C8_topcam | True |
| C9_cost | True |

数值：A05 L2 45.2 vs L08-F 41.1；Stage 1 最强简单融合 C01-U 43.5；相对 L08-F 唯一对净 +3、ΔF1 +6.3、ΔMRR +0.024；相对 R14 纠正 15 / 破坏 2，破坏率 4.7，最大单类型 type:metzenbaum_scissors 占 20.0；链条局部 A01 TopCam 29.8（L04 15.3）；完整 94 类 1.0686 s / 记录，Top-10 0.1747 s / 记录（各变体中的最大值）。

**判定：GO**（A05 的局部来源：A01；仅来自简单模块：True）。

## 表 G：失败子集

| 子集 | N | R14 | F-A07 | L08-F | A05 | 成对胜率 L04 → 链条局部 |
|---|---|---|---|---|---|---|
| all | 124 | 34.7 | 39.5 | 41.1 | 45.2 | - |
| unique_pairs | 94 | 34.0 | 39.4 | 40.4 | 43.6 | - |
| R14_wrong | 81 | 0.0 | 12.3 | 13.6 | 18.5 | 66.3 → 74.7 |
| GT_in_R14_top10 | 105 | 41.0 | 46.7 | 48.6 | 53.3 | - |
| hemostatic_forceps_kb_family | 30 | 6.7 | 20.0 | 16.7 | 20.0 | 70.1 → 81.2 |
| needle_holder_tissue_group | 38 | 39.5 | 36.8 | 60.5 | 57.9 | 71.9 → 84.3 |
| CAKI_stable_but_wrong | 17 | 0.0 | 0.0 | 11.8 | 0.0 | - |

## 针持与组织钳（逐类型正确数）

| 类型 | n | L00 | L02 | C00-F | A05 |
|---|---|---|---|---|---|
| type:mayo_hegar_needle_holder | 10 | 9 | 8 | 7 | 10 |
| type:allis_tissue_forceps | 6 | 0 | 0 | 5 | 2 |
| type:backhaus_towel_clamp | 6 | 4 | 3 | 5 | 6 |
| type:kelly_hemostatic_forceps | 8 | 0 | 0 | 2 | 1 |
| type:mixter_right_angle_forceps | 6 | 2 | 2 | 3 | 3 |
| type:webster_needle_holder | 2 | 0 | 1 | 1 | 0 |

Phase 10A L08-F 相对 R14 的 11 个纠正、3 个破坏：A05 保留其中 5 个纠正，恢复 3 个破坏。

A05 相对 R14 的逐类型净纠正：{'type:scalpel_handle': -2, 'type:kelly_hemostatic_forceps': 1, 'type:mayo_hegar_needle_holder': 1, 'type:metzenbaum_scissors': 3, 'type:crile_hemostatic_forceps': 2, 'type:allis_tissue_forceps': 2, 'type:mixter_right_angle_forceps': 1, 'type:backhaus_towel_clamp': 2, 'type:sponge_holding_forceps': 2, 'type:gelpi_retractor': 1}；L08-F 相对 R14：{'type:kelly_hemostatic_forceps': 2, 'type:mayo_hegar_needle_holder': -2, 'type:allis_tissue_forceps': 5, 'type:mixter_right_angle_forceps': 1, 'type:backhaus_towel_clamp': 1, 'type:webster_needle_holder': 1}。

## 单视角（TopCam-only / SideView-only / 双视角，完整 94 类 L2）

| 方法 | TopCam | SideView | 双视角 |
|---|---|---|---|
| L03 | 22.6 | 4.0 | 21.8 |
| L04 | 15.3 | 5.6 | 33.1 |
| L05 | 22.6 | 5.6 | 24.2 |
| P01-G | 23.4 | 4.8 | 23.4 |
| P01-U | 18.5 | 5.6 | 16.1 |
| P02-G | 27.4 | 6.5 | 27.4 |
| P02-U | 29.8 | 8.9 | 37.1 |
| P03-G | 22.6 | 7.3 | 29.8 |
| P03-U | 16.9 | 8.9 | 25.0 |
| M02 | 29.8 | 12.1 | 32.3 |
| M03 | 25.8 | 7.3 | 28.2 |
| M04 | 21.8 | 7.3 | 19.4 |
| S01 | 11.3 | 0.0 | 9.7 |
| S02 | 13.7 | 5.6 | 31.5 |
| A01 | 29.8 | 8.9 | 37.1 |

## 参考图形式（共同覆盖类型，数量对齐）

共同覆盖记录 n = 110。数量对齐：每个类型两种形式各取 min(照片数, 线图数) 张（按 KB 的 rank_in_type）。

| 方法 | 照片 | 线图 | 照片（对齐） | 线图（对齐） | 全部 | 对齐后差 照片 − 线图 [95% CI] |
|---|---|---|---|---|---|---|
| L03 | 26.4 | 8.2 | 22.7 | 9.1 | 24.5 | +13.6 [+1.7, +25.9] |
| L04 | 29.1 | 10.9 | 29.1 | 20.0 | 35.5 | +9.1 [-2.7, +20.9] |
| L05 | 24.5 | 17.3 | 25.5 | 20.9 | 26.4 | +4.5 [-6.7, +16.1] |
| CHAIN | 30.0 | 20.0 | 36.4 | 23.6 | 38.2 | +12.7 [-0.9, +26.1] |

照片与线图来自不同厂商和型号，参考图数量也不同；差异不能解释为单一因果效应。

## 逐家族 L2

| 家族 | n | L00 | L03 | L04 | C00-F | A05 |
|---|---|---|---|---|---|---|
| Clamps | 54 | 14.8 | 13.0 | 25.9 | 31.5 | 33.3 |
| Forceps | 22 | 45.5 | 31.8 | 45.5 | 45.5 | 45.5 |
| Scissors | 18 | 44.4 | 22.2 | 66.7 | 44.4 | 61.1 |
| Needle Holders | 12 | 75.0 | 66.7 | 16.7 | 66.7 | 83.3 |
| Retractors | 12 | 50.0 | 8.3 | 25.0 | 50.0 | 58.3 |
| Scalpel Handles | 6 | 33.3 | 0.0 | 0.0 | 33.3 | 0.0 |
