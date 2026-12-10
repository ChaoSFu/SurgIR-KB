# Phase 10A：配对判别诊断（表 D）

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10a_eval.py` 生成（2026-12-10T11:20:12Z，bootstrap 10000 次）。

对 GT 在 R14 Top-10 内的记录：胜率 = 平均_记录 平均_c [score(GT) > score(c)]，c 为 Top-10 中评价类型不同于 GT 的候选，同分记 0.5。全局用 R12b（或 768 全局）的类型分数，局部用对应局部方法的类型分数。只比较排序胜负，不比较原始 margin。

## 表 D

| 方法 | 对照 | GT 在候选内 N | 全局胜率 | 局部胜率 | 差 [重复组 95% CI] | R14 Top-1 错误时 N | Global wrong / Local correct | Global correct / Local wrong | 两者都对 | 两者都错 |
|---|---|---|---|---|---|---|---|---|---|---|
| Uniform Patch | Global I2I (R12b) | 105 | 68.8 | 77.2 | +8.4 [+2.4, +15.0] | 62 | 19 | 2 | 8 | 33 |
| Foreground Patch | Global I2I (R12b) | 105 | 68.8 | 79.7 | +10.9 [+3.1, +19.4] | 62 | 26 | 3 | 7 | 26 |
| High-res Foreground Patch | Global I2I (R12b) | 105 | 68.8 | 75.5 | +6.7 [-1.1, +14.5] | 62 | 34 | 6 | 4 | 18 |
| High-res Foreground Patch | High-resolution Global I2I | 105 | 61.7 | 75.5 | +13.8 [+6.7, +21.1] | 62 | 32 | 2 | 6 | 22 |

四格表的“对”指 GT 的分数高于 R14 Top-1 干扰项的分数（只在 R14 Top-1 错误且 GT 在 Top-10 内的记录上）。

## 子集上的胜率（全局 L03 / 局部 L05）

| 子集 | N | 全局胜率 | 局部胜率 |
|---|---|---|---|
| R14_wrong | 81 | 53.0 | 71.2 |
| GT_in_R14_top10 | 105 | 68.8 | 79.7 |
| R14_wrong_same_family | 56 | 54.3 | 74.3 |
| R14_wrong_cross_family | 25 | 48.9 | 61.5 |
| CAKI_stable_but_wrong | 17 | 10.1 | 68.1 |
| hemostatic_forceps_kb_family | 30 | 77.8 | 66.0 |

## 参考图形式（GT 类型同时有照片和线图参考图的记录）

可比记录 110 条。

| 方法 | 全部参考图 L2 | 只用照片 L2 | 只用线图 L2 | 差（照片 − 线图）[重复组 CI] | MRR 照片 / 线图 |
|---|---|---|---|---|---|
| Global I2I (R12b) | 24.5 | 26.4 | 8.2 | +18.2 [+5.8, +30.5] | 0.394 / 0.250 |
| Uniform Patch Matching | 35.5 | 29.1 | 10.9 | +18.2 [+5.5, +30.6] | 0.433 / 0.301 |
| Foreground Patch Matching | 26.4 | 24.5 | 17.3 | +7.3 [-5.6, +20.2] | 0.412 / 0.350 |

混杂因素：同一类型的照片与线图来自不同厂商、型号，数量也不同；不能把差距解释为单一原因。
