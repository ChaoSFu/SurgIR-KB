# Phase 10A+ Stage 4：Soft Foreground

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。ε = 0.1、λ_bg = 0.1 在评分前固定，未搜索。

## 表 D（前景部分）

| 方法 | L2 | Macro-F1 | MRR | TopCam / SideView | 成对胜率（R14 Top-10，参照 → 方法） | 有效 Patch 覆盖 |
|---|---|---|---|---|---|---|
| M00 / S00 Uniform（L04） | 33.1 | 24.3 | 0.460 | 15.3 / 5.6 | 68.8 → 77.2（+8.4 [+2.4, +15.0]） | 576 / 576（均匀） |
| M01 Hard（L05） | 24.2 | 24.7 | 0.408 | 22.6 / 5.6 | 68.8 → 79.7（+10.9 [+3.1, +19.4]） | TopCam 中位数 27.0 个 Patch |
| M02 | 32.3 | 30.7 | 0.464 | 29.8 / 12.1 | 77.2 → 81.2（+4.0 [-0.8, +8.8]） | 扩展一格的 hard mask |
| M03 | 28.2 | 23.0 | 0.443 | 25.8 / 7.3 | 77.2 → 78.1（+0.8 [-2.2, +4.0]） | 软权重和中位数 TopCam 73.52 |
| M04 | 19.4 | 15.2 | 0.332 | 21.8 / 7.3 | 77.2 → 70.9（-6.3 [-12.8, +0.2]） | 同 M03（目标端减背景） |

## 模块进入规则（相对 M00 = L04）

| 候选 | 父方法 | ΔL2 | ΔMRR | ΔF1 | 唯一对净 | 净纠正类型数 | E1 | E2 | E3 | E4 | E5 | 通过 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M02 | L04 | -0.8 | +0.004 | +6.4 | +3 | 7 | True | False | True | True | True | **False** |
| M03 | L04 | -4.8 | -0.017 | -1.4 | -1 | 4 | False | False | True | True | True | **False** |
| M04 | L04 | -13.7 | -0.128 | -9.2 | -11 | 3 | False | False | False | True | True | **False** |

选择结果：F* = **None**。

组合 7.4（P* + F*）：no foreground module entered (Stage 4)；保留 = False。

## 前景质量审计（P00，无标签）

| 图像 | 数量 | 前景像素占比中位数 | 前景 Patch 占比中位数 | hard keep 中位数 | 软权重和中位数（占比） | 连通分量中位数 | 主轴范围 / 对角线 | keep ≤ 5 | 不可靠 | 主轴状态 |
|---|---|---|---|---|---|---|---|---|---|---|
| query_topCam | 94 | 2.8 | 4.7 | 27 | 73.52（12.8） | 1 | 0.38 | 3 | {'patch_mass_too_small': 1, 'foreground_too_small': 2} | {'ok': 72, 'foreground_unreliable': 3, 'low_anisotropy': 19} |
| query_sideView | 94 | 8.6 | 12.3 | 71 | 102.26（17.8） | 2 | 0.69 | 0 | - | {'ok': 73, 'low_anisotropy': 21} |
| reference | 1492 | 23.1 | 27.4 | 158 | 177.14（30.8） | 1 | 0.71 | 0 | - | {'low_anisotropy': 836, 'ok': 656} |

是否遗漏端部和环柄无法在无标签条件下自动判定，需在本地 `phase10aplus_cases.html` 中人工检查。

## 比较

| 比较 | 类型 | ΔL2 [95% CI dup] | ΔMRR [CI] | ΔF1 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|
| H4: M03 vs L05 | primary | +4.0 [-4.2, +12.4] | +0.035 [-0.027, +0.099] | -1.7 | 11 / 6 | 6 / 5 | 1.000 | 1.000 | consistent_positive_signal |
| M03-vs-L04 | secondary | -4.8 [-14.8, +4.8] | -0.017 [-0.081, +0.045] | -1.4 | 9 / 15 | 8 / 9 | 1.000 | - | clearly_negative |
| M02-vs-L04 | secondary | -0.8 [-10.6, +8.8] | +0.004 [-0.072, +0.079] | +6.4 | 12 / 13 | 11 / 8 | 0.648 | - | no_substantive_improvement |
| M04-vs-L04 | secondary | -13.7 [-24.2, -3.3] | -0.128 [-0.215, -0.043] | -9.2 | 8 / 25 | 7 / 18 | 0.043 | - | clearly_negative |
| M02-vs-L05 | secondary | +8.1 [+0.0, +16.4] | +0.056 [+0.005, +0.109] | +6.1 | 13 / 3 | 7 / 2 | 0.180 | - | statistically_supported |
| M04-vs-L05 | secondary | -4.8 [-15.2, +5.5] | -0.076 [-0.148, -0.005] | -9.5 | 11 / 17 | 6 / 15 | 0.078 | - | clearly_negative |

