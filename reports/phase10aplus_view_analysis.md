# Phase 10A+ Stage 2：双视角聚合诊断

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。

## 表 B：视角聚合（完整 94 类）

| 表示 | 聚合 | TopCam | SideView | 双视角 L2 | MRR | Macro-F1 | 两个单视角都错但双视角对 | 双视角破坏单视角正确 |
|---|---|---|---|---|---|---|---|---|
| Global I2I | V00 | 22.6 | 4.0 | 21.8 | 0.376 | 13.1 | 14 | 17 |
| Global I2I | V01 | 22.6 | 4.0 | 25.0 | 0.399 | 13.0 | 16 | 15 |
| Global I2I | V02 | 22.6 | 4.0 | 25.0 | 0.403 | 13.1 | 16 | 15 |
| Global I2I | V03 | 22.6 | 4.0 | 21.0 | 0.359 | 14.0 | 13 | 17 |
| Global I2I | V04 | 22.6 | 4.0 | 21.0 | 0.362 | 9.5 | 11 | 15 |
| Uniform Patch | V00 | 15.3 | 5.6 | 33.1 | 0.460 | 24.3 | 25 | 5 |
| Uniform Patch | V01 | 15.3 | 5.6 | 33.1 | 0.457 | 21.6 | 24 | 4 |
| Uniform Patch | V02 | 15.3 | 5.6 | 33.1 | 0.457 | 21.7 | 24 | 4 |
| Uniform Patch | V03 | 15.3 | 5.6 | 23.4 | 0.381 | 13.7 | 17 | 9 |
| Uniform Patch | V04 | 15.3 | 5.6 | 27.4 | 0.422 | 15.8 | 15 | 2 |
| Foreground Patch | V00 | 22.6 | 5.6 | 24.2 | 0.408 | 24.7 | 6 | 9 |
| Foreground Patch | V01 | 22.6 | 5.6 | 16.9 | 0.339 | 16.4 | 6 | 18 |
| Foreground Patch | V02 | 22.6 | 5.6 | 16.9 | 0.343 | 16.3 | 6 | 18 |
| Foreground Patch | V03 | 22.6 | 5.6 | 21.0 | 0.356 | 14.5 | 8 | 15 |
| Foreground Patch | V04 | 22.6 | 5.6 | 31.5 | 0.471 | 25.3 | 17 | 11 |

## 单视角四格表与 GT 名次

| 表示 | 两视角都对 | 仅 TopCam 对 | 仅 SideView 对 | 都错 | GT 名次中位数 Top / Side | R@10 Top / Side |
|---|---|---|---|---|---|---|
| Global I2I | 3 | 25 | 2 | 94 | 4 / 16 | 79.8 / 41.1 |
| Uniform Patch | 5 | 14 | 2 | 103 | 3 / 14 | 80.6 / 37.9 |
| Foreground Patch | 2 | 26 | 5 | 91 | 4 / 15 | 70.2 / 40.3 |

## SideView 的作用（TopCam 错、V00 双视角对的记录）

| 表示 | n | SideView 自身排第 1（正向证据） | SideView 把 TopCam 干扰项排在 GT 之后（抑制） | 仅分数叠加 | SideView 中 GT 名次中位数 | 干扰项名次中位数 |
|---|---|---|---|---|---|---|
| Global I2I | 14 | 0 | 14 | 0 | 6.0 | 16.5 |
| Uniform Patch | 27 | 2 | 25 | 0 | 5.0 | 20.0 |
| Foreground Patch | 9 | 3 | 6 | 0 | 2.0 | 21.0 |

## 无标签统计

| 表示 | 类型分数方差中位数 Top / Side | 两视角 Spearman 中位数 | 双视角 Top-1 同一参考图 / 产品 / 厂商 | GT 类型同一参考图（评价侧） | 参考图数量与平均分数的 Spearman Top / Side |
|---|---|---|---|---|---|
| Global I2I | 1.43e-03 / 1.08e-03 | 0.585 | 75.0 / 78.2 / 80.6 | 64.5 | +0.495 / +0.611 |
| Uniform Patch | 9.47e-04 / 3.34e-04 | 0.459 | 62.9 / 63.7 / 75.0 | 51.6 | +0.295 / +0.428 |
| Foreground Patch | 5.12e-03 / 7.42e-04 | 0.450 | 28.2 / 28.2 / 74.2 | 46.0 | +0.249 / +0.338 |

## R14 Top-10 内的次要诊断

| 表示 | 聚合 | 局部单独重排 L2 | R14 + V RRF L2 | 融合 纠正 / 破坏 |
|---|---|---|---|---|
| Global I2I | V00 | 27.4 | 31.5 | 0 / 4 |
| Global I2I | V01 | 30.6 | 33.9 | 2 / 3 |
| Global I2I | V02 | 31.5 | 33.9 | 2 / 3 |
| Global I2I | V03 | 25.8 | 29.8 | 0 / 6 |
| Global I2I | V04 | 29.0 | 31.5 | 2 / 6 |
| Uniform Patch | V00 | 35.5 | 41.1 | 11 / 3 |
| Uniform Patch | V01 | 37.1 | 44.4 | 15 / 3 |
| Uniform Patch | V02 | 37.1 | 42.7 | 13 / 3 |
| Uniform Patch | V03 | 26.6 | 36.3 | 5 / 3 |
| Uniform Patch | V04 | 32.3 | 46.0 | 22 / 8 |
| Foreground Patch | V00 | 28.2 | 41.1 | 11 / 3 |
| Foreground Patch | V01 | 24.2 | 41.1 | 13 / 5 |
| Foreground Patch | V02 | 25.8 | 42.7 | 14 / 4 |
| Foreground Patch | V03 | 23.4 | 37.9 | 9 / 5 |
| Foreground Patch | V04 | 31.5 | 48.4 | 26 / 9 |

## 比较（相对 V00，次要）

| 比较 | 类型 | ΔL2 [95% CI dup] | ΔMRR [CI] | ΔF1 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|
| V01-G-vs-V00-G | secondary | +3.2 [-4.0, +10.8] | +0.023 [-0.023, +0.070] | -0.1 | 9 / 5 | 7 / 3 | 0.344 | - | consistent_positive_signal |
| V02-G-vs-V00-G | secondary | +3.2 [-4.0, +10.8] | +0.027 [-0.019, +0.074] | -0.0 | 9 / 5 | 7 / 3 | 0.344 | - | consistent_positive_signal |
| V03-G-vs-V00-G | secondary | -0.8 [-5.4, +3.2] | -0.016 [-0.040, +0.004] | +0.9 | 2 / 3 | 2 / 2 | 1.000 | - | no_substantive_improvement |
| V04-G-vs-V00-G | secondary | -0.8 [-5.4, +3.2] | -0.013 [-0.040, +0.010] | -3.6 | 2 / 3 | 2 / 2 | 1.000 | - | no_substantive_improvement |
| V01-U-vs-V00-U | secondary | +0.0 [-6.0, +5.9] | -0.003 [-0.037, +0.029] | -2.7 | 5 / 5 | 4 / 4 | 1.000 | - | no_substantive_improvement |
| V02-U-vs-V00-U | secondary | +0.0 [-6.0, +5.9] | -0.003 [-0.036, +0.029] | -2.6 | 5 / 5 | 4 / 4 | 1.000 | - | no_substantive_improvement |
| V03-U-vs-V00-U | secondary | -9.7 [-16.3, -4.0] | -0.079 [-0.119, -0.045] | -10.6 | 0 / 12 | 0 / 9 | 0.004 | - | clearly_negative |
| V04-U-vs-V00-U | secondary | -5.6 [-14.2, +2.5] | -0.038 [-0.106, +0.023] | -8.6 | 6 / 13 | 5 / 9 | 0.424 | - | clearly_negative |
| V01-F-vs-V00-F | secondary | -7.3 [-15.1, +0.0] | -0.068 [-0.119, -0.019] | -8.2 | 4 / 13 | 3 / 11 | 0.057 | - | clearly_negative |
| V02-F-vs-V00-F | secondary | -7.3 [-15.1, +0.0] | -0.064 [-0.113, -0.017] | -8.3 | 4 / 13 | 3 / 11 | 0.057 | - | clearly_negative |
| V03-F-vs-V00-F | secondary | -3.2 [-11.1, +4.7] | -0.051 [-0.099, -0.006] | -10.1 | 6 / 10 | 3 / 9 | 0.146 | - | clearly_negative |
| V04-F-vs-V00-F | secondary | +7.3 [-2.5, +17.6] | +0.063 [-0.007, +0.137] | +0.7 | 17 / 8 | 11 / 5 | 0.210 | - | consistent_positive_signal |

