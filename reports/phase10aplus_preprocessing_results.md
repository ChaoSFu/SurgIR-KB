# Phase 10A+ Stage 3：保持几何形态的预处理

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。

查询图像均为 1000 × 1000，因此 P01 只改变参考图；P02 / P03 的裁剪才改变查询图像。

## 表 C：预处理

| 预处理 | Global L2 | Local L2 | Local − Global | Local Macro-F1 | Local MRR | Global TopCam / Side | Local TopCam / Side |
|---|---|---|---|---|---|---|---|
| P00 | 21.8 | 33.1 | +11.3 | 24.3 | 0.460 | 22.6 / 4.0 | 15.3 / 5.6 |
| P01 | 23.4 | 16.1 | -7.3 | 7.1 | 0.302 | 23.4 / 4.8 | 18.5 / 5.6 |
| P02 | 27.4 | 37.1 | +9.7 | 29.0 | 0.525 | 27.4 / 6.5 | 29.8 / 8.9 |
| P03 | 29.8 | 25.0 | -4.8 | 18.7 | 0.405 | 22.6 / 7.3 | 16.9 / 8.9 |

## 模块进入规则（相对 P00 Uniform = L04）

| 候选 | 父方法 | ΔL2 | ΔMRR | ΔF1 | 唯一对净 | 净纠正类型数 | E1 | E2 | E3 | E4 | E5 | 通过 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P01-U | L04 | -16.9 | -0.158 | -17.3 | -14 | 0 | False | False | False | False | True | **False** |
| P02-U | L04 | +4.0 | +0.065 | +4.7 | +6 | 6 | True | True | True | True | True | **True** |
| P03-U | L04 | -8.1 | -0.055 | -5.6 | -6 | 3 | False | False | False | True | True | **False** |

选择结果：P* = **P02**。

## 预处理统计（无标签）

| 预处理 | 图像 | 长宽比失真中位数 / P90 | 失真 > 2:1 | 输入中前景占比中位数 | 有效 Patch 中位数 | Padding Patch 中位数 | 裁剪回退率 |
|---|---|---|---|---|---|---|---|
| P00 | query_topCam | 1.00 / 1.00 | 0.0 | 2.8 | 576 | 0 | - |
| P00 | query_sideView | 1.00 / 1.00 | 0.0 | 8.6 | 576 | 0 | - |
| P00 | reference | 2.45 / 10.42 | 66.8 | 23.1 | 576 | 0 | - |
| P01 | query_topCam | 1.00 / 1.00 | 0.0 | 2.8 | 576 | 0 | - |
| P01 | query_sideView | 1.00 / 1.00 | 0.0 | 8.6 | 576 | 0 | - |
| P01 | reference | 1.00 / 1.00 | 0.0 | 23.1 | 240 | 336 | - |
| P02 | query_topCam | 1.67 / 2.09 | 16.0 | 4.6 | 576 | 0 | 0.0 |
| P02 | query_sideView | 1.00 / 2.57 | 24.5 | 12.2 | 576 | 0 | 51.1 |
| P02 | reference | 2.50 / 10.42 | 71.3 | 23.8 | 576 | 0 | 84.2 |
| P03 | query_topCam | 1.00 / 1.00 | 0.0 | 4.6 | 384 | 192 | 0.0 |
| P03 | query_sideView | 1.00 / 1.00 | 0.0 | 12.2 | 576 | 0 | 51.1 |
| P03 | reference | 1.00 / 1.00 | 0.0 | 23.8 | 240 | 336 | 84.2 |

## 比较

| 比较 | 类型 | ΔL2 [95% CI dup] | ΔMRR [CI] | ΔF1 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|
| H3: P01-U vs L04 | primary | -16.9 [-25.8, -8.9] | -0.158 [-0.230, -0.092] | -17.3 | 0 / 21 | 0 / 14 | 0.000 | 0.001 | clearly_negative |
| P01-G-vs-L03 | secondary | +1.6 [-4.0, +7.1] | -0.013 [-0.050, +0.024] | -2.0 | 5 / 3 | 4 / 2 | 0.688 | - | no_substantive_improvement |
| P02-G-vs-L03 | secondary | +5.6 [-1.5, +13.0] | +0.067 [+0.023, +0.113] | +5.5 | 11 / 4 | 9 / 3 | 0.146 | - | statistically_supported |
| P03-G-vs-L03 | secondary | +8.1 [-2.4, +18.6] | +0.089 [+0.019, +0.164] | +7.0 | 19 / 9 | 14 / 6 | 0.115 | - | statistically_supported |
| P02-U-vs-L04 | secondary | +4.0 [-4.3, +12.6] | +0.065 [+0.013, +0.121] | +4.7 | 12 / 7 | 10 / 4 | 0.180 | - | statistically_supported |
| P03-U-vs-L04 | secondary | -8.1 [-18.4, +2.5] | -0.055 [-0.133, +0.026] | -5.6 | 8 / 18 | 5 / 11 | 0.210 | - | clearly_negative |
| P03-U-vs-P02-U | secondary | -12.1 [-22.5, -2.3] | -0.119 [-0.189, -0.052] | -10.3 | 6 / 21 | 3 / 15 | 0.008 | - | clearly_negative |
| P03-G-vs-P02-G | secondary | +2.4 [-6.7, +11.9] | +0.022 [-0.036, +0.083] | +1.5 | 12 / 9 | 8 / 6 | 0.791 | - | consistent_positive_signal |
| P01-U-vs-P01-G | secondary | -7.3 [-15.2, +0.0] | -0.061 [-0.110, -0.012] | -4.0 | 4 / 13 | 3 / 10 | 0.092 | - | clearly_negative |
| P02-U-vs-P02-G | secondary | +9.7 [-1.6, +20.9] | +0.082 [+0.010, +0.152] | +10.5 | 23 / 11 | 17 / 8 | 0.108 | - | statistically_supported |
| P03-U-vs-P03-G | secondary | -4.8 [-12.6, +2.5] | -0.059 [-0.119, +0.001] | -1.4 | 6 / 12 | 5 / 10 | 0.302 | - | clearly_negative |
| L04-vs-L03 | secondary | +11.3 [+0.8, +22.0] | +0.084 [+0.007, +0.162] | +11.2 | 22 / 8 | 15 / 6 | 0.078 | - | statistically_supported |

前景与 Safe ROI 属于 UFG-SIC 专用的预处理（蓝色托盘、亮度阈值），不代表 HOSPI 跨域能力；保持长宽比是通用的几何预处理。固定尺寸 SigLIP2 的 Transformer 与 pooling 仍然能感知 Padding，排除 Padding token 不等于模型内部不受 Padding 影响。

