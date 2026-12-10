# Phase 10A+ Stage 1：强基线上的局部融合

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。融合规则与 Phase 10A L08 相同（候选 Top-10 内 RRF，k = 60）。

## 表 A：强基线融合

| 生成器 | 原始 L2 | R@10（GT 覆盖） | Uniform RRF | Foreground RRF | Δ U / F | Macro-F1 原 / U / F | MRR 原 / U / F |
|---|---|---|---|---|---|---|---|
| R14 | 34.7 | 86.3 | 41.1 | 41.1 | +6.5 / +6.5 | 24.1 / 34.4 / 31.0 | 0.511 / 0.551 / 0.561 |
| Name + Alias RRF（F-T02） | 38.7 | 87.1 | 43.5 | 37.1 | +4.8 / -1.6 | 34.7 / 33.1 / 30.9 | 0.534 / 0.568 / 0.548 |
| F-A07 | 39.5 | 87.9 | 42.7 | 42.7 | +3.2 / +3.2 | 31.9 / 34.2 / 33.3 | 0.552 / 0.569 / 0.583 |
| R13（I2T） | 27.4 | 73.4 | 37.9 | 35.5 | +10.5 / +8.1 | 21.6 / 30.5 / 26.2 | 0.446 / 0.529 / 0.500 |
| SigLIP2 zero-shot（K00） | 18.5 | 62.1 | 29.0 | 30.6 | +10.5 / +12.1 | 16.9 / 25.1 / 25.7 | 0.317 / 0.422 / 0.425 |

## 转移统计（相对各自生成器）

| 方法 | 纠正 | 破坏 | 净 | 唯一对净 | 破坏率 | 条件纠正 | 最大单类型占比 |
|---|---|---|---|---|---|---|---|
| C00-U | 11 | 3 | +8 | +5 | 7.0 | 11/62 | 27.3（type:metzenbaum_scissors） |
| C00-F | 11 | 3 | +8 | +6 | 7.0 | 11/62 | 50.0（type:allis_tissue_forceps） |
| C01-U | 11 | 5 | +6 | +2 | 10.4 | 11/58 | 27.3（type:metzenbaum_scissors） |
| C01-F | 7 | 9 | -2 | +0 | 18.8 | 7/58 | 50.0（type:allis_tissue_forceps） |
| C02-U | 10 | 6 | +4 | +1 | 12.2 | 10/56 | 28.6（type:sponge_holding_forceps） |
| C02-F | 12 | 8 | +4 | +3 | 16.3 | 12/56 | 33.3（type:backhaus_towel_clamp） |
| C03-U | 19 | 6 | +13 | +9 | 17.6 | 19/57 | 27.8（type:backhaus_towel_clamp） |
| C03-F | 14 | 4 | +10 | +7 | 11.8 | 14/57 | 28.6（type:backhaus_towel_clamp） |
| C04-U | 14 | 1 | +13 | +10 | 4.3 | 14/54 | 28.6（type:debakey_atraumatic_forceps） |
| C04-F | 16 | 1 | +15 | +11 | 4.3 | 16/54 | 31.2（type:allis_tissue_forceps） |
| C05 | 0 | 4 | -4 | -3 | 9.3 | 0/62 | -（-） |
| C06-U | 10 | 2 | +8 | +6 | 4.7 | 10/62 | 40.0（type:crile_hemostatic_forceps） |
| C06-F | 7 | 1 | +6 | +4 | 2.3 | 7/62 | 28.6（type:backhaus_towel_clamp） |
| C07 | 1 | 7 | -6 | -4 | 16.3 | 1/62 | 100.0（type:mayo_hegar_needle_holder） |

## 重复视觉证据控制

| 方法 | L2 | Macro-F1 | MRR | R@1 / 3 / 5 / 10 |
|---|---|---|---|---|
| R14 | 34.7 | 24.1 | 0.511 | 34.7 / 59.7 / 69.4 / 86.3 |
| C05 R14 + Global I2I（嵌套） | 31.5 | 20.8 | 0.487 | 31.5 / 58.9 / 66.9 / 86.3 |
| C00-U R14 + Uniform | 41.1 | 34.4 | 0.551 | 41.1 / 62.1 / 70.2 / 86.3 |
| C00-F R14 + Foreground | 41.1 | 31.0 | 0.561 | 41.1 / 64.5 / 72.6 / 86.3 |
| C06-U 直接三分支 I2I + I2T + Uniform | 41.1 | 28.9 | 0.552 | 41.1 / 61.3 / 71.8 / 86.3 |
| C06-F 直接三分支 I2I + I2T + Foreground | 39.5 | 29.5 | 0.557 | 39.5 / 63.7 / 75.8 / 86.3 |
| C07 I2I + I2T + I2I（控制） | 29.8 | 18.8 | 0.476 | 29.8 / 55.6 / 66.9 / 86.3 |

## 比较

| 比较 | 类型 | ΔL2 [95% CI dup] | ΔMRR [CI] | ΔF1 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|
| H1: C02-F vs L02 | primary | +3.2 [-5.3, +11.8] | +0.031 [-0.021, +0.082] | +1.4 | 12 / 8 | 9 / 6 | 0.607 | 1.000 | consistent_positive_signal |
| H2: C00-F vs C05 | primary | +9.7 [+2.3, +18.2] | +0.074 [+0.025, +0.129] | +10.2 | 15 / 3 | 11 / 2 | 0.022 | 0.112 | consistent_positive_signal |
| C01-U-vs-L01 | secondary | +4.8 [-3.3, +13.2] | +0.034 [-0.013, +0.082] | -1.6 | 11 / 5 | 6 / 4 | 0.754 | - | consistent_positive_signal |
| C01-F-vs-L01 | secondary | -1.6 [-9.8, +6.6] | +0.014 [-0.035, +0.063] | -3.8 | 7 / 9 | 5 / 5 | 1.000 | - | no_substantive_improvement |
| C02-U-vs-L02 | secondary | +3.2 [-4.8, +11.4] | +0.017 [-0.027, +0.062] | +2.3 | 10 / 6 | 6 / 5 | 1.000 | - | consistent_positive_signal |
| C03-U-vs-R13 | secondary | +10.5 [+0.8, +20.3] | +0.083 [+0.029, +0.136] | +8.8 | 19 / 6 | 13 / 4 | 0.049 | - | statistically_supported |
| C03-F-vs-R13 | secondary | +8.1 [+0.0, +16.5] | +0.054 [+0.008, +0.101] | +4.5 | 14 / 4 | 10 / 3 | 0.092 | - | statistically_supported |
| C04-U-vs-K00 | secondary | +10.5 [+4.1, +17.8] | +0.105 [+0.064, +0.149] | +8.2 | 14 / 1 | 11 / 1 | 0.006 | - | statistically_supported |
| C04-F-vs-K00 | secondary | +12.1 [+5.4, +19.8] | +0.108 [+0.063, +0.158] | +8.8 | 16 / 1 | 12 / 1 | 0.003 | - | statistically_supported |
| C05-vs-L00 | secondary | -3.2 [-7.5, +0.0] | -0.024 [-0.049, -0.004] | -3.3 | 0 / 4 | 0 / 3 | 0.250 | - | clearly_negative |
| C00-U-vs-C05 | secondary | +9.7 [+3.3, +17.0] | +0.064 [+0.027, +0.108] | +13.6 | 12 / 0 | 8 / 0 | 0.008 | - | statistically_supported |
| C06-U-vs-C07 | secondary | +11.3 [+4.8, +18.5] | +0.076 [+0.041, +0.114] | +10.1 | 14 / 0 | 10 / 0 | 0.002 | - | statistically_supported |
| C06-F-vs-C07 | secondary | +9.7 [+2.5, +17.4] | +0.081 [+0.035, +0.130] | +10.7 | 14 / 2 | 10 / 2 | 0.039 | - | statistically_supported |
| C06-U-vs-C00-U | secondary | +0.0 [-6.4, +6.2] | +0.000 [-0.035, +0.037] | -5.5 | 5 / 5 | 4 / 3 | 1.000 | - | no_substantive_improvement |
| C06-F-vs-C00-F | secondary | -1.6 [-8.0, +4.7] | -0.004 [-0.039, +0.031] | -1.5 | 5 / 7 | 4 / 6 | 0.754 | - | no_substantive_improvement |
| C07-vs-L00 | secondary | -4.8 [-10.7, +0.0] | -0.035 [-0.068, -0.006] | -5.3 | 1 / 7 | 1 / 5 | 0.219 | - | clearly_negative |

