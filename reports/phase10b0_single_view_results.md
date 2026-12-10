# Phase 10B.0：单视角诊断（次要）

> UFG-SIC test_v2（516 条记录，394 个唯一图像对，23 个评价类型，94 类候选空间）。**Retrospective evaluation of a frozen development-selected method**：test_v2 已在历史 benchmark 中使用，被评价的方法在 dev_v2 上经多轮研发选出，不是首次盲测或独立确认。由 `SurgIR_Bench/scripts/eval_phase10b0_test.py` 生成（2026-12-10T15:42:02Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md`。单视角的每一步都从第一阶段重算，候选集合来自单视角 F-T02。

## 表 E：L2

| 方法 | TopCam-only | SideView-only | 双视角 |
|---|---|---|---|
| R12b Global I2I | 20.5 | 3.3 | 19.0 |
| R13 I2T（原始） | 21.5 | 7.9 | 18.2 |
| R14 / SurgIR-R | 36.4 | 5.2 | 30.8 |
| Name + Alias I2T（T02） | 14.7 | 7.4 | 16.1 |
| F-T02（Name + Alias RRF） | 38.2 | 6.8 | 30.6 |
| P02 Uniform Patch（直接识别） | 26.4 | 6.2 | 33.7 |
| SurgIR-MG-v1（F-T02 + P02 Uniform） | 37.6 | 8.5 | 38.8 |

## MRR

| 方法 | TopCam-only | SideView-only | 双视角 |
|---|---|---|---|
| R14 / SurgIR-R | 0.539 | 0.190 | 0.476 |
| F-T02（Name + Alias RRF） | 0.553 | 0.191 | 0.484 |
| P02 Uniform Patch（直接识别） | 0.425 | 0.191 | 0.491 |
| SurgIR-MG-v1（F-T02 + P02 Uniform） | 0.551 | 0.213 | 0.546 |

## 比较（次要）

| 比较 | ΔL2 [95% CI 重复组] | ΔL2 [CI 类别] | ΔMRR [CI] | ΔF1 | 唯一对 ΔL2 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|---|
| T07@top-vs-T05@top | -0.6 [-4.5, +3.4] | [-7.0, +6.5] | -0.001 [-0.027, +0.024] | -0.7 | -0.8 | 34 / 37 | 24 / 27 | 0.780 | - | no_substantive_improvement |
| T07@top-vs-T03@top | +1.2 [-3.6, +5.9] | [-7.8, +9.9] | +0.013 [-0.018, +0.044] | +3.5 | +2.0 | 56 / 50 | 43 / 35 | 0.428 | - | consistent_positive_signal |
| T06@top-vs-T01@top | +5.8 [+1.2, +10.4] | [-3.9, +16.5] | +0.036 [-0.002, +0.075] | +9.5 | +5.1 | 67 / 37 | 50 / 30 | 0.033 | - | statistically_supported |
| T07@side-vs-T05@side | +1.7 [-0.6, +4.2] | [-1.4, +5.0] | +0.022 [+0.005, +0.038] | +0.4 | +1.5 | 17 / 8 | 12 / 6 | 0.238 | - | statistically_supported |
| T07@side-vs-T03@side | +3.3 [+0.6, +6.0] | [-0.2, +7.2] | +0.023 [+0.005, +0.041] | +0.7 | +2.8 | 24 / 7 | 16 / 5 | 0.027 | - | statistically_supported |
| T06@side-vs-T01@side | +2.9 [+0.6, +5.4] | [-0.2, +6.6] | +0.068 [+0.046, +0.091] | -0.2 | +3.3 | 21 / 6 | 16 / 3 | 0.004 | - | statistically_supported |

## 单视角纠正

| 比较 | 纠正 | 破坏 | 净 | 破坏率 |
|---|---|---|---|---|
| T07@top-vs-T05@top | 34 | 37 | -3 | 18.8 |
| T07@side-vs-T05@side | 17 | 8 | +9 | 22.9 |
