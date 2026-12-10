# Phase 10B.0：UFG-SIC test_v2 主结果

> UFG-SIC test_v2（516 条记录，394 个唯一图像对，23 个评价类型，94 类候选空间）。**Retrospective evaluation of a frozen development-selected method**：test_v2 已在历史 benchmark 中使用，被评价的方法在 dev_v2 上经多轮研发选出，不是首次盲测或独立确认。由 `SurgIR_Bench/scripts/eval_phase10b0_test.py` 生成（2026-12-10T15:42:02Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md`。

## 表 A：完整 test_v2 benchmark（94 类候选）

| ID | 方法 | L1 Acc | L2 Acc | L2 Macro-F1 | L1 Macro-F1 | Macro Recall | MRR | R@1 | R@3 | R@5 | R@10 | R@20 | 唯一对 L2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T00 | SigLIP2 zero-shot（B06） | 46.1 | 15.9 | 16.7 | 60.0 | 15.0 | - | - | - | - | - | - | 16.8 |
| T01 | R12b Global I2I | 61.8 | 19.0 | 11.5 | 52.3 | 14.0 | 0.343 | 19.0 | 38.8 | 51.2 | 69.6 | 91.5 | 19.0 |
| T02 | R13 I2T（原始） | 71.3 | 18.2 | 15.9 | 71.4 | 16.1 | 0.363 | 18.2 | 45.3 | 57.8 | 70.2 | 82.4 | 19.0 |
| T03 | R14 / SurgIR-R | 77.1 | 30.8 | 23.8 | 71.8 | 26.0 | 0.476 | 30.8 | 55.2 | 68.4 | 82.8 | 97.5 | 30.7 |
| T04 | Name + Alias I2T（T02） | 58.5 | 16.1 | 13.0 | 71.1 | 13.6 | 0.316 | 16.1 | 34.3 | 52.7 | 70.2 | 85.5 | 17.5 |
| T05 | F-T02（Name + Alias RRF） | 80.8 | 30.6 | 25.2 | 74.3 | 27.4 | 0.484 | 30.6 | 58.7 | 69.8 | 84.7 | 96.9 | 31.7 |
| T06 | P02 Uniform Patch（直接识别） | 83.7 | 33.7 | 28.3 | 68.6 | 29.7 | 0.491 | 33.7 | 57.2 | 66.7 | 82.6 | 92.1 | 31.0 |
| T07 | SurgIR-MG-v1（F-T02 + P02 Uniform） | 88.6 | 38.8 | 33.8 | 76.4 | 36.0 | 0.546 | 38.8 | 66.1 | 70.5 | 84.7 | 96.9 | 38.8 |

T00 取自历史 B06 评价（分类器输出，没有排名，因此没有 MRR / R@k）。T01–T03 由本 runner 重算，与历史 B13–B15 排名逐样本一致。

## 主要比较（Holm 校正，共 4 个）

| 比较 | ΔL2 [95% CI 重复组] | ΔL2 [CI 类别] | ΔMRR [CI] | ΔF1 | 唯一对 ΔL2 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|---|
| T07-vs-T03 | +7.9 [+3.9, +12.0] | [+2.4, +14.2] | +0.070 [+0.043, +0.097] | +10.0 | +8.1 | 58 / 17 | 43 / 11 | 1.4e-05 | 4.2e-05 | statistically_supported |
| T07-vs-T05 | +8.1 [+4.9, +11.6] | [+3.6, +13.0] | +0.062 [+0.040, +0.085] | +8.6 | +7.1 | 46 / 4 | 31 / 3 | 7.7e-07 | 3.1e-06 | statistically_supported |
| T07-vs-T08 | +5.4 [+2.7, +8.4] | [+1.9, +9.1] | +0.037 [+0.022, +0.054] | +5.7 | +5.3 | 32 / 4 | 23 / 2 | 1.9e-05 | 4.2e-05 | statistically_supported |
| T07-vs-T09 | +5.6 [+2.3, +9.1] | [+2.4, +9.6] | +0.047 [+0.025, +0.069] | +7.9 | +5.8 | 40 / 11 | 29 / 6 | 1.2e-04 | 1.2e-04 | statistically_supported |

## 表 C：dev_v2 与 test_v2

| 方法 | dev L2 | test L2 | dev F1 | test F1 | dev MRR | test MRR |
|---|---|---|---|---|---|---|
| R14 / SurgIR-R | 34.7 | 30.8 | 24.1 | 23.8 | 0.511 | 0.476 |
| F-T02（Name + Alias RRF） | 38.7 | 30.6 | 34.7 | 25.2 | 0.534 | 0.484 |
| P02 Uniform Patch（直接识别） | 37.1 | 33.7 | 29.0 | 28.3 | 0.525 | 0.491 |
| SurgIR-MG-v1（F-T02 + P02 Uniform） | 51.6 | 38.8 | 45.6 | 33.8 | 0.630 | 0.546 |
| F-T02 + P00 Uniform（无裁剪） | 43.5 | 33.3 | 33.1 | 28.1 | 0.568 | 0.509 |

## 表 F：逐类型（L2 召回，test_v2）

| 类型 | N | Zero-shot | R14 | F-T02 | P02 Local | SurgIR-MG-v1 | Δ vs R14 |
|---|---|---|---|---|---|---|---|
| kelly_hemostatic_forceps | 42 | 0.0 | 0.0 | 2.4 | 19.0 | 9.5 | +9.5 |
| debakey_atraumatic_forceps | 40 | 75.0 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 |
| mayo_hegar_needle_holder | 40 | 7.5 | 95.0 | 70.0 | 42.5 | 87.5 | -7.5 |
| metzenbaum_scissors | 40 | 12.5 | 5.0 | 17.5 | 27.5 | 25.0 | +20.0 |
| babcock_tissue_forceps | 32 | 12.5 | 9.4 | 6.2 | 37.5 | 31.2 | +21.9 |
| mayo_scissors | 32 | 0.0 | 100.0 | 87.5 | 93.8 | 87.5 | -12.5 |
| kocher_hemostatic_forceps | 26 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 |
| allis_tissue_forceps | 24 | 16.7 | 0.0 | 0.0 | 0.0 | 8.3 | +8.3 |
| backhaus_towel_clamp | 24 | 0.0 | 54.2 | 20.8 | 33.3 | 58.3 | +4.2 |
| mixter_right_angle_forceps | 24 | 0.0 | 8.3 | 20.8 | 4.2 | 20.8 | +12.5 |
| scalpel_handle | 24 | 91.7 | 12.5 | 16.7 | 0.0 | 0.0 | -12.5 |
| tonsil_hemostatic_forceps | 24 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 |
| volkmann_rake_retractor | 24 | 16.7 | 50.0 | 62.5 | 50.0 | 62.5 | +12.5 |
| merged:standard_dressing_forceps+standard_tissue_forceps_toothed | 16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 |
| adson_forceps | 16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 |
| crile_hemostatic_forceps | 16 | 0.0 | 12.5 | 62.5 | 87.5 | 75.0 | +62.5 |
| ferris_smith_forceps | 16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 |
| sponge_holding_forceps | 16 | 12.5 | 0.0 | 0.0 | 75.0 | 50.0 | +50.0 |
| gelpi_retractor | 8 | 50.0 | 62.5 | 62.5 | 75.0 | 100.0 | +37.5 |
| mosquito_hemostatic_forceps | 8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 |
| senn_retractor | 8 | 12.5 | 12.5 | 0.0 | 12.5 | 0.0 | -12.5 |
| webster_needle_holder | 8 | 0.0 | 0.0 | 25.0 | 0.0 | 25.0 | +25.0 |
| weitlaner_retractor | 8 | 37.5 | 75.0 | 75.0 | 25.0 | 87.5 | +12.5 |

## 逐家族 L2

| 家族 | n | R14 | F-T02 | P02 Local | SurgIR-MG-v1 | T08 | T09 |
|---|---|---|---|---|---|---|---|
| Clamps | 236 | 8.5 | 9.7 | 23.3 | 23.3 | 15.7 | 14.0 |
| Forceps | 88 | 45.5 | 45.5 | 45.5 | 45.5 | 45.5 | 45.5 |
| Scissors | 72 | 47.2 | 48.6 | 56.9 | 52.8 | 51.4 | 48.6 |
| Needle Holders | 48 | 79.2 | 62.5 | 35.4 | 77.1 | 64.6 | 70.8 |
| Retractors | 48 | 50.0 | 54.2 | 43.8 | 62.5 | 56.2 | 60.4 |
| Scalpel Handles | 24 | 12.5 | 16.7 | 0.0 | 0.0 | 0.0 | 0.0 |

## SurgIR-MG-v1 最常见的错误（GT → 预测，记录数）

| GT | 预测 | n |
|---|---|---|
| metzenbaum_scissors | mayo_scissors | 29 |
| kelly_hemostatic_forceps | crile_hemostatic_forceps | 22 |
| babcock_tissue_forceps | towel_clamp_general | 21 |
| allis_tissue_forceps | towel_clamp_general | 18 |
| ferris_smith_forceps | debakey_atraumatic_forceps | 16 |
| adson_forceps | debakey_atraumatic_forceps | 16 |
| merged:standard_dressing_forceps+standard_tissue_forceps_toothed | debakey_atraumatic_forceps | 16 |
| mixter_right_angle_forceps | towel_clamp_general | 12 |
| tonsil_hemostatic_forceps | crile_hemostatic_forceps | 9 |
| kelly_hemostatic_forceps | towel_clamp_general | 9 |
| scalpel_handle | debakey_atraumatic_forceps | 8 |
| kocher_hemostatic_forceps | towel_clamp_general | 8 |
