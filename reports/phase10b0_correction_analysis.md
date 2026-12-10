# Phase 10B.0：纠正与候选上限分析

> UFG-SIC test_v2（516 条记录，394 个唯一图像对，23 个评价类型，94 类候选空间）。**Retrospective evaluation of a frozen development-selected method**：test_v2 已在历史 benchmark 中使用，被评价的方法在 dev_v2 上经多轮研发选出，不是首次盲测或独立确认。由 `SurgIR_Bench/scripts/eval_phase10b0_test.py` 生成（2026-12-10T15:42:02Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md`。

## 表 D

| 比较 | 都对 | 都错 | 纠正 | 破坏 | 净 | 唯一对净 | 纠正率 | 破坏率 | 条件纠正 | 正 / 负净类型数 | 最大单类型（占正净） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T07-vs-T03 | 142 | 299 | 58 | 17 | +41 | +32 | 16.2 | 10.7 | 58/266 | 12 / 4 | crile_hemostatic_forceps（19.2） |
| T07-vs-T05 | 154 | 312 | 46 | 4 | +42 | +28 | 12.8 | 2.5 | 46/273 | 10 / 1 | backhaus_towel_clamp（19.6） |
| T07-vs-T08 | 168 | 312 | 32 | 4 | +28 | +21 | 9.3 | 2.3 | 32/259 | 10 / 1 | mayo_hegar_needle_holder（18.8） |
| T07-vs-T09 | 160 | 305 | 40 | 11 | +29 | +23 | 11.6 | 6.4 | 40/260 | 9 / 1 | sponge_holding_forceps（25.8） |
| T08-vs-T05 | 148 | 334 | 24 | 10 | +14 | +7 | 6.7 | 6.3 | 24/273 | 6 / 4 | backhaus_towel_clamp（34.8） |
| T09-vs-T05 | 146 | 333 | 25 | 12 | +13 | +5 | 7.0 | 7.6 | 25/273 | 7 / 4 | backhaus_towel_clamp（29.2） |
| T07@top-vs-T05@top | 160 | 285 | 34 | 37 | -3 | -3 | 10.7 | 18.8 | 34/271 | 6 / 6 | backhaus_towel_clamp（46.7） |
| T07@side-vs-T05@side | 27 | 464 | 17 | 8 | +9 | +6 | 3.5 | 22.9 | 17/205 | 4 / 3 | debakey_atraumatic_forceps（62.5） |

## 主要比较的效应量

| 比较 | ΔL2 [95% CI 重复组] | ΔL2 [CI 类别] | ΔMRR [CI] | ΔF1 | 唯一对 ΔL2 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|---|
| T07-vs-T03 | +7.9 [+3.9, +12.0] | [+2.4, +14.2] | +0.070 [+0.043, +0.097] | +10.0 | +8.1 | 58 / 17 | 43 / 11 | 1.4e-05 | 4.2e-05 | statistically_supported |
| T07-vs-T05 | +8.1 [+4.9, +11.6] | [+3.6, +13.0] | +0.062 [+0.040, +0.085] | +8.6 | +7.1 | 46 / 4 | 31 / 3 | 7.7e-07 | 3.1e-06 | statistically_supported |
| T07-vs-T08 | +5.4 [+2.7, +8.4] | [+1.9, +9.1] | +0.037 [+0.022, +0.054] | +5.7 | +5.3 | 32 / 4 | 23 / 2 | 1.9e-05 | 4.2e-05 | statistically_supported |
| T07-vs-T09 | +5.6 [+2.3, +9.1] | [+2.4, +9.6] | +0.047 [+0.025, +0.069] | +7.9 | +5.8 | 40 / 11 | 29 / 6 | 1.2e-04 | 1.2e-04 | statistically_supported |

## 候选上限（F-T02 → SurgIR-MG-v1）

- Top-10 集合完全相同：True；Top-10 之外完全相同：True；R@10 84.7 → 84.7，R@20 96.9 → 96.9。
- GT 在 F-T02 Top-10 内：431 / 516；其中 F-T02 错：273；SurgIR-MG-v1 纠正了 46，破坏 4。
- 剩余候选内错误：231；GT 不在 Top-10 的不可恢复错误：85。

## 逐类型净纠正（相对 F-T02 / R14）

- T07-vs-T05：backhaus_towel_clamp +9，babcock_tissue_forceps +8，sponge_holding_forceps +8，mayo_hegar_needle_holder +7，kelly_hemostatic_forceps +3，metzenbaum_scissors +3，gelpi_retractor +3，crile_hemostatic_forceps +2，allis_tissue_forceps +2，weitlaner_retractor +1，scalpel_handle -4
- T07-vs-T03：crile_hemostatic_forceps +10，metzenbaum_scissors +8，sponge_holding_forceps +8，babcock_tissue_forceps +7，kelly_hemostatic_forceps +4，mixter_right_angle_forceps +3，volkmann_rake_retractor +3，gelpi_retractor +3，allis_tissue_forceps +2，webster_needle_holder +2，backhaus_towel_clamp +1，weitlaner_retractor +1，senn_retractor -1，scalpel_handle -3，mayo_hegar_needle_holder -3，mayo_scissors -4
