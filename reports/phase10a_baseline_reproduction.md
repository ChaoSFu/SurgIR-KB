# Phase 10A：冻结基线复现

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10a_eval.py` 生成（2026-12-10T11:20:12Z，bootstrap 10000 次）。

## 1. 排序复现（审计与排序脚本）

| 检查 | 结果 |
|---|---|
| phase8_sample_list_same | 通过 |
| phase8_rankings_match_manifest | 通过 |
| phase8_checks_passed | 通过 |
| R12b_reproduced_124 | 通过 |
| R13_reproduced_124 | 通过 |
| R14_reproduced_124 | 通过 |
| phase8_frozen_copies_equal | 通过 |
| original_global_path_bitwise | 通过 |
| patch_path_global_close | 通过 |
| patch_path_rankings_unchanged | 通过 |
| L03_equals_frozen_R12b | 通过 |
| L03_patchpath_equals_frozen_R12b | 通过 |
| no_nan_in_used_pairs | 通过 |
| candidate_sets_and_tails_unchanged | 通过 |

## 2. 指标与历史冻结结果

| ID | 方法 | 本轮 L2 | 历史 L2 | 一致 | Macro-F1 | MRR |
|---|---|---|---|---|---|---|
| L00 | R14 | 34.7 | 34.7 | 是 | 24.1 | 0.511 |
| L01 | Name + Alias RRF (F-T02) | 38.7 | 38.7 | 是 | 34.7 | 0.534 |
| L02 | F-A07 | 39.5 | 39.5 | 是 | 31.9 | 0.552 |
| L03 | Global I2I (R12b) | 21.8 | 21.8 | 是 | 13.1 | 0.376 |
| R13 | R13 (I2T) | 27.4 | 27.4 | 是 | 21.6 | 0.446 |
| K00 | SigLIP2 zero-shot | 18.5 | 18.5 | 是 | 16.9 | 0.317 |

历史值来自 Phase 8 报告（`reports/phase8_final_summary.md`）。本轮的数值由同一组冻结排序和同一评价器重新计算，不是抄录。
