# Phase 10A+ Stage 0：审计与冻结基线复现

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。

## 1. 冻结资产

| 资产 | 指纹 | 与 Phase 10A 审计一致 |
|---|---|---|
| KB v1 | `7ffc2306b2d3…`（133 个文件） | True |
| FineG KB v1 | `51316b15d85c…`，373 张参考图，94 个类型 | True |
| R12b 参考缓存 | key `9b91aa0b6a74e160`，npz `6c78253ec34f…` | True |
| R13 文本缓存 | key `bde838c081be7d99`，npz `3767018545ba…` | True |
| dev_v2 列表 | `f0d98ddbd224…`，124 条 | True |
| Phase 10A pair 分数 | `6ceab333768c…`（与其 manifest 一致：True） | - |
| Phase 10A 类型分数 | `bbe2ec3f0c78…` | - |

## 2. 排序复现（推理侧，不读 GT）

| 检查 | 结果 |
|---|---|
| `kb_v1_equals_phase10a` | True |
| `fineg_kb_v1_equals_phase10a` | True |
| `r12b_cache_equals_phase10a` | True |
| `r13_cache_equals_phase10a` | True |
| `dev_list_equals_phase10a` | True |
| `phase10a_audit_passed` | True |
| `R12b_reproduced_124` | True |
| `R13_reproduced_124` | True |
| `R14_reproduced_124` | True |
| `phase8_rankings_match_manifest` | True |
| `phase10a_L00_equals_R14` | True |
| `phase10a_L01_equals_F-T02` | True |
| `phase10a_L02_equals_F-A07` | True |
| `phase10a_R13_equals_R13` | True |
| `phase10a_K00_equals_K00` | True |
| `phase10a_R12b_equals_R12b` | True |
| `phase10a_rank_checks_passed` | True |
| `phase10a_ranking_files_match_manifest` | True |
| `phase10a_pairs_match_manifest` | True |
| `kb_v1_unchanged` | True |
| `rank:L03_scores_equal_phase10a` | True |
| `rank:L04_scores_equal_phase10a` | True |
| `rank:L05_scores_equal_phase10a` | True |
| `rank:L03_equals_frozen_R12b` | True |
| `rank:L03_equals_phase10a` | True |
| `rank:L04_equals_phase10a` | True |
| `rank:L05_equals_phase10a` | True |
| `rank:L04@top_equals_phase10a` | True |
| `rank:L04@side_equals_phase10a` | True |
| `rank:L05@top_equals_phase10a` | True |
| `rank:L05@side_equals_phase10a` | True |
| `rank:L03@top_equals_phase10a` | True |
| `rank:L03@side_equals_phase10a` | True |
| `rank:C00-U_equals_phase10a_L08-U` | True |
| `rank:C00-F_equals_phase10a_L08-F` | True |
| `rank:RR-R14-L04_equals_phase10a_RR-R14-L04` | True |
| `rank:RR-R14-L05_equals_phase10a_RR-R14-L05` | True |
| `rank:RR-F-T02-L04_equals_phase10a` | True |
| `rank:RR-F-T02-L05_equals_phase10a` | True |
| `rank:RR-F-A07-L04_equals_phase10a` | True |
| `rank:RR-F-A07-L05_equals_phase10a` | True |
| `rank:RR-K00-L04_equals_phase10a` | True |
| `rank:RR-K00-L05_equals_phase10a` | True |
| `rank:V00_equals_phase10a` | True |
| `rank:engine_S00_matches_frozen_pairs_1e-5` | True |
| `rank:engine_S00_rankings_equal_frozen` | True |
| `rank:engine_M01_matches_frozen_pairs_1e-5` | True |
| `rank:engine_M01_rankings_equal_frozen` | True |
| `rank:candidate_sets_and_tails_unchanged` | True |
| `prepare P00:query_ratio_max_abs_diff` | 2.9788971178668078e-08 |
| `prepare P00:ref_ratio_max_abs_diff` | 2.9801463075074253e-08 |
| `prepare P00:query_keep_equal` | True |
| `prepare P00:ref_keep_equal` | True |
| `prepare P00:valid_all_ones` | True |
| `prepare P00:reproduces_phase10a_patch_geometry` | True |

- 新引擎用 P00 原生缓存重算 S00（Uniform）和 M01（冻结 Hard Mask）：与 `pairs.npz` 的最大绝对差分别为 1.19e-07 与 1.49e-07，排序完全一致。正式结果中 M00 / M01 使用冻结的 `pairs.npz`。
- 修订 A1（评分前）：Phase 10A 在 15 张参考图上存在恰好 0.25 的 Patch 前景比例。新的通用面积公式与 Phase 10A 函数的浮点舍入不同，使这些 Patch 落在阈值另一侧。无 Padding 时改为直接调用 Phase 10A 的 `patch_ratio`，P00 的 keep 因此逐位一致。

## 3. 指标复现（评价侧）

| 方法 | Phase 10A L2 / F1 / MRR | 本轮 L2 / F1 / MRR | 一致 |
|---|---|---|---|
| L00 | 34.7 / 24.1 / 0.511 | 34.7 / 24.1 / 0.511 | True |
| L01 | 38.7 / 34.7 / 0.534 | 38.7 / 34.7 / 0.534 | True |
| L02 | 39.5 / 31.9 / 0.552 | 39.5 / 31.9 / 0.552 | True |
| L03 | 21.8 / 13.1 / 0.376 | 21.8 / 13.1 / 0.376 | True |
| L04 | 33.1 / 24.3 / 0.460 | 33.1 / 24.3 / 0.460 | True |
| L05 | 24.2 / 24.7 / 0.408 | 24.2 / 24.7 / 0.408 | True |
| L08-U | 41.1 / 34.4 / 0.551 | 41.1 / 34.4 / 0.551 | True |
| L08-F | 41.1 / 31.0 / 0.561 | 41.1 / 31.0 / 0.561 | True |
| RR-R14-L04 | 35.5 / 27.2 / 0.510 | 35.5 / 27.2 / 0.510 | True |
| RR-R14-L05 | 28.2 / 24.1 / 0.472 | 28.2 / 24.1 / 0.472 | True |

## 4. 缓存完整性与测试

- 结束时重新计算 Phase 10A 缓存（206 个文件）与 Phase 8 缓存（75 个文件）的 sha256：与开始前的快照完全一致。
- 新增测试 `tests/test_phase10aplus.py`：31 passed（tests/test_phase10aplus.py）。
- Phase 10A 测试与全量回归：全量 427 passed、13 skipped、1 failed；唯一失败为 test_hospi_phase3::test_topcam_training_smoke_in_test_mode，原因是本 worktree 有意不链接 benchmark/splits/test_v2_seed42.json（未为此链接或读取 test_v2）；Phase 10A 的 32 个测试全部通过。
