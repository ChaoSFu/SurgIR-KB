# Phase 10B.0：审计与基线复现

> UFG-SIC test_v2（516 条记录，394 个唯一图像对，23 个评价类型，94 类候选空间）。**Retrospective evaluation of a frozen development-selected method**：test_v2 已在历史 benchmark 中使用，被评价的方法在 dev_v2 上经多轮研发选出，不是首次盲测或独立确认。由 `SurgIR_Bench/scripts/eval_phase10b0_test.py` 生成（2026-12-10T15:42:02Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md`。

## 1. 冻结资产与 test_v2 清单

| 检查 | 结果 |
|---|---|
| `kb_v1_equals_phase10a` | True |
| `fineg_kb_v1_equals_phase10a` | True |
| `r12b_reference_cache_key` | True |
| `r13_text_cache_key` | True |
| `test_list_matches_split_manifest` | True |
| `test_list_matches_confirmation_run` | True |
| `p02_reference_cache_reencodes_within_1e-5` | True |
| `kb_v1_unchanged` | True |

- test_v2：516 条记录，394 个唯一图像对，764 张去重查询图像（topCam 382、sideView 382）；评价类型 23 个（评价器从 GT 核实）。
- P02 参考缓存：token sha256 `4aacf3b47e0b…`；抽取 16 张（8 张裁剪、8 张未裁剪）重新编码，token 最大差 0.0e+00，pooled 最大差 0.0e+00。
- KB v1：`7ffc2306b2d3…`，前后一致；FineG KB v1 `51316b15d85c…`。

## 2. dev_v2 回归（正式运行的前提）

| 检查 | 结果 |
|---|---|
| `T01_equals_frozen_R12b` | True |
| `T02_equals_frozen_R13` | True |
| `T03_equals_frozen_R14` | True |
| `T04_equals_phase8_T02` | True |
| `T05_equals_phase8_F-T02` | True |
| `T06_equals_phase10aplus_P02-U` | True |
| `T07_equals_phase10aplus_A05-FT02` | True |
| `T08_equals_phase10aplus_C01-U` | True |
| `T06@top_equals_phase10aplus_P02-U__top` | True |
| `T06@side_equals_phase10aplus_P02-U__side` | True |
| `P02_local_scores_max_abs_diff_le_1e-6` | True |
| `P02_query_tokens_equal_phase10aplus` | True |
| `candidate_sets_and_tails_unchanged` | True |
| `T03_metrics_equal_L00` | True |
| `T05_metrics_equal_L01` | True |
| `T06_metrics_equal_P02-U` | True |
| `T07_metrics_equal_A05-FT02` | True |
| `T08_metrics_equal_C01-U` | True |
| `T07_L2_51.6` | True |
| `T07_F1_45.6` | True |
| `T07_MRR_0.630` | True |
| `T07_vs_T05_16_0` | True |

| 方法 | 本轮 L2 / F1 / MRR | Phase 10A+ 对应臂 | Phase 10A+ L2 / F1 / MRR |
|---|---|---|---|
| T03 R14 / SurgIR-R | 34.7 / 24.1 / 0.511 | L00 | 34.7 / 24.1 / 0.511 |
| T05 F-T02（Name + Alias RRF） | 38.7 / 34.7 / 0.534 | L01 | 38.7 / 34.7 / 0.534 |
| T06 P02 Uniform Patch（直接识别） | 37.1 / 29.0 / 0.525 | P02-U | 37.1 / 29.0 / 0.525 |
| T07 SurgIR-MG-v1（F-T02 + P02 Uniform） | 51.6 / 45.6 / 0.630 | A05-FT02 | 51.6 / 45.6 / 0.630 |
| T08 F-T02 + P00 Uniform（无裁剪） | 43.5 / 33.1 / 0.568 | C01-U | 43.5 / 33.1 / 0.568 |

T07 相对 T05（dev）：纠正 16、破坏 0；唯一对纠正 10、破坏 0。T09 在 dev 上首次计算（Phase 10A+ 没有这个臂）：L2 37.9。

## 3. test_v2 上的历史排名复现

| 方法 | 历史 | 历史 L2 / F1 / L1 | 本轮 L2 / F1 / L1 | 一致 |
|---|---|---|---|---|
| T01 R12b Global I2I | B13 | 19.0 / 11.5 / 61.8 | 19.0 / 11.5 / 61.8 | True |
| T02 R13 I2T（原始） | B14 | 18.2 / 15.9 / 71.3 | 18.2 / 15.9 / 71.3 | True |
| T03 R14 / SurgIR-R | B15 | 30.8 / 23.8 / 77.1 | 30.8 / 23.8 / 77.1 | True |

排名逐样本与历史文件一致的检查：{'T01_equals_historical_B13': True, 'T02_equals_historical_B14': True, 'T03_equals_historical_B15': True, 'candidate_sets_and_tails_unchanged': True}。全部排名的 sha256 清单摘要 `f803fcad3b1d6d11…`；评价前重新哈希，与推理时一致。

