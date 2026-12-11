# Phase 10B.2 Stage 0：审计与单视角基线复现

> UFG-SIC dev_v2 **TopCam-only**（124 条记录，94 张唯一 TopCam 图像，94 类候选）。**development-set exploratory evidence**：dev_v2 已被反复使用，统计显著性不代表独立确认。主要终点为 TopCam-only L2。由 `SurgIR_Bench/scripts/eval_phase10b2.py` / `phase10b2_reports.py` 生成（2026-12-11T03:13:33Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b2_protocol.md`。

## 冻结资产与隔离

| 检查 | 结果 |
|---|---|
| kb_v1_prefix | 通过 |
| fineg_prefix | 通过 |
| references_373 | 通过 |
| photos_127 | 通过 |
| illustrations_246 | 通过 |
| types_94 | 通过 |
| records_124 | 通过 |
| topcam_images_94 | 通过 |
| only_topcam_rows | 通过 |
| phase10b1_baselines_topcam_rankings_unchanged | 通过 |
| phase10b1_ranking_topcam_rankings_unchanged | 通过 |
| kb_v1_unchanged | 通过 |

- KB v1 `7ffc2306b2d328a3…`（前后一致）；FineG KB v1 `51316b15d85cf5d2…`；参考图 373 张，94 类。
- TopCam-only：124 条记录对应 94 张唯一 TopCam 图像；唯一评价单元 94 个（与唯一 TopCam 图像一一对应）。新 worktree 未链接 test 列表、全量 GT 和任何 test 输出；runner 只按内存映射读取冻结缓存中的 TopCam 行，不读取 SideView 的像素、特征、分数或排名。
- 参考图元数据：modality {'photo': 127, 'illustration': 246}；来源 {'official_web_rendition': 119, 'official_pdf_embedded': 129, 'official_web_image': 125}；厂商 {'aesculap': 119, 'klsmartin': 179, 'sklar': 75}；sha256 全部唯一：True；每类参考图数 {'1': 11, '2': 8, '3': 11, '4': 7, '5': 57}；图像尺寸中位数 [400, 453]。
- 独立参考组（同类型共享产品号的连通分量）：355 个，其中多成员组 15 个，组大小分布 {'1': 340, '2': 13, '3': 1, '4': 1}；≥ 2 个独立组的类型 82 个。KB 没有显式的重复组字段。

## 缓存审计

- per_query_per_reference_global：recomputed from frozen pooled features (TopCam rows)
- per_query_per_reference_local：recomputed with S00 from frozen tokens (TopCam rows); 10B.1 matrices hold SideView rows and are not read
- per_rotation：yes (373 x 4, angle-minor)
- type_level：10B.1 TopCam type scores (regression)
- photo_illustration：KB modality
- manufacturer_product：KB product_ids
- duplicate_groups：none in the KB; derived: shared product id within type

## 表 A：冻结基线（TopCam-only）

| 方法 | L1 | L2 | F1 | MRR | 唯一图像 L2 | 纠正 | 破坏 | 唯一图像净 | 条件纠正 | 破坏率 | 同家族胜率 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SigLIP2 zero-shot（K00 模板） | 58.9 | 24.2 | 18.7 | 0.377 | 27.7 | 3 | 25 | -16 | 3/59 | 48.1 | - |
| R12b Global I2I | 66.9 | 22.6 | 14.6 | 0.408 | 23.4 | 6 | 30 | -20 | 6/59 | 57.7 | - |
| R13 I2T | 86.3 | 20.2 | 19.9 | 0.402 | 22.3 | 5 | 32 | -21 | 5/59 | 61.5 | - |
| R14 / SurgIR-R | 82.3 | 42.7 | 27.7 | 0.582 | 43.6 | 4 | 3 | -1 | 4/59 | 5.8 | - |
| F-T02 | 83.9 | 41.9 | 28.0 | 0.588 | 44.7 | - | - | +0 | - | - | - |
| SurgIR-MG-v1（TopCam） | 87.1 | 41.9 | 27.7 | 0.586 | 44.7 | 4 | 4 | +0 | 4/59 | 7.7 | - |
| R03 ROI Global | 75.8 | 27.4 | 17.0 | 0.456 | 26.6 | 10 | 28 | -17 | 10/59 | 53.8 | 0.791 |
| R03 ROI Local | 82.3 | 29.8 | 26.4 | 0.456 | 29.8 | 9 | 24 | -14 | 9/59 | 46.2 | 0.756 |
| F-T02 + R03 Global | 81.5 | 40.3 | 25.5 | 0.587 | 40.4 | - | - | +0 | - | - | - |
| F-T02 + R03 Local | 87.9 | 41.9 | 27.4 | 0.578 | 44.7 | - | - | +0 | - | - | - |

- 回归：B01–B09 与 Phase 10B.1 的 TopCam 排名逐条一致，B06 / B07 的类型分数与 10B.1 完全相同，H00 与 `diag.type_max` 完全相同（14/14 项检查通过）。
- 预期值检查：7/7 通过（F-T02 41.9、SurgIR-MG-v1 41.9、R03 Global 27.4、R03 Local 29.8、F-T02 + R03 Global 40.3、F-T02 + R03 Local 41.9）。
- B00 的 TopCam 版本没有历史排名可比对，它与 Phase 8 K00 使用同一冻结文本嵌入和同一打分函数（agg = single）。
- 原始与校正后的参考图级分数（每张 TopCam 图像 × 373 × 4 旋转）全部从冻结特征重算；10B.1 的 188 行矩阵含 SideView 行，未被读取。
