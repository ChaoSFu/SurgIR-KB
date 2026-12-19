# Phase 13 Stage A V01：视觉描述与知识贡献审查（汇总）

- **范围：** Stage A，28 道已暴露题，每题冻结 top 10。C02、C03 共 560 次已缓存调用，本轮没有新的模型调用。
- **内容：** 只含汇总统计，不含图片和逐题答案。逐题案例在本地报告 `SurgIR_Bench/reports/phase13_description_review_local.md`，交互页面在本地 `SurgIR_Bench/reports/phase13_description_review.html`，都不提交。
- **性质：** 已知答案条件下的诊断，不是独立盲标。视觉判断的对错只有 3 个属性有人工依据（第 5 节）；其余视觉错误一律待核验。
- **因果：** 同一候选的 C02 与 C03 只差知识文本和随之改变的提示措辞，二者的差异只能说与加入知识相关，不能单独归因于知识内容。

## 主要发现

1. **C03 的证据几乎不区分候选。** 两两候选之间共有证据的属性中，双方证据不同、对得分有贡献的只占 6.4%（C02 为 9.5%）；其余双方证据相同（绝大多数是都 match），在成对比较中相互抵消。F-T02 答错的 11 题中，C03 下 GT 与原 Top-1 的 d 全部为 0：共有证据属性 147 个，有贡献的 0 个。C02 下 d > 0 的 1 题，= 0 的 6 题，< 0 的 4 题；不利于 GT 的贡献来自 {'overall.jaw_state': 2, 'shank.relative_length': 2}，有利于 GT 的来自 {'working_end.jaw_surface': 1, 'working_end.tip_teeth': 1}。其中 overall.jaw_state 是钳口开合状态，不是类别属性，但按冻结规则它的 DIFFERENT 也计入得分。
2. **同一测试图的描述随候选条件变化。** 矛盾最多的属性是 working_end.serration_extent, working_end.tip_teeth, working_end.jaw_surface, handle.ratchet；例如 working_end.serration_extent 在 C02 中 28/28 题、C03 中 28/28 题出现不同确定值。C02 中候选之间只换了参考图，所以这些矛盾与参考图相关。
3. **加入知识后，测试图描述更多地与该候选的知识预期一致。** q 改变 590/5040（11.7%），其中 180 次改变后与该候选的知识预期一致、29 次远离；q 落在知识预期中的次数从 933 增至 1084。变化最多的属性：working_end.serration_extent, working_end.tip_teeth, working_end.tip_shape, working_end.jaw_surface。working_end.type 在 C02 中有 0 题出现跨候选矛盾，C03 中 15 题。
4. **参考图相同，参考图描述也随知识改变。** r 改变 671 次，其中 212 次改变后与知识预期一致；r 落在知识预期中的次数 C02 987、C03 1163。同一参考图在不同测试题中，同一属性的 r 每次都相同的比例：C02 70.4%，C03 79.6%。
5. **可比较性标签几乎不提供信息。** C02 中 5039/5040 个属性判断标为 comparable，C03 中 4987/5040。
6. **有人工依据的属性上，模型描述与人工观察很少一致。** E01（与 V01 同一张 TopCam 图）下：C02 开窗 0/10、齿尖 5/20 一致，另有 409 次（3 个属性合计）模型给出确定值而人工判为看不清；C03 开窗 1/10、齿尖 5/20 一致，另有 408 次（3 个属性合计）模型给出确定值而人工判为看不清。
7. **截断调用的解析问题（待登记修复，本轮未改）。** 2 次调用达到 1024 token 上限；原始响应中已有大部分属性，但冻结解析器解析出的属性数为 [0, 0]，即这些调用的全部属性按 unknown 计。这是解析器对截断 JSON 的处理问题；本轮按要求不修改解析与评分。

## 0. 复现校验

- 用 runner 的 request() 重建提示，与缓存键一致：560/560
- 用冻结解析器重新解析原始响应，与存储的解析一致：560/560
- 用冻结证据规则重算关系与 Copeland，与 traces 一致：56/56

## 1. 跨候选观察一致性

同一测试图、同一模式下，模型面对 10 个候选时对测试图的描述（q）。矛盾 = 至少两个不同的确定值。

| 属性 | C02 矛盾题数 | C03 矛盾题数 | C03 新增矛盾 | C03 消除矛盾 | C02 全部一致且确定 | C03 全部一致且确定 | C02 每题平均 unknown 调用 | C03 每题平均 unknown 调用 |
|---|---|---|---|---|---|---|---|---|
| overall.jaw_state | 9 | 4 | 1 | 6 | 18 | 23 | 0.04 | 0.04 |
| overall.symmetry | 9 | 10 | 7 | 6 | 18 | 17 | 0.04 | 0.04 |
| overall.overall_curvature | 3 | 2 | 2 | 3 | 24 | 25 | 0.04 | 0.04 |
| working_end.type | 0 | 15 | 15 | 0 | 27 | 12 | 0.04 | 0.04 |
| working_end.curvature | 15 | 14 | 2 | 3 | 13 | 13 | 0.04 | 0.04 |
| working_end.jaw_surface | 22 | 22 | 0 | 0 | 6 | 6 | 0.04 | 0.04 |
| working_end.serration_extent | 28 | 28 | 0 | 0 | 0 | 0 | 0.04 | 0.07 |
| working_end.tip_teeth | 22 | 27 | 6 | 1 | 6 | 1 | 0.04 | 0.11 |
| working_end.fenestration | 1 | 9 | 8 | 0 | 26 | 18 | 0.04 | 0.04 |
| working_end.tip_shape | 14 | 21 | 8 | 1 | 10 | 5 | 0.75 | 0.43 |
| joint.present | 0 | 0 | 0 | 0 | 27 | 27 | 0.04 | 0.04 |
| joint.type | 10 | 14 | 7 | 3 | 17 | 13 | 0.04 | 0.04 |
| shank.relative_length | 17 | 22 | 5 | 0 | 11 | 6 | 0.04 | 0.04 |
| shank.curvature | 3 | 0 | 0 | 3 | 24 | 27 | 0.04 | 0.04 |
| shank.thickness | 0 | 0 | 0 | 0 | 27 | 27 | 0.04 | 0.04 |
| handle.ring_handle | 0 | 0 | 0 | 0 | 27 | 27 | 0.04 | 0.04 |
| handle.ratchet | 19 | 23 | 4 | 0 | 9 | 5 | 0.04 | 0.04 |
| handle.spring | 1 | 5 | 4 | 0 | 26 | 21 | 0.04 | 0.07 |

- C02 中候选之间只换了参考图，所以 C02 的矛盾与参考图相关；C03 相对 C02 新增的矛盾与加入知识相关。两者都只是关联。
- 每题平均 unknown 调用约 0.04（= 1/28）的属性，来自第 7 条所述的截断调用。

## 2. 加入知识前后（同一测试图、同一候选、同一参考图）

- 属性对（候选 × 属性）5040 个；q 改变 590：UNKNOWN → 确定值 31，确定值 → UNKNOWN 26，确定值 → 另一确定值 533。
- 改变后与该候选知识预期一致（原来不一致）180；改变后不再一致 29。
- q 落在该候选知识预期中：C02 933，C03 1084（有知识预期的属性对共 1417）。
- r 改变 671，其中趋向知识预期 212；采用的关系改变 780。

| 属性 | q 改变 | UNKNOWN→确定 | 确定→UNKNOWN | 趋向知识 | 远离知识 | r 改变 | r 趋向知识 |
|---|---|---|---|---|---|---|---|
| overall.jaw_state | 17 | 1 | 1 | 0 | 0 | 21 | 0 |
| overall.symmetry | 19 | 1 | 1 | 0 | 0 | 21 | 0 |
| overall.overall_curvature | 6 | 1 | 1 | 0 | 0 | 26 | 0 |
| working_end.type | 21 | 1 | 1 | 18 | 0 | 21 | 18 |
| working_end.curvature | 21 | 1 | 1 | 6 | 9 | 51 | 23 |
| working_end.jaw_surface | 62 | 1 | 1 | 21 | 7 | 67 | 19 |
| working_end.serration_extent | 108 | 1 | 2 | 44 | 1 | 111 | 39 |
| working_end.tip_teeth | 89 | 1 | 3 | 32 | 3 | 98 | 47 |
| working_end.fenestration | 17 | 1 | 1 | 10 | 0 | 17 | 10 |
| working_end.tip_shape | 81 | 14 | 5 | 34 | 2 | 82 | 39 |
| joint.present | 2 | 1 | 1 | 0 | 0 | 3 | 0 |
| joint.type | 40 | 1 | 1 | 0 | 0 | 41 | 0 |
| shank.relative_length | 50 | 1 | 1 | 0 | 0 | 39 | 0 |
| shank.curvature | 5 | 1 | 1 | 0 | 0 | 15 | 0 |
| shank.thickness | 2 | 1 | 1 | 0 | 0 | 3 | 0 |
| handle.ring_handle | 2 | 1 | 1 | 1 | 1 | 3 | 1 |
| handle.ratchet | 41 | 1 | 1 | 14 | 6 | 44 | 16 |
| handle.spring | 7 | 1 | 2 | 0 | 0 | 8 | 0 |

## 3. 共享属性与判别属性对得分的贡献（S01，M03–M06 所用）

| 模式 | 两两候选共有证据的属性实例 | 其中有贡献（双方证据不同） | 占比 | F-T02 答错题中 GT 对原 Top-1：d > 0 / = 0 / < 0 | 其中共有证据 / 有贡献 |
|---|---|---|---|---|---|
| C02 | 17852 | 1688 | 9.5% | 1 / 6 / 4 | 142 / 6 |
| C03 | 16491 | 1055 | 6.4% | 0 / 11 / 0 | 147 / 0 |

按属性（共有证据实例 / 有贡献实例）：

| 属性 | C02 | C03 |
|---|---|---|
| overall.jaw_state | 1082 / 187 | 1070 / 37 |
| overall.symmetry | 1146 / 128 | 1087 / 77 |
| overall.overall_curvature | 1224 / 260 | 1224 / 133 |
| working_end.type | 1251 / 8 | 1075 / 0 |
| working_end.curvature | 881 / 241 | 1056 / 285 |
| working_end.jaw_surface | 618 / 200 | 381 / 68 |
| working_end.serration_extent | 384 / 134 | 176 / 69 |
| working_end.tip_teeth | 590 / 156 | 413 / 130 |
| working_end.fenestration | 1234 / 0 | 1100 / 0 |
| working_end.tip_shape | 694 / 34 | 498 / 23 |
| joint.present | 1251 / 0 | 1242 / 0 |
| joint.type | 1029 / 0 | 860 / 0 |
| shank.relative_length | 823 / 138 | 678 / 94 |
| shank.curvature | 1224 / 150 | 1242 / 115 |
| shank.thickness | 1251 / 0 | 1242 / 0 |
| handle.ring_handle | 1251 / 16 | 1242 / 8 |
| handle.ratchet | 677 / 36 | 717 / 16 |
| handle.spring | 1242 / 0 | 1188 / 0 |

F-T02 答错题中，支持 GT 或原 Top-1 的属性（实例数）：

- C02：支持 GT {'working_end.jaw_surface': 1, 'working_end.tip_teeth': 1}；支持原 Top-1 {'overall.jaw_state': 2, 'shank.relative_length': 2}
- C03：支持 GT 无；支持原 Top-1 无

Copeland 分数的形态（每题一次）：

| 模式 | 原 Top-1 与他人并列最高 | 原 Top-1 唯一最高 | 有候选高于原 Top-1 | 全部为 0 |
|---|---|---|---|---|
| C02 | 23 | 0 | 5 | 0 |
| C03 | 25 | 0 | 1 | 2 |

R02 的回退原因“第一名已经最好”在这里大多来自并列：并列时按 F-T02 顺序取原 Top-1。

## 4. 参考图质量与可比较性

- Stage A 用到的参考图 38 张。模态：{"photo": 19, "illustration": 19}；来源：{"official_web_rendition": 11, "official_web_image": 20, "official_pdf_embedded": 7}。
- 10B.9 风险标记（一张图可有多个）：{"shared_by_multiple_skus": 10, "mapping_low_confidence": 15, "pdf_embedded": 7, "generic_type_mapping": 2, "merged_eval_type": 2, "multi_type_name_match": 2, "extreme_aspect": 1}。
- 参考图短边：最小 214 px，中位 410 px，短于 300 px 的 11 张。
- 测试图是 TopCam 1000×1000 整图；工作端框的中位尺寸 [172, 185] px（28 题；来自定位缓存，只用于定位，不是 GT，V01 中未送入模型）。
- 可比较性标签：

| 模式 | comparable | not_visible | occluded | view_differs |
|---|---|---|---|---|
| C02 | 5039 | 0 | 1 | 0 |
| C03 | 4987 | 25 | 4 | 24 |

- 参考图描述为 unknown 的比例（按参考图模态）：{"C02": {"photo": 0.0024, "illustration": 0.014}, "C03": {"photo": 0.0101, "illustration": 0.013}}。
- 采用关系的作废原因：{"C02": {"none": 4128, "query_conflict": 758, "query_outlier": 135, "inconsistent": 19}, "C03": {"none": 3912, "query_conflict": 925, "query_outlier": 164, "inconsistent": 39}}（query_conflict / query_outlier 来自跨候选一致性规则，inconsistent 是模型关系与它自己的 q、r 不符）。
- 同一参考图在 2 题以上出现时，同一属性的 r 每题都相同：{"C02": {"reference_attribute_pairs_seen_in_2plus_queries": 486, "same_r_in_every_query": 342}, "C03": {"reference_attribute_pairs_seen_in_2plus_queries": 486, "same_r_in_every_query": 387}}。

## 5. 有人工依据的观察（11A AI 辅助人工审查，只覆盖 3 个属性）

人工条件：E01 TopCam 整图（与 V01 同一张图），E02 TopCam 工作端裁剪，E03 SideView，E04 二者结合。只有 E01 与 V01 的输入相同；其他条件下人工能看到 V01 中模型看不到的细节，只作参考。计数单位是候选调用。

| 模式 | 人工条件:属性 | 双方都确定 | 一致 | 一致率 | 模型确定、人工判为看不清 | 模型 unknown、人工确定 | 双方 unknown |
|---|---|---|---|---|---|---|---|
| C02 | E01:working_end.fenestration | 10 | 0 | 0.0% | 150 | 0 | 0 |
| C02 | E01:working_end.serration_extent | 0 | 0 | - | 119 | 0 | 1 |
| C02 | E01:working_end.tip_teeth | 20 | 5 | 25.0% | 140 | 0 | 0 |
| C02 | E02:working_end.fenestration | 0 | 0 | - | 160 | 0 | 0 |
| C02 | E02:working_end.serration_extent | 50 | 25 | 50.0% | 69 | 0 | 1 |
| C02 | E02:working_end.tip_teeth | 40 | 12 | 30.0% | 120 | 0 | 0 |
| C02 | E03:working_end.fenestration | 150 | 68 | 45.3% | 10 | 0 | 0 |
| C02 | E03:working_end.serration_extent | 49 | 9 | 18.4% | 70 | 1 | 0 |
| C02 | E03:working_end.tip_teeth | 130 | 45 | 34.6% | 30 | 0 | 0 |
| C02 | E04:working_end.fenestration | 160 | 78 | 48.8% | 0 | 0 | 0 |
| C02 | E04:working_end.serration_extent | 109 | 40 | 36.7% | 10 | 1 | 0 |
| C02 | E04:working_end.tip_teeth | 140 | 49 | 35.0% | 20 | 0 | 0 |
| C03 | E01:working_end.fenestration | 10 | 1 | 10.0% | 150 | 0 | 0 |
| C03 | E01:working_end.serration_extent | 0 | 0 | - | 119 | 0 | 1 |
| C03 | E01:working_end.tip_teeth | 20 | 5 | 25.0% | 139 | 0 | 1 |
| C03 | E02:working_end.fenestration | 0 | 0 | - | 160 | 0 | 0 |
| C03 | E02:working_end.serration_extent | 50 | 29 | 58.0% | 69 | 0 | 1 |
| C03 | E02:working_end.tip_teeth | 40 | 13 | 32.5% | 119 | 0 | 1 |
| C03 | E03:working_end.fenestration | 150 | 65 | 43.3% | 10 | 0 | 0 |
| C03 | E03:working_end.serration_extent | 49 | 17 | 34.7% | 70 | 1 | 0 |
| C03 | E03:working_end.tip_teeth | 129 | 49 | 38.0% | 30 | 1 | 0 |
| C03 | E04:working_end.fenestration | 160 | 75 | 46.9% | 0 | 0 | 0 |
| C03 | E04:working_end.serration_extent | 109 | 53 | 48.6% | 10 | 1 | 0 |
| C03 | E04:working_end.tip_teeth | 139 | 55 | 39.6% | 20 | 1 | 0 |

## 6. F-T02 答错题的失败形态

| 形态 | 题数 |
|---|---|
| C02: GT < F-T02 top-1 (d) | 4 |
| C02: GT = F-T02 top-1 (d) | 6 |
| C02: GT > F-T02 top-1 (d) | 1 |
| C02: d = 0 with only common attributes | 5 |
| C03: GT = F-T02 top-1 (d) | 11 |
| C03: d = 0 with only common attributes | 11 |

## 7. 截断的调用

| 模式 | 输出 token | 解析出的属性数 | 候选是 GT | 候选是 F-T02 Top-1 |
|---|---|---|---|---|
| C03 | 1024 | 0 | False | False |
| C02 | 1024 | 0 | False | True |
