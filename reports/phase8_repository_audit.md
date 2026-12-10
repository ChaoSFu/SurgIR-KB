# Phase 8.0：仓库与检索实现审计

审计于 2026-12-10 完成，早于任何 Phase 8 计算，所有结论都来自代码、manifest 和缓存。

## 1. 工作区

**本阶段工作区**
- worktree：`.claude/worktrees/phase8-knowledge-utilization`，分支 `research/phase8-knowledge-utilization`，基于 4f7feda。

**不动的工作区和分支**
- 共享工作区 `bench/multigranular-retrieval`（4f7feda）里有另一会话 Phase 7A 遗留的未跟踪文件，这些文件已经提交在分支 `research/phase7a-caki` 上。共享工作区不切换、不修改。
- 已有的其他 worktree：`elated-kepler-fa1246`（detached），不动。

**冻结输入的接入方式**
- worktree 用符号链接只读引用以下内容，Phase 8 不往其中写任何东西：
  - git-ignored 的 `data/`；
  - `SurgIR_Bench/knowledge`、`benchmark/*`、`annotations/*`；
  - 冻结的检索目录 `diag_dev_v2`、`mg_dev_v2`、`p2text_dev_v2`、`fineg_kb_v1__mean`。
- `confirm_test_v2` 没有链接，因此 test_v2 的排序和特征不可达。

## 2. 检索实现

| 组件 | 代码 | 实际规则 |
|---|---|---|
| R12b | `retrieval/views.py:r12b_view` | topCam：查询与参考图 4 个旋转的最大值，再取每个类型的最大值；sideView：只用正向参考图，取每个类型的最大值；两个视角取平均。参考图特征缓存 `siglip2_refs_9b91aa0b`，大小 1,492×768（373 张 × 4） |
| R13 | `retrieval/type_text.py` + `views.type_text_matrix` | 每个类型若干条文本，分别 L2 归一化后取均值，再整体 L2 归一化（即嵌入均值）；与查询的余弦按 (top + side) / 2 合并。文本缓存 `siglip2_texts_bde838c0` |
| R14 | `views.rrf` / `r14_rows` | RRF k = 60；如果某类型不在某一排名中，记为第 T + 1 名 |
| SigLIP2 零样本（B06） | `bp1/zeroshot.py` | 模板 `a photo of a surgical instrument called {name}.`，94 个规范名称，每类一条文本，同一编码器，文本小写，两个视角的余弦取平均 |
| K 臂 | `retrieval/knowledge_controls.py`、`scripts/retrieval_p2_text.py` | K0、N、S、K1、K3、K2；K1 必须复现 R13，F-K1 必须复现 R14 |

## 3. R13 的 474 条文本

| 文本类别 | 条数 | 说明 |
|---|---|---|
| 名称 | 173 | 94 条规范名称、79 条已核验别名 |
| 家族 | 94 | 每个类型一条 |
| 属性 | 207 | 137 条 “所有产品一致”，70 条 “随变体变化”（最多列 3 个取值） |

**模板**
- 名称：`a photo of a {name}, a surgical instrument.`
- 家族：`… from the {family} family.`
- 属性：`a photo of a {canonical} with {attribute}: {value}.`

**每个类型的文本数**
- 范围是 2 到 14 条。
- 25 个类型只有 2 条，即名称加家族。
- 30 个类型没有属性文本，64 个有。
- 36 个类型有别名。

**属性的来源和分布**
- 只用 `VISUAL_ATTRIBUTES`，不包含功能属性或测量值。
- 按出现次数：曲度 59、钳口面 29、手柄 22、锁扣 18、有无齿 12、尖端 12、齿型 11、锯齿 7、工作端 7，其余属性都少于 6 条。

**与零样本的差异**
- 零样本与 R13 的名称模板不同。
- 零样本每类只有一条文本，没有别名和家族。

## 4. 历史 K 臂

**K2 的筛选规则**
- 条件：origin 为 education；证据等级为 llm_verified 或 source_supported；视觉粒度为 macro、meso、micro 或 fine；范围为 type_typical、type_invariant 或 variant_specific。
- 去掉 K1 已有或可兼容的取值。

**K2 的选取结果**
- 符合条件的 claim 有 126 条，其中 29 条因 K1 已有而去掉，最终新增 80 条文本，分布在 31 个类型。
- 有 19 处与 K1 的取值不同。

**dev_v2 上的结果**（来源：`docs/retrieval_p2_dev_v2.md`）

| 比较 | 纯文本 ΔMRR | 融合 ΔMRR |
|---|---|---|
| K2 − K1 | −0.019 [−0.040, −0.001] | −0.014 [−0.036, +0.001] |
| K1 − K0 | +0.077 | −0.017 |
| N − K0 | −0.056 | |
| K1 − K3 | +0.023（不显著） | |

test_v2 上 K2 − K1 为 −0.009 [−0.020, +0.001]。这是检索层面的结果。

## 5. KB v3 claim 的核验状态（qwen4max release）

| 证据等级 | 条数 | 含义 |
|---|---|---|
| kb_v1 | 2,517 | 由 KB v1 规则事实转换而来 |
| source_supported | 123 | 规则抽取，有来源原文支持 |
| llm_verified | 332 | qwen4-max 抽取，再经模型核验 |
| pending | 419 | 未经核验，不进入主要实验 |

所有 claim 的人工核验数都是 0。

## 6. 知识映射

| 知识来源 | 映射方式 |
|---|---|
| KB v2 release | 记录按（类型，属性）组织，每个取值带 origin、evidence_status 和 scope。education 来源的取值共 91 个，其中直接支持且属于视觉粒度的约 40 个 |
| KB v3 | 属性词表经 `configs/text_kb/attributes.yaml` 的 legacy_map 与 KB v1 对应 |
| 文本 KB 1.0 | 类型卡使用自己的属性词表，经 legacy_map 的逆映射对应到 R13 的属性；审计时估计在 31 个类型中有 53 个 K1 没有的视觉属性 |

## 7. 统一评价器与历史检索指标的区别

| | 统一评价器 `unified_type_v1` | 历史检索评价 |
|---|---|---|
| 计分层面 | 评价类型：两种标准镊子合并为一个，共 93 个 | KB 类型 |
| R@1 | 等于 L2 准确率 | 按 KB 类型计算 |
| 本阶段用法 | 主要指标 | 同时报告，便于与历史结果对照 |
