# Phase 8：已有知识利用研究（协议，冻结于任何 Phase 8 计算之前）

- 分支：`research/phase8-knowledge-utilization`（独立 git worktree，基于 `bench/multigranular-retrieval` 的 4f7feda）。
- 共享工作区 `bench/multigranular-retrieval` 不切换、不修改。
- 本协议提交以后才运行 Phase 8 的排序和评价。提交时间以该文件的 git 提交为准。

## 1. 研究问题

在不训练、不调用新 LLM、不改变冻结视觉检索的条件下，回答三个问题：
1. 已有的外部文本知识，能否在类别名称和参考图之外，提供可测量、具有判别性、并与它们互补的识别信息？
2. 文本知识的版本、知识类型和表示方式，对 SigLIP2 图像到文本（I2T）检索和 R14 式融合有什么影响？

## 2. 数据与隔离

**数据范围**
- 只使用 UFG-SIC dev_v2（`benchmark/splits/dev_v2_seed42.json`），124 条记录。
- 排序代码不读取 GT；GT 只由独立的评价脚本读取。
- 不读取 test_v2 或 HOSPI 的逐样本结果，也不运行 test_v2、HOSPI 或 G3 的识别。

**配置来源与标注**
- 所有配置都在本协议中事先固定。
- 本阶段没有任何依据 dev GT 挑选的配置。如果之后出现这种配置，必须标记为 `development-selected`，并且不得称为完全 label-free。

## 3. 冻结输入（运行时逐项核对）

| 输入 | 指纹 |
|---|---|
| KB v1（`data/knowledge_cards`、`processed`、`text_knowledge`、`manifests/images.jsonl`） | 133 个文件，`7ffc2306…` |
| FineG KB v1（94 类，373 张代表图） | `51316b15…` |
| R12b 参考图特征（373 张 × 0/90/180/270°） | 缓存 `siglip2_refs_9b91aa0b6a74e160` |
| R13 类型文本（474 条） | 缓存 `siglip2_texts_bde838c081be7d99` |
| dev_v2 查询特征（topCam、sideView） | `retrieval/diag_dev_v2/_cache/stage3` |
| 冻结 dev 排序 | `retrieval/diag_dev_v2/{R12b,R13,R14}/rankings.jsonl` |
| SigLIP2 | `google/siglip2-base-patch16-384` @ `f775b65a…`，只用本地文件，文本小写，64 token |
| KB v2 release | `data/kb_v2/release`（`kb_v2.0+33c127555191`） |
| KB v3 release | `kb_v3_pre_llm`（`kb_v3.0+4adf498128a3`）、`kb_v3_rules_baseline`（`kb_v3.0+6367b61866ba`）、`kb_v3_qwen4max`（`kb_v3.0+0c5b2297ba6c`）；三者都是 `default_for_experiments: false` |
| 文本 KB 1.0 | `text_kb-1.0+17ac6e2f6202`（type_cards、source_facts） |

所有新文本、新嵌入缓存和新排序都写到 `retrieval/phase8_dev_v2/`。冻结缓存只读。

## 4. 共同固定设置

以下设置在所有实验中保持不变：
- 94 类候选空间和 373 张参考图；
- 同一 SigLIP2 模型、同一组查询特征和同一图像预处理；
- R12b 规则：topCam 取 4 个旋转中的最大值，sideView 只用正向参考图，每个类型取最大值，两个视角取平均；
- 文本通道的视角规则：(top + side) / 2；
- 融合规则：RRF，k = 60，类型 ID 决定平局次序；
- 统一评价器 `unified_type_v1`：L2 按评价类型计分，两种合并的标准镊子算作一个评价类型；L1 取预测类型在分类中的 L1。

## 5. Phase 8.0：审计、复现与 Oracle

**复现**
- R12b、R13 和 R14 在 124 条记录上必须与冻结排序逐样本一致；R13 和 R14 用冻结的文本缓存重算。
- 历史 K2 在 `retrieval/p2text_dev_v2` 中已有排序，直接复用，不重复构造。
- 本阶段新算的 K05 必须与 K2 文本逐条一致，否则先解释差异。
- 任何一项不一致，后续实验都不继续。

**零样本基线**
- K00 沿用 B06 的规则：模板 `a photo of a surgical instrument called {name}.`，只用 94 个规范名称，两个视角的余弦取平均。

**Oracle 分析**
- 比较组合：(K00, R12b)、(K00, R13)、(K00, R14)、(R12b, R13)，以及 (K00, R12b, R13, R14)。
- 报告内容：
  - 按 top-1 正确性划分四种情况：都对、只有基线对、只有另一个对、都错；
  - Oracle L2 准确率；
  - 可恢复错误率：基线答错、但其他方法答对的样本占基线错误的比例；
  - R@5、R@10、R@20 的上限：GT 落在任一方法 top-k 中的比例；
  - 按 L1 家族划分的互补情况。

## 6. Phase 8A：知识版本对照

| ID | 文本知识 | 规则 |
|---|---|---|
| K00 | 只有名称 | B06 零样本 |
| K01 | 冻结的 KB v1 | R13 的 474 条文本 |
| K02 | KB v1 + KB v2 | KB v2 release 中 origin 为 education、证据状态为 `directly_supported`、视觉粒度为 macro/meso/micro/fine、范围为 type_typical/type_invariant/variant_specific 的取值 |
| K03 | KB v1 + KB v3 pre_llm | 沿用历史 K2 的筛选规则 `knowledge_controls.kb_v3_additions`：origin = education，证据等级为 llm_verified 或 source_supported，视觉粒度和范围同上；去掉 K1 已有或可兼容的取值 |
| K04 | KB v1 + KB v3 rules_baseline | 同上 |
| K05 | KB v1 + KB v3 qwen4max | 同上，等于历史 K2 |
| K06 | KB v1 + 文本 KB 1.0 | 见下文 |

**K02 的补充规定**
- 文本模板与 K2 相同：`a photo of a {canonical} with {attribute}: {values joined by " or "}.`，每个（类型，属性）生成一条。
- 不使用 KB v3 pre_llm 代替 KB v2。

**K06 的适配规则**
- 来源：文本 KB 1.0 的类型卡。
- 用 `legacy_map` 把属性映射回 R13 的 `VISUAL_ATTRIBUTES`，K1 已有的属性不再加入。
- 类型级：`common_attributes` 中，至少 2 个产品支持、且没有冲突产品的单一取值。
- 变体级：`variable_attributes` 中取支持产品最多的前 3 个取值，用 “or” 连接，作为候选形态集合。
- 只出现在单一产品上的属性（manufacturer_specific 或 single_product）不进入。
- 尺寸、长度等测量值不进入，因为它们不属于 VISUAL_ATTRIBUTES。
- 每一条新增文本都记录其支持事实的抽取方法：只有 LLM、只有规则，或两者都有。

**纳入与排除**
- pending、unsupported 和冲突未解决的知识不进入主要知识臂。
- llm_verified 不等于专家审核，审核状态照原样保留。

**文本数量对照**
- **对照 A（重复基线文本），对 K02 到 K06 各做一组：** 每个获得新增文本的类型，增加与该臂同样数量的文本，内容是循环重复该类型已有的 K1 属性文本；没有属性文本的类型，重复其名称文本。这是重复，不是独立知识。
- **对照 B（数量匹配的知识）：** 只在 K04（规则）和 K05（qwen4max）都有新增的（类型，属性字段）交集上，各取一条该字段的文本，构成 K04∩ 和 K05∩。两者在类型覆盖、属性字段和文本数量上一致，来源范围都是 KB v3 的教育来源。

**评价方式**
- 每个臂都分别评价纯文本检索（I2T），以及与冻结 R12b 的 RRF 融合（k = 60）。
- 必须包含的组合：只用名称的 I2T（K00）、只用名称 + R12b、冻结 R13、冻结 R14、扩展知识的 I2T、扩展知识 + R12b。
- 每个版本都记录：每类文本数、新增文本数、token 长度、类型覆盖、属性字段覆盖、来源覆盖，以及去重前后的数量。

## 7. Phase 8B：视觉知识选择

**知识池**
- 选用 KB v3 qwen4max release 的 claim，这是覆盖最清楚、可追溯的版本，依据是知识审计，而不是测试表现。
- 证据等级只取 kb_v1、source_supported 和 llm_verified；pending 不用。
- 范围只取 type_typical、type_invariant 和 variant_specific；sku_specific 和 product_specific 不用。
- 名称和别名来自 KB v1 的名称词典。

**知识类型**（按属性固定划分）

| 知识类型 | 属性 |
|---|---|
| 名称和别名 | |
| 全局形态 | 视觉粒度为 macro 或 meso 的属性：手柄、工作端类型、锁扣、整体形态、两端、曲度、器械规格样式（pattern weight）、几何、齿数、开窗、关节、比例 |
| 局部形态 | 视觉粒度为 micro 或 fine 的属性：齿、尖端、齿型、钳口面、锯齿、刃、打结平台、齿大小 |
| 功能 | `clinical_function` |
| 材料与规格 | 不进入主要臂，只统计 |
| 判别属性 | 同一 KB 家族内，至少与另一个类型在该属性上两边都有取值、取值不相容（`kb_v3.metrics.differ` + `COMPATIBLE_V3`）的形态属性；缺失不算差异 |

**文本形式**
- 每个（类型，属性）生成一条，模板沿用 R13：`a photo of a {canonical} with {attribute}: {value or value}.`
- 变体级取值最多 3 个，按支持数从多到少、再按字母顺序。
- polarity 为 absent 的写成 `no {value}`。

**实验臂**

| ID | 名称 | 别名 | 形态 | 功能 | 判别 |
|---|---|---|---|---|---|
| T01 | ✓ | | | | |
| T02 | ✓ | ✓ | | | |
| T03 | ✓ | ✓ | 全局 + 局部 | | |
| T04 | ✓ | ✓ | | ✓ | |
| T05 | ✓ | ✓ | 全局 + 局部 | ✓ | |
| T06 | ✓ | ✓ | | | 只有判别属性 |
| T07 | ✓ | ✓ | 全局 + 局部 | | 再加对比文本 `a {canonical}, unlike a {other}, has {attribute}: {value}.`，每对同家族类型最多一条，取第一个差异属性 |
| M1 | ✓ | ✓ | 只有全局 | | |
| M2 | ✓ | ✓ | 只有局部 | | |

宏观加局部形态即 T03，只有判别形态即 T06。

## 8. Phase 8C：表示与聚合

**知识池：** 与 8B 相同，表示只用名称、别名和形态，不用功能。

**实验臂**

| ID | 表示 | 聚合 |
|---|---|---|
| A00 | 冻结 R13 | 原有方式：L2(文本嵌入均值) |
| A01 | 紧凑描述：每类一句 `a photo of a {canonical}, a surgical instrument with {a}: {v}; …` | 单个嵌入 |
| A02 | 原子属性（名称、别名，加每个形态属性一条） | 嵌入均值 |
| A03 | 原子属性 | 相似度均值 |
| A04 | 原子属性 | 相似度最大值 |
| A05 | 原子属性 | top-3 相似度均值，不足 3 条用实际条数 |
| A06 | 判别属性（名称、别名，加判别属性） | 相似度均值 |
| A07 | 判别属性 | top-3 相似度均值 |
| NP | 保留名称的融合 | S = 0.5 × S_name + 0.5 × S_attr |

各臂的补充规定：
- **A01 的长度上限：** 属性按 macro → meso → micro → fine、再按属性名的固定顺序加入，直到 64 token 为止，并记录被截掉的属性数。
- **A02 与 A03 不等价：** A02 的得分是 q·m / ‖m‖，A03 是 q·m，两者相差一个随类型变化的系数 ‖m‖，排序可能不同，所以两个都运行。
- **NP 的定义：** S_name 是规范名称文本的余弦；S_attr 是形态属性文本的相似度均值，没有属性的类型令 S_attr = S_name。权重 0.5 事先固定，不做搜索。这是一个简单的非学习对照，不是新算法。

每个臂都评价 I2T，以及与 R12b 的 RRF 融合。

**图像聚合诊断**
- 参考图仍是原有的 373 张，聚合以独立的原始参考图为单位；topCam 先在每张图的 4 个旋转中取最大值。
- 对比方式：原有的最大值（R12b）、top-3 均值、相似度均值、只用照片、只用线图。
- 只用照片或只用线图时，报告类别覆盖率。没有对应形式参考图的类型不参与排名，不把缺失解释为匹配失败。
- 另外在两种形式都有参考图的共同类别上，做配对比较。

## 9. 评价

**主要指标**
- L2 准确率、L2 Macro-F1、MRR，都在评价类型层面计算。

**次要指标**
- L1 准确率和 L1 Macro-F1；
- 宏平均召回；
- R@1、R@3、R@5、R@10、R@20；
- 唯一图像对准确率；
- 各家族结果、运行时间、知识覆盖、文本嵌入条数。

**候选空间**
- 主要结果用 94 类。
- 敏感性分析用 24 类，即冻结 bp1 的 dev_seen_types，做法是把最终排名过滤到这 24 类。不根据结果选择候选空间。

**受影响子集**
- 定义为 GT 类型在该臂中获得新增文本的样本，依据知识日志在评价之前确定。

**统计方法**
- 复用 `unified.compare`：
  - 对 L2 正确性：重复组 bootstrap 和 GT 类别 bootstrap（10,000 次，seed 0），以及在唯一图像对上的 McNemar 精确检验；
  - 对倒数排名（MRR）：同样使用这两种 bootstrap。
- Macro-F1 只报告点估计。
- 逐样本记录纠正（gained）和改错（lost）。

**主要比较**

| # | 比较 | 对应 RQ |
|---|---|---|
| 1 | 扩展知识对比冻结 KB v1：K02–K06 对 K01，纯文本和融合两种形式 | RQ1 |
| 2 | LLM 抽取对比匹配的规则抽取：K05∩ 对 K04∩；另报 K05 对 K04 | RQ2 |
| 3 | 视觉知识对比功能知识：T03 对 T04，T05 对 T03 | RQ3 |
| 4 | 判别知识对比描述性形态：T06 对 T03，T07 对 T03 | RQ4 |
| 5 | 新表示对比 R13：A01–A07 和 NP 对 A00 | RQ5、RQ7 |
| 6 | 新融合对比冻结 R14：每个臂的 F-X 对 R14 | RQ7 |
| 7 | 新方法对比 SigLIP2 零样本：每个臂对 K00 | RQ6 |

**判定规则（事先固定）**

| 判定 | 条件 |
|---|---|
| SUPPORTED | 主要比较中 ΔMRR > 0 且重复组 95% CI 不含 0；ΔL2 ≥ 0；ΔMacro-F1 ≥ −0.01；受影响子集上方向一致 |
| PARTIALLY_SUPPORTED | ΔMRR > 0 且 ΔL2 ≥ 0，但 CI 含 0；或只在受影响子集上满足 SUPPORTED |
| NOT_SUPPORTED | ΔMRR ≤ 0，或 ΔMRR 的 CI 完全小于 0 |
| INCONCLUSIVE | 主要指标方向不一致（例如 L2 上升而 MRR 下降），且 CI 都含 0 |
| NOT_EVALUATED | 该臂无法构建（权限、schema 或缺少缓存），并写明原因 |

**按研究问题落地**

| RQ | 判定依据 |
|---|---|
| RQ1 | 比较 1，任一扩展知识臂 |
| RQ2 | 比较 2 |
| RQ3 | 比较 3 |
| RQ4 | 比较 4 |
| RQ5 | A02、A03、A04、A05 和 NP 是否优于 A00；只有当保留名称或分开评分的表示满足 SUPPORTED 时，才算存在可验证的知识稀释 |
| RQ6 | Oracle(K00, R12b) 的可恢复错误率，以及 F-K00 对 K00 的比较 |
| RQ7 | 是否有某个表示同时改善 L2、Macro-F1 和 MRR |
| RQ8 | 相对 K01 或 R14，lost 是否少于 gained，并按唯一图像对计数 |

**解读约束**
- dev_v2 只有 124 条记录，新增知识覆盖的类型也有限，因此不要求统计显著才做研发判断。
- 少数样本上的提升不得解释为普遍规律。
- 所有主要结果都要公开，不只报告事后挑出的最佳组合。

## 10. 停止条件与不做的事

**完成以下工作后停止**
- 完成 Phase 8.0、8A、8B 和 8C 的 dev 评价、汇总和 go/no-go 判定。
- 完成 Phase 9A 的准备工作：权限审计、适配代码、mock 测试、dry-run、成本估算。
- 写好 Phase 9B 和 Phase 10A 的协议。

然后等待项目负责人审阅。

**本阶段不做**
- 不调用 qwen4-max 或其他 API，不重新抽取任何历史知识；
- 不冻结 G3，不运行 G3、test_v2 或 HOSPI 的识别；
- 不运行 CDPS 或 RGCT，不开发局部消歧算法，不重启 CAKI，不修改 VLM refinement；
- dev 上准确率最高的配置不自动发布为正式方法。
