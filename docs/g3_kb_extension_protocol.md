# G3 知识库扩展协议（kb_v1_extended_g3）

本阶段只建设知识库，不做识别实验。具体来说：
- 只做知识缺口审计、知识来源登记、知识采集、质量与泄漏审计，以及构建独立的扩展版本。
- 不运行 HOSPI G3 正式识别实验，不比较新旧类别的准确率，不修改检索器和 VLM。

结果见 `reports/g3_kb_extension_final.md`。分类见 `docs/g3_taxonomy_extension.md`。

## 1. 冻结内容（不改动）

**知识库与参考图**
- SurgIR-KB v1：内容哈希 `7ffc2306…`，共 133 个文件，计入范围为 `data/knowledge_cards`、`data/processed`、`data/text_knowledge` 和 `data/manifests/images.jsonl`。
- 94 个检索类型及其 ID、373 张代表图（FineG KB v1，内容哈希 `51316b15…`）。
- 原有类型卡、别名和 KB v1 分类（`configs/taxonomy.yaml`）。

**检索算法与模型**
- R12b、R13、R14 的规则：参考图旋转 0/90/180/270，type_text_v1 模板，每个类型取文本向量均值，RRF k = 60。
- SigLIP2 `google/siglip2-base-patch16-384`，revision `f775b65a…`；DINOv2 `facebook/dinov2-base`，revision `f9e44c81…`。两者都只从本地文件加载。

**评测侧**
- HOSPI 映射 `hospi_label_mapping_v1`（2026-12-09 批准）、HOSPI 单视角输入协议、`bp1_taxonomy_v1`。

扩展采用 append-only 方式，只做叠加。KB v1 的任何文件都不覆盖、不修复、不重新生成。每一步运行前后都核对 KB v1 哈希。

## 2. 禁止事项

**图片使用**
- 不用 HOSPI 或 UFG-SIC 的图片构建参考图库、生成知识描述或选择代表图。
- 测试图像只在独立的泄漏审计中出现，而且只用冻结的哈希记录（SHA-256、pHash），不打开图片本身。

**结果驱动**
- 不根据测试预测、识别错误或检索结果选择知识来源，也不修改类别映射。

**模型与检索器**
- 不训练、不微调模型。
- 不修改 R14，不增加检索分支，不做参数搜索。

**外部服务**
- 不调用付费 API。
- 不把数据集图片、受限教材或制造商资料上传到外部服务。

## 3. 步骤

| 步骤 | 内容 | 代码 | 产出 |
|---|---|---|---|
| 1 审计（KB-E0） | 用冻结的 HOSPI 映射、UFG-SIC 全部类别、KB v1 的 94 个类型、别名和分类规则，在规范类型层面判断哪些类型属于 G3 | `scripts/audit_g3_knowledge_gap.py` | `reports/g3_knowledge_gap_audit.md`、`reports/g3_missing_types.csv`、`data/manifests/g3_target_types.jsonl` |
| 2 冻结目标 | 记录目标列表，以及映射表、分类、HOSPI 清单、KB v1 和 FineG 的哈希 | 同上 | `configs/kb_extension_g3/g3_target_freeze.json` |
| 3 来源发现 | KB v1 已有的发现清单和产品、KLS Martin 骨科分类列表页、本地 PDF 的逐行规则命中 | `scripts/collect_g3_sources.py check\|discover` | `configs/kb_extension_g3/source_registry.yaml`、`reports/g3_source_to_type_coverage.csv` |
| 4 获取 | 只抓取允许使用的来源（G3-S01 到 S03）中选中的官方产品页及其引用的图片 | `scripts/collect_g3_sources.py acquire` | `data/kb_extension_g3/`（本地） |
| 5 抽取 | 产品名到 G3 类型的规则、KB v1 规格解析器、别名核验、补充属性、类型卡 | `scripts/extract_g3_semantic_knowledge.py`、`scripts/extract_g3_visual_knowledge.py` | `data/kb_extension_g3/semantic/`、`visual/` |
| 6 质量审核 | 图文匹配与完整器械审核、去重、冲突、类别重复、泄漏、权限 | `scripts/build_g3_extension.py leakage`、`scripts/audit_g3_kb.py` | `reports/g3_kb_*.md/csv`、`reports/g3_kb_review.html`（本地） |
| 7 构建 | 选代表图（FineG 规则）、编码扩展特征（冻结的 SigLIP2 和 DINOv2）、生成模块 | `scripts/build_g3_extension.py build` | `SurgIR_Bench/knowledge/kb_v1_extended_g3/` |
| 8 测试 | 用合成数据测试 schema、加载器、分类、R14 扩展词表，并做回归测试 | `tests/test_kb_extension_g3.py` | |
| 9 服务器 | Mac 本地已有 DINOv2 和 SigLIP2 权重，编码在 Mac（MPS）完成，不需要 A100 | | |
| 10 兼容性冒烟测试 | 只用知识库参考图作为查询，检查加载、查询、ID、Top-5 渲染和基础 KB 不变 | `scripts/build_g3_extension.py smoke` | `data/kb_extension_g3/audit/smoke_test.json` |
| 11 冻结 | 生成清单和校验和。只要还有未关闭的审核项，正式冻结就不执行 | | `kb_extension_manifest.json`、`kb_extension_checksums.json` |

## 4. G3 的判定（第 3 节）

G3 = 可纳入的 HOSPI 类型 − (UFG-SIC 全部 L2 ∪ KB v1 检索类型)。

判定在规范类型层面进行，不做字符串差集：
- 每个候选类型的所有名称形式都要经过四项检查：冻结的 L2 规范化器（`l2_canonical` 加 `answer_aliases.json`）、UFG L2 词表、冻结的 bp1 名称索引（94 个类型加已核验别名），以及 KB v1 分类规则。
- 任何一项命中都列为审核项，不静默改映射。
- 冻结的 HOSPI 协议把“KB v1 分类有定义、但没有检索参考图”的类型算作 G3。新协议与这一点的差异作为决定项 D1 报告。
- 被 KB v1 覆盖、但不在 UFG-SIC 中的类型属于 G2，在本阶段不增加参考图，也不改知识。
- 图片数量只做统计，不用于挑选目标。

## 5. 来源与权限（第 4–8 节）

- 每个权限都是单独的问题：本地研究使用、自动抽取、本地模型处理、派生嵌入、再分发。取值为 `allowed_local_research`、`pending_permission`、`not_allowed`、`not_accessible`。
- 一个来源只有在“本地研究使用”和对应用途都是 `allowed_local_research` 时才进入抽取（`sources.processing_allowed`）。
- G3-S01 到 S03 是 KB v1 原有的三家制造商，按任务说明沿用 KB v1 的访问路径和使用依据：仅限本地、非商业研究，不再分发。
- 新增的制造商不沿用这一依据。对它们只做可访问性检查（robots.txt 加一个落地页，PDF 只发 HEAD 请求），不下载、不抽取。
- 不绕过 robots、CAPTCHA、登录、付费墙或访问控制。

## 6. 视觉知识（第 9–11 节）

**获取方式**
- 只使用官方产品页面本身引用的图片，复用 KB v1 的图片流程，存储在 G3 自己的目录。
- 每张图都有第 11 节要求的记录字段。

**主参考图库的准入条件**（全部满足才能进入）
- 已经过审核的 `whole_instrument`（完整器械）。
- 图片与类型匹配。
- 产品身份已确认。
- 质量合格、权限允许，且没有确认的泄漏。

部件、整套、损坏或无法确定的图片单独保存，不参加 R12b 主检索。

**审核**
- 由 assistant 目检，记录为 `assistant_visual_review`，不算专家审核。正式冻结前需要项目负责人复核。

**去重**
- SHA-256：内容寻址，同一文件只有一条记录。
- pHash 近重复：汉明距离 ≤ 4，与 KB v1 质控相同。
- 产品实例分组：同一厂商、去掉尺寸后名称相同的产品算作一组。

**代表图**
- 沿用 KB v1 的 FineG 规则：k-means++，K = 5，seed 42，使用冻结的 DINOv2 向量（含照片和线图），每个簇取离中心最近的图片。
- 只对新增类型运行；原有的 373 张代表图不变。

## 7. 语义知识（第 12–15 节）

**事实来源**
- 只用官方规格文本，经 KB v1 的规格解析器抽取，并记录来源 ID、定位和原文证据。
- 没有使用模型，所以不存在模型推断的事实。

**范围划分**
- 所有规格事实都是产品级。
- 同一类型中至少 2 个产品取值相同的属性，报告为“类型上观察到一致”，不当作普遍规律。
- 不同产品取值不同的属性属于变体级。
- 尺寸、长度和左右始终属于变体级或产品级。

**别名**
- 只有当候选别名出现在该类型的官方产品名中时，才算已核验。

**补充属性**
- 包括驱动接口、空心、刻度、连接方式、手柄、尖端和左右。
- 只从官方名称或规格中的明确用词读取，单独保存，不进入冻结的 R13 文本。

**R13 文本**
- 严格沿用 type_text_v1 模板和规则，不为骨科器械另设模板。

## 8. 覆盖状态（第 20 节）

按以下顺序判定：

| 状态 | 条件 |
|---|---|
| AMBIGUOUS | 只有待确认身份的产品，且没有合格图片 |
| FULL | 有合格图片，有来源支持的类型卡，并有属性知识 |
| IMAGE_ONLY | 有合格图片，但没有属性知识；文本只有名称、别名和家族，与 KB v1 中无形态知识的类型相同 |
| TEXT_ONLY | 有带属性的类型卡，但没有任何图片 |
| PARTIAL | 有类型卡，但图片都不合格 |
| PERMISSION_BLOCKED | 没有可用知识，而可能提供知识的制造商资料仍待许可 |
| MISSING | 其余情况 |

进入正式扩展索引的只有 FULL 和 IMAGE_ONLY，因为这两类在 R14 的两个通道里都有数据。冻结的 R14 没有为缺失某一模态设计行为，所以其他类型不进入融合空间。所有 31 个目标类型的状态都会报告，分母不变。

## 9. 构建与兼容（第 22–27 节）

**目录结构**
- 扩展目录为 `SurgIR_Bench/knowledge/kb_v1_extended_g3/`：
  - `extension/`：代表图、DINOv2 向量、类型卡、名称词典，以及 SigLIP2 的参考图×旋转特征和类型文本特征；
  - `modules/`：G3-Names、G3-Visual、G3-Semantic 和类型注册表；
  - 清单和校验和。
- 基础 KB 只按哈希引用，不复制。

**加载器**
- 加载器为 `SurgIR_Bench/src/surgir_bench/retrieval/kb_extension.py`。
- 它先调用未改动的 `frozen_r14.load_assets`，再把扩展追加上去。
- 以下情况会拒绝加载：基础不一致、ID 冲突、文件被改动。

**评分与排名**
- 评分函数仍是冻结的那几个。
- 旧类型的相似度不变；新类型加入后，旧类型的名次可能变化，这是正常现象，没有为此对新类型做特殊处理。

## 10. 留给后续对照实验的模块（第 28 节）

四个模块都来自同一份冻结的类型注册表（`modules/g3_type_registry.jsonl`）：

| 模块 | 内容 |
|---|---|
| G3-Names | 类型 ID、规范名、L1/L2 |
| G3-Visual | 图片、来源、DINOv2 向量 |
| G3-Semantic | 名称、别名、家族、属性、来源 |
| G3-Multimodal | 扩展目录加加载器 |

本阶段只准备资源，不运行这些实验。

## 11. 数据管理

**提交到仓库**
- 代码、协议、配置、来源登记、类型映射、汇总报告和哈希清单。

**只留在本地（git-ignored）**
- 制造商图片、页面快照、产品级知识、审核页面、嵌入，以及 `data/` 和 `SurgIR_Bench/knowledge/`。
