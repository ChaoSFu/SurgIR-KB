# Phase 11A 协议：对比判别知识构建（Contrastive Knowledge Construction）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase11a-contrastive-knowledge`，独立 worktree，从 10B.9 最新提交 `802d009` 建立 |
| 研究目标 | 利用外部专业知识，帮助视觉语言模型区分视觉上高度相似的手术器械，并支持跨域和新类别识别（Leverage external expert knowledge to enable vision-language models to discriminate visually similar surgical instruments, with cross-domain and novel-class generalization） |
| 本阶段范围 | 只完成三个拟研究方法中的第一项"对比判别知识构建"，以及 Phase 11B 的实验准备；不预设方法一定有效 |
| 性质 | 知识构建与审查准备；凡是用到已有 dev_v2 / test_v2 / HOSPI 结果的分析，都标记为 **RETROSPECTIVE DIAGNOSTIC** |
| 冻结 | 本协议、`configs/phase11a.yaml`、两个 schema、全部代码和测试，在构建对比知识库和计算任何覆盖统计之前提交 |

## 0. 研究定位的调整

- 视觉检索性能不再作为主要研究创新。
- SigLIP2 zero-shot、F-T02、R14、A04 等作为候选生成器、历史基线或消融对照保留。
- 拟研究的三个方法：
  1. Contrastive Knowledge Construction（本阶段）；
  2. Knowledge-guided Visual Attribute Verification；
  3. Evidence-constrained Instrument Discrimination。

## 1. 禁止事项

- 修改或覆盖历史 KB（KB v1、FineG KB v1、KB v2 / v3、HOSPI G3 扩展知识库）；
- 删除原始参考图，或全量清洗 373 张参考图；
- 优化 SigLIP2、RRF 或 ROI；做度量学习或任何训练；
- 新的 Qwen（或任何 VLM / LLM）推理；重新运行完整 benchmark；
- 根据查询图的 GT 或模型错误反向编造知识。

全部历史结果、注册表、embedding 缓存、Qwen 与 grounding 缓存，以及 10B.9 的报告、manifest、审查页面和答案键都保留，不修改。

## 2. Stage A：历史知识资产审计

**审计对象：**
- KB v1：产品事实、类型卡、type_vs_type 判别卡、部件视觉卡，以及 10B.3 的属性索引；
- FineG KB v1；
- KB v2 / v3 的教育来源事实和对比句：教材 T01–T09、教育网页 S01–S15；
- HOSPI G3 扩展；
- Phase 8 的判别属性臂（T06 / T07、A07、F-A07）；
- ADR（Phase 4）和 CAKI（Phase 7A）使用的知识；
- 10B.3 的知识引导部件选择；
- 10B.8 的 11 组混淆对；
- 10B.9 的来源和映射审计。

**回答 6 个问题：**
1. 已有哪些真正有判别性的知识？
2. 哪些有明确来源？
3. 哪些只适用于特定产品或 SKU？
4. 哪些能直接转化为视觉属性验证问题？
5. 以前是否做过显式的视觉属性验证？
6. 哪些代码、知识和缓存可以直接复用？

**脚本：** `scripts/phase11a_evidence.py`。只读取已有文件，并对每条证据做原文核验（第 4 节）。输出：
- 本地证据池 `reports/phase11a_evidence_pool.json`：含第三方原文，不提交；
- 资产清单 `reports/phase11a_assets.json`：本地。

## 3. Stage B：对比判别知识构建

### 3.1 研究范围（10B.8 的 11 组混淆对，按评价类型）

| pair_id | candidate_a | candidate_b | 标记 |
|---|---|---|---|
| P01 | mayo_hegar_needle_holder | webster_needle_holder | |
| P02 | debakey_atraumatic_forceps | merged: standard_dressing + standard_tissue_toothed | 合并评价类型 |
| P03 | kelly_hemostatic_forceps | crile_hemostatic_forceps | 优先 |
| P04 | mayo_scissors | kelly_scissors | **ONE_SIDED_DIAGNOSTIC**：Kelly Scissors 在 UFG-SIC 中没有查询样本 |
| P05 | babcock_tissue_forceps | allis_tissue_forceps | 优先 |
| P06 | kocher_hemostatic_forceps | kelly_hemostatic_forceps | 优先 |
| P07 | kelly_hemostatic_forceps | allis_tissue_forceps | 优先 |
| P08 | tonsil_hemostatic_forceps | kelly_hemostatic_forceps | |
| P09 | sponge_holding_forceps | allis_tissue_forceps | |
| P10 | adson_forceps | debakey_atraumatic_forceps | |
| P11 | ferris_smith_forceps | debakey_atraumatic_forceps | |

优先级来自研究设计，不代表这些器械对已经有有效知识。

### 3.2 知识的分类

- **共同属性（shared）：** 两类都有，不能用来区分。
- **判别属性（discriminative）：** 两类的取值不同，并且两侧都有来源支持；或有一句来源原文直接对比两类。
- **非视觉属性（non_visual）：** 用途、材料、以毫米计的尺寸等，在当前图像中无法判断。用途不能当作可观察的视觉证据。
- **依赖变体的属性（variant_dependent）：** 只对部分产品或变体成立，例如弯 / 直、长度、齿数。
- **未知或冲突（unknown / conflicting）：** 至少一侧没有来源，或来源之间互相矛盾。

### 3.3 证据层级

| 层级 | 定义 | 例子 |
|---|---|---|
| `product_level` | 单个产品或 SKU 的事实 | KB v1 的产品规格；按名称规则抽取的属性 |
| `type_level` | 来源对整个类型的陈述 | 教材或教育网页的句子；厂商描述中"make this instrument unique"一类的类型陈述（KB v1 中 scope = type） |
| `variant_dependent` | 同一类型的不同产品取值不同，或来源明确说明有多种变体 | |
| `contrastive` | 一句原文同时提到两个候选并给出差异 | KB v3 的对比句 |

只凭一个 SKU 或一张厂商图片，**不能**把属性推广到整个类型。产品级证据只能作为支持；类型级的判别属性至少需要一条类型级证据或对比证据。

### 3.4 来源核验与许可

- **原文核验：** 每条证据的原文必须能在本地保存的来源文本中找到，归一化空白和连字符之后做子串匹配：
  - 教育网页查 KB v2 / v3 的 segment 文本；
  - 教材查 PDF 对应页的文本（PyMuPDF）；
  - KB v1 查产品记录的原始描述。

  找不到的证据记为 `quote_verified = false`，不能支持判别属性。
- **抽取方法：** 记录 rule、llm（qwen4-max 抽取的 KB v3）或 keyword（本阶段对教材的关键词检索）。LLM 抽取的属性解释必须经人工复核。
- **许可：**
  - 只使用 `local_extraction` 为 allowed 或 unclear_local_only 的来源；not_allowed 的来源（S06、S07、S14、T10）不读取；
  - 第三方原文只保存在本地文件和本地审查页面中，提交的 `reports/phase11a_contrastive_kb.jsonl` 不含原文，只保存来源 ID、位置、原文 sha256 和核验结果；
  - 不得编造来源、页码、原文、结构或属性；
  - 现有资料不足时，列出需要补充的资料和检索方向，本阶段不联网补充。

### 3.5 状态与 VERIFIED 条件（预先定义）

| 状态 | 条件（按规则自动赋予，人工审查后可改） |
|---|---|
| `VERIFIED` | **只能由人工审查赋予**，并且同时满足：两侧取值都有原文核验通过的类型级或对比证据；没有冲突证据；不依赖变体；审查者在审查页面中确认，并记录姓名、日期和核验方式（例如"重读原文"）。模型生成的内容不能直接标为 VERIFIED |
| `NEEDS_HUMAN_REVIEW` | 自动检查都通过：两侧有证据、原文核验通过、至少一侧为类型级或有对比证据；等待人工 |
| `CONFLICTING_EVIDENCE` | 同一侧有互相矛盾的取值 |
| `VARIANT_DEPENDENT` | 只有产品级或变体级证据，或已知变体与预期取值相反 |
| `NON_VISUAL` | 属性在当前 TopCam 图像中不可观察 |
| `NO_VALID_KNOWLEDGE` | 用于整个器械对：没有任何满足自动检查的判别属性 |

### 3.6 Taxonomy 有效性

结合 10B.9，核查以下名称及其 KB 类型到评价类型的映射：
- Adson-DeBakey、Adson-Baby；
- Kelly-Rankin；
- Kocher 甲状腺钳、Ochsner 持线钳；
- Collin / Lister / Waugh 敷料镊。

**合并评价类型的约束：** standard dressing 与 standard tissue toothed 合并为一个评价类型。P02 的判别属性必须对合并类的两个成员都成立；只对其中一个成立的属性标为 `VARIANT_DEPENDENT`（合并类内变体）。

脚本 `scripts/phase11a_build_kb.py` 输出 taxonomy 核查表，报告为 `reports/phase11a_taxonomy_validity_audit.md`。

### 3.7 对比知识卡

- **草稿：** 由助手阅读证据池后撰写，保存在 `configs/phase11a_contrastive_draft.yaml`。每个判别属性必须引用证据池中的证据 ID；草稿只能引用证据，不能自行添加事实。
- **构建：** `scripts/phase11a_build_kb.py` 校验每个引用，并按第 3.5 节的规则赋予状态。
- **输出：**
  - `reports/phase11a_contrastive_kb.jsonl`：提交，不含原文；
  - `reports/phase11a_contrastive_kb_full.jsonl`：本地，含原文。
- **字段：** 见 `reports/phase11a_knowledge_schema.json`。自动内容和人工修订分开保存。

## 4. Stage C：知识覆盖

**统计：**
- 有有效双边判别知识的器械对数；
- 每对的判别属性数；
- 来源可靠的比例、类型级与变体级的比例、可通过图像验证的比例；
- 缺少知识的器械对；
- 10B.9 的 117 道题中，有判别知识支持的题数（只看知识，不看图像）；
- 4 个优先器械对的覆盖。

**规则：**
- 知识覆盖与实际图像可见性分开统计：有知识不等于查询图中看得见；
- 不用任何模型在已有测试集上的准确率来决定知识是否有效。

脚本：`scripts/phase11a_coverage.py`。

## 5. Stage D：知识审查页面 `phase11a_knowledge_review.html`（本地）

- **每个器械对展示：** 两个候选、候选定义、共同属性、拟定判别属性、两侧预期取值、原文证据、来源链接和页码、适用的型号与范围、潜在变体、观察条件、拟定的验证问题。
- **操作：** 确认、修改、拒绝、标记不确定。自动生成的内容与人工修订分开保存，保留审查记录（时间、审查者、核验方式），支持 JSON 导入导出。

## 6. Stage E：分阶段的人工视觉判别审查 `phase11a_visual_discrimination_review.html`（本地）

- **题目：** 复用 10B.9 冻结的 117 道 A/B 题（同一题号，同一 A/B 顺序）。不修改 10B.9 的 manifest 和答案键；本页面只读取其中的候选和图像链接，不读取答案。
- **5 个阶段：** 每个阶段独立记录；完成并锁定后才能进入下一阶段；锁定后不能修改。

| 阶段 | 展示 | 记录 |
|---|---|---|
| A 无知识判别 | 原始 TopCam 查询图 + 两个候选名称 | A / B / UNKNOWN / NEITHER |
| B 独立属性观察 | 查询图 + 需要观察的属性及其可选取值；不显示取值与类别的对应 | 每个属性的 observed_value、visibility、evidence_region、uncertainty_reason。UNKNOWN 不等于不存在 |
| C 知识辅助判别 | 加上经审查的对比知识（属性与类别的对应） | A / B / UNKNOWN / NEITHER |
| D 参考图辅助（可选） | 加上候选参考图 | A / B / UNKNOWN / NEITHER |
| E 侧视图辅助（可选） | 加上侧视图 | A / B / UNKNOWN / NEITHER |

- 单视角阶段不提前显示侧视图。
- 始终隐藏 GT、历史模型预测和相似度。
- 有完整性检查、进度保存、标注者信息和 JSON 导出。
- **限制：** 这些题目在 10B.8 / 10B.9 中已暴露，并且有阶段顺序效应。结果是机制诊断，不是独立的确认性实验。

## 7. Stage F：可移植审查包 `phase11a_priority_pair_review_portable_<pair>.html`（本地）

- 4 个优先器械对各一个文件，所有图像以 base64 嵌入：
  - 查询图为原始 PNG 字节；
  - 参考图为原始文件；
  - 参考图工作端特写为原始像素裁剪，裁剪框来自 10B.6 已缓存的 Qwen 工作端框。
- 不依赖外部路径，支持原始像素查看、阶段 A–D 的独立标注和 JSON 导出。
- 侧视图不嵌入，以控制文件大小；阶段 E 只在本地页面中提供。
- 题号与 117 题一致，便于合并。
- 不嵌入 GT、答案键、历史预测或准确率。
- 文件含基准图像和厂商图像，不提交，只供用户自行分发。

## 8. Stage G：Phase 11B 受控试点设计（只写协议，不推理）

M01–M09 和 H01 的定义、5 个研究问题、固定条件、指标、样本量和调用量估计，写在 `reports/phase11a_pilot_protocol.md`。

## 9. Stage H：泛化评价规划

三个评价层级，以及"新类别"和"未见实例"的定义，写在 `reports/phase11a_independent_evaluation_plan.md`。

## 10. 交付物与停止条件

**交付物：**

| 文件 | Git |
|---|---|
| 本协议、`configs/phase11a.yaml`、`configs/phase11a_contrastive_draft.yaml` | 提交 |
| `reports/phase11a_knowledge_schema.json`、`reports/phase11a_annotation_schema.json` | 提交 |
| `reports/phase11a_contrastive_kb.jsonl`（不含原文） | 提交 |
| `reports/phase11a_existing_asset_audit.md`、`_knowledge_provenance.md`、`_taxonomy_validity_audit.md`、`_knowledge_coverage.md`、`_pilot_protocol.md`、`_independent_evaluation_plan.md`、`_final_summary.md` | 提交 |
| 证据池、含原文的知识库、三类 HTML 页面 | 本地，不提交 |

**停止条件：** 完成资产审计、知识构建、来源核验、覆盖统计、审查页面和 Phase 11B 设计后停止。
- 不启动 Qwen 推理；
- 未经人工核验的知识不作为确定性判别规则。

## 11. 修订记录

（无）
