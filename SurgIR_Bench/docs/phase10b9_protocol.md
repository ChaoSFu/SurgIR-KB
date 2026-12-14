# Phase 10B.9 协议：参考图质量与视觉可判别性审计

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b9-reference-quality-audit`，独立 worktree，从 Phase 10B.8 最新提交 `c83ec57` 建立 |
| 性质 | **AUDIT / RETROSPECTIVE DIAGNOSTIC**：审查页面、来源核验、预处理审计和数据可行性分析 |
| 冻结 | 本协议、配置 `configs/phase10b9.yaml`、标注 schema、全部代码和测试，在生成任何审计统计之前提交 |
| 不做的事 | 训练；新增 Qwen 推理；HOSPI；新的融合算法；新的识别实验；新的 test 集评价；修改 KB v1 / FineG KB v1；删除参考图；改写历史结果 |
| 数据 | dev_v2 与 test_v2 分开报告；test_v2 在 10B.7 / 10B.8 中已经使用，本阶段所有 test 数字都是回顾性的 |

## 0. 背景与待验证假设

对 10B.8 本地页面（11 个混淆对、61 张唯一查询图、74 张去重后的参考图）的回顾性视觉审查，提出了 7 个**待验证的假设**：

1. Standard Dressing、Adson、Babcock 中存在疑似类别错误、或不适合整体匹配的参考图；
2. KB 混合了完整器械图、局部特写和附加示意图；
3. 查询多为大角度张开，参考图多为闭合或小角度张开；
4. 查询与参考图存在正面、侧面等视角差异；
5. Qwen 框裁剪加固定尺寸缩放，可能损失尺度和几何比例；
6. 部分器械有可观察的判别信息，但现有融合方法没有利用；
7. 10B.8 页面是缩略图，无法判断原图是否缺少细粒度结构。

在本阶段的人工标注完成之前，以上都不视为已验证的结论。

## 1. 原则

1. **不改动历史。**
   - KB v1、FineG KB v1（373 张参考图）和全部历史结果只读；
   - 新的参考图索引只能在人工审查完成后生成，并写到新文件。
2. **标注页面盲于检索结果。** 参考图审查页面不展示该参考图造成的检索错误、GT 匹配分数或测试准确率；也不展示 KB 自动给出的图像角色启发式标签，避免锚定。
3. **不因 test 错误删除参考图。** 参考图是否保留，只由人工质量标注决定；索引生成脚本不读取任何匹配或评价结果。
4. **自动规则只给出"需核验项"，不给结论。** 来源核验中的规则标记（例如产品名同时匹配多个类型）只用于排序和提示，不能单独判定类别错误。
5. **视觉判断以人工为准。** 没有人工查看原始分辨率图像，不声称任何视觉原因已经验证。所有图像只在本地页面展示，不发送给外部 API，也不提交到 Git。
6. **统计单位。** 查询以唯一 TopCam 图像为主要单位，同时给出记录数；参考图以 373 张代表图为单位。

## 2. Stage A：参考图质量审查

### 2.1 本地页面 `phase10b9_reference_quality_review.html`

- **覆盖范围：** 全部 373 张。以下 6 个类型排在最前（只是核验顺序，不预判标签错误）：Standard Dressing、Adson、Babcock、Kocher、Allis、DeBakey Atraumatic。其余类型按 L1 家族和类型名排序。
- **每张图展示：**
  - Reference ID（`F000`–`F372`，与 10B.6 的参考图定位一致）和 KB image_id；
  - 原始类别（KB 类型）；
  - 原有映射：评价类型、L1 家族、产品名到类型的规则；
  - 原始分辨率，以及完整原始图像（可放大到原始像素）；
  - 来源 URL、来源类型、原始产品名称、SKU、PDF 页码与页内框（如有）；
  - 已缓存的 Qwen 器械框裁剪（10B.6 step 3，没有新的调用；回退为整图的 15 张会标注出来）；
  - 跨类别的完全重复和近重复图像（只作事实提示）。
- **标注字段：** 见 `reports/phase10b9_reference_annotation_schema.json`，包括 category_validity、image_scope、instrument_count、articulation_state、viewpoint、image_type、key_structure_visibility、retrieval_usage 和 notes。
- **功能：**
  - 原始分辨率放大；
  - 进度自动保存在浏览器本地存储；
  - JSON 导出，以及导入已导出的 JSON 继续标注；
  - 按类型和完成状态筛选。

### 2.2 来源核验 `reports/phase10b9_reference_provenance_audit.md`

对每张参考图追溯：
- 来源类型：官网图、官网渲染、PDF 内嵌图、PDF 渲染裁剪；
- PDF 页码和页内框；
- 关联产品及其原始名称；
- 产品到类型的映射方法：匹配的规则、置信度、审核状态；
- 一张图是否被多个 SKU 共享；
- KB 的图像角色启发式标签及其审核状态；
- 评价时的类型合并。

**规则核验项**（只是提示，需人工确认）：

| 核验项 | 含义 |
|---|---|
| `multi_type_name_match` | 产品原始名称同时符合多个类型的命名规则；KB 按 taxonomy 顺序取第一个匹配 |
| `generic_type_mapping` | 映射到通用类型（standard_dressing / standard_tissue_toothed），名称中没有具体的命名词 |
| `mapping_low_confidence` | 映射置信度为 medium / low，或名称的匹配位置不是产品名本身 |
| `kb_role_not_global` | KB 启发式角色不是 global_photo / global_illustration（例如部件图、技术图） |
| `pdf_embedded` | 图像来自 PDF 内嵌或渲染裁剪，可能包含附加示意图或局部图 |
| `shared_by_multiple_skus` | 一张图被多个 SKU 共享 |
| `extreme_aspect` | 长宽比 ≥ 4 |
| `low_resolution` | 短边 < 128 px |
| `merged_eval_type` | 评价时与其他类型合并 |
| `cross_type_duplicate` | 与另一类型的参考图完全重复或近重复 |

**重复检测：**
- 完全重复：sha256 相同，或解码后像素相同；
- 近重复：在 0/90/180/270 度旋转下，64 位 dHash 的最小汉明距离 ≤ 6，或 SigLIP2 缓存特征的余弦 ≥ 0.97（4 个旋转取最大）；
- 两种结果分开报告，并区分同类型和跨类型。

## 3. Stage B：参考图匹配诊断（不修改 KB）

- **数据：** 只用已缓存的 SigLIP2 特征（没有新的推理）。
  - 查询：10B.7 的 `query_features.npz`，原图和 Qwen 框；
  - 参考图：R12b 的 373 × 4 旋转缓存（原图），以及 10B.6 的 Qwen 框裁剪特征；
  - 类别分数在两个旋转维度和类型内的参考图上都取最大值，与 10B.7 的 A00 / A04 完全相同（Stage 0 会核对重算值与 10B.7 已保存的分数一致）。
- **分支：** A00（原始图像检索）和 A04（Qwen 双端定位后的图像检索），dev 与 test 分开。
- **指标（全部描述性）：**
  1. **胜出参考图：** 每个查询在其 Top-1 类型上的胜出参考图 ID 和旋转角度；GT 类型上的胜出参考图。
  2. **高频错误参考图：** Top-1 错误时，胜出参考图被计数一次（按唯一图像计）。列出每个分支、每个 split 的前 20 张，同时给出这些参考图的正确胜出次数。
  3. **单张参考图的支配程度：**
     - 对每个至少有 2 张参考图的类型，统计其胜出参考图在全部查询上的分布：最大份额、归一化熵、最大份额 ≥ 0.8 的类型数；
     - 统计 Top-1 类型中最佳与次佳参考图的分数差（去掉胜出图后类别分数的下降量）。
  4. **局部参考图整体胜出的比例：**
     - 人工标注完成前，使用 KB 启发式角色（part_* / technical_drawing / dimension_diagram）作为**暂定代理**；
     - 人工标注后，用 image_scope ≠ whole_instrument 重算（脚本支持 `--annotations`）；
     - 报告局部图在参考图池中的份额，以及在 Top-1 胜出、错误胜出中的份额。
  5. **参考图数量与类别分数：**
     - 每个类型的参考图数（1–5）与该类型作为非 GT 类型时的平均分数、错误 Top-1 率的关系，用 Spearman 相关和按参考图数分组的均值描述；
     - 由于取最大值，参考图越多，分数在期望上越高。
- **新索引：** `scripts/phase10b9_reference_index.py` 只读取人工标注导出文件和 KB 元数据，不读取匹配或评价结果。只有当 373 张全部标注完成时才生成新索引，并记录每个类型和评价类型在过滤前后的参考图数，以及失去全部参考图的类型。本阶段不运行（还没有人工标注）。

## 4. Stage C：视觉预处理审计

1. **核对代码路径**（`retrieval/encoders.py`、`local_visual_matching/patch_encoder.py`、`retrieval/frozen_r14.py`、10B.4 的 A1 letterbox）以及本地 transformers SigLIP2 图像处理器的实际配置。
   - 用合成图像（不是数据集图像）验证 resize 是否保持长宽比，以及输出尺寸。
2. **逐图统计**（dev 与 test 的唯一查询图、373 张参考图）：
   - 原始分辨率和长宽比；
   - Qwen 框和 R03 框的尺寸；
   - 进入 SigLIP2 时的缩放系数，以及各向异性 = 长宽两个方向缩放系数之比；
   - 实际输入尺寸、patch 大小、token 网格；
   - 器械框在最终输入中的像素占比和覆盖的 token 数（框是上界）；
   - 工作端框在最终输入中的像素尺寸和 token 数：Qwen 工作端框覆盖全部图像；10B.4 的人工工作端框覆盖 30 张 dev 查询和 30 张参考图，作为核对；
   - 同一框在"保持长宽比 + 填充"下的对应值，只做几何计算，不做识别。
3. **本地页面 `phase10b9_preprocessing_review.html`：** 对抽样图像并排展示
   - 原图（原始分辨率）；
   - 当前 Qwen ROI；
   - 当前 SigLIP2 实际输入：由真实的图像处理器生成像素值后反归一化得到，叠加 16 px 的 token 网格；
   - 保持长宽比 + 填充的版本；
   - 工作端的原始分辨率局部图。

   抽样：dev 唯一查询图 24 张（seed 0）、长宽比最极端的参考图 12 张、6 个优先类型的全部参考图。页面不显示 GT。
4. 本阶段只审查预处理是否改变几何比例，**不开展新的识别实验**。

## 5. Stage D：原始分辨率人工判别（`phase10b9_visual_audit.html`）

- **混淆对：** 10B.8 的 11 个混淆对（`reports/phase10b8_knowledge.json`）。
- **题目：**
  - 每个混淆对、每个 split：取 10B.8 本地页面中展示过的查询图（GT 一侧、被某方法误判为混淆类型的唯一图像，每对每 split 最多 4 张）；
  - 再取相同数量、GT 为混淆类型的唯一图像作为对照（seed 0，同一 split 内抽取；数量不足时取全部）；
  - 合并并按 seed 0 打乱。
- **每道题：**
  - 原始分辨率的查询图（TopCam，可放大）；
  - 候选 A、B：两个类型的全部参考图（原始分辨率）和类型名称，A/B 顺序按 seed 0 随机；
  - 隐藏 GT 和全部模型预测；
  - 侧视图默认折叠，打开与否会被记录。
- **答案键：** 只写在本地文件 `phase10b9_visual_audit_key.json` 中，页面里不包含。
- **记录字段：**
  - 判断：A / B / 两者都可能 / 都不是 / 不确定；
  - 能否从整体形态区分；能否从局部结构区分；
  - 是否需要更高分辨率；是否需要另一视角；
  - 是否缺少正确的参考图；是否需要专业判别知识；
  - 备注。
- **限制：** 这些查询图已在 10B.8 的回顾性页面中带 GT 展示过，所以本页面的结果**不能用作独立的盲测准确率**，只用于判别性诊断。页面支持进度保存和 JSON 导出。

## 6. Stage E：度量学习数据可行性（`reports/phase10b9_training_data_audit.md`）

1. **独立物理器械实例数。** 数据中没有实例 ID，因此报告：
   - 每个评价类型对应的类别文件夹数（以及托盘）、每个文件夹的采集数；
   - major 与 minor 托盘之间的完全重复；
   - 原始 `major/` 目录（1920 × 1080）的文件命名结构（SKU_a_b_c）及其与类别文件夹的对应关系。

   在没有人工确认之前，"一个类别文件夹 = 一个物理器械"只作为假设，并给出实例数的上下界。
2. **dev_v2 与 test_v2 的隔离：**
   - 两者共享的类别文件夹，也就是同一器械在两个 split 中；
   - 两者之间的完全重复与近重复图像：dHash 和 SigLIP2 缓存特征余弦，TopCam 与侧视图分别统计；
   - 采集序号在两个 split 中的分布。
3. **可行性判断：**
   - 每个类型可用于实例不重叠划分的独立实例数；
   - 11 个混淆对涉及类型的实例数；
   - 参考图作为训练数据时的领域差异。
4. **新的独立评价图像规划：** 新的物理器械或新的采集批次；张开与闭合状态；视角；比例尺；样本量估计。
5. **不训练任何模型。**

## 7. 交付物

| 文件 | Git |
|---|---|
| `SurgIR_Bench/docs/phase10b9_protocol.md`、`SurgIR_Bench/configs/phase10b9.yaml` | 提交 |
| `reports/phase10b9_reference_annotation_schema.json` | 提交 |
| `reports/phase10b9_reference_provenance_audit.md` | 提交 |
| `reports/phase10b9_reference_matching_diagnosis.md` | 提交 |
| `reports/phase10b9_preprocessing_audit.md` | 提交 |
| `reports/phase10b9_training_data_audit.md` | 提交 |
| `reports/phase10b9_registry_summary.json` | 提交 |
| `SurgIR_Bench/reports/phase10b9_reference_quality_review.html` | 本地，含图像，不提交 |
| `SurgIR_Bench/reports/phase10b9_preprocessing_review.html` | 本地，含图像，不提交 |
| `SurgIR_Bench/reports/phase10b9_visual_audit.html` | 本地，含图像，不提交 |
| `SurgIR_Bench/reports/phase10b9_visual_audit_key.json` | 本地答案键，不提交 |
| 页面图像资源 `SurgIR_Bench/reports/phase10b9_assets/` | 本地，不提交 |
| 中间结果 `SurgIR_Bench/reports/phase10b9_*.json` | 本地，不提交 |

完成审查页面、来源核验、预处理审计和数据可行性报告后停止：
- 不修改 KB，不删除参考图；
- 不生成新的参考图索引（需要人工标注）；
- 不训练，不开展新的测试集评价。

## 8. 修订记录

（无）
