# Phase 11A.1 协议：针对性的知识与视觉证据复核（Focused Knowledge and Visual Evidence Review）

分支 `research/phase11a-contrastive-knowledge`，接在 Phase 11A（结果提交 ddc7e77）之后。本协议在修订后的知识卡、白名单、
页面和样本构成统计生成之前写好并提交。

本阶段的输入是研究者转来的 AI 辅助审查意见（针对 11A 的知识审查页和 P03 / P05 可移植页）。这些意见**不是专业人工金标准**：
- 它们只作为修订的线索；每一条修订都要回到本地原文重新核对；
- 不会因为这些意见把任何属性标为 VERIFIED。

## 1. 禁止事项（沿用 11A，并补充）

- 不启动任何新的 Qwen / VLM / LLM 推理，不训练，不运行 HOSPI，不重新运行 Benchmark。
- 不修改或覆盖历史 KB（KB v1、FineG KB v1、KB v3）和 11A 的知识卡、页面、样本 manifest 与答案键。
  11A.1 的产物全部使用新文件名（`phase11a1_*`）。
- 不删除难以观察的样本，不修改原始图像。
- 不根据查询图、GT 或模型错误构造或修改知识。本阶段的知识修订只读来源文本，不看任何查询图。
- AI 辅助审查意见只保存为草稿（`annotation_source: ai_assisted`）：
  - 不写入正式人工标注；
  - 不伪造审查者、锁定记录或 VERIFIED 状态；
  - 页面拒绝把它导入为人工标注。
- 第三方原文不提交（同 11A）。提交的知识库只含来源编号、定位、原文 sha256 和本项目的转述。

## 2. 知识修订（KB v1.1 = 11A 草稿 + 修订覆盖层）

修订写在 `configs/phase11a1_revision.yaml`：
- 只覆盖 P03 和 P05 的相关字段，其余器械对保持 11A 原样；
- 11A 草稿 `configs/phase11a_contrastive_draft.yaml` 不改；
- 构建脚本 `scripts/phase11a1_build_kb.py` 先读 11A 草稿，再应用覆盖层，然后沿用 11A 的自动状态规则（11A 协议 3.5、3.6）。
  VERIFIED 仍然只能由人工给出。

### 2.1 P03 Kelly / Crile

1. 保留 `serration_extent` 作为主要属性：
   - 视觉区域和验证问题中的"从关节到钳尖"改为"整个有效夹持面"；
   - 观察值保持 `full_jaw_length / distal_half_only / other / unknown`。
2. 增加横纹可见性 `serration_visibility`：
   - `complete_extent_visible`：完整覆盖范围可见；
   - `partial_visible`：仅部分横纹可见；
   - `not_reliably_identifiable`：横纹不可可靠辨认；
   - `truncated_or_occluded`：钳口被截断或遮挡。
3. 一致性规则（页面和脚本同时执行）：
   - `full_jaw_length`、`distal_half_only`、`other` 只能在 `complete_extent_visible` 时选择；
   - 其他三种可见性下，观察值必须是 `unknown`，并给出原因；
   - 只看到部分横纹时不能判为 `distal_half_only`。
   - 可另记部分可见的位置（`partial_location`），只用于诊断，不映射到候选。
4. `jaw_to_shank_length_ratio` 暂缓（`deferred: true`）：每侧只有一家厂商（Sklar）的类型陈述。
   它不进入白名单、不出现在视觉页面的任何阶段、不进入任何知识贡献条件。
5. 重新核对引用：一条引用不说明覆盖范围的，从该属性移除，并记录原因。

### 2.2 P05 Babcock / Allis

1. 增加状态变量 `jaw_state`：`open / partially_open / closed / unknown`。它不对应任何候选。
2. `jaw_closure_shape`：
   - 表述只保留 T02 能支持的内容：Babcock 钳口呈弓形、两片之间有间隙；Allis 钳口合在一起。
   - 不写"只有尖端接触"或"沿全长贴合"。
   - 规则只在 `jaw_state = closed` 时适用；其他状态下观察值必须是 `unknown`，原因 `state_not_applicable`。
3. `tip_teeth`：
   - 保留"典型 Allis 钳尖末端有短咬合齿"；
   - "Babcock 无齿"保留 Beasley-Babcock 等变体例外：看到齿只作为支持 Allis 的证据，不作为排除 Babcock 的规则（`rule_strength`）；
   - 区分 `no_teeth`（钳尖末端清楚可见且没有齿）和 `unknown`（看不清）。
4. 另行核查"抓持端自身形态"（intrinsic grasping-end geometry）是否有来源支持：
   - 只检索来源文本；
   - 有支持的写成候选属性，并标明证据缺口；
   - 来源相互矛盾的写入冲突列表。

### 2.3 来源的二次核对

修订中发现的抽取错误：
- 写入覆盖层的 `excluded_evidence`（例如来源章节归属错误）；
- 构建脚本拒绝任何属性引用这些证据。

### 2.4 知识版本与白名单

- `knowledge_version_hash`：对提交的公开知识库内容（去掉构建时间）计算 sha256。
  `attribute_sha256`：对每个属性的内容（不含审查字段）计算 sha256。
  二者写入 `reports/phase11a1_knowledge_version.json`。
- 白名单 `configs/phase11a1_knowledge_whitelist.yaml` 绑定 `knowledge_version_hash` 和每个属性的 `attribute_sha256`。
  - 收录条件：自动状态为 `NEEDS_HUMAN_REVIEW`，且没有暂缓。
  - 初始状态全部为 `pending`。
  - 状态只能由 `scripts/phase11a1_whitelist.py apply` 从研究者导出的知识审查 JSON 更新：
    - 确认，且填写了核验方式和审查者 → `approved`；
    - 修改 → `needs_revision`；
    - 拒绝 → `rejected`；
    - 其他 → `pending`。
  - 导出文件的版本哈希或属性哈希不一致时拒绝更新。
- 白名单中的 `approved` 表示研究者批准该属性进入试点。脚本不修改知识库的 `review_status`。

## 3. AI 辅助视觉审查草稿

`reports/phase11a1_ai_assisted_visual_review_draft.json`：
- 逐条转录研究者给出的 P03 / P05 观察意见，并核对每个题号确实属于对应器械对；
- 不对照答案键，不改写成正式取值，只给出"建议核查"的类别；
- 字段 `annotation_source: ai_assisted`、`reviewer: null`、`locked: false`。
- 页面导入时拒绝 `annotation_source` 不是 `human` 的文件。
- 草稿不嵌入审查页面，人工复核应独立完成。

## 4. 与知识版本绑定的审查页面（本地，不提交）

- `phase11a1_knowledge_review.html`：
  - 显示知识版本哈希、属性哈希、修订记录、暂缓标记、拟定角色（primary / exploratory）、可见性与一致性规则；
  - 导出 schema `phase11a1-knowledge-review/v1`，带版本哈希和属性哈希。
- `phase11a1_visual_review_P03_P05.html`（28 题，相对链接），以及 `phase11a1_review_portable_P03.html`、
  `phase11a1_review_portable_P05.html`（图像嵌入）：
  - 题号、A / B 顺序和图像与 10B.9 / 11A 完全相同；
  - 页面嵌入 `knowledge_version_hash` 和白名单 sha256，构建时两者不一致则拒绝生成；
  - 阶段 A（只有名称）：选择 UNKNOWN 时必须给出原因。
  - 阶段 B（不显示名称、不显示取值到候选的映射）：
    - 观察 `jaw_state`、每个白名单属性（`pending` 或 `approved`）的可见性、观察值、UNKNOWN 原因和证据区域；
    - 实时执行一致性规则，不一致的题不能计为完成；
    - 可选画出工作端 ROI，标为 Oracle ROI，只用于 11B 诊断。
  - 阶段 C：只显示白名单中 `approved` 的属性。全页没有已批准属性时，阶段 C 不开放，D / E 也不开放。
  - 阶段 D（参考图，可选）、E（侧视图，可选，仅本地版）。
  - 导出 schema `phase11a1-visual-review/v1`，带 `annotation_source: human`、版本哈希、白名单哈希、页面清单哈希；
    导入时这些字段都必须一致。
- GT、历史模型预测、相似度和 AI 草稿都不进入页面。

## 5. 样本构成与 Phase 11B 最小试点设计（只写协议，不推理）

- 样本：P03 和 P05 的全部 28 题（10B.9 冻结题目）。
- 先核对真实类别数、唯一查询图像数、文件夹数（含 major / minor 重复文件夹合并后的独立文件夹）、类别平衡、dev / test 构成。
  逐题明细只存本地；提交的报告只有汇总数字。
- 估计推理次数和时间，并给出 n = 28 时精确 McNemar 检验能检测的最小差异。
- 方法（固定模型、候选集合、图像条件、候选顺序控制和解码参数）：
  - 第一轮（全图）：
    - M01 名称；
    - M02 一般知识；
    - M03 对比知识；
    - M04 不看名称的独立属性观察 + 确定性映射。
  - 第二轮（全图 + ROI）：
    - M05 无知识；
    - M06 判别知识；
    - M07 属性验证 + 确定性映射。
  - ROI 使用已缓存的 Qwen 工作端框（10B.6 / 10B.7），不需要新的定位推理。
  - 人工 ROI 只用于诊断，标为 Oracle ROI（M05o / M06o / M07o）。
- 主要比较：相同图像输入下有知识与无知识的差异（M03 − M01，M06 − M05）。
- 报告范围：全体 28 题，以及预先由人工定义的属性可见子集。该子集由阶段 B 锁定的人工观察决定，必须在任何 11B 推理之前锁定。
- 保留 UNKNOWN，报告覆盖率、答出部分的准确率，以及把 UNKNOWN 计为错误的准确率。
- 这些题目曾在 10B.8 / 10B.9 暴露，test_v2 也不再是独立确认集：试点结果只是机制诊断。

## 6. 交付物与停止条件

1. 修订后的知识卡（`reports/phase11a1_contrastive_kb.jsonl`）及来源审查报告（`reports/phase11a1_knowledge_revision.md`）；
2. AI 辅助视觉审查草稿（`reports/phase11a1_ai_assisted_visual_review_draft.json`）；
3. 与知识版本绑定的视觉审查页面（本地），以及白名单和版本文件；
4. Phase 11B 最小试点协议（`reports/phase11a1_minimal_pilot_protocol.md`）；
5. 样本构成及预计推理成本（`reports/phase11a1_pilot_composition.md`、`reports/phase11a1_pilot_composition.json`）。

生成以上内容后停止。不启动 Qwen 推理。所有专业知识最终由研究者或专业人员审核批准。

## 7. 修订记录

- **R1（2026-12-17，任何人工审查和推理之前）：** 第 4 节阶段 B 增加诊断用状态变量 `jaw_curvature`（直型 / 弯型 / 无法判断）。
  - 原因：样本构成统计发现，P03 的 Kelly、Crile 各只有一个独立文件夹，Crile 文件夹名称标为 curved；
  - 它不对应任何候选，不进入确定性映射，只用于报告弯直与类别是否混杂；
  - 加入后知识版本哈希改变，白名单重新绑定。当时没有任何属性被批准，没有任何人工标注。
