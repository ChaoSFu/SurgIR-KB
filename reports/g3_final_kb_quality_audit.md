# G3 最终知识库质量审计（Phase 9B 使用的冻结版本）

**本文件的作用**
- 汇总 Phase 9B 基准实际使用的全部知识版本：质量状态、质控规则、派生扩展，以及基准结束后的哈希复核。
- 机器可读清单：`reports/g3_final_kb_manifest.json`（preflight 时生成，提交 8ff95e8）。
- 构建阶段的逐类型审计：`reports/g3_kb_quality_audit.md`（KB-E4）。本文件不重复其中的内容。

**审核状态**
- 所有 G3 知识均为 `auto_quality_controlled_ai_assisted_review`：
  - human_verified = false，expert_verified = false；
  - owner_authorized_for_experimental_use = true。
- 依据：AI 辅助初审（ChatGPT，只看文字）加自动化质控。没有任何人工或专家核实，本文件也没有把任何 AI 审核记作人工审核。

## 1. 冻结版本与基准后的哈希复核

基准全部完成后（2026-12-11）在 Mac 上重新计算，所有哈希与冻结值一致。看到 G3 结果之后，知识内容没有任何改动。

| 版本 | 用途 | 冻结标识 | 复核 |
|---|---|---|---|
| KB v1 | 基础 94 类 | sha256 `7ffc2306…`，133 个文件 | 一致 |
| FineG KB v1 | 基础参考图 373 张 | content hash `51316b15…` | 一致 |
| `knowledge/kb_v1_extended_g3`（原始规则版） | 只读，未用于正式索引 | `29bc3a32…`，状态 built_pending_owner_review | 一致，逐文件校验 |
| `knowledge/g3_rules_clean_v1` | B21、B22 | `4ef103e2…` | 一致，逐文件校验 |
| `knowledge/g3_llm_clean_v1` | 其余知识增强方法 | `e0fb066e…` | 一致，逐文件校验 |
| `knowledge/fineg_kb_v1_g3` | B10、B16、B17 记忆库 | `a78dea87…`，373 + 57 = 430 张，112 类 | 3 个文件一致 |
| `knowledge/candidate_kb_v1_g3` | B11 候选卡片 | `e9a1ac5d…`，94 + 18 = 112 类 | 一致 |
| `knowledge/text_kb_g3`（text_kb-1.0+g3_llm_clean_v1） | B09 | release 中 7 个文件 | 一致 |

服务器运行包 `data/hospi/g3/g3_inputs.json` 记录的 FineG 和候选 KB 哈希，与上表一致。每个服务器运行也记录了这个文件的哈希，评分时逐一核对。

## 2. 覆盖（31 个目标类型）

| 状态 | 类型数 | G3-All 图片 | 是否正式索引 |
|---|---:|---:|---|
| FULL（图像 + 文本 + 映射 + 许可） | 16 | 3,464 | 是 |
| IMAGE_ONLY | 2 | 1,106 | 是 |
| TEXT_ONLY | 1 | 170 | 否 |
| AMBIGUOUS | 2 | 129 | 否（名称不明确，按负责人决定不索引） |
| PERMISSION_BLOCKED | 9 | 583 | 否 |
| MISSING | 1 | 79 | 否 |
| 合计 | 31 | 5,531 | 18 个类型，覆盖 82.6% 的图片 |

**负责人决定**
- Ollier 和 St Mark's 留在 G3，标为 completion_of_partial_knowledge。
- Electrosurgical Pencil 保留。
- Plate_Holding_Forceps_with_Swivel_Foot 留在 G4。
- Pick 和 Spreader Forceps 不进入正式索引。

## 3. 参考图

| 项目 | 数值 |
|---|---|
| 代表图 | 57 张：照片 14，线图 43；3 个清理版共用 |
| 身份与许可 | preflight 逐张核验：类型一致，许可为 allowed_local_research，没有未确认身份的图片 |
| 泄漏审计 | 对 5,531 张测试图片：sha256 精确重复 0；pHash（Hamming ≤ 4）候选 1 个，由助手（Claude）目视比对两张图，判定不是泄漏（不是专家判定，记录在 `SurgIR_Bench/configs/hospi_external/g3_leakage_review.json`） |
| 使用限制 | 只限本地非商业研究，不发布；图片不进 Git |

## 4. 文本知识（R13 type texts）

| 版本 | 文本数 | 名称 / family / 属性 | 有属性文本的类型 |
|---|---:|---|---:|
| 原始规则版 | 71 | 当时未记录文本类别 | 10 |
| Rules Clean | 61 | 33 / 18 / 10 | 5 |
| LLM Clean | 64 | 33 / 18 / 13 | 6 |

**质控**（规则见 `g3_final_kb_manifest.json` 的 `quality_control`）
- 属性的来源归属、图像证据、身份或审核意见有疑问时，删除。
- LLM 增量中，取值超出 KB v1 词表或被 QC 标记的，拒绝。
- 质控后，两个清理版真正内容不同的只有 3 个类型：Cobra、Ollier、Watson-Cheyne。

## 5. 为基准生成的派生扩展（新版本目录，原 KB 未覆盖）

**FineG KB v1 + G3**（`fineg_kb_v1_g3`）
- 基础 373 张一字不改，追加 57 张 G3 代表图。
- G3 描述按 FineG 原模板，由 LLM Clean 卡片和已核验别名生成，不调用 LLM。
- 编码器与基础库一致：DINOv2，revision `f9e44c81…`。

**候选 KB v1 + G3**（`candidate_kb_v1_g3`）
- 94 + 18 张类型卡片，参考图规则固定为每类 FineG 第 1 张代表图。
- 清单记录了 KB v1 哈希和 FineG 扩展哈希，B11 运行时会核对。

**Text KB 1.0 + G3**（`text_kb_g3`）
- Text KB 1.0（`text_kb-1.0+17ac6e2f6202`）的行逐字节保留，G3 行追加在后面。
- G3 文档：18 个类型卡，100 个变体，108 个产品，6 个 family；合计 3,334 篇文档。
- 产品质控：114 个产品留下 108 个。
  - 3 个类型不在 18 个索引类型中；
  - 3 个类型未确认（sklar:40-1792、40-7349、40-8410），连同其事实一起去掉。
- 事实质控：2,014 条留下 1,840 条。

  | 去掉原因 | 条数 |
  |---|---:|
  | 产品已去掉 | 92 |
  | 核验失败（原文找不到） | 46 |
  | 审核暂缓 | 25 |
  | 知识单元暂缓 | 17 |
  | 审核排除 | 13 |
  | 合并时去掉 | 18 |

- 另有 72 条在 LLM 抽取阶段即被拒绝。
- 与 Text KB 1.0 重名的 5 个 family 文档没有加入。6 个与 1.0 重复的产品改名为 `product.g3.<id>`，1.0 原文档不变。
- 只重建 1.0 部分的 BM25，可以复现冻结的 1.0 索引。

## 6. 质量对识别的影响（基准中观察到的，只作说明，不据此修改知识）

- 在已索引的 18 个类型中，SurgIR-R（B15）有 8 个召回低于 2%。有完整知识（FULL）不等于能识别。
- 两个清理版的属性文本差异太小，在识别上测不出差异（B15 − B21 = −0.0 pp）。
- 名称和已核验别名在 G3 上贡献了大部分可用信息：只用名称的 SigLIP2 零样本（B06）不低于任何知识增强方法。详见 `reports/hospi_g3_knowledge_ablation.md`。

## 7. 未做的事和限制

- 没有人工或专家核实。负责人授权的依据是 AI 辅助初审加自动质控。
- 9 个类型因许可受限没有知识，尤其是 HOSPI 原厂的骨科系统器械。这是覆盖率的主要缺口。
- 本轮没有新增来源，没有调用知识抽取 API，也没有使用未经登记的外部证据。
