# HOSPI G3 全量基准实验协议（Phase 9B）

**本协议在任何模型对 G3 测试图片进行计算之前提交。** 提交后，不依据任何 G3 结果修改知识库、方法、参数或评价规则；如必须修改，只能以带日期的修订记录追加，并在报告中说明。

## 0. 状态与盲态

- G3 从未用于方法开发或参数选择。
- 在此之前对 G3 图片的接触只有两次，都不涉及模型：
  - 建 taxonomy 时，每个文件夹看过 4 帧；
  - 单器械筛选：助手（Claude）在随机顺序、隐藏标签的拼版上逐帧目视检查（`configs/hospi_external/amendment_g3_single_instrument.json`），不是专家标注。
- 知识库：负责人决定以 AI 辅助初审加自动化质控作为本轮实验的知识质量依据，标记为 `auto_quality_controlled_ai_assisted_review`。human_verified 和 expert_verified 均为 false，owner_authorized_for_experimental_use 为 true。
- G1 与 test_v2 的结果只作为回顾性参照，本轮不运行它们。

## 1. 研究问题

| RQ | 问题 | 主要比较 |
|---|---|---|
| RQ1 | 不重新训练、只扩展外部知识，能否识别新增器械类型？ | B15、B14、B13 在 G3-Covered 上的 L2，对照 B01–B04 的结构性 0 |
| RQ2 | 外部知识是否优于只增加类别名称的零样本？ | B15、B18、B20 对 B06 |
| RQ3 | 图像知识与文本知识是否互补？ | B15 对 B13、B14；oracle |
| RQ4 | LLM 抽取知识是否优于清理后的规则知识？ | B15 对 B21，B14 对 B22 |
| RQ5 | Phase 8 的选择性聚合能否迁移到 G3？ | B19 对 B14，B20 对 B15 |
| RQ6 | Name + Alias RRF 是否仍是有竞争力的简单基线？ | B18 对 B15 |
| RQ7 | VLM refinement 在新类别上是否有正向作用？ | B11 对 B15（纠正、改错、净增益） |
| RQ8 | 知识覆盖不足对完整系统的影响有多大？ | G3-All 对 G3-Covered；未覆盖类别的错误率 |
| RQ9 | 骨科与普外器械的差异 | 按专科分组的结果与知识覆盖率 |

## 2. 冻结输入

| 输入 | 标识 |
|---|---|
| KB v1 | sha256 `7ffc2306…`（133 个文件），只读 |
| FineG KB v1 | content hash `51316b15…`，373 张参考图，只读 |
| G3 原始规则版 `knowledge/kb_v1_extended_g3` | content hash `29bc3a32…`，只读 |
| `knowledge/g3_rules_clean_v1` | content hash `4ef103e2…`（构建器 `src/surgir_kb/kb_extension_g3/clean.py`，配置 `configs/kb_extension_g3/g3_clean_v1.yaml`，提交 c774a73） |
| `knowledge/g3_llm_clean_v1` | content hash `e0fb066e…` |
| G3 图片池 `data/manifests/hospi_g3_pool.jsonl` | 6,815 张，31 个 L2 类型 |
| 单器械修订 `configs/hospi_external/amendment_g3_single_instrument.json` | 排除 1,284 张，保留 5,531 张；拼版顺序 sha `7afedd28…`（提交 8a35c3e） |
| 冻结检索规则 | R2、R12b（参考图 0/90/180/270 旋转，HOSPI 单视角协议）、R13（type_text_v1）、R14（RRF k=60） |
| Phase 3 方法实现 | `scripts/run_hospi_g1_benchmark.py`、`hospi_phase3_prepare.py`、`configs/hospi_external/benchmark_phase3/*`（提交 66c61d3），同一 checkpoint、预处理、prompt 和推理参数 |
| Phase 8 方法 | `src/surgir_bench/knowledge_utilization/*`（提交 744a612） |

## 3. 样本集

| 集合 | 图片 | 类型 | 采集文件夹 | 专科 |
|---|---:|---:|---:|---|
| 原始 G3 池 | 6,815 | 31 | 118 | 骨科 5,848，普外 967 |
| 最终测试集 = **G3-All** | 5,531 | 31 | 118 | 骨科 4,999，普外 532 |
| **G3-Covered**（有正式图文索引的 18 个类型） | 4,570 | 18 | 96 | 骨科 4,117，普外 453 |
| 未覆盖类别 | 961 | 13 | — | — |

- 5,531 张图片的 sha256 各不相同；共 213 个近重复组。
- 单器械筛选在任何识别计算之前完成，与模型预测和识别正确性无关；之后不再排除任何图片。
- G3-All 始终保留未覆盖类别。方法无法预测的类别仍在分母中，计为错误。

## 4. 知识版本

两个清理版共用来源范围、类型映射、57 张参考图（身份和许可均已核验）、名称（标准名 + 已核验别名）、family 文本、type_text_v1 模板和质控标准，只在 R13 属性文本上不同：

| 版本 | R13 属性文本 | 有属性文本的类型 |
|---|---:|---:|
| 原始规则版 | 20 | 10 |
| Rules Clean | 10 | 5 |
| LLM Clean | 13 | 6 |

正式索引 18 个类型（FULL 16 个，IMAGE_ONLY 2 个）。按负责人决定：
- Ollier 和 St Mark's 保留在 G3，标为 completion_of_partial_knowledge；
- Electrosurgical Pencil 保留；
- Plate_Holding_Forceps_with_Swivel_Foot 留在 G4；
- Pick 和 Spreader Forceps 不进入正式索引。

## 5. 方法矩阵

| ID | 方法 | G3 配置 | 运行位置 |
|---|---|---|---|
| B01–B04 | EfficientNet-B7 / ViT-B/16，LP / FT | Phase 3 的 UFG TopCam 冻结模型，3 个种子；输出空间仍是 24 个 dev 已见类型，与 G3 无重叠，L2 结构性为 0，只评价 L1 | A100 |
| B05 | CLIP 零样本 | 125 个名称（94 个基础 + 31 个 G3），模板与 G1 相同 | A100 |
| B06 | SigLIP2 零样本 | 同上 | A100 |
| B07 | Qwen3.5-9B 零样本 | 与 G1 相同的 prompt 和设置；答案用扩展别名表映射（第 7 节） | A100 |
| B08 | qwen4-max 零样本（API） | 与 G1 相同；先估算成本，由负责人执行（第 10 节） | API |
| B09 | Text RAG | Text KB 1.0 加 G3 文档（第 6 节），BM25 top-5，同一 prompt | A100 |
| B10 | FineG-RAG（Adapted） | FineG KB v1 加 G3 参考图及描述（第 6 节） | A100 |
| B11 | SurgIR-V | 扩展 R14（LLM Clean）的 top-5 候选，同一 VLM prompt | A100（候选在 Mac 上生成） |
| B12 | DINOv2 检索 | R2，373 + 57 张参考图，112 类 | Mac |
| B13 | SigLIP2 I2I | R12b，扩展参考图，112 类 | Mac |
| B14 | SigLIP2 I2T | R13，基础类型用冻结文本，G3 类型用 LLM Clean 文本 | Mac |
| B15 | SurgIR-R | R14 = RRF(B13, B14) | Mac |
| B16 | RAR（Adapted） | 记忆库加入 57 张 G3 参考图的 CLIP 特征；编码器和验证机制不变 | A100 |
| B17 | G2D（Adapted） | 类名扩展到 125 个；CLIP 检索和验证不变 | A100 |
| B18 | Name + Alias RRF | Phase 8 F-T02：RRF(B13, 标准名 + 已核验别名的名称文本，R13 均值规则) | Mac |
| B19 | 判别属性 + Top-3 I2T | Phase 8 A07：名称文本 + 判别属性文本，取相似度 top-3 均值 | Mac |
| B20 | 判别属性 + Top-3 RRF | Phase 8 F-A07：RRF(B13, B19) | Mac |
| B21 | SurgIR-R + Rules Clean | R14，G3 类型用 Rules Clean 文本 | Mac |
| B22 | SigLIP2 I2T + Rules Clean | R13，G3 类型用 Rules Clean 文本 | Mac |

所有方法沿用 G1 的 checkpoint、预处理、单视角输入、prompt 和推理设置，不针对 G3 调参，也不重新训练任何模型。

## 6. 各方法的 G3 知识索引

所有知识增强方法都以同一个冻结的 G3 资产（LLM Clean；B21 和 B22 用 Rules Clean）为扩展来源，但保留原算法的知识表示和检索机制。所有扩展都写入新的版本目录，原 KB 不覆盖。

- **B12–B15、B21、B22**：通过 `surgir_bench.retrieval.kb_extension` 加载，基础部分一字不改。查询特征用冻结编码器在 Mac 上计算并缓存。
- **B18**：基础类型的名称文本与 Phase 8 完全相同；G3 类型用标准名和已核验别名，同一模板。
- **B19、B20**：
  - 基础类型的文本与 Phase 8 冻结的 A07 完全相同。
  - G3 类型的判别属性用 Phase 8 的同一规则（`knowledge.discriminative`，即 `kb_v2.build.differ`）计算，但只在同一 KB 家族的 G3 类型之间比较；知识来自 LLM Clean 卡片的 R13 属性。基础类型的文本不因 G3 而改变。
  - 缺失处理沿用 Phase 8：没有判别属性的类型只保留名称文本，top-3 聚合时少于 3 条就取全部。报告回退比例。
- **B11**：候选 = 扩展 R14（B15）排名的前 5 个类型；候选文件不含 GT。
- **B10**：
  - 参考图 = FineG KB v1 的 373 张加 57 张 G3 代表图。
  - G3 描述按 FineG 原描述模板，由 LLM Clean 卡片生成。
  - 检索仍是 DINOv2 图到图、单视角 top_only 融合。
- **B09**：Text KB 1.0 的语料与 BM25 机制不变。G3 文档由同一 text_kb 发布流程，从 G3 text-KB 暂存区生成，只保留质控后的知识：
  - 去掉类型待确认产品的事实，以及被排除、暂缓或核验失败的事实；
  - 文档结构与 Text KB 1.0 相同；
  - 生成新版本 `text_kb-1.0+g3_llm_clean_v1`，并重建 BM25 索引。
- **B16**：记忆库 = 原有参考图特征加 57 张 G3 参考图，用同一 CLIP 编码器。
- **B17**：只扩展类别名称。

每个方法的知识库、索引、词表和配置指纹都记入运行 manifest。

## 7. 词表协议

**协议 A（原生词表，主要协议）**

| 方法 | 输出空间 |
|---|---|
| B05、B06、B17 | 125 个名称 |
| 检索类（B12–B16、B18–B22，B11 的候选） | 112 个有效索引类型（94 + 18） |
| 生成类（B07–B11） | 开放回答，用 G1 冻结别名表映射；表中只新增 31 个 G3 类型的标准名和已核验别名。家族级答案计为错误，不新增其他别名 |
| B01–B04 | 24 个已见类型 |

**协议 B（共同词表）**
- 方法：B05、B06、B12、B13、B14、B15。
- 统一限制在 112 类（包含全部原有类别），再按冻结规则重新排名。
- 零样本因此从 125 类变为 112 类；检索类本来就是 112 类，与协议 A 相同。
- 生成式方法不在此协议重跑，标为 `-`；B01–B04 标为 N/A。

## 8. GT 隔离

- 推理只读取无标签的问题集：样本 ID 加 `<sample_id>.jpg` 别名链接，路径中不含类名。
- 图片打开前逐张核对 sha256。
- 只有独立的评价脚本读取 G3 池清单中的 GT（HOSPI canonical type → G3 type，经 `g3_target_types.jsonl` 映射）。
- L1 映射：G3 类型用 benchmark_l1；基础类型用 bp1 冻结的 type_to_L1。

## 9. 评价指标

**所有方法**
- L1 / L2 准确率、L1 / L2 Macro-F1、Macro Recall；
- 采集文件夹宏平均准确率；
- 每个类型的 Precision / Recall / F1；
- 每张图的延迟、可训练参数量、API 调用次数和费用。

**检索方法另报**
- Recall@1/3/5/10/20、MRR；
- 候选覆盖：GT 类型是否在方法的输出空间中；
- 知识覆盖：GT 类型是否有正式索引；
- 未覆盖类别的错误率。

**VLM refinement 方法另报**
- 直接准确率、候选召回、候选内准确率、候选外准确率；
- 纠正数、改错数、净纠正。

**报告的总体**
- G3-All、G3-Covered、未覆盖类别；
- 普外与骨科分组。
- 未运行的结果标 `-`，结构性不适用标 N/A，两者不混用。

## 10. B08（API）

- 调用前估算：唯一查询图片数为 5,531 张，按 G1 的实际 token 计算费用。
- 复用历史 API client，启用断点续跑和请求缓存，记录实际返回的模型版本。
- 当前没有可确认的预算和凭证，因此只生成请求计划和可执行命令，由负责人执行；其他方法不因 B08 阻塞。

## 11. 统计（在看到任何 G3 结果之前固定）

**基本设定**
- 主要置信区间：采集文件夹聚类 bootstrap，10,000 次，种子 0。
- 敏感性分析：近重复组聚类，以及类别聚类。
- 差值 = 逐图 L2 正确性之差（监督方法先在 3 个种子上取平均）。
- p 值：文件夹层面的双侧符号翻转检验；Holm 校正在每个比较族内进行。

**比较族（主要总体为 G3-All 加协议 A；G3-Covered 作为次要分析）**

| 族 | 比较 |
|---|---|
| 知识 vs 只加名称 | B15−B06，B18−B06，B20−B06 |
| LLM vs 规则 | B15−B21，B14−B22 |
| Phase 8 迁移 | B19−B14，B20−B15，B18−B15 |
| 互补性 | B15−B13，B15−B14 |
| VLM | B11−B15 |
| 对基线 | B15−B12，B15−B05，B11−B07，B11−B09，B11−B10，B11−B16，B11−B17 |

文件夹数为 118（G3-Covered 为 96），但类型与文件夹高度重合，因此统计功效仍然有限；不显著不等于等价。

## 12. 执行顺序与停止条件

1. 提交本协议。
2. 运行 preflight 审计：
   - 各冻结哈希核验；
   - Rules Clean / LLM Clean manifest；
   - 参考图身份与许可审计；
   - 参考图对 5,531 张测试图片的精确和近重复泄漏审计（sha256 精确匹配，pHash Hamming ≤ 4）；
   - R13 文本 manifest 和候选词表 manifest；
   - 加载器兼容测试。
3. 生成无标签问题集、各方法的索引和候选，以及服务器运行包。
4. Smoke 测试：只用非测试数据（如 FineG 参考图），不看 G3 预测。
5. 运行方法：Mac 上 B12–B15、B18–B22；A100 上 B01–B07、B09–B11、B16、B17；B08 按第 10 节处理。
6. 统一评分、统计和案例分析，输出报告。

**停止条件**：出现以下任一情况，停止受影响的实验并报告：
- 冻结哈希不一致；
- 系统性权限问题；
- 参考图与测试图片的确认泄漏（无法逐条排除）；
- 评价映射错误。

正式运行后，不再依据结果调整任何东西。

## 13. 输出

**提交到 Git 的报告**：`reports/` 下的
- g3_final_kb_manifest.json、g3_final_kb_quality_audit.md
- hospi_g3_preflight_audit.md、hospi_g3_benchmark_results.md
- hospi_g3_knowledge_ablation.md、hospi_g3_retrieval_recognition_analysis.md

**只在本地**：逐样本预测、CSV / JSON、运行 manifest，以及 `reports/hospi_g3_cases.html`（嵌入 HOSPI 图片）。

厂商原文、受限图片和本地审核材料不提交。

## 14. 修订记录

**修订 1（2026-12-10）：批准状态。** 状态：**已批准**（2026-12-10，项目负责人在对话中批准："Approve, add marker"；依据其下达的 Phase 9B 任务说明"HOSPI G3 Full Benchmark Execution"）。

- 原因：服务器端的 B11 读取测试集候选时，`runner.py` 要求候选 manifest 记录的协议带有批准标记。原版本（提交 fefd3d5，SHA-256 `0ddbb416…`）没有这一行。
- 本修订只追加本节，第 0–13 节的规则一字未改。
- Mac 上已完成的 B12–B15、B18–B22 是在原版本下运行的，manifest 记录的是原版本的哈希。规则相同，不重跑。
- 服务器运行包（`data/hospi/g3`）在本修订提交后重新生成，记录修订后的哈希。
