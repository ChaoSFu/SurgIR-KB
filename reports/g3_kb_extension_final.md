# G3 知识库扩展：最终报告

扩展版本为 `kb_v1_extended_g3_v1`，内容哈希 `29bc3a32…`，状态为 **built_pending_owner_review**：已经构建并通过兼容性测试，但正式冻结要等项目负责人完成第 16 节的审核项。本阶段没有运行 HOSPI G3 识别实验，没有比较新旧类别的准确率，也没有修改检索器或 VLM。

相关文档：
- 协议：`docs/g3_kb_extension_protocol.md`
- 分类：`docs/g3_taxonomy_extension.md`
- 机器可读的汇总：`reports/g3_kb_extension_summary.json`

## 结论

- **目标与覆盖：** 冻结后的 G3 目标共 31 个 L2 类型。其中 18 个进入正式扩展索引（16 个 FULL，2 个 IMAGE_ONLY）。按 HOSPI 图片数加权，这 18 个类型覆盖 G3 池 80.8% 的图片。
- **未进入索引的 13 个类型：**
  - 9 个受权限限制：知识只在 DePuy Synthes、TriMed、Medtronic 和 Stryker 的资料中。
  - 2 个身份未确认。
  - 1 个只有文本。
  - 1 个没有找到任何来源。
- **知识来源：** 全部来自 KB v1 原有的三家制造商：Aesculap、KLS Martin 和 Sklar。包括 119 个产品、1,072 条有原文证据的事实，以及 57 张代表图。
- **基础 KB 不变：**
  - KB v1 哈希仍是 `7ffc2306…`（133 个文件），FineG KB v1 仍是 `51316b15…`。
  - 扩展后，94 个旧类型的 R12b 和 R13 得分与扩展前完全相同。
- **兼容性：** R14 可以通过叠加加载器直接使用扩展后的 112 类空间，RRF k = 60 不变。
- **泄漏：** 没有确认的数据泄漏。G3 池没有历史暴露记录。

## 1. HOSPI G3 实际有多少新增 L2 类型？

**31 个。** 这与已批准的 HOSPI 映射中 G3 池的 L2 数完全一致：120 个文件夹，6,815 张图片。

用冻结的 L2 规范化器、bp1 名称索引、UFG L2 词表和 KB v1 分类规则逐个核查了所有名称形式，没有一个类型与 UFG-SIC 的 L2 或 KB v1 的 94 个检索类型相同。

审计中发现、但没有自行修改的差异见第 16 节，例如 D1：Ollier 和 St Mark's 在 KB v1 中有类型卡，却没有参考图。

## 2. 这些类型属于哪些 L1？

共用到 15 个 L1，本阶段没有新建 L1：
- 3 个是 benchmark L1：
  - Clamps 4 个；
  - Retractors 4 个；
  - Depressors 1 个。
- 12 个是 HOSPI 阶段 0 已预先声明的扩展 L1：
  - Drilling & Tapping 3 个；
  - Awls, Probes & Trocars 4 个；
  - Drill Guides & Sleeves 2 个；
  - Screwdrivers & Drivers 2 个；
  - Spreading & Tensioning 2 个；
  - Holding & Reduction Forceps 2 个；
  - Other Orthopaedic 2 个；
  - Depth Gauges、Wrenches & Keys、Impactors & Mallets、Pliers & Benders、Electrosurgical 各 1 个。

每个类型的归属见 `docs/g3_taxonomy_extension.md`。

## 3. 哪些类别确认属于 G2 而非 G3？

这 13 个 L2 类型已被 KB v1 覆盖、但不在 UFG-SIC 中，属于 G2：

| L2 | HOSPI 图片数 |
|---|---|
| Balfour Abdominal Retractor | 43 |
| Bone Holding / Reduction Forceps | 116 |
| Bonney Tissue Forceps | 189 |
| DeBakey Needle Holder | 131 |
| Deaver Retractor | 151 |
| Gillies Tissue Forceps | 146 |
| Hohmann Retractor | 155 |
| Lahey Forceps | 130 |
| Langenbeck Retractor | 42 |
| Micro / Microvascular Needle Holder | 283 |
| Periosteal Elevator / Raspatory | 138 |
| Skin / Sharp Hook | 113 |
| Wire Cutter / Pliers | 54 |

本阶段没有为它们增加参考图或知识。

另外有 9 个只确定到家族的文件夹（G4）和 2 个无法判定的文件夹，按已批准的映射保持原状。它们是否其实属于 G3，列在审计报告第 4 节，未作改动。

## 4. 新增类型中多少具有完整图文知识？

**16 个 FULL。** 同时具备合格的完整器械参考图、有来源支持的类型卡和属性知识，映射和权限也都允许：
- **通用外科：** Awl、Ball-and-Socket Towel Clamp、Littlewood Tissue Forceps、Roberts Artery Forceps、Watson-Cheyne Probe / Dissector、Morris、Ollier、St Mark's、Cobra Retractor。
- **骨科工具：** Depth Gauge、Bone Tap、Drill Bit、Plate Holding Forceps、Impactor、Screwdriver、Wrench / Spanner。

进入 R14 时，这 16 个类型中有 10 个带有形态属性文本，其余 8 个的 R13 文本只有名称、已核验别名和家族。KB v1 中也有这样只有名称和家族文本的类型。

## 5. 多少类型只能获得文本或视觉知识？

| 状态 | 数量 | 类型 | 原因 |
|---|---|---|---|
| IMAGE_ONLY | 2 | Drill Guide / Drill Sleeve、Electrosurgical Pencil | 有合格参考图，没有属性知识。进入了索引，文本为名称、别名和家族 |
| TEXT_ONLY | 1 | Plate Bending Iron | 3 个 Sklar 产品页都没有图片 |
| AMBIGUOUS | 2 | Pick (bent-tip probe)、Spreader Forceps | 找到的只有软骨 pick 和颅面骨撑开钳，是否就是 HOSPI 中的类型无法确认 |
| PERMISSION_BLOCKED | 9 | Pedicle / Feeler Probe、Trocar、Pin Guide Block、Countersink、Rod Holder、Bone Graft Funnel、Laminoplasty Trial、Screw Extraction Bolt、Articulated Tension Device | 知识只在待许可或不允许使用的制造商资料中 |
| MISSING | 1 | Mayo Artery Forceps | 三家原有制造商的目录中都没有这个名称 |

## 6. 哪些来源提供了最多有效知识？

| 来源 | 产品 | 事实 | 合格图片 | 代表图 |
|---|---|---|---|---|
| G3-S03 Sklar | 73 | 646 | 52 | 36 |
| G3-S01 Aesculap | 23 | 302 | 21 | 13 |
| G3-S02 KLS Martin | 23 | 127 | 11 | 8 |
| 其他所有来源 | 0 | 0 | 0 | 0 |

KLS Martin 的骨科分类列表页共列出 1,025 个产品，命中 G3 规则的主要是 twist drill、tamper、Obwegeser awl 和颅面骨撑开钳。本地 PDF（KB v3 的 T01、T02、T04、T06）中只找到对 Morris、St Mark's、awl 等器械的顺带提及，没有作为知识抽取。

## 7. 原有制造商和新增骨科制造商分别贡献了多少知识？

**原有三家：** 贡献了全部知识，即 119 个产品、1,075 条事实、84 张合格图片和 57 张代表图。

**新增骨科制造商：** 没有贡献任何知识。
- **DePuy Synthes / J&J MedTech（G3-S04、S05）：** 法律声明明确禁止使用机器人或自动方式抓取、数据挖掘和复制，并限于个人、非商业用途。因此“自动抽取”标为 not_allowed，其余用途为 pending_permission。
- **TriMed（G3-S06）：** 只有销售条款，网站版权保留所有权利。
- **Medtronic（G3-S07）和 Stryker（G3-S08）：** 在落地页中没有找到使用条款。
- **教材：** 两本 Springer 的 AO 手册需付费，本地没有副本；AO Surgery Reference 的使用条款未找到；两本 Elsevier 教材本地没有副本。
- **核查方式：** 对这些来源只检查了 robots.txt 和落地页，PDF 只发了 HEAD 请求，没有下载或抽取任何内容。

HOSPI 中的 G3 器械大多来自这四家制造商的系统。所以扩展库是用其他制造商的产品来描述这些类型的：如果拿它做识别，测的是跨制造商迁移；扩展库中也没有与测试器械相同的产品型号。

## 8. 每类最终有多少完整参考图？

格式为“合格的完整器械图片 → 代表图（照片 / 线图）”：

| 类型 | 合格图 → 代表图（照片/线图） | 来源情况 |
|---|---|---|
| Awl | 11 → 5（1/4） | |
| Impactor | 9 → 5（3/2） | |
| Roberts | 6 → 5（2/3） | |
| Watson-Cheyne | 5 → 5（1/4） | |
| St Mark's | 13 → 5（1/4） | |
| Screwdriver | 7 → 5（2/3） | |
| Morris | 6 → 4（2/2） | |
| Ollier | 4 → 4（1/3） | |
| Drill Bit | 4 → 4（0/4） | |
| Drill Guide / Sleeve | 4 → 4（0/4） | |
| Depth Gauge | 3 → 3（0/3） | |
| Plate Holding Forceps | 2 → 2（0/2） | |
| Cobra | 3 → 1 | 3 个 SKU 的线图互为近重复 |
| Bone Tap | 2 → 1 | 近重复 |
| Electrosurgical Pencil | 2 → 1 | 近重复 |
| Ball-and-Socket | 1 → 1 | 只有 1 个产品，来源单一 |
| Littlewood | 1 → 1 | 只有 1 个产品，来源单一 |
| Wrench | 1 → 1 | 只有 1 个产品，来源单一 |

- **选图规则：** 沿用 KB v1 的 FineG 规则，每类最多 5 张代表图，近重复只保留一张。
- **单一来源：** 共有 8 个进入索引的类型只有 Sklar 一家来源：Ball-and-Socket、Littlewood、Depth Gauge、Drill Guide / Sleeve、Bone Tap、Electrosurgical Pencil、Plate Holding Forceps 和 Cobra（见 `reports/g3_kb_coverage.csv`）。参考图偏少作为覆盖局限记录，没有因此删除任何测试样本。

## 9. 实拍图和线图的比例

- **代表图：** 照片 14 张，线图 43 张，约 25% 对 75%。
- **合格图库：** 照片 21 张，线图 63 张。
- **KB v1 对比：** KB v1 的 373 张代表图中，照片 127 张、线图 246 张，比例约 34% 对 66%。G3 扩展的线图比例更高，主要因为 Sklar 的产品图都是线图。

## 10. 有多少形态属性具有可靠来源证据？

- **事实总数：** 1,072 条事实带有原文证据，类型为 explicitly_stated，来源是官方规格文本，每条都记录了来源 ID、定位和原文。另有 3 条是同一产品内部互相冲突的事实，标为 unsupported，不用于类型文本。
- **范围：** 1,071 条是产品级事实，4 条是厂商对类型的陈述。
- **进入索引的 18 张类型卡：**
  - 18 个“类型上观察到一致”的属性：至少 2 个产品取值相同，不当作普遍规律；
  - 23 个变体级属性；
  - 其中 20 条是 R13 可以使用的视觉属性文本，分布在 10 个类型中。
- **补充属性：** 17 条，包括尖端、驱动接口、T 柄和刻度，只取官方文本中的明确用词，单独保存，不进入 R13。
- **审核状态：** 所有事实都是 `auto_extracted_unreviewed`，没有模型推断的事实。

## 11. 是否存在类别重复、图文错配或知识冲突？

存在，全部列在 `reports/g3_kb_conflicts.csv`，共 58 行：

| 类别 | 行数 | 说明 |
|---|---|---|
| 粒度问题 | 19 | 冻结映射合并了某些类型，例如 Drill Guide 与 Sleeve、Screwdriver 与 Driver Shaft、Socket Wrench 与 USS Key、几种 Impactor、Bending Iron 与 Plate Bender、Pedicle 与 Feeler Probe |
| 与 KB v1 或 UFG 的语义关系 | 20 | 其中 5 个可能是下位关系，需要审核 |
| 名称命中 KB v1 检索类型的分类规则 | 3 | 未核验的别名 Cobra Hohmann、Pick 中的 “probe”、Ollier Rake 中的 “rake” |
| 图文不符或无法确定 | 9 | 例如 CCR/CLR 测深尺其实是普通刻度杆；髓内钉 tap；Lane 钢板扳手更像折弯工具；两种颅面撑开钳；“已停产”占位图。这些图片都已排除在主图库之外 |
| 同一产品内的事实冲突 | 3 | |
| 决定项 | 4 | 见第 16 节 |

**类别重复：** 没有发现与 KB v1 检索类型重复的 G3 类型。按 KB v1 分类，Ball-and-Socket 与通用 Towel Clamp、Pedicle / Feeler 与 Surgical Probe、Watson-Cheyne 与 Surgical Probe 都是明确并列的类型，不是同义。

## 12. 是否存在数据泄漏或历史开发暴露？

**没有确认的泄漏。** 125 张 G3 图片都和以下集合的冻结哈希记录做了比对，没有打开 HOSPI 或 UFG 的图片：

| 比对集合 | 规模 | SHA-256 完全相同 | pHash 近重复候选 |
|---|---|---|---|
| HOSPI | 24,924 张 | 0 | 2 |
| UFG-SIC | 2,683 张 | 0 | 0 |
| FineG 参考图 | 373 张 | 0 | 0 |
| KB v1 图片库 | | | 有 |
| KB v2/v3 派生图片 | | | 有 |

**HOSPI 的 2 个候选：** 一张 Sklar 的 impactor-extractor 线图与一张钢板照片 pHash 相同，另一张螺丝刀线图与一张测深尺照片 pHash 距离为 4。
- 两对的 dHash 距离分别为 24/64 和 30/64；
- 图片尺寸分别是 900×900 的线图和 600×400 的照片；
- 都是细长物体放在白底上造成的 pHash 碰撞，不是同一张图、同一型号或同一件器械。

**KB 图片库中的命中：** 都是 KB 自己的图片（不属于测试集），而且命中的图片本来就已排除在主图库之外。

**历史暴露：** G3 池中所有图片的 previously_exposed、方法开发使用、pilot 和 dev 标记都是 false。唯一接触过的是阶段 0 做映射时，每个文件夹目检过 4 张样例，没有使用模型。

## 13. 扩展后的知识库包含多少类型及参考图？

- **类型：** 112 个检索类型，即 KB v1 的 94 个加 G3 的 18 个。
- **参考图：** 430 张代表图，即 373 张加 57 张。经 R12b 旋转后，参考特征为 1,492 + 228 行。
- **R13 文本：** 扩展部分有 71 条，没有文本因超出长度被截断。
- **G3 目标总数：** 31 个类型全部保留在注册表 `modules/g3_type_registry.jsonl` 中，并标明覆盖状态。

## 14. 原 KB 是否保持完全不变？

**是。**
- KB v1 哈希 `7ffc2306…`（133 个文件）在每一步前后都核对过。
- FineG KB v1 的文件与它的清单一致，内容哈希 `51316b15…`。
- 冻结的 SigLIP2 参考图缓存和文本缓存只读，没有重算。
- 冒烟测试确认：94 个旧类型的 R12b 和 R13 得分，在加入扩展前后完全相同。
- 所有抓取和中间产物都写在 `data/kb_extension_g3/`，扩展本身在 `SurgIR_Bench/knowledge/kb_v1_extended_g3/`。
- KB v1 的分类、类型卡和别名都没有改动。

## 15. R14 能否直接使用扩展 KB？

**能。** `surgir_bench.retrieval.kb_extension.load_assets_extended`：
- 先调用未改动的 `frozen_r14.load_assets`，再追加扩展部分；
- 在以下情况会拒绝加载：基础 KB 不一致、ID 冲突、文件被改动、参考图旋转角度不同；
- 打分仍用冻结的 `views.r12b_scores`、`r13_scores` 和 `r14_rows`（RRF k = 60）。

**冒烟测试：** 只用 2 张扩展代表图和 2 张 FineG 代表图作为查询，不涉及任何测试图像。结果：
- 三种排名都覆盖全部 112 类；
- 类型 ID 与注册表一致；
- Top-5 候选能带名称正常渲染，所以 SurgIR-V 使用的 candidate_kb 也能工作。

**索引范围：** 只放入两个通道都有数据的类型。冻结的 R14 没有为缺失某一模态设计行为，因此其余 13 个类型没有进入融合空间，也没有为它们设置任何人为的分数。

**测试：**
- `tests/test_kb_extension_g3.py`：26 项全部通过；
- 根目录测试：116 项通过（不含 network）；
- SurgIR_Bench 测试：366 项全部通过。

## 16. 哪些问题仍需人工确认？

**决定项：**
- **D1：** Ollier 和 St Mark's 按冻结的 HOSPI 协议属于 G3，但 KB v1 有它们的类型卡（没有参考图），按新协议的字面理解可能算 G2。扩展暂按 G3 处理。
- **D2：** G4 文件夹 `Plate_Holding_Forceps_with_Swivel_Foot` 是否应归入 G3 的 Plate Holding Forceps。
- **D3：** Electrosurgical Pencil 是带电缆的电动设备，是否属于研究范围。

**粒度和身份：**
- 9 个合并类型的粒度问题（第 11 节）。
- Pick 和 Spreader Forceps 找到的产品身份是否对应。
- 5 张类型匹配不确定的图片。

**审核层面：**
- 125 张图片的目检结论，由 assistant 完成，不是专家审核，需要项目负责人复核。
- 1,075 条事实的抽样复核。

**权限：** 如果要补齐 9 个受权限限制的类型，需要向 J&J、TriMed、Medtronic 和 Stryker 取得书面许可，或由你自己合法获取 AO 手册。

本地审核页面为 `reports/g3_kb_review.html`（只在本地，不提交）。

## 17. 是否满足启动 G3 正式识别实验的条件？

**工程上已经满足：**
- 扩展可以加载，排名覆盖完整的类型空间；
- 基础 KB 不变；
- 四个模块（Names、Visual、Semantic、Multimodal）来自同一份类型注册表；
- 冒烟测试全部通过。

**协议上尚不满足，正式冻结被阻止：**
- **未关闭的审核项：** 第 16 节的决定项、粒度和身份问题，以及图片审核还未由人工确认。
- **覆盖局限：** 31 个目标类型中只有 18 个能被检索，按 HOSPI 图片计为 80.8%。另外 13 个类型（1,306 张 HOSPI 图片）不在检索空间里，必然识别错误，但它们必须留在 G3 的分母中报告。
- **结论的适用范围：** 知识来自其他制造商的目录，因此结果只能用来评估跨制造商迁移，不能声称验证了同一型号的识别能力。

**建议顺序：** 先处理 D1 到 D3，复核图片和身份问题，把状态改为 frozen；然后再按独立的 G3 识别协议运行实验，同时报告全部 31 类和进入索引的 18 类。

## 复现

```bash
python scripts/audit_g3_knowledge_gap.py
python scripts/collect_g3_sources.py check && python scripts/collect_g3_sources.py discover && python scripts/collect_g3_sources.py acquire
python scripts/extract_g3_semantic_knowledge.py && python scripts/extract_g3_visual_knowledge.py
python scripts/record_g3_image_review.py data/kb_extension_g3/review/decisions_assistant.yaml
python scripts/build_g3_extension.py leakage && python scripts/build_g3_extension.py build && python scripts/build_g3_extension.py smoke
python scripts/audit_g3_kb.py
pytest -q tests/test_kb_extension_g3.py
```

编码在 Mac（MPS）上完成，模型只从本地文件加载，所以不需要 A100。
