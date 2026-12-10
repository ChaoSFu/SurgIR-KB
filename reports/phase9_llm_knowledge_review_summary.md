# Phase 9A：G3 LLM 形态知识审核汇总（AI 辅助初审之后，等待负责人最终批准）

**状态**
- 本轮的审核记录是 **AI 辅助初审（ai_assisted_pre_review）**，由 ChatGPT 依据文本完成。它不是人工审核，也不是专家审核，更不是负责人批准。
- 所有结果都是候选知识，没有进入 `kb_v1_extended_g3`、KB v1 或任何检索索引。

**本轮没做的事**
- 没有调用任何 LLM API，也没有运行识别实验；
- 没有读取 test_v2 或 HOSPI；
- 没有修改冻结的 KB v1（哈希 `7ffc2306…`）和 G3 规则版本。

**怎么复现**

```
python scripts/prepare_g3_llm_extraction.py review-import --decisions <AI 初审 JSON> --review-type ai_assisted_pre_review
python scripts/prepare_g3_llm_extraction.py consolidate --review-type ai_assisted_pre_review
```

- 整理规则写在 `configs/kb_extension_g3/llm_review_consolidation_v1.yaml`（随本次提交）。
- 结果只在本地：`data/kb_extension_g3_llm_v1/review/consolidated_ai_assisted_pre_review/`。

## 1. 审核文件验证

| 检查项 | 结果 |
|---|---|
| 页面 ID / build | `g3_llm_review_v1` / `5da53cf2ac7f`，与审核页面一致 |
| item_id | 91 / 91，没有缺失或未知的条目 |
| content_sha | 91 / 91 与审核条目一致，没有证据已变的条目 |
| 决定 | 变体级 29、产品级 19、类型典型 16、拒绝 14、不确定 9、修改 4 |
| 修改项 | 4 项都填了更正取值；没有 “未选修改却填了取值” 的情况 |
| R13 映射 | 初审没有填写（0 / 91），本轮的映射建议由第 8 节依据 R13 schema 生成 |
| 备注中引用的条目编号（如 “第 24 条”） | 29 个条目引用了其他条目，全部能对应到同一类型的条目（编号即页面顺序） |
| 备注中提到的 SKU | 全部出现在该条目的证据中；关于 40-1792、40-8410 身份待定的说法与图片审核记录一致 |
| 备注中的事实性说法 | Cobra 三个型号为 Aufranc 系列：已在产品名称中核实。有 2 处引用了知识库来源以外的证据（St Mark's 无唇型号的“第三方登记”、Littlewood 的“外部同名型号”），不能作为证据，已列入负责人决定队列 |
| 审核类型 | 导入时记为 `ai_assisted_pre_review`，`human_verified` 和 `expert_verified` 均为 false，`owner_approved` 为 false |

**导入防护**
- 审核人名称中含有 AI 系统名称时，脚本拒绝把它作为人工或专家审核导入，已实际验证。
- 不同类型的审核分别保存为不同文件，不会相互覆盖。

**另一项核查：取值中出现原文没有的词**
- 共 9 条事实：已接受 2 条，作为重复溯源 3 条，暂缓 3 条，已排除 1 条。
- 真正属于原文没有的内容有两处：
  - Screwdriver 的整体描述里有 “stainless steel / plastic”，该条已被拒绝；
  - Watson-Cheyne 的整体描述把器械称为 “elevator”，该条只作产品级知识，规范化取值中已去掉这个词。

## 2. 条目处理结果

| 状态 | 条目数 | 说明 |
|---|---|---|
| 接受（主条目） | 61 | 计入有效知识 |
| 重复（只作溯源） | 14 | 包括 7 个被拒绝的重复条目，以及 7 个初审接受或修改、但备注要求合并的条目；事实保留并挂到对应知识单元下，但不重复计数，也不重复生成文本 |
| 排除 | 7 | 整体标题拼接 2、规格编号 3（Figure 编号、Mini / Small、适配钢板尺寸）、类型名称写错字段 1、标题含原文没有的内容 1 |
| 暂缓 | 9 | 初审 “不确定”，全部进入复核队列，不计入有效知识 |

被排除或拒绝的原始事实都没有删除，仍保留在抽取记录中，整理结果里也记录了排除原因。

## 3. 整理方法（本轮新增的规则）

**语义维度**
- 共 23 个语义维度，每个维度只对应一个部位、一种粒度。例如工作端形式、工作端曲度、杆部曲度、尖端锐钝、刀缘纹理、手柄形式、手柄细节、手柄刻度、端数、锁扣等。
- 每个条目的每个取值都映射到（维度，规范取值），或者带原因被丢弃。

**合并重复（第 4 点）**

| 合并后的知识单元 | 由哪些条目合并而来 |
|---|---|
| Cobra 刀片轮廓 | blade_geometry，以及 overall_appearance、overall_shape |
| Cobra 尖端锐钝和刀缘纹理 | tip_configuration、blade_edge，以及 tip_shape |
| Ollier 工作端形式 prong | working_end_type，以及 working_end_structure（初审修改为 rake-like multiple prongs） |
| Ollier 齿数、齿尖 | prong_count、prong_tip_shape，以及 tip_configuration、tip_shape |
| Roberts 环形手柄和棘齿锁扣 | handle_type、locking_mechanism，以及 handle_geometry、overall_appearance |
| Watson-Cheyne 钝尖 | tip_configuration 与 tip_shape 合并 |
| 其他 | Morris、Plate Bending Iron、Plate Holding Forceps、Littlewood、Watson 手柄等同类合并 |

**纠正属性放错的字段**
- 刻度手柄 → 手柄刻度（不是手柄形状）；
- Impactor 的 jaw profile → 冲击端面纹理；
- 钳类的 “sharp/blunt (s/b)” → 沿用 KB v1 的 tip_profile 成对写法；
- Morris 的 tip_configuration: blade → 工作端形式；
- Drill Guide 的 “drill sleeve” → 排除。

**范围上限（第 5 点）**
- 每个（类型，维度）的范围不得超过证据允许的上限：
  - ≥2 个产品、只有一种取值，才允许类型典型；
  - ≥2 个产品、多种取值，允许变体级；
  - 只有 1 个产品，只能是产品级。
- 初审给的范围高于上限时会被下调，下调的单元进入负责人队列，由负责人决定是否提升。
- LLM 标注的 “厂商类型陈述” 不足以作为提升依据：其中多条其实只是单个产品的描述。
- 产品级知识不生成 R13 文本。

**判别关系的新逻辑（第 6 点）**
- 候选对比必须同时满足：
  - 同一 KB 家族；
  - 同一语义维度（因而同一部位、同一粒度）；
  - 两侧都是有证据支持的类型典型；
  - 两侧的规范取值分属该维度预先声明的互斥组。
- 不再用 “字符串集合不相交” 来判断。例如 grip handle 与 hollow grip 属于同一组；hook 与 prong 沿用 `kb_v3.fusion.COMPATIBLE_V3` 视为相容；curved 与 angled 不互斥；无法归类的取值一律不构成对比。
- 变体级的差异只报告，不计入。

**其他规则**
- 类型待确认产品的事实一律不计入（第 7 点的身份类条目）。
- 每个 R13 属性只对应一个维度，因此每个（类型，R13 属性）最多生成一条文本，与 `type_text_v1` 相同。

## 4. 审核后的统计（第 9 点）

| 指标 | 数值 |
|---|---|
| 有效知识单元（类型 × 维度 × 规范取值） | 74：类型典型 12、变体级 37、产品级 25 |
| 因证据不足而下调范围的单元 | 8（Ball-and-Socket 的球窝和环柄、Littlewood 的环柄 / 有齿 / 2x3、Awl 的 hook / 手柄 / round base） |
| 暂缓单元 | 5 |
| 有效形态事实 | 173 条，另有 22 条重复溯源事实 |
| 丢弃的事实 | 类型待确认 3、atraumatic（设计类别，不是表面）4、类型选项陈述 1，另有排除条目的事实 15 |
| 有有效形态知识的类型 | 16 个；其中 14 个有类型典型或变体级知识 |
| 能生成 R13 候选文本的类型 | 11 个，共 26 条候选文本（不进入索引） |
| 类型典型单元中只来自一个厂商的 | 12 个中有 6 个，已列入负责人决定队列 |
| 判别属性（类型 × 维度） | 4 |
| 衍生对比 | 3，都是工作端形式：Ollier（prong）分别与 Cobra、Morris、St Mark's（blade） |
| 直接对比 | 0（来源中没有显式比较两个类型的原文） |
| 变体级差异（不计入） | 0 |

## 5. Rules、LLM 原始抽取与 LLM 审核后的比较（第 10 点）

| 指标 | Rules | LLM 原始 | LLM 审核后（AI 初审） |
|---|---|---|---|
| 有来源支持的事实 | 850 | 1,164 | — |
| 形态事实 | 137 | 243 | 有效 173（另有 22 条溯源） |
| （类型，属性名）组合（旧口径） | 39 | 91 | — |
| （类型，语义维度）组合 | 37 | 63 | 62 |
| 覆盖类型 | 15 | 17 | 16 |
| 类型典型 / 变体级 / 产品级（按维度） | 16 / 5 / 16 | 23 / 20 / 20 | 12 / 25 / 25 |
| 判别属性：旧口径（字符串不相交） | 5 | 19 | — |
| 判别属性：新口径 | 0 | 0（属性名精确映射时为 4） | 4 |
| 衍生对比：旧口径 | 3 | 6 | — |
| 衍生对比：新口径 | 0 | 0（属性名精确映射时为 3） | 3 |
| 直接对比 | 0 | 0 | 0 |
| R13 属性文本 | 20 条，10 个类型（当前冻结版本） | — | 26 条候选，11 个类型 |
| 审核状态 | 未审核 | 未审核 | 只经过 AI 辅助初审 |

**怎么读这张表**
- Rules 和 LLM 原始两栏没有经过审核，按统一的默认映射和证据上限计算，以便与审核后的结果用同一口径比较。
- **旧口径的判别属性大多是假象。**
  - LLM 原始的 19 个，在新口径下只剩 4 个，对应 3 组对比，都在工作端形式上。
  - 其余都来自不同粒度或不同部位的字符串差异，例如 grip handle 对 graduated handle、hollow grip 对 grip handle。
- **审核没有创造新的判别知识，只是去掉了噪声。**
  - 如果只按属性名一一映射（不把 working_end_structure、tip_configuration、handle_geometry 并入），LLM 原始数据同样得到这 3 组对比。
  - 默认映射下 LLM 原始为 0，是因为 “blunt, 4 prongs”、“with lip” 这类混杂取值把类型典型拉成了变体级。
- **Rules 在新口径下为 0。** 原因是规则只在 1 个 Ollier 产品上抽到工作端形式；LLM 从 KLS Martin 和 Sklar 的产品名中补到了另外 3 个产品。
- **类型典型数量下降**（LLM 原始 23 → 审核后 12）。这是范围上限和合并重复的结果；初审本身也把不少条目定为变体级。

**R13 文本对比**

| 类别 | 数量 | 说明 |
|---|---|---|
| 两者都有 | 13 | 11 条取值相同；Watson-Cheyne 的曲度（规则只有 curved，审核后为 curved / angled / straight）和尖端（blunt/blunt 对 blunt）不同 |
| 只在规则版 | 7 | 见下 |
| 只在审核后 | 13 | 手柄形式（6 个类型）、Cobra 和 Ollier 的工作端形式、Ollier 齿尖、Cobra 刀缘和尖端、Awl 尖端、Plate Bending Iron 曲度 |

只在规则版的 7 条：
- Morris 和 St Mark's 各有一条 jaw design: blade，与 working end type: blade 内容重复，同一知识在 R13 中被计了两次；
- Cobra 和 Impactor 各有一条 jaw surface，但这两类器械没有钳口，初审也指出了这一点；
- Bone Tap 和 Drill Bit 的 curvature，LLM 把它归为杆部曲度，部位待核；
- Cobra 的 curvature，因 40-8410 身份待定而暂缓。

**这是规则版本身的问题。** 本轮没有修改冻结的规则版本，只在这里记录，供负责人冻结 G3 时参考。

## 6. 独立人工复核队列（第 7 点）

**人工核实队列**：24 个条目，35 项任务。

| 类别 | 任务数 | 内容 |
|---|---|---|
| 身份 | 3 | Lane 钢板扳手 40-1792（Wrench / Spanner）、Deep Cobra 40-8410（Cobra 曲度）、Bone Tamper CONC TIP 40-7349（Impactor 尖端） |
| 属性归属 | 18 | Sklar 的 “Curvature” 字段指杆部还是工作端（Awl、Bone Tap、Drill Bit、Impactor）；Cobra / Impactor 的 jaw 字段；twist 指钻体还是尖端；round base；Littlewood 的 pointed；Screwdriver 的尖端与接口；Impactor 的 round / cross-serrated 拆分等 |
| 看图确认 | 14 | 初审备注要求核图的条目，例如 Cobra 刀片轮廓、杆部曲度、Ball-and-Socket 环柄、Plate Holding Forceps 的非对称尖端 |

**负责人决定队列**：43 个对象，44 项任务。

| 类别 | 任务数 |
|---|---|
| 初审 “不确定” | 9 |
| 修改取值待确认 | 4 |
| 引用来源以外的证据 | 2 |
| 与 KB v1 词表冲突（Roberts 的 atraumatic：KB v1 的 jaw_surface 已有此值，初审将其删除） | 1 |
| 范围提升（8 个因证据不足下调、6 个类型典型只来自一个厂商） | 14 |
| R13 中没有对应属性的维度 | 7 |
| R13 词表中的新取值 | 7 |

完整队列在本地 `human_review_queue.jsonl` 中，每项都附有问题、初审备注和待核产品。

## 7. 类型典型、变体级与产品级（第 5 点）

**类型典型（12 个）**
- 6 个有两个以上厂商支持：
  - Morris：工作端 blade、单头；
  - Ollier：工作端 prong、钝齿尖；
  - Watson-Cheyne：双头、钝尖。
- 6 个只有一个厂商（待负责人决定是否保留为类型典型）：
  - Cobra：工作端 blade、刀片先变宽后收窄；
  - Roberts：环形手柄、棘齿锁扣；
  - St Mark's：工作端 blade、单头。

**产品级（25 个）**
- 只描述单个 SKU，不生成任何类型文本。

## 8. R13 映射建议（第 8 点）

**依据**
- R13 schema：`SurgIR_Bench/src/surgir_bench/retrieval/type_text.py` 中的 `VISUAL_ATTRIBUTES`（19 个属性）；
- `configs/text_kb/attributes.yaml` 中已有的 `legacy_map`。

本轮没有新增任何属性。

| 语义维度 | 建议的 R13 属性 | 说明 |
|---|---|---|
| 工作端形式 | working_end_type | blade / prong 与 KB v1 词表一致 |
| 工作端曲度 | curvature | 一致 |
| 尖端锐钝 | tip_profile | KB v1 用成对写法（blunt/blunt）；单尖器械的 sharp / blunt 是新取值 |
| 刀缘纹理 | blade_edge | KB v1 只有 beveled；serrated / smooth 是新取值 |
| 钳口表面 | jaw_surface | 一致；atraumatic 冲突待定 |
| 锯齿纹理 | serration_pattern | 一致（Impactor 冲击端面） |
| 手柄形式 | handle_design | KB v1 只有 ring_handle；plier / t_bar / single_piece 是新取值 |
| 锁扣 | locking_mechanism | 一致 |
| 齿数 / 齿尖 | prong_count / prong_tip | 一致 |
| 有齿 / 齿列 | toothed / teeth_pattern | 一致 |
| 刀片轮廓、端数、杆部曲度、尖端几何（pyramidal / diamond）、手柄刻度、唇、起子驱动形式、截面、整体形态 | 无 | R13 没有对应属性。KB v1 的 `design` 能表示端数，但不在 R13 中。是否新增属性由负责人决定，本轮不新增 |

## 9. 观察到的其他问题

- KB v1 已有 “Ollier Rake Retractor” 和 “St Mark's Retractor” 两张类型卡（属于 Hand-held Retractors 家族，没有视觉属性）。这与待定事项 D1（Ollier / St Mark's 归 G2 还是 G3）直接相关。
- 冻结规则版的 R13 文本有两个问题（第 5 节）：一是同一知识重复计数（jaw design 与 working end type）；二是给没有钳口的类型写了 jaw surface。

## 10. 建议负责人按以下顺序决定

1. 批准或修改本轮的整理规则：范围上限（是否要求类型典型跨厂商）、23 个语义维度和互斥组、新的判别逻辑。
2. 处理人工核实队列：身份 3、属性归属 18、看图 14。只有完成这一步，相关单元才能从 “AI 初审” 升级为 “人工核实”。
3. 决定负责人队列中的范围提升、R13 新取值和是否新增 R13 属性。
4. 以上都完成后，才冻结 `kb_v1_extended_g3_llm_v1`，并按 Phase 9B 协议把它作为单独的 “LLM 版” 来评价。在此之前，这些知识不参与任何实验。
