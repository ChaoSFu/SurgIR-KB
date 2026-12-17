# Phase 11A Stage B：对比判别知识的来源核验

> **性质：** 知识构建。所有内容都是**助手根据本地证据整理的草稿**，没有经过专业人员核验，**没有任何属性是 VERIFIED**。
>
> **文件：**
> - 证据池 `SurgIR_Bench/reports/phase11a_evidence_pool.json`（本地，含原文）；
> - 草稿 `SurgIR_Bench/configs/phase11a_contrastive_draft.yaml`；
> - 构建脚本 `SurgIR_Bench/scripts/phase11a_build_kb.py`；
> - 知识库：`reports/phase11a_contrastive_kb.jsonl`（提交，不含原文），`SurgIR_Bench/reports/phase11a_contrastive_kb_full.jsonl`（本地，含原文）。

## 1. 核验方法

1. **原文核验：** 归一化（NFKC、小写、统一引号和连字符、合并断行连字符和空白）之后做子串匹配：
   - 教育网页查 KB v2 / v3 的 segment 文本；
   - 教材查对应 PDF 页的 PyMuPDF 文本；
   - KB v1 查产品记录的原始描述。

   在证据池的 1,629 条证据中，教育事实 563 / 606、对比句 18 / 20 通过；KB v1、10B.3 和关键词句都通过。未通过的 45 条不能作为判别证据，例如 S10 的 Kelly / Crile 对比句在已保存的 segment 中找不到。
2. **类型归属：** 一条证据只有在以下情况才支持某个候选：抽取时映射到了该类型，或者原文中出现了该类型的名称（KB v1 的类型规则）。
   - 只靠关键词标签、原文中没有名称的句子不算。例如 T01 的"Tips are oval, fenestrated"位于 Babcock 和海绵钳的段落之间，没有用作证据。
3. **证据层级：**
   - 类型级：教材、教育网站，以及 KB v1 中 scope = type 的厂商陈述；
   - 对比句；
   - 依赖变体（来源明确为变体）；
   - 产品级：KB v1 产品事实、判别卡、10B.3 索引。
4. **抽取方法：** 规则、qwen4-max（KB v3 的 LLM release），或本阶段的关键词检索。原文已核验，但 LLM 抽取的属性解释仍需人工复核。

## 2. 每个器械对的候选判别属性

"来源"列中，KBv1:Sklar 表示 Sklar 官网的类型陈述，其余为教育来源或教材的 ID。

| 器械对 | 属性 | A 的预期取值 | B 的预期取值 | A 侧来源 | B 侧来源 | 对比句 | 自动状态 | 注意 |
|---|---|---|---|---|---|---|---|---|
| P03 Kelly / Crile | 钳口横纹覆盖范围 | 只在远端一半 | 全长 | S05、S08、S09、KBv1:Sklar | S08、S09、KBv1:Sklar | S08 | NEEDS_HUMAN_REVIEW | 两侧都有 3 个以上独立来源，是最强的一条 |
| P03 | 钳口 / 钳杆长度比 | 约 1/3 | 约 1/2 | KBv1:Sklar | KBv1:Sklar | — | NEEDS_HUMAN_REVIEW | 每侧只有一个厂商来源 |
| P05 Babcock / Allis | 钳口闭合形态 | 弓形，中间有空隙 | 沿长度贴合 | S02、T02 | T02 | T02 | NEEDS_HUMAN_REVIEW | 两侧都只有 qwen4-max 抽取 |
| P05 | 钳尖有无齿 | 无齿 | 有短的咬合齿 | T02 | S02、S03、S08、T03 | T02 | NEEDS_HUMAN_REVIEW | 变体例外：Beasley-Babcock 有细齿（Sklar；KB v1 有 2/19 个产品） |
| P06 Kocher / Kelly | 钳尖有无齿 | 有齿 | 来源只描述了横纹 | S01、S02、T02、T03 | S03、S09 | — | NEEDS_HUMAN_REVIEW | **absence_not_stated**：没有来源明确写出 Kelly 无齿 |
| P06 | 钳口横纹覆盖范围 | 全长 | 只在远端一半 | S02 | S08、S09、KBv1:Sklar | — | NEEDS_HUMAN_REVIEW | Kocher 侧只有 S02 一个来源 |
| P07 Kelly / Allis | 工作端夹持结构 | 钳口上的横纹 | 钳尖上的一排短齿 | S03、S08、S09 | S02、S03、S08、T03 | — | NEEDS_HUMAN_REVIEW | absence_not_stated（Kelly 无齿没有明确写出）；没有直接对比句 |
| P09 海绵钳 / Allis | 工作端形状 | 两个环形钳头 | 带短齿的窄钳尖 | S02、T03 | S02、S08 | — | NEEDS_HUMAN_REVIEW | absence_not_stated（海绵钳无齿没有明确写出） |

## 3. 没有通过自动检查的器械对

| 器械对 | 已整理的属性 | 状态 | 原因 |
|---|---|---|---|
| P01 Mayo-Hegar / Webster | 钳口夹持面（光滑 / 有齿纹）、锁止结构 | VARIANT_DEPENDENT ×2 | Mayo-Hegar 侧只有产品级证据；Webster 的光滑与有齿纹产品都存在；锁止结构两侧都只有单个产品。Mayo-Hegar"短、宽、强"的钳口没有 Webster 一侧的对应描述 |
| P02 DeBakey / 合并类 | 夹持面纹路 | VARIANT_DEPENDENT | 合并类的 dressing 成员只有产品级证据；是否有齿在合并类内部本身就不同，不能用来区分 |
| P04 Mayo / Kelly 剪刀 | 尖端形状 | VARIANT_DEPENDENT | Kelly 剪刀只有 Aesculap 的 2 / 7 个产品；关键词 "kelly" 无法区分剪刀和止血钳；ONE_SIDED_DIAGNOSTIC |
| P08 Tonsil / Kelly | — | NO_VALID_KNOWLEDGE | 可用来源中没有 Tonsil / Schnidt 钳的类型级描述 |
| P10 Adson / DeBakey | 有无齿 | VARIANT_DEPENDENT | Adson 有齿和无齿两种变体都有文献记载；镊柄 / 镊尖形状只有 Adson 一侧有描述 |
| P11 Ferris-Smith / DeBakey | 有无齿 | VARIANT_DEPENDENT | Ferris-Smith 只有一个厂商的 3 个产品，没有类型级来源 |

**冲突或单侧的知识**（记录在卡片中，不作为判别属性）：
- Babcock 齿纹方向：纵向（S08、S09、Sklar）对横向（Sklar 另一条、T01），两种说法冲突；
- Babcock 三角形开窗钳尖：Allis 一侧没有对应描述；
- 海绵钳是否有棘轮：T02"without ratchets"与 KB v1 的 Aesculap 产品冲突；
- 长度、宽度、损伤程度：都是非视觉属性。

## 4. 需要人工或专业人员确认的内容

1. **全部 8 个候选属性**都需要审查者在 `phase11a_knowledge_review.html` 中重读原文，并确认属性解释；特别是只有 qwen4-max 抽取支持的 5 个侧。
2. **3 个 absence_not_stated 属性**（P06 钳尖齿、P07、P09）：需要确认"Kelly / 海绵钳钳尖无齿"可以作为类型级事实，或者补充明确的来源。
3. **单一来源的属性：** P03 钳口 / 钳杆长度比（只有 Sklar），P06 Kocher 横纹全长（只有 S02）。
4. **变体：** Beasley-Babcock 有齿；Kelly 与 Crile 都有直和弯两种。

## 5. 需要补充的资料（本阶段没有联网检索）

| 器械对 | 需要的资料 | 检索方向 |
|---|---|---|
| P01 | Webster 持针器钳口形状、宽度、齿纹的类型级描述；与 Mayo-Hegar 的对比 | 手术器械图谱或器械手册；厂商的持针器选型指南 |
| P02 | 普通敷料镊夹持面纹路的类型级描述；DeBakey 无创纹与普通镊的对比 | 心血管器械手册、教材中镊子一章 |
| P04 | Kelly 剪刀的类型级描述；只有在有真实查询样本时才能做双向判别 | 解剖剪的厂商目录与教材 |
| P06 / P07 | 明确写出 Kelly 钳尖无齿的来源；第二个描述 Kocher 横纹分布的来源 | 止血钳比较表（例如"hemostat types"的教学页面或教材） |
| P08 | Schnidt / tonsil 钳的描述（钳口长度、弧度、齿纹） | 耳鼻喉器械目录与教材 |
| P10 | DeBakey 镊柄和镊尖形状的描述；与 Adson 的对比 | 镊子比较表 |
| P11 | Ferris-Smith 镊的教材或图谱描述 | 整形外科器械手册 |

## 6. 许可与可追溯性

- 第三方原文只保存在本地证据池、本地完整知识库和本地知识审查页面中。
- 提交的知识库只保存来源 ID、定位、原文 sha256 和核验结果；教育事实中由抽取得到的自由文本取值也不保存，因为它们可能重复原文措辞。
- 草稿中的定义、预期取值和备注都是助手的转述，不是原文。提交前做了检查：在知识库和草稿中，除器械名称外，没有任何与来源原文相同的 25 字符片段。
- 可移植审查页面不嵌入原文，只列来源 ID 和位置。
- 草稿中没有一处引用证据池之外的事实；构建脚本会拒绝未知的证据 ID。
- 没有任何知识来自查询图、GT 或模型错误：10B.8 只用来决定研究哪 11 对。
