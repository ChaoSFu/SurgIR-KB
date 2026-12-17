# Phase 11A 总结：对比判别知识构建

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase11a-contrastive-knowledge`，独立 worktree，从 10B.9 的 `802d009` 建立 |
| 提交 | 协议、配置、schema、代码和测试 51cba6e，早于知识库和覆盖统计 → 结果（本次） |
| 研究目标 | 利用外部专业知识，帮助视觉语言模型区分视觉上高度相似的手术器械，并支持跨域和新类别识别。视觉检索性能不再作为主要创新，已有检索方法作为候选生成器、基线和对照保留 |
| 没做的事 | 训练、新的 Qwen / VLM / LLM 推理、修改任何 KB、删除或全量清洗参考图、优化 SigLIP2 / RRF / ROI、重跑 benchmark、根据 GT 或模型错误编造知识 |
| 结果的性质 | 知识是**助手根据本地证据整理的草稿**，没有任何属性是 VERIFIED；用到 dev_v2 / test_v2 的部分都是 RETROSPECTIVE DIAGNOSTIC |

## 主要产出

1. **历史资产审计**（`phase11a_existing_asset_audit.md`）：
   - 真正有用的是 KB v3 的教育来源句和对比句（教材 T01–T09、教育网站），以及 KB v1 的厂商类型陈述；
   - KB v1 产品规格与派生文本对类型判别帮助有限；
   - HOSPI G3 扩展与这些类型没有重叠；
   - ADR（Phase 4）已经做过不看名称的显式属性验证，但用的是 KB v1 的产品级差异，结果降低了 R@1。
2. **证据池：** 1,629 条，每条都做了原文核验。教育事实 563 / 606、对比句 18 / 20 能在本地来源中找到原文；未通过的不作为证据。
3. **对比知识库**（`phase11a_contrastive_kb.jsonl`，提交版不含第三方原文）：
   - 11 张卡、14 个判别属性；
   - 自动状态：NEEDS_HUMAN_REVIEW 8，VARIANT_DEPENDENT 6，VERIFIED 0。
4. **审查页面**（本地，不提交）：
   - 知识审查页面：确认、修改、拒绝、不确定，人工修订单独保存；
   - 117 题的分阶段视觉判别页面：A → E，每个阶段对所有题目锁定后才能进入下一阶段，并且不显示 GT；
   - 4 个优先器械对的可移植页面：图像全部嵌入，14–28 MB。
5. **设计文件：** Phase 11B 试点协议，以及泛化评价规划。

## 对 6 个问题的回答

| 问题 | 回答 |
|---|---|
| 1. 是否已有足够的专业知识支持相似器械判别研究？ | **部分有。** 11 对中只有 5 对有候选判别知识（8 个属性），而且全部未经人工核验；另外 6 对没有有效知识。最强的一条是 Kelly / Crile 的钳口横纹覆盖范围：两侧都有 3 个以上独立来源，S08 有直接对比句。其余候选或者只有单一来源，或者依赖"没有写明不存在"（absence_not_stated），或者只有 qwen4-max 抽取。足够开展一个小规模的机制试点，不足以支持广泛的结论 |
| 2. 哪些器械对最适合开展知识贡献实验？ | 首选 P03 Kelly / Crile（横纹覆盖范围）和 P05 Babcock / Allis（闭合形态和钳尖齿，有教材对比句）。P09 海绵钳 / Allis 适合作为整体形态差异明显的正对照。P06 Kocher / Kelly 和 P07 Kelly / Allis 要等"Kelly 钳尖无齿"得到确认。**不适合：** P01、P02（合并评价类型冲突）、P04（ONE_SIDED）、P08、P10、P11 |
| 3. 哪些知识需要人工或专业人员确认？ | **全部 8 个候选属性。** 重点是：只有 qwen4-max 抽取支持的 5 个侧；3 个 absence_not_stated 属性；单一来源的 P03 钳口 / 钳杆长度比（只有 Sklar）和 P06 Kocher 横纹全长（只有 S02）；Beasley-Babcock 有齿的变体例外。参考图（10B.9）也需要确认后才能用于参考图条件 |
| 4. 117 道题目中，多少题具备可用的判别知识？ | **64 题（54 张唯一图像）**，属于有候选知识的 5 对。4 个优先器械对 52 题（45 张唯一图像）。这是知识覆盖的上界，属性在图像中是否可见要由人工阶段 B 判断；目前 0 题有已核验的知识 |
| 5. 是否有必要补充专业教材和制造商资料？ | **有必要。** 需要的资料包括：Webster 持针器、Tonsil / Schnidt 钳、Ferris-Smith 镊、Kelly 剪刀的类型级描述；明确写出 Kelly 钳尖无齿的来源；第二个描述 Kocher 横纹分布和 Kelly / Crile 长度比的来源；普通敷料镊夹持面的描述；DeBakey 镊柄形状的描述。见 `phase11a_knowledge_provenance.md` 第 5 节 |
| 6. Phase 11B 的最小可行实验规模和预计成本是多少？ | **主集 64 题（54 张唯一图像）。** M04、M05、M06、M08、M09 各按两种候选顺序运行，加上 M07 的属性观察，共 **704 次 Qwen 调用**。按 10B.7 测得的中位数 13.3 秒 / 次作为上界，约 1.2–2.7 GPU 小时（一张 A100）。M01–M03 在 Mac 上几分钟。另外需要人工完成知识审查和视觉审查阶段 A–E。这个规模约能检测 20 pp 的差异，只是机制试点；确认性实验需要约 190 道以上、按实例划分的新独立题目 |

## 下一步（由研究者决定，不自动开始）

1. 在 `phase11a_knowledge_review.html` 中审查 14 个属性，导出 JSON。只有确认的属性才能进入 Phase 11B 的 M06 / M07 / H01。
2. 完成可移植页面或本地页面的阶段 A–E 人工审查，回答"属性在原图中是否可见"。
3. 补充第 5 题列出的资料，然后按同一协议更新知识卡。
4. 写出并提交 Phase 11B 的预登记协议：prompt、配置和规则都冻结之后，再由用户在服务器上运行。

## 文件

| 文件 | 说明 |
|---|---|
| `SurgIR_Bench/docs/phase11a_protocol.md`、`SurgIR_Bench/configs/phase11a.yaml`、`SurgIR_Bench/configs/phase11a_contrastive_draft.yaml` | 协议、配置、知识草稿 |
| `reports/phase11a_knowledge_schema.json`、`reports/phase11a_annotation_schema.json` | 知识卡与标注导出的 schema |
| `reports/phase11a_contrastive_kb.jsonl` | 对比知识库，不含原文 |
| `reports/phase11a_existing_asset_audit.md`、`_knowledge_provenance.md`、`_taxonomy_validity_audit.md`、`_knowledge_coverage.md`、`_pilot_protocol.md`、`_independent_evaluation_plan.md` | 报告 |
| 本地 `SurgIR_Bench/reports/` 下：`phase11a_evidence_pool.json`、`phase11a_contrastive_kb_full.jsonl`、`phase11a_coverage.json`、`phase11a_knowledge_review.html`、`phase11a_visual_discrimination_review.html`、`phase11a_priority_pair_review_portable_P0{3,5,6,7}.html` | 含原文或图像，不提交 |
