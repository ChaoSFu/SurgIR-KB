# Phase 11A Stage A：历史知识资产审计

> **性质：** AUDIT。只读取已有文件，没有任何推理，没有修改知识库。
>
> **来源：** `SurgIR_Bench/scripts/phase11a_evidence.py`，输出 `SurgIR_Bench/reports/phase11a_evidence_pool.json`（含第三方原文，本地）。
>
> **范围：** 10B.8 的 11 组混淆对涉及的 16 个 KB 类型（合并评价类型展开为两个成员）。

## 1. 已有知识资产清单

| 资产 | 规模 | 内容 | 对 11 组混淆对的价值 |
|---|---|---|---|
| KB v1 产品事实 `data/processed/facts.jsonl` | 11,360 条（16 个类型的产品相关 2,014 条） | 厂商官网 / PDF 的产品规格，每条带原始描述 | 产品级；聚合为 657 条（类型，属性，取值），多为长度、宽度、齿数等变体信息 |
| KB v1 类型陈述（facts 中 scope = type） | 16 个类型共 42 条 | 厂商描述中对整个类型的说法，例如 Sklar："Horizontal serrations the entire length of the jaw … make this instrument unique" | **类型级**；是 Kelly / Crile、Babcock、Mayo-Hegar 的重要来源，但只来自单一厂商（多为 Sklar） |
| KB v1 type_vs_type 判别卡 `discriminative_cards.jsonl` | 485 张（11 对中 11 张） | 按厂商产品事实自动比较属性 | 产品级；有差异属性的只有 5 对（P01–P05） |
| KB v1 部件视觉卡、类型卡 | 769 / 97 | 部件图和类型汇总 | 未直接用作判别证据 |
| 10B.3 属性索引 `attribute_index.jsonl` | 602 条（16 个类型 142 条） | 产品共识，带"是否可用"的标记 | 产品级；在 10B.3 / 10B.8 中已经证明可用的差异很少 |
| **KB v3 教育事实**（rule 和 qwen4-max 两个 release） | 1,525 / 3,227 条；16 个类型去重后 606 条 | 教材 T01–T09、教育网站 S01–S15 中的句子级属性，带页码 / 元素定位和原文 | **类型级的主要来源**；563 / 606 条原文能在本地来源中找到 |
| KB v3 对比句 | 184 / 313 条；16 个类型 20 条 | 同一句中比较两个器械 | **最直接的判别证据**：Kelly / Crile（S08）、Babcock / Allis（T02、S08、S09） |
| KB v2 release（educational_facts、contrastive_cards 等） | 297 / 159 条 | KB v3 的前身 | 已被 KB v3 覆盖，没有单独使用 |
| 本地教材 PDF 与教育网页的关键词句 | 151 条（未被已有抽取覆盖的句子） | 本阶段用类型命名规则检索 | 多为器械清单或人名引用；少数有用，例如 S05"Kelly hemostats have shorter serrations" |
| HOSPI G3 扩展（`kb_extension_g3`） | 31 个新类型、1,075 条事实 | HOSPI 新类别 | **与 16 个类型没有重叠**（只有 `g3:mayo_artery_forceps`，是另一种器械） |
| Phase 8 文本臂 T06 / T07、A07、F-A07 | Phase 8 缓存 | 由 KB v1 判别属性生成的文本，再用 SigLIP2 I2T | 派生文本，不是独立来源；10B.8 显示家族内 Top-1 只有 0.17–0.19 |
| ADR（Phase 4）知识与观测 prompt | `knowledge/adr_v1`、`prompts/adr_observe_v2.yaml` | KB v1 属性差异 + VLM 不看名称的属性观测 + 规则重排 | 见第 2 节问题 5 |
| CAKI（Phase 7A） | 分支 `research/phase7a-caki` | 对 R14 候选的结构化干预 | 不是属性知识；dev 门槛 NO-GO |
| 10B.3 知识引导部件选择 | `retrieval/phase10b3_dev_v2` | KB v1 差异只覆盖 5.3% 的类型对，而且都在工作端 | 证明 KB v1 自身不足 |
| 10B.9 来源与映射审计 | `reports/phase10b9_*` | 参考图产品名指向其他器械等线索 | 用于第 4 节 taxonomy 核查 |

**来源许可：** 只读取 `local_extraction` 为 allowed 或 unclear_local_only 的来源。S06、S07、S14、T10 没有读取。

## 2. 六个问题的回答

### 1. 目前已经有哪些真正具有判别性的专业知识？

只有少数，而且集中在止血钳和组织钳：

- **Kelly vs Crile：**
  - 钳口横纹的覆盖范围：Crile 全长，Kelly 只在远端一半；
  - 两个教育网站（S08、S09）和一个厂商类型陈述（Sklar）都支持，S08 还有直接对比句；
  - 另有钳口 / 钳杆长度比（1/3 对 1/2），只有 Sklar 一个来源。
- **Babcock vs Allis：**
  - 钳口闭合形态：Babcock 弓形、中间有空隙，Allis 贴合（T02 对比句）；
  - 钳尖有无齿：Allis 有齿，有 4 个来源；Babcock 无齿，只有 T02，并且存在 Beasley-Babcock 有齿变体。
- **Kocher vs Kelly：** Kocher 横纹沿钳口全长（S02），Kelly 只在远端一半；Kocher 钳尖有齿（4 个来源）。
- **Kelly vs Allis：** 钳口横纹对钳尖短齿。
- **Sponge vs Allis：** 环形钳头对带齿的窄钳尖。

其余 6 对（P01、P02、P04、P08、P10、P11）没有可用的判别知识：
- 只有产品级证据；
- 或只有一侧有描述；
- 或属性依赖变体；
- 或与合并评价类型冲突。

### 2. 哪些知识具有明确来源？

- 所有教育事实都带来源 ID、页码或 HTML 元素定位，以及原文。本阶段在本地来源文本中核验了原文：606 条中 563 条找到，43 条找不到的不作为证据。
- KB v1 事实带产品 ID、URL 和原始描述。
- 关键词句由本阶段直接从来源抽取。

### 3. 哪些知识仅适用于特定产品或 SKU？

- KB v1 的产品规格（657 条聚合）和 type_vs_type 判别卡几乎都是产品级的，例如：
  - Webster 有 5/11 个产品为光滑钳口、2/11 为有齿纹；
  - Kelly 剪刀只有 Aesculap 的 2/7 个产品为 sharp/sharp；
  - Babcock 有 2/19 个产品（Beasley-Babcock）有 5×5 齿。
- 长度、宽度、弯直、齿数都是变体属性。
- 厂商的类型陈述虽然措辞是类型级，但只代表单一厂商的说法。

### 4. 哪些知识可以直接转化为视觉属性验证问题？

8 个候选判别属性都写成了不提及类别名称的观察问题，例如"钳口内侧的横向齿纹从关节延伸到钳尖，还是只在远端一半？"，并给出可观察条件和 unknown 条件。

非视觉属性没有转成问题：
- 用途、损伤程度；
- 以毫米计的长度和宽度：TopCam 没有标定比例尺。

### 5. 之前是否已经做过显式视觉属性验证？

**做过，即 ADR（Phase 4，dev_v2）。**
- 做法：VLM 不看候选名称，按属性观测 prompt 判断 KB v1 中的属性取值，再按规则对 R14 的 Top-20 重排。
- 结果：
  - adr_v2 把 R@1 从 34.7% 降到 25.0%（p = 0.023），损失主要来自细节属性的错误观测（例如弯曲）；
  - 同家族的 30 个类型对中只有 5 个有可用的 KB v1 属性差异，镊子 0 / 10，Mayo-Hegar 与 Webster 没有。
- 与本阶段方案的区别：
  - ADR 的知识来自 KB v1 产品事实，没有教材级的对比知识，也没有人工核验；
  - ADR 输入顶视和侧视两张图；
  - ADR 在 Top-20 上重排，而不是做两两判别。

其他方法都不是显式属性验证：
- Phase 8 T06 / T07、A07 是文本 embedding；
- NG2 / 10B.3 / 10B.5 / 10B.6 是部件或区域匹配；
- E2 / E3 和 NG5 / NG6 是直接类别推理。

### 6. 哪些已有代码、知识和缓存可以直接复用？

- **知识：**
  - KB v3 educational_facts 和 contrastive_cards（两个 release）；
  - KB v1 类型陈述、产品事实和 type_vs_type 卡；
  - 本地教材 PDF。
- **代码：**
  - ADR 的属性观测 prompt 和解析、证据重排（`src/surgir_bench/adr/`、`prompts/adr_observe_v2.yaml`），可作为 M07 的起点；
  - 10B.4 / 10B.6 的 Qwen 运行器和共享调用缓存（M04–M09 可复用运行框架，但需要新的 prompt）；
  - `run_phase10b7.Ctx` 和 10B.7 的特征与分数缓存（M01 / M02 可以直接限制在两个候选上，不需要新的推理）；
  - 10B.9 的 117 道 A/B 题、opaque 图像链接和答案键。
- **缓存：**
  - 10B.7 的 `query_features.npz`、`type_scores.npz`（K00 名称、A00 原图）；
  - Phase 8 的文本 embedding 缓存（T06 / T07）；
  - 10B.6 的参考图 Qwen 框与工作端框（本阶段用于参考图特写）。

## 3. 结论

- 已有资产中真正有用的是 **KB v3 的教育来源句和对比句，以及 KB v1 的厂商类型陈述**。
- 产品级规格和派生文本对类型判别帮助有限。
- 本阶段没有新建知识库，只在这些资产上做了来源核验和对比整理。新的判别知识只能来自补充资料（见 `phase11a_knowledge_provenance.md` 第 4 节）。
