# Phase 9A：G3 的 LLM 辅助知识抽取（协议与准备，未执行真实调用）

## 版本

| 版本 | 状态 |
|---|---|
| `kb_v1_extended_g3`（规则版本） | 保持不变 |
| `kb_v1_extended_g3_llm_v1`（新增候选版本） | 产物写入 `data/kb_extension_g3_llm_v1/`，该目录 git-ignored |

## 本阶段已完成与未完成

**已完成**
- 历史抽取流程审计；
- 来源权限审计；
- 新旧 schema 兼容检查；
- 适配代码、mock 测试、dry-run；
- 调用规模与成本估算。

**已执行的真实运行**
- 项目负责人于 2026-12-10 在对话中批准，并在自己的终端运行。
- 114 次调用全部成功，接受 1,164 条事实，费用 1.83 美元。
- 结果见 `reports/phase9_llm_extraction_results.md`。LLM 知识尚未进入任何索引，等待负责人审核。

## 1. 复用的历史流程

### 第一轮：产品级事实（`surgir_kb.text_kb`）

| 项目 | 值 |
|---|---|
| prompt | `prompts/text_knowledge_extraction_v2.txt`，文件哈希 `4a8f9af6…`，填入属性表后 `7e5e32c7…` |
| schema | `LLMProductExtraction`，`e7f23d98…` |
| 参数 | provider `openai_compatible`，model `qwen4-max`，temperature 0，max_output_tokens 8192，`response_format: json_schema` |
| 核验 | 字段 ID 必须属于该产品；supporting_text 必须原文出现在字段中；数值必须出现在支持文本中 |
| 其他 | SQLite 缓存、usage ledger、可续跑 |

**与历史运行的对应关系**
- 历史上第一轮的最终记录中，有 2,693 条成功记录用的正是 prompt `7e5e32c7…` 和 max_output_tokens 8192。
- 本次 G3 的 dry-run 得到相同的 prompt 哈希和 schema 哈希，所以抽取逻辑与历史完全一致。

### 第二轮：教育资料的专业知识（`kb_v2/llm_extract.py`）

| 项目 | 值 |
|---|---|
| prompt | `kb_v3_llm_facts_v2`，`88eb0ddc…` |
| 核验 prompt | `a62eaec7…` |
| schema | `kb_v3_llm_schema_v2` |
| max_output_tokens | 32768 |

**本阶段不准备第二轮。** 原因：G3 没有获准的新教育资料。已登记的本地文档中，只有顺带提到 Morris、St Mark's、awl、depth gauge 等名称的句子，没有成段的器械描述。

### schema 兼容性

- 第一轮的 schema 可以表达 G3 骨科工具的形态，因为它有开放的 `attribute` 和 `other_attribute_name` 字段，例如驱动接口、空心、刻度、尖端，无需扩展 schema。
- G3 规则版本中已有的补充属性（`supplemental_attributes`）保持独立保存。
- LLM 抽到的新属性名按原有 `unknown_attributes` 机制记录，以后经映射表对应到 R13 属性，不另建知识体系。

## 2. 权限与批次

| 来源 | 第三方 LLM | 依据 |
|---|---|---|
| G3-S01 Aesculap、G3-S02 KLS Martin、G3-S03 Sklar | **按负责人政策允许** | 项目负责人在 2026-12-01 定下的 KB v3 `llm_policy`：条款未禁止 AI 使用的来源，可用于非商业研究。这三个网站就是 KB v3 中的 M01、M03、M02 |
| G3-S04、S05 DePuy Synthes | **不允许** | J&J 法律声明禁止自动访问和数据挖掘 |
| G3-S06 TriMed、S07 Medtronic、S08 Stryker、T01–T03 | **PERMISSION_BLOCKED** | 未取得任何内容 |
| G3-T04、T05 Elsevier | **UNAVAILABLE** | 无合法副本 |
| G3-L01、L02、L04、L06 本地文档 | 不需要 | 只有顺带提及，不计划抽取 |

**批次构成**
- 共 114 个产品：Aesculap 23、KLS Martin 21、Sklar 70。
- 身份待确认的 5 个产品不发送（2 个颅面撑开钳、3 个软骨 pick）。LLM 不得替代人工判定类型身份。

**发送内容**
- 只发送官方页面的文本字段，不发送图片。
- API 密钥只从环境变量读取，不写入文件或日志。

## 3. LLM 输出的约束（继承第一轮，外加 G3 规则）

**不允许**
- 创建未经批准的新类型；
- 解决身份存疑的问题；
- 依据测试图片推断产品型号；
- 生成来源中没有的事实；
- 把产品级事实泛化到类型；
- 把模型自己的核验当作专家审核。

**接受条件**
- 每条事实必须能逐字追溯到某个字段，否则拒收。
- 被接受的事实仍是 `pending` 状态。

**进入类型知识的方式**
- 产品级事实按 G3 规则版本的口径汇总：至少 2 个产品一致，才算 “类型上观察到一致”；取值不同时作为变体级候选集合。
- 不确定的知识保留为 pending 或 ambiguous，不进入正式索引。

## 4. 规则与 LLM 的公平比较（同来源、同类型、同参考图）

| 知识资产 | 规则（G3 规则版本，本批 114 个产品） | LLM |
|---|---|---|
| 有来源支持的事实 | 1,045（原文直接陈述） | - |
| 视觉相关事实 | 316（含长度等尺寸） | - |
| 有形态知识的类型 | 17 | - |
| 判别属性 | 未计算（G3 尚无同家族判别） | - |
| 直接对比 | 0 | - |
| 推导对比 | 0 | - |
| 不受支持的事实 | 3（产品内冲突） | - |
| 待审核事实 | 1,048（全部为 auto_extracted_unreviewed） | - |
| 冲突率 | 3 / 1,048 | - |
| 证据可追溯性 | 100%（来源 ID、定位、原文） | - |

上表规则一栏按 G3 规格事实计数。真实运行之后，在同一套 text-KB 属性词表上重新比较，结果见 `reports/phase9_llm_extraction_results.md`：

| 项目 | 规则 | LLM |
|---|---|---|
| 事实 | 850 | 1,164 |
| 形态事实 | 137 | 243 |
| （类型，形态属性）组合 | 39 | 91 |
| 判别属性 | 5 | 19 |
| 推导对比 | 3 | 6 |
| 共同组合上的取值一致 | 91 / 93 | 91 / 93 |
| 核验失败 | — | 0 |

比较重点不在数量，而在于 LLM 是否能找到规则漏掉、但有原文支持的视觉判别属性。在这批来源上，答案是能，但新增知识需要人工审核。

**参考 Phase 8 的结论**
- 在相同覆盖下，KB v3 中 LLM 与规则的取值完全相同。
- LLM 超出规则覆盖的新增知识，反而使检索效果下降。

## 5. 执行命令（等待负责人批准，本阶段不执行）

```bash
export TEXT_KB_API_KEY=...          # 由负责人在本机设置，不写入任何文件
python scripts/prepare_g3_llm_extraction.py extract --config <path to the local text_kb config with base_url / model_name qwen4-max> --owner-approved "<姓名，日期>"
```

**执行规模**
- 共 114 次调用，可续跑、有缓存。
- 估算费用约 1.5–1.6 美元，上限约 3.6 美元，见 `reports/phase9_llm_cost_estimate.md`。

**执行后的后续步骤**
1. 聚合结果；
2. 映射到 G3 分类；
3. 构建类型级形态档案；
4. 与规则版本对比；
5. 生成审核页面；
6. 由负责人审核。

## 6. 负责人审核（延续 G3 规则版本的人工审核协议）

需要审核的内容：
- 57 张代表图；
- 存疑的器械身份；
- 分类决定项 D1–D3；
- 类型卡；
- R13 最终文本；
- LLM 新增知识；
- 来源权限；
- 泄漏审计结果与版本冻结。

无法确认的知识不进入正式索引。
