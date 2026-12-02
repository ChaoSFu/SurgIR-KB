# SurgIR-KB v3：统一多模态知识扩充（报告与服务器指南）

本报告只包含统计数字和方法说明，不包含教材原文、产品编号或图片。以下内容只保存在本地或你的服务器上（`data/`、`reports/kb_v3/` 都已被 git 忽略）：
- 完整知识数据；
- 原句；
- 审核页面；
- 图片。

**结论**

- **统一登记：** 全部已知来源都已登记，共 27 条：
  - 制造商基础层 3 个（M01–M03，即 KB v1）；
  - 网页来源 S01–S15（S12 不存在）；
  - 本地文档 T01–T10。
- **处理状态：**
  - 9 份本地 PDF 全部完成登记、章节筛选和分块；
  - S08/S09 补齐了官方课程章节，EyeRounds（S15）完成许可审计，并解析了 13 个器械托盘专题；
  - T10（*101 of Surgical Instruments*）没有合法获取的本地文件，记为 `awaiting_local_file`，不影响其他来源。
- **LLM 抽取已完成（qwen4-max，DashScope，2026-12-01 至 12-02），发布版本为 `kb_v3_qwen4max`。**
  - 183 个分块全部抽取成功。首轮成功 158 个；另外 25 个因推理 token 占满 `max_output_tokens`（8192）而输出不完整，已用 32,768 的上限重跑成功（第 4 节）。
  - 来源支持口径（KB v3 pre-LLM → qwen4-max）：
    - 有宏观结构知识的类型：36 → 46；
    - 有直接对比的类型：3 → 23，其中库内类型对：0 → 11；
    - 可区分的同家族对：36 → 42；
    - 可由宏观或中等粒度区分的对：18 → 22。
  - 含待审核口径：可区分对 40 → 47，其中宏观或中等粒度 18 → 30。
  - 新增知识都还没有人工确认：LLM 核验通过 332 条 claim，待审核 419 条。
  - 质量核查发现并在生成发布版本时修正了以下问题（`configs/kb_v3/release_guards.yaml`、`fusion.COMPATIBLE_V3`）：
    - 涉及 5 个库内类型的类型映射错误；
    - 1 处来源本身的错误；
    - S15 托盘清单的产品规格被记成了类型典型值；
    - KB v3 新增的取值名称（如 hook）与 KB v1（prong）不一致。
- **已经完成、不依赖 LLM 的部分：**
  - 统一来源登记和许可审计；
  - PDF 章节筛选，结果和理由逐条记录；
  - 186 个 LLM 分块（约 11.1 万文本 token），五个来源组都已试运行验证；
  - 厂商图册的结构化产品行 834 条（ELMED 75、Karlmed 759）；
  - EyeRounds 的器械条目、"aka"同义词和目录号；
  - 统一图片清单：新增候选 845 张，全部 pending、未激活；
  - KB v3 融合代码（claim 去重、佐证、变体、冲突、manifest）、15 项指标、统一审核页、测试。
- **LLM 前的覆盖情况：** 在 LLM 之前，KB v3 没有增加类型级判别知识。
  - pre-LLM 版本：可区分的同家族类型对与 KB v2 规则版相同，来源支持 36/313，含待审核 40/313；其中可由宏观或中等粒度区分的有 18 对。
  - 用 KB v2 规则词表处理新来源（只作基线，不作为 KB v3）：含待审核的可区分对变为 42/313，宏观或中等粒度为 20 对；来源支持口径没有变化。

  这说明新资料的形态知识规则几乎抽不出来，需要 LLM。
- **未改动的内容：**
  - KB v1 的内容哈希保持 `7ffc2306…`（133 个文件），每次运行前后都核对；
  - KB v2 的规则版和历史版本没有被覆盖；KB v3 写在独立目录 `data/kb_v3/` 下；
  - 没有修改 R14、ADR、Benchmark 或 GT，也没有修改实验默认使用的知识库；
  - 没有读取 test_v2、GT、逐样本结果或失败案例；没有运行任何识别实验。

## 1. 统一来源登记与许可（`configs/kb_v3/sources_v3.yaml`）

**登记方式：** v3 只追加，不修改 KB v2 的两份登记文件。每个来源分别记录六项权限：
- 本地抽取（local_extraction）；
- 自托管处理（self_hosted_processing）；
- 第三方 LLM（third_party_llm）；
- 图片复用（image_reuse）；
- 图片修改（image_modification）；
- 再发布（redistribution）。

**两类授权严格分开：**
- 你允许使用 LLM，不等于原始来源允许把内容发给第三方。
- 你提供的、没有开放许可的副本（T01–T05、T07、T09）：本地抽取和自托管处理的依据，是你 2026-12-01 在本任务中的指示。这条依据已记入本地权限清单 `configs/kb_v2/source_permissions.local.yaml`（git 已忽略，请你自己核对）。
- **你的 LLM 政策（2026-12-01）：** 来源条款没有明确禁止 AI 使用的，第三方 LLM 一律改为允许（非商业科研）。
  - 记录在 `configs/kb_v3/sources_v3.yaml` 的 `llm_policy` 中，加载登记表时生效。
  - 每个来源原来的许可结论保留在 `third_party_llm_licence`，决定依据保留在 `third_party_llm_basis`。所以登记表能区分"许可本身允许"和"按你的政策允许"。
  - 图片、修改、再发布权限不变。
  - **按政策放开：** S01–S04、S08–S11、S15、T01–T05、T07、T09、M01–M03。
  - **没有放开：**
    - S05 WPI：条款明确禁止传输和上传，没提到 AI；你决定保持不允许（2026-12-01）；
    - S06 AORN：明确禁止数据挖掘和 AI prompting；
    - S07、S14：被拦截，没有内容，条款也读不到；
    - T10：没有文件。
  - **闸门仍然生效：** 政策不能用来放开明确禁止的来源、被拦截的来源或缺文件的来源，加载时会报错。

| 组 | 来源 | 类型 | 访问 | 本地抽取 | 自托管 LLM | 第三方 LLM | 图片 | 说明 |
|---|---|---|---|---|---|---|---|---|
| KB v1 基础层 | M01 Aesculap、M02 Sklar、M03 KLS Martin | 厂商图册 | 复用 KB v1 | 不明确（仅本地） | 允许 | 允许（政策；许可结论：不明确） | 仅本地 | 不重新下载，不修改；条款审计见下文 |
| existing_web | S01–S05 | 协会、教育网站 | 复用快照 | 允许或不明确（仅本地） | 允许 | S01–S04 允许（政策）；S05 不允许 | 按页面 | 与第一、二阶段相同 |
| blocked | S06 AORN、S07 CSTSetup、S14 Pressbooks | — | 条款禁止、403、机器人校验 | 不允许 | 不允许 | 不允许 | — | 不再请求，不绕过 |
| additional_web | S08 USask WCVM | 兽医教育 | 新增 6 个官方章节和术语表 | 仅本地 | 允许 | 允许（政策） | 不复用 | 保留 veterinary 标记 |
| additional_web | S09 Veterinary Surgery Online | 兽医教育 | 新增 7 个章节页 | 仅本地 | 允许 | 允许（政策） | 不复用 | 保留 veterinary 标记 |
| additional_web | S10、S11 | 消毒供应、临床教学 | 复用快照 | 仅本地 | 允许 | 允许（政策） | 不复用 | S10 为商业或聚合来源，需要佐证 |
| open_media | S13 Wikimedia Commons | 开放媒体库 | 复用 53 张 | 允许 | — | 按单个文件许可 | 开放许可 | 全部 pending |
| ophthalmic_education | S15 EyeRounds | 大学临床教学 | 索引页加 13 个托盘专题 | 允许（个人和教育用途） | 允许 | 允许（政策） | 只记录元数据，不下载 | 见下文 |
| textbook | T01 *A Concise Book on Surgical Instruments* | 教材 | 本地 PDF | 用户确认 | 用户确认 | 允许（政策） | 仅本地 | 版权归出版方 |
| textbook | T02 *Primary Surgery* 第 4 章 | 教材 | 本地 PDF | 用户确认 | 用户确认 | 允许（政策） | 仅本地 | 文件中没有许可声明 |
| textbook | T03 *Basics of Operative Surgery* 第 3 章 | 教材 | 本地 PDF | 用户确认 | 用户确认 | 允许（政策） | 仅本地 | 同上 |
| textbook | T04 Oxford（JNDSS）器械入门 | 大学临床教学 | 本地 PDF | 用户确认 | 用户确认 | 允许（政策） | 仅本地 | 同上 |
| textbook | T06 *Oral and Maxillofacial Surgery for the Clinician* | 教材，CC BY 4.0 | 本地 PDF | 允许 | 允许 | 允许 | 按图核查 | 版权页 PDF 第 4 页；第三方图片除外 |
| textbook | T08 *Mastering Endo-Laparoscopic and Thoracoscopic Surgery* | 教材，CC BY 4.0 | 本地 PDF | 允许 | 允许 | 允许 | 按图核查 | 版权页 PDF 第 5 页；第三方图片除外 |
| textbook | T09 APGO BCS Surgical Instruments | 专业协会教育 | 本地 PDF | 用户确认 | 用户确认 | 允许（政策） | 不复用 | ©2017 APGO |
| textbook | T10 *101 of Surgical Instruments* | 教材 | 没有本地文件 | — | — | — | — | `awaiting_local_file`；书目介绍页不当作正文 |
| manufacturer_catalog | T05 ELMED | 厂商图册 | 本地 PDF | 用户确认 | 用户确认 | 允许（政策） | 仅本地 | 功能检查知识单独存放 |
| manufacturer_catalog | T07 Karlmed | 厂商图册 | 本地 PDF | 用户确认 | 用户确认 | 允许（政策） | 仅本地 | 与 Shinva 链接是同一份文档，不重复下载、不重复计数 |

**EyeRounds 的许可审计（TOS.htm，2026-12-01）：**
- 条款允许"为个人或教育用途复制本站部分内容"，所以文本可以在本地或自托管抽取。
- 条款禁止用其图片建立图库，图片也只允许修改尺寸和亮度。因此图片只记录 URL、说明、所属条目和图片类型，不下载、不裁剪、不做 VLM 处理。
- 不允许用于营利，不允许再发布。

**三家厂商的条款审计（2026-12-01）：**

只读取了各厂商存档页面页脚链接的条款页。用项目自己的抓取器读取（遵守 robots.txt），快照存在 `data/kb_v2/raw/edu_M0*/`，记录在 `data/kb_v3/manifests/web_audit.jsonl`。

| 来源 | 读到的条款 | 关于 AI、数据挖掘、自动抓取 | 结论 |
|---|---|---|---|
| M01 Aesculap / B. Braun | Terms of Use 的知识产权条款：图片和信息受版权保护；商业用途的使用和复制需要事先书面许可。登录用户（My B. Braun）的条款只适用于登录用户，我们从未登录。 | 没有提到；三个域名的 robots.txt 都没有针对 AI 爬虫的规则；页面没有 TDM 保留标记 | 禁止商业用途；非商业研究没有明确规定 |
| M02 Sklar | "Terms & Conditions" 只是销售条款（价格、保修、账期、退货）；没有网站内容使用条款。页脚：版权所有。 | 没有提到；robots.txt 没有 AI 规则；没有 TDM 保留标记 | 只有版权声明 |
| M03 KLS Martin | Imprint 只有公司信息，没有链接使用条款。页脚：版权所有。图册 PDF（90-100-48-07）末页：版权所有。 | 没有提到；网站没有 robots.txt（HTTP 404）；没有 TDM 保留标记 | 只有版权声明 |

- **对抽取的影响：** 三家都没有明确禁止 AI 使用或数据挖掘，但都没有开放许可。许可结论记为 `unclear`；按你的 LLM 政策，第三方 LLM 为允许。
- **对 Text KB 的影响：** Text KB 用 qwen4-max（DashScope）抽取了这三家的 15,411 条事实，那时还没有这个闸门。条款里没有明确禁止，但也没有授权。是否具备合法依据（例如非商业科研用途），需要你或所在机构判断。

**图片的许可核查：**
- 两本 Springer 教材的图片逐张检查图注中的署名。本轮选中的章节里，没有发现标注为第三方的图片。
- **第三方端点试运行（DashScope，2026-12-01，按 LLM 政策，跨页修复后）：** 186 个分块放行 183 个，只拒绝 S05 的 3 个。
  - existing_web 27 块（S01–S04）；
  - additional_web 38 块；
  - textbook 72 块（T10 没有文件）；
  - manufacturer_catalog 33 块；
  - ophthalmic_education 13 块。

## 2. 网页资料补齐

**S08 和 S09 补齐的章节：**
- 链接都取自课程自己的目录：S08 来自 Lab 1 的索引页，S09 来自 Chapter 3 的目录。
- S08：Lab 1 Part 1–6，包括 Towel Clamps，外加 Glossary，共 494 个片段。
- S09：3.1 Needle Holders 到 3.6 Other Instruments，共 238 个片段。任务中列出的 `/tissue-forceps/` 和 `/hemostatic-forceps/` 经核实是 3.4 Forceps 下真实存在的子页面，也已纳入。
- 只解析每页的正文容器，章节目录行已剔除。
- 每个片段都带页面主题作为最顶层标题，所以不同页面的内容不会混进同一个分块。

**S15 EyeRounds 的 13 个托盘专题：**
- 解析出 430 个片段：76 条带说明的条目、352 条图片链接条目、2 张对照图说明。放大图与原图说明逐字相同的 34 条已去重，剩余 396 个分块。
- 从结构化说明中取出 10 个 "aka" 同义词和 7 个目录号。
- 430 张图片只记录元数据：全图 304 张（含 3 张张开状态）、特写或放大 115 张、多器械对照 5 张、托盘 6 张。

## 3. PDF 章节筛选（`reports/kb_v3/pdf_section_report.md`，本地）

**筛选方式：** 按文档实际的目录或标题确定章节，不只依赖任务中建议的页码。大型教材不会整本发给 LLM。

| 文档 | 方式 | 选中 | 剔除或单独存放 |
|---|---|---|---|
| T01 | 页范围 | PDF 第 4–24 页（第 1–4 章：器械组成、钳类、切割器械、牵开器） | 封面和目录（1–3）、第 5 章缝线与针（25–28）、参考文献 |
| T02 | 编号标题 | 4.2 手术刀、4.3 剪刀、4.4 镊钳、4.5 牵开器与拉钩、4.7 针与持针器 | 4.13 器械包：单独存放为 instrument_sets；缝线、引流、吻合器等其余 7 节剔除 |
| T03 | 页范围 | PDF 第 1–8 页（印刷页 20–27：器械正文与图注） | 针与缝线（第 9–11 页）；中英双语页眉已去除 |
| T04 | 页范围 | 全部 3 页（器械名称、描述和照片） | — |
| T05 | 页范围 | 第 5–9 页（剪、镊、环柄钳、止血钳、持针器）、第 12 页（刀柄与刀片） | 第 21–23 页清洗与检查：单独存放为 instrument_inspection，不作为静态图像属性；其余剔除 |
| T06 | 目录加结构检查 | 11.3.1 缝合器械、13.7 拔牙器械（第 277–288 页）、38.4.4.2 鼻骨截骨器械（候选，通过结构检查） | 另外 9 个候选（"Armamentarium"等）未通过结构检查，原因多为只列器械名或讲操作 |
| T07 | 页范围 | 第 4–55 页（显微、心血管、喉显微器械） | 封面和目录 |
| T08 | 目录加结构检查 | Instrumentations and Access Devices、Care and Handling of Laparoscopic Instrumentations、Equipment and Instruments（候选，通过） | 其余 29 个手术章节里的 "Instruments" 小节未通过结构检查 |
| T09 | 页范围 | 第 3 页（器械说明） | 第 7–11 页各操作步骤的器械清单：单独存放为 instrument_sets；教学流程、病例和考核剔除 |

**结构检查的标准：**
- 至少 120 个词；
- 每百词至少 2 个结构术语（handle、jaw、blade、joint、ratchet、curved 等）；
- 至少 3 个器械名词。

**每个分块保留的字段：**
- 来源和文档：source_id、document_id、segment_id；
- 位置：章节标题、PDF 物理页码、书内印刷页码；
- 内容：原文、content_hash；
- 权限：permission_status；
- 知识类别：器械正文、器械包、检查。

**图册版面解析：**
- **ELMED：** 按"SKU 列—描述列"同行配对；紧贴照片的 SKU 视为图片标签，不当作表格行；无法唯一配对的记为 ambiguous。英寸尺寸按分数斜杠正确换算，例如 5 1⁄2″ 为 139.7 mm。
- **Karlmed：** 每页是两页跨页，按半页分组。每组记录组标题、手柄或尖端等变体标签；每个 SKU 记录长度、角度、尖端代码和工作端长度。整张照片只关联到"本组 SKU"，不硬性指定到某一个 SKU。

## 4. LLM 抽取（沿用第二阶段的四阶段流程）

**流程：** 继续使用第二阶段的接口和四个阶段，只做向后兼容的扩展。
- **接口：** `kb_v2/llm_extract.py` 加 OpenAI 兼容客户端，带缓存、断点续跑和权限闸门。
- **Prompt：** `prompts/kb_v3_llm_facts_v2.txt`。v1 的 prompt 和 schema 保留不变，仍是第二阶段的默认版本。
- **Schema：** `configs/kb_v3/llm_schema_v2.yaml`，共 34 个属性。在 v1 基础上新增：整体形态、指环数量、轴结构、绝缘、刃轴比、钳口或刀刃相对宽度、轴径、工作端长度；枚举值只扩充，不删改。

**校验规则：**
- 适用范围分六类：type_invariant、type_typical、variant_specific、product_specific、sku_specific、unknown。
  - 只有原文含有"all/always/every"等全称措辞时，才允许标为 invariant；
  - 厂商图册的陈述一律降为产品级。
- 同义词关系增加了 product_name 和 design_modifier 两类。
- 新增产品输出：SKU 必须在原文引文中逐字出现。
- 新增器械包输出。
- 观测说明增加视角和"证据不足条件"两项。
- 每个请求附带领域说明：
  - 兽医来源只抽取通用器械的结构，不抽取动物解剖、兽医专用器械和操作；
  - 图册陈述按产品级记录；
  - 器械包和检查内容单独处理。

**试运行规模（自托管端点，本机试运行，没有实际调用）：**

| 来源组 | 来源 | 分块 | 估算输入 token（含系统 prompt） |
|---|---|---|---|
| existing_web | S01–S05 | 30 | 约 8.7 万 |
| additional_web | S08–S11 | 38 | 约 11.5 万 |
| textbook | T01–T04、T06、T08、T09（T10 被拒绝） | 72 | 约 18.7 万 |
| manufacturer_catalog | T05、T07 | 33 | 约 7.9 万 |
| ophthalmic_education | S15 | 13 | 约 3.8 万 |

核验阶段对每条通过校验的事实再调用一次模型。

**分块修复（2026-12-01，qwen4-max 试抽后）：**

试抽发现，部分 PDF 的每一行都是一个独立文本块，引文因此只能引用一行。例如 "not be present (e.g. cheatle's forcep, …)" 丢了主语 "Catch or Ratchet"，核验结果只能是 unclear。修复内容：
- **段落合并：** 同一页、同一栏、字号相同、行距不超过 0.8 倍行高、下一行不是新的列表项（I.、a)、1.、•），这样的连续行合并为一个分块，上限 1,500 字符。
  - 句子以逗号结尾，或下一行以小写字母开头时，多行文本块也会接上，可以跨栏，也可以跨页（见下文第二轮试抽后的修复）。
  - 厂商图册的产品行不合并。
  - 页脚 "Page | N" 去掉。
  - 结果：T01 从 222 个分块降为 130 个，引文成为整句或整个列表项。
- **小标题写进分块文本：** 每个小标题以 "## " 行写在它所覆盖的分块前面，并在 prompt 中说明。
  - "Uses:"、"Parts:" 等通用小标题不再替换器械名，例如 "BABCOCK FORCEP > Uses:"。
  - 分块文字已经包含小标题最后一级时，只写上级标题。
  - 解决的问题：同一页里多个器械的部件和用途不会再混在一起。
- **图片按章节页码读取：** 读取所选章节的全部页面，只有照片、没有正文的页面也会读到。图片仍为 362 张，与修复前一致。
- **泛称实体单独拒绝：** "surgical instrument"、"surgical instrument having finger bows" 这类名称记入 rejected，原因为 `generic_entity`，不再进入审核页。
- **补充家族级泛称：** hemostat(s)、artery forceps、swab holding forceps、tissue holding forceps、vascular clamps。只映射到家族，不映射到具体类型。towel clamps 原本映射到库内类型，所以不加入。
- **EyeRounds 放大图说明去重。**
- **对已有结果的影响：** 两个 release 的指标与修复前完全一致，只有规则基线的未解决映射从 805 降到 802。图册产品行没有变化。
- **对服务器的影响：** 分块变了，缓存键也随之改变。服务器需要重新同步分块文件，试抽要用新的版本名。

**第二轮试抽后的修复（2026-12-01，`v3_pilot2_textbook_qwen4max`，T01 前 3 个分块）：**

试抽结果正常：引文都是整句或整个列表项；cheatle's forcep 那句核验为 supported（修复前为 unclear）；"surgical instrument" 记为 `generic_entity`；Hemostats、swab holding forceps 等映射到家族。Bulldog、Doyen、Payr、cheatle's、sinus forceps 不在 94 类分类表里，保持未映射，进入审核页。还剩两个 PDF 文本问题：
- **跨页断句：** 段落在页末断开时，前后两半成了两个分块。共 8 处：T01 3 处、T03 3 处、T08 2 处。例如 T03 第 4 页末是 "Smooth"，第 5 页开头是 "forceps are used to hold viscera …"；T01 的 "Pivot joint (eg. Scissors) where as in" | "box type of joint …"。
  - 修复：上一页的最后一块没有句末标点、下一页的第一块以小写字母开头时，两段接成一个分块。厂商图册不跨页合并。
  - 定位：分块按第一部分定位（`page`、`bbox`）。`locator` 追加 `continued_page`/`continued_bbox`，并增加字段 `continued_on`。
- **软连字符：** T08 的行末断词用软连字符（U+00AD），共 111 处，出现在 57 个分块中，文字成了 `sub\u00ad sequently`、`dam\u00ad aged`。器械名一旦被这样断开，模型写出的完整名称就和原文对不上。
  - 修复：软连字符连同其后的换行一起去掉。T06 有 4 处，同样处理。
  - T08 原有 9 个只含软连字符或页码的空块，也随之去掉。
- **结果：**
  - 分块 2,409 → 2,392（T01 130 → 127，T08 102 → 93），LLM 分块 188 → 186，textbook 74 → 72。
  - pre-LLM 版本完全不变。
  - 规则基线多出 2 条事实（1 条 pending claim）：T03 "Smooth forceps are used to hold viscera …"（standard_dressing_forceps，holding），以及 T01 的 "Blade no. 11 can also be used to incise …"。94 类和 313 对的指标没有变化。

**qwen4-max 全量运行（DashScope 第三方端点）：**
- **首轮：** 版本 `v3_<group>_qwen4max`，2026-12-01，`max_output_tokens` 8,192。
- **重跑：** 版本 `v3_<group>_qwen4max_r1`，2026-12-02，上限 32,768，只含首轮没有成功的 25 个分块。

下表为两轮合计，括号内为重跑部分。

| 来源组 | 分块 | 成功 | 事实 | 拒绝 | 核验 supported / unclear / not_supported |
|---|---|---|---|---|---|
| existing_web | 27 | 27（4） | 527（210） | 20（6） | 396 / 131 / 17 |
| additional_web | 38 | 38（4） | 604（179） | 19（7） | 476 / 128 / 17 |
| textbook | 72 | 72（7） | 861（399） | 38（12） | 731 / 130 / 34 |
| manufacturer_catalog | 33 | 33（1） | 181（23） | 11（1） | 168 / 13 / 10 |
| ophthalmic_education | 13 | 13（9） | 518（444） | 24（18） | 500 / 18 / 24 |
| 合计 | 183 | 183（25） | 2,691（1,255） | 112（44） | 2,271 / 420 / 102 |

- **调用量：**
  - 首轮 1,610 次（抽取 183 次，其余为逐条核验）：输入约 79.3 万 token，输出约 87.5 万 token，其中推理 58.8 万；
  - 重跑 1,324 次：输入约 37.0 万 token，输出约 57.3 万 token，其中推理 35.5 万。
- **首轮输出不完整的原因：** qwen4-max 是推理模型，推理 token 也计入 `max_output_tokens`。
  - 25 个失败分块的输出都正好是 8,192 token：20 个答案在 JSON 中途被截断，5 个推理就用完了上限，答案为空。
  - 眼科组 13 块中 9 块失败。这一组是 EyeRounds 的托盘清单，每个托盘有几十件器械。
  - **处理：** 新增 `--retry-failed-from <版本>`，只重跑该版本中没有抽取成功的分块，写入新版本 `_r1`。已完成的版本不变，发布时两个版本一起列入（第 8 节）。
  - **重跑结果：** 25 个分块全部成功。单次抽取输出 7,590–26,496 token，其中 6 个超过 16,384，所以上限需要 32,768。
- **质量核查（首轮）：** 人工阅读了两部分：每组随机 9 条已映射到库内类型的视觉事实（共 45 条），以及全部 129 个"实体 → 类型"映射。
  - **事实与原句是否一致：**
    - 39/45 完全一致；
    - 1 条把 "longitudinal grooves" 记为 serrated（核验结果为 unclear，已是待审核）；
    - 1 条把托盘清单中单件器械的规格记成了类型典型值；
    - 其余 5 条都错在类型映射，见下一项。
  - **类型映射：** 129 个映射中有 3 类错误。原因相同：分类表规则的 require / exclude 是对"名称 + 标题路径"判断的，标题满足了规则。
    - T06（口腔颌面外科）的牙挺（Coupland、Cryer、Warwick James、Apexo、cross bar、straight elevator）被映射为 `periosteal_elevator`，涉及 39 条事实。分类表本来已排除 tooth / dental / root 挺子，但这些名称和标题里都没有 "dental"。原文写的是 "Luxation of maxillary and mandibular teeth"。
    - S15 的 "Spatula, cyclodialysis, double-ended Castroviejo" 被映射为 `castroviejo_scissors`，因为托盘标题里有 scissors。
    - S15 的 "Scissor, eye angular probe points" 被映射为 `surgical_probe`。
    - 以下映射符合分类表本身的定义（规则里写明了 wire twist、rongeur、mcpherson），保持不变："wire twisters" → `wire_cutting_pliers`、"Kerrison rongeurs" → `bone_rongeur`、"Pierse tying forceps with McPherson handle" → `mcpherson_tying_forceps`。
  - **来源本身的错误：** S08（WCVM 毛巾钳页面）在 Backhaus 标题下逐字重复了 Edna / Lorna 毛巾钳的四条要点，例如 "multiple blunted teeth"、"without perforating drape"，与 Backhaus 的穿透性尖端相反。原始 HTML 本身就是这样，不是解析错误。
- **质量核查（重跑部分）：** 随机抽取 40 条视觉事实（教材 10 条、S15 12 条、两个网页组各 9 条），并阅读了重跑中新出现的全部"实体 → 类型"映射（涉及约 75 个类型）。
  - **事实与原句是否一致：** 40 条都一致。
  - **适用范围：** S15 的 12 条中有 9 条把单件托盘器械名称中的规格记成了类型典型值，例如 "19 Gage Curved Lacrymal Cannula" → 弯。
    - S15 是 EyeRounds 的托盘清单：每个条目是一件带目录号的产品，396 个分段中只有 41 个在器械名之外还有说明。
    - T02 的设备清单行后面大多跟着描述性句子，属于教材的类型描述，问题不大。个别只有规格的产品行（如 Volkmann 耙 "sharp, 4 prong, 220mm"）留给审核。
  - **类型映射：** 新发现 3 处错误：
    - T02 的 "Lane's tissue forceps"（有齿组织钳）被映射为 `bone_holding_forceps`，因为分类表按 "lane … forceps" 匹配；
    - S15 的 "Utility (Eye Angled Blades Probe Points)" 和 "Bowman Probes" 被映射为 `surgical_probe`。前者是 Scissors 标题下的探针头剪，名称里没有 scissors；后者是泪道探针，分类表排除了 lacrimal，但 S15 拼作 "Lachrymal"；
    - S15 的 "Dean Periosteotome" 同时匹配到 `osteotome`。它的状态为 ambiguous，本来就不进入类型记录。
    - 核对后正确的映射：S03 的 "Kelly"（Kelly 拉钩）、"St Mark's hospital"（St Mark's 拉钩），T02 的 "malleable copper"（可塑铜拉钩）。
  - **取值名称不一致：** KB v3 schema（`configs/kb_v3/llm_schema_v2.yaml`）给 working_end_type 新增了 hook、tine、cutting_edge、beak 等取值，而 KB v1 把 Graefe 肌肉钩、虹膜钩的工作端记为 prong。
    - 按原有比较规则，这些取值会被当成差异或冲突。Graefe 肌肉钩与皮肤钩、虹膜钩与皮肤钩（prong 与 hook）、骨咬钳与骨凿（cutting_edge 与 blade）因此被误判为可区分，骨咬钳还多出 1 处冲突。
    - 首轮结果中新增的"骨咬钳与骨凿"也属于这种情况。
    - serration_coverage 的 partial 与 half_of_jaw 也一样，只是粗细不同，此前在 Kelly 上被判为冲突。
- **修正方式：** 都在生成发布版本时处理。已存储的抽取结果和 `configs/taxonomy.yaml`（benchmark 使用）不改动。
  - **发布守卫 `configs/kb_v3/release_guards.yaml`（v2）：**
    - **类型映射守卫：** 按实体自己的名称判断，原映射记在 `mapping_guard`；去掉后没有类型的实体进入未解决列表。
      - T06 的挺子名称不含 periost / raspator 时，去掉 `periosteal_elevator`；
      - `castroviejo_scissors` 要求名称含 scissor；
      - 名称含 scissor、probe point、Bowman 或 lachrymal 时，去掉 `surgical_probe`；
      - 名称含 tissue 时，去掉 `bone_holding_forceps`；
      - 名称含 periost 时，去掉 `osteotome`。
    - **来源勘误：** 上述 4 个 S08 分块的事实保持待审核，原因记在 `source_erratum`，不删除。
    - **适用范围规则：** S15 的类型典型（或类型不变）值改为 product_specific，原值记在 `scope_guard`。这与厂商图册的规则相同：单个产品的属性不升为类型属性。同一器械列出多个规格时，保持 variant_specific。
  - **取值兼容：** `fusion.COMPATIBLE_V3` 规定以下取值互相兼容：
    - working_end_type：hook、prong、tine 互相兼容；cutting_edge 与 blade、cutting_edge 与 jaws、beak 与 jaws 兼容；
    - serration_coverage：partial 与 half_of_jaw 兼容。
    - 兼容的取值既不算类型差异，也不算冲突。这张表通过 `kb_v2.build` 的可选参数传入，KB v2 的默认行为不变。
  - **作用范围：**
    - qwen4max 发布版本：
      - 类型映射：65 条事实、8 条对比、25 个实体、4 个产品；
      - 勘误：5 条事实；
      - 适用范围：414 条事实。
    - 规则基线：
      - 类型映射：8 条事实、20 个实体；
      - 适用范围：237 条事实（规则词表处理 S15 时同样记成了类型典型）。
    - pre-LLM 版本：9 个 EyeRounds 实体，claim 数不变。
- **冲突：** 30 处（pre-LLM 为 2 处）。
  - 11 处是取值不同的来源分歧，例如：
    - Mixter 的锯齿方向：KB v1 为纵向，S09 为横向；
    - Babcock 有齿与无齿：KB v1 为有齿，S11、T02 为无齿；
    - Bonney 有齿与无齿：T02 写 "without teeth"；
    - Kelly/Crile 的 "heavier"：S08 是相对说法，模型记成了绝对值；
    - 海绵钳有无棘轮：T02 器械包清单写 "without ratchets"。
  - 18 处是自由文本的措辞不同，例如 Mosquito 的 "a small length forceps" 与 "the smallest clamps"。自由文本不参与类型区分，只会增加审核量。
  - 1 处是产品级取值：S15 同时列了带锁和不带锁的 Castroviejo 缝合镊。KB v2 的 `build.py` 在判断"有/无"冲突时不区分适用范围，这里没有改动。
- **审核页：** 共 2,975 个任务（pre-LLM 为 1,472 个），任务类型见第 7 节。没有 SKU 的 LLM 产品（例如 S01 中只提到商品名的能量器械）此前会导致审核页生成失败，已修正。
- **服务器上的 KB v1 哈希：**
  - 运行记录中的 KB v1 哈希来自服务器副本：128 个文件，`602e32f7…`；Mac 上是 133 个文件，`7ffc2306…`。
  - KB v1 数据不在 git 中，服务器副本少 5 个文件。
  - LLM 抽取只读 `configs/` 中的分类表和词表，不读 KB v1，所以不影响抽取结果。

## 5. 知识融合（`src/surgir_kb/kb_v3/fusion.py`）

**输入：** KB v1（经 `kb_v2.build`）、KB v2 规则事实、各来源组的 LLM 版本、结构化解析结果（图册 SKU 行、EyeRounds 条目），以及统一图片清单。发布时先应用 `configs/kb_v3/release_guards.yaml`（类型映射守卫、来源勘误和适用范围规则，第 4 节），再融合。

**融合规则：**
- **去重：** 同一个"类型、属性、取值、有无、范围"只算一条 claim。所有陈述它的事实都作为证据；独立支持按不同来源计数，不按抽取方法计数。知识增量按 claim 计算。
- **佐证：** 兽医来源或商业聚合来源的事实，需要人用专业来源或 KB v1 佐证。未获佐证的事实保持 pending，并且不能用来反驳。
- **产品不推广到类型：** 图册产品事实一律是 sku_specific。只有当同一类型至少 2 个产品取值不同时，才记为 variant_specific，并写明依据。单个产品的属性永远不会升为类型典型属性。
- **冲突：** 冲突两侧连同各自来源都保留，生成待审核记录；不按最后写入覆盖，也不按多数票决定。ratchet 或 locking_catch 与泛称 locking 视为兼容，不算冲突。
- **取值兼容：** KB v3 schema 新增的取值如果与 KB v1 / KB v2 的已有取值指同一事物，就视为兼容（`fusion.COMPATIBLE_V3`）。例如 hook 与 prong、cutting_edge 与 blade、partial 与 half_of_jaw。兼容的取值不算差异，也不算冲突。
- **自由文本不判差异：** LLM 或规则产生的自由文本取值永远不作为两类器械之间的差异，只有 KB v1 的规范化编码可以。
- **人工确认：** 审核决定按 claim 统一应用到它的全部事实上。只有审核日志中的接受决定才产生 human_verified。

**发布版本：** 每个版本写入 `data/kb_v3/releases/<name>/`，被替换的 manifest 保存在 `_history/`。manifest 记录以下字段：
- kb_version、base_kb_hash、source_ids、components；
- extraction_model、model_config、extraction_prompt_version、schema_version；
- source_permission_hash、artifact_hashes、git_commit、build_timestamp；
- `default_for_experiments: false`。

## 6. 知识质量评价（固定 94 类，313 个同家族类型对）

每格写作"来源支持 / 含待审核"。
- **来源支持：** KB v1、人工确认、LLM 核验通过，或者有原句直接支持且已获必要佐证。
- **含待审核：** 在来源支持的基础上，再加上待审核的值。

| 指标 | KB v1 | KB v2 rules_v1 | KB v2 rules_plus_new | KB v3 pre-LLM | 规则基线（新来源） | KB v3 qwen4-max |
|---|---|---|---|---|---|---|
| 1 有视觉属性的类型 | 64 | 66 / 68 | 66 / 68 | 66 / 68 | 66 / 69 | 71 / 79 |
| 2 有宏观结构知识的类型 | 34 | 36 / 37 | 36 / 37 | 36 / 37 | 36 / 39 | 46 / 58 |
| 3 有中等粒度几何知识的类型 | 62 | 63 / 64 | 63 / 64 | 63 / 64 | 63 / 64 | 67 / 76 |
| 4 有相对形态知识的类型 | 16 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 22 | 22 / 24 |
| 5 有明确适用范围的类型属性值 | 378 | 413 / 431 | 413 / 435 | 425 / 447 | 466 / 523 | 568 / 818 |
| 6 有直接对比的类型；类型对 | 0；0 | 3；0 | 3；0 | 3；0 | 4；1 | 23；11 |
| 7 有推导对比的类型；类型对 | 34；31 | 34/36；36/40 | 34/36；36/40 | 34/36；36/40 | 34/39；36/42 | 38/43；42/47 |
| 8 可由宏观或中等粒度区分的同家族对 | 14 | 18 / 18 | 18 / 18 | 18 / 18 | 18 / 20 | 22 / 30 |
| 8b 可区分的同家族对（任意粒度） | 31 | 36 / 40 | 36 / 40 | 36 / 40 | 36 / 42 | 42 / 47 |
| 9 只能靠细节或微观区分的对 | 17 | 18 / 22 | 18 / 22 | 18 / 22 | 18 / 22 | 20 / 17 |
| 10 没有可用判别知识的对 | 282 | 277 / 273 | 277 / 273 | 277 / 273 | 277 / 271 | 271 / 266 |
| 有相对形态差异的对 | 2 | 7 / 7 | 7 / 7 | 7 / 7 | 7 / 9 | 7 / 9 |
| 11 有来源支持的观测要求（已映射类型） | 0 | 0 | 0 | 0 | 0 | 5 |
| 12 新增参考图候选 | — | — | — | 845 | 845 | 同左，另加 LLM 的图文关联 |
| 13 知识冲突（库内类型） | — | 1 | 2 | 2 | 2 | 29 |
| 14 未解决的类型映射（实体；产品组） | — | — | — | 333；41 | 820；41 | 842；61 |
| 15 库内视觉 claim（KB v1 / 来源支持 / 待审核 / 人工确认） | 378 / – / – / 0 | — | — | 378 / 47 / 22 / 0 | 378 / 88 / 57 / 0 | 378 / 190（其中 LLM 核验 154）/ 250 / 0 |

- 规则基线和 KB v3 两列都已应用发布守卫 v2 和取值兼容（第 4 节）。规则基线的 1–4 行比上一版低，是因为 S15 适用范围规则把规则词表从托盘条目中得到的类型典型值降为产品级。
- 第 6 行的直接对比按出现次数统计，不区分审核状态；KB v3 的 23 个类型、11 个类型对目前都是待审核。

**与已有指标的核对：** KB v1 可区分 31/313；KB v2 规则版来源支持 36/313，含待审核 40/313；不只依赖细节或微观属性的可区分对 18/313。这些数字在同一套计算方式下全部复现。

**KB v3 qwen4-max 的解读（与 KB v3 pre-LLM 相比）：**
- **宏观或中等粒度可区分的对：** 来源支持 18 → 22。
  - 新增 6 对：
    - Czerny 拉钩分别与 Deaver、Kocher、Langenbeck、Volkmann 耙（ends：T02 的 "double-ended"，KB v1 为单头）；
    - Hohmann 拉钩与 Volkmann 耙（working_end_type：S09 的 Hohmann 为 blade，KB v1 的 Volkmann 为 prong）；
    - Allis 与 Babcock（原来只能靠细节区分，现在多了 working_end_type 的宏观差异）。
  - 失去 2 对：骨咬钳、骨凿分别与钢丝钳。新增的成角变体（T06 的成角骨凿，S15 的 Kerrison / Stille 成角咬骨钳，均为 variant_specific）与钢丝钳的 angled 重叠。
- **任意粒度可区分的对：** 来源支持 36 → 42。在上面 6 对之外（Allis 与 Babcock 此前已可区分，不计入新增），还新增 Adson、Bonney、DeBakey 分别与标准敷料镊（jaw_surface：T03 的 "smooth"）；失去的 2 对同上。
- **含待审核口径：** 可区分对 40 → 47，宏观或中等粒度 18 → 30。新增的宏观或中等粒度对还有：
  - Balfour 与 Weitlaner、Gelpi 与 Weitlaner（S09）；
  - 骨切割钳与骨把持钳、骨把持钳与骨凿（S09 的 blade 与 jaws）；
  - Castroviejo 持针器、Barraquer 持针器分别与 Mayo-Hegar（pattern_weight：S09 的 Mayo-Hegar 为 heavy）；
  - Czerny 与 Senn（prong_count：T02 为 2，KB v1 为 3）；
  - 标准手术剪与拆线剪（working_end_curvature，S04）。
  - 另外失去 3 对：S09 的 Mixter "transversely serrated jaws" 与 KB v1 的纵向记录冲突，使 Mixter 与 Crile、Kocher、Rochester-Pean 不再可区分。这是指标定义的结果（比较取值集合），审核时决定取舍。
- **直接对比：** 11 个库内类型对，都已对照原文核对，表述属实。
  - 9 个是可见的形态差异：
    - Kelly 与 Crile 的横纹覆盖范围；
    - Mayo-Hegar 与 Olsen-Hegar 的剪线刃；
    - Allis 与 Babcock（T02："bowed jaws with a gap"）；
    - Kocher 分别与 Allis、Babcock（T02：Kocher 更粗壮，末端有齿）；
    - Kelly、Crile 分别与 Mosquito 的大小；
    - Gelpi 与 Weitlaner 的尖端与齿；
    - Senn 与 Volkmann 耙的宽度。
  - 2 个只讲用途：Czerny 与 Langenbeck（"more versatile"）、Mayo 与 Metzenbaum。
- **增量集中在少数几种结构差异上：** 单头与双头、blade 与 prong、轻重（pattern_weight）。313 对中仍有 271 对（含待审核 266 对）没有可用的判别知识。
- **各来源组的新增 claim（库内类型，相对 KB v1 和 KB v2 规则版）：**

| 来源组 | claim | 新增 | 新增：宏观 / 中等 / 细节 / 微观 | LLM 核验 / 来源支持 / 待审核 |
|---|---|---|---|---|
| additional_web | 161 | 120 | 48 / 40 / 26 / 6 | 26 / 4 / 131 |
| textbook | 75 | 58 | 17 / 23 / 15 / 3 | 42 / 1 / 32 |
| existing_web | 119 | 56 | 31 / 11 / 13 / 1 | 48 / 22 / 49 |
| manufacturer_catalog | 7 | 3 | 0 / 0 / 3 / 0 | 1 / 6 / 0 |
| ophthalmic_education | 5 | 3 | 0 / 3 / 0 / 0 | 4 / 0 / 1 |

  - **按来源：** S09 新增 82、S08 37、S03 29、T02 27、S02 16、T03 11、S11 10、T01 9、T06 8、S04 6、S01 5、T04 4、S15 3、T07 3；S05 和 T05 为 0。
  - 眼科组（S15）重跑后抽取了 518 条事实，但按适用范围规则，托盘条目都是产品级，所以类型级的新增只有 3 条。这些产品级知识保留在发布版本中（产品、变体），可供审核和以后的产品级用途。

**规则基线中各来源的新增 claim（相对 KB v1 和 KB v2 规则版，只作基线）：**
- S08：9 条；
- S09：5 条；
- T03、T04、T07：各 2–3 条；
- S15：0 条（应用适用范围规则前为 12 条）；
- 其余来源：0 条。

**新增图片候选的统计：**

| 类别 | 数量 | 说明 |
|---|---|---|
| 全器械图 | 585 | 照片 570、示意图 12、张开状态 3 |
| 局部或特写 | 233 | |
| 多器械对照 | 20 | |
| 托盘 | 6 | |
| 技术图 | 1 | |
| 本地已保存 | 362 | 文档图片 |
| 只有元数据 | 430 | EyeRounds |
| Commons 开放许可 | 53 | |
| 身份明确、属于库内类型、许可允许本地保存、且未复用于多个类型 | 66 | |
| 重复 | 2 | |
| 同一图片关联多个类型 | 1 | |

所有图片都是 pending、未激活。

**PDF 图片的保存方式（2026-12-01 修正）：**
- **跳过单色图层：** 底图只有一种颜色、透明度遮罩只是模糊边缘的图层（照片下的投影和边框）不作为图片候选。例如 T01 每张照片下都有一层纯黑 RGB 加柔边遮罩的阴影，共 18 张。遮罩边缘锐利的单色线稿会保留。
- **跳过小图标：** 页面上两边都小于 40 pt 的图片视为图标。包括 Springer 的 "Check for updates" 角标，以及 T05 的国旗徽标（6 处，同一张图）。
- **应用透明度遮罩：** 带遮罩的图片（T04 18 张、T05 4 张、T07 184 张、T01 1 张）按页面效果合成到白底上，以 PNG 保存。此前只保存底图，透明区域显示为黑色。
- **按页面方向保存：** 页面上旋转或镜像放置的图片按页面方向保存，同样为 PNG。
  - 旋转 90°：T01 4 张、T05 7 张、T07 31 张；
  - 转置或镜像：T07 7 张。
  - T07 有 40 张在页面上倾斜 22°–132°，不是 90° 的整数倍，保留原图方向，并记为 `placement_on_page: skewed`。
- **溯源字段：** `original_image_hash` 和 `image_id` 仍取自 PDF 内嵌的原始字节，所以已有的审核记录不受影响。另外记录 `placement_on_page`、`soft_mask` 和 `stored_file_hash`。
- **核对结果：** 逐张把保存的图片和页面渲染对比，非倾斜图片的平均像素差中位数为 2.7（0–255）。所有旋转或镜像的图片都和页面方向一致。
- **仍需人工排除：** T07 第 10 页等宣传页上的叠放构图（器械投影、背景层），没有关联产品，记为 page_level_unassociated，留给审核时排除。

## 7. 人工审核

**生成审核页：** `--stage review-queue --name <release>` 生成 `reports/kb_v3/kb_v3_review_queue_<release>.html`（只在本地，含原文和图片）。

| 任务类型 | pre-LLM | qwen4-max |
|---|---|---|
| 类型映射 | 466 | 989 |
| 同义词 | 15 | 308 |
| claim | 69 | 440 |
| 直接对比 | 12 | 117 |
| 冲突 | 2 | 30 |
| 产品组 | 75 | 258 |
| 产品图片 | 145 | 145 |
| 其他图片 | 688 | 688 |
| 合计 | 1,472 | 2,975 |

**建议的审核顺序（qwen4-max）：**
1. 30 处冲突，尤其是改变可区分对的 Mixter 锯齿方向，以及 Babcock、Bonney 的有齿与无齿；
2. 新增可区分对所依赖的 claim，例如 Czerny 的 "double-ended"、Hohmann 的 blade、T03 的 smooth 敷料镊；
3. 11 个库内类型对的直接对比；
4. 类型映射，从涉及库内类型的开始。

**页面内容：** 每个任务显示：
- 同一类型、同一属性的 KB v1 原值，以及新增值；
- 来源、原句、PDF 页码或网页章节；
- 适用范围和证据层级；
- 图片，仅在许可允许本地显示时展示。

**去重：** 等价的知识只建一个任务，任务 ID 在各个版本之间保持稳定：
- claim、同义词：按标签和别名；
- 类型映射：按来源和标签；
- 产品组：按厂商和组名；
- 图片：按原图哈希。

**应用决定：** 审核结果导出后，用 `python scripts/build_kb_v2.py --stage apply-reviews --file <json>` 写入同一份审核日志，再重新生成发布版本即可生效。系统不会自动产生 human_verified。

## 8. 在 GPU 服务器上运行 LLM 抽取

**分工：**
- **服务器：** 只做 LLM 抽取。
- **Mac：** 生成发布版本、做评价和审核。这些步骤需要 KB v1 数据、固定的 94 类列表和图片，它们都在 Mac 上。

`<SERVER>`、`<REPO>`、`<MODEL_DIR>` 需要替换成实际值。

**需要同步到服务器的文件（只有这些；不需要 PDF，也不需要图片）：**
1. `data/kb_v2/derived/segments.jsonl`（S01–S05）
2. `data/kb_v2/derived_phase2/segments.jsonl`（S10、S11）
3. `data/kb_v3/derived/web/segments.jsonl`（S08、S09 各章节，S15）
4. `data/kb_v2/derived_local/T01 … T09/segments.jsonl`（本地文档中选中的章节）
5. `configs/kb_v2/source_permissions.local.yaml`（你的权限依据，git 已忽略）

```bash
# 1) 服务器：同步代码（先 git status，确认没有未提交的修改）
cd <REPO> && git status && git pull --ff-only origin kb/text-knowledge-base && pip install -e .
```

```bash
# 2) Mac（在仓库根目录执行）：传输上面 5 类文件
rsync -avR data/kb_v2/derived/segments.jsonl data/kb_v2/derived_phase2/segments.jsonl data/kb_v3/derived/web/segments.jsonl data/kb_v2/derived_local configs/kb_v2/source_permissions.local.yaml <SERVER>:<REPO>/
```

```bash
# 3) 服务器：在单独的 conda 环境里用 vLLM 启动自托管服务（不影响 benchmark 环境），指定卡 2
CUDA_VISIBLE_DEVICES=2 nohup vllm serve <MODEL_DIR> --served-model-name kb-extractor --host 127.0.0.1 --port 8000 --max-model-len 32768 > logs/vllm_kb.log 2>&1 &
curl -s http://127.0.0.1:8000/v1/models
```

```bash
# 4) 服务器：模型 API 配置。在配置文件中修改：
#    model_name: kb-extractor
#    extra_body: {"chat_template_kwargs": {"enable_thinking": false}}
#    如果出现 invalid_json，可把 max_output_tokens 调到 8192
cp configs/kb_v2/llm_extraction.example.yaml configs/kb_v2/llm_extraction.local.yaml
export KB_V2_LLM_API_KEY=EMPTY
```

```bash
# 5) 权限检查（试运行，不调用模型）：每个组应显示 endpoint_class self_hosted；只有 T10 被拒绝
for g in existing_web additional_web textbook manufacturer_catalog ophthalmic_education; do python scripts/build_kb_v3.py --stage llm-extract --group $g --llm-config configs/kb_v2/llm_extraction.local.yaml | head -40; done
```

```bash
# 6) Pilot：小规模真实抽取
python scripts/build_kb_v3.py --stage llm-extract --group textbook --llm-config configs/kb_v2/llm_extraction.local.yaml --limit 3 --execute --output-version v3_pilot_textbook
python scripts/build_kb_v3.py --stage llm-extract --group manufacturer_catalog --llm-config configs/kb_v2/llm_extraction.local.yaml --limit 2 --execute --output-version v3_pilot_catalog
```

Pilot 跑完后，打开 `data/kb_v2/llm/v3_pilot_*/` 下的 `run_manifest.json`、`facts.jsonl`、`rejected.jsonl`、`products.jsonl`，检查以下几项：
- 器械身份是否映射对了；
- 适用范围是否合理（图册的陈述应为产品级）；
- 引文是否逐字来自原文；
- invalid_json 的数量；
- 有没有明显漏抽。

```bash
# 7) 全量抽取（后台），五个来源组依次运行，结果写到 data/kb_v2/llm/v3_<group>/
nohup sh -c 'for g in existing_web additional_web textbook manufacturer_catalog ophthalmic_education; do python scripts/build_kb_v3.py --stage llm-extract --group $g --llm-config configs/kb_v2/llm_extraction.local.yaml --execute || exit 1; done' > logs/kb_v3_llm.log 2>&1 &
```

```bash
# 8) 断点续跑：已完成的组（有 run_manifest.json）跳过；中断的组从响应缓存继续
nohup sh -c 'for g in existing_web additional_web textbook manufacturer_catalog ophthalmic_education; do [ -f data/kb_v2/llm/v3_$g/run_manifest.json ] && continue; python scripts/build_kb_v3.py --stage llm-extract --group $g --llm-config configs/kb_v2/llm_extraction.local.yaml --execute || exit 1; done' > logs/kb_v3_llm_resume.log 2>&1 &
```

```bash
# 9) Mac：把结果同步回来（不取缓存）
rsync -av --exclude cache/ <SERVER>:<REPO>/data/kb_v2/llm/ data/kb_v2/llm/
```

```bash
# 10) Mac：生成 KB v3 发布版本
python scripts/build_kb_v3.py --stage release --name kb_v3 --llm v3_existing_web,v3_additional_web,v3_textbook,v3_manufacturer_catalog,v3_ophthalmic_education
```

```bash
# 11) Mac：知识覆盖评价（KB v1 / v2 / v3，各来源组和各来源的贡献）
python scripts/build_kb_v3.py --stage compare
```

```bash
# 12) Mac：生成人工审核页
python scripts/build_kb_v3.py --stage review-queue --name kb_v3
```

**用 qwen4-max（DashScope）时：**
- **配置：** 由 `llm_extraction.example.yaml` 改出 `configs/kb_v2/llm_extraction.qwen4max.local.yaml`：`extraction_backend: third_party`，`base_url` 指向 DashScope，`model_name: qwen4-max`。API key 只通过环境变量 `KB_V2_LLM_API_KEY` 读取。
- **上限要给推理留出空间：** 推理 token 计入 `max_output_tokens`。8,192 时有 25/183 个分块输出不完整。重跑用 32,768，接口接受，25 块全部成功。单块最多用了 26,496 token，有 6 块超过 16,384，所以 16,384 不够。
- **只重跑没有抽取成功的分块：** 已完成的版本不会被覆盖，结果写入新版本 `_r1`：
  ```bash
  sed 's#max_output_tokens: 8192#max_output_tokens: 32768#' configs/kb_v2/llm_extraction.qwen4max.local.yaml > configs/kb_v2/llm_extraction.qwen4max32k.local.yaml
  nohup sh -c 'for g in existing_web additional_web textbook manufacturer_catalog ophthalmic_education; do [ -f data/kb_v2/llm/v3_${g}_qwen4max_r1/run_manifest.json ] && continue; python scripts/build_kb_v3.py --stage llm-extract --group $g --llm-config configs/kb_v2/llm_extraction.qwen4max32k.local.yaml --retry-failed-from v3_${g}_qwen4max --output-version v3_${g}_qwen4max_r1 --execute || exit 1; done' > logs/kb_v3_qwen4max_r1.log 2>&1 &
  ```
- **发布时两个版本一起列入（Mac）：**
  ```bash
  python scripts/build_kb_v3.py --stage release --name kb_v3_qwen4max --llm v3_existing_web_qwen4max,v3_existing_web_qwen4max_r1,v3_additional_web_qwen4max,v3_additional_web_qwen4max_r1,v3_textbook_qwen4max,v3_textbook_qwen4max_r1,v3_manufacturer_catalog_qwen4max,v3_manufacturer_catalog_qwen4max_r1,v3_ophthalmic_education_qwen4max,v3_ophthalmic_education_qwen4max_r1
  ```
- **修改发布守卫或取值兼容后：** 对比用的三个版本都要重新生成，然后再做评价和审核页，这样各列用的是同一套规则：
  ```bash
  python scripts/build_kb_v3.py --stage release --name kb_v3_pre_llm
  python scripts/build_kb_v3.py --stage release --name kb_v3_rules_baseline --rules-on-new
  python scripts/build_kb_v3.py --stage compare
  python scripts/build_kb_v3.py --stage review-queue --name kb_v3_qwen4max
  ```

**补充说明：**
- **单独比较某个来源组：** 不需要重新调用 LLM，可以用已有结果生成只含该组的版本来比较，例如：
  ```bash
  python scripts/build_kb_v3.py --stage release --name kb_v3_textbook_only --llm v3_textbook --no-rules
  ```
- **使用 DashScope 等第三方 API：** 按你的 LLM 政策，除 S05、S06、S07、S14、T10 以外都会放行。这几个来源会被自动拒绝，无法通过配置关闭这个检查。

## 9. 最终问题的回答（截至本次提交）

1. **全部已知来源是否已统一登记？** 是。共 27 条：M01–M03、S01–S15（没有 S12）、T01–T10。T10 处于 awaiting_local_file。
2. **哪些来源实际参与了 LLM 抽取？** qwen4-max（DashScope）处理了 S01–S04、S08–S11、S15、T01–T09，共 183 个分块，全部抽取成功：首轮 158 个，另外 25 个用 32,768 的上限重跑成功。S05 按你的决定不发送给第三方。
3. **哪些来源没能处理？原因是什么？**
   - S06：条款禁止；
   - S07：HTTP 403；
   - S14：机器人校验；
   - T10：没有合法获取的本地文件；
   - S13 只用于图片，不抽取文本；
   - EyeRounds 的图片：许可不允许复用或修改，只记录元数据。
4. **每份教材和每个来源组提供了多少独立新增知识？** 库内类型的新增 claim（相对 KB v1 和 KB v2 规则版）：
   - 按来源组：additional_web 120、textbook 58、existing_web 56、manufacturer_catalog 3、ophthalmic_education 3；
   - 按教材：T02 27、T03 11、T01 9、T06 8、T04 4、T07 3，T05、T08、T09 为 0；
   - 按网页来源：S09 82、S08 37、S03 29、S02 16、S11 10、S04 6、S01 5、S15 3、S05 0。
5. **宏观和中等粒度的判别知识增加了多少？**
   - 有宏观结构知识的类型：来源支持 36 → 46，含待审核 37 → 58；
   - 有中等粒度知识的类型：来源支持 63 → 67，含待审核 64 → 76；
   - 新增的宏观 / 中等粒度 claim：96 / 77（按来源组相加）；
   - 可由宏观或中等粒度区分的同家族对：来源支持 18 → 22，含待审核 18 → 30。
6. **313 个同家族类型对中，有多少不依赖微观细节即可区分？** KB v3 qwen4-max：来源支持 22 对，含待审核 30 对（KB v1 为 14 对，KB v2 和 KB v3 pre-LLM 为 18 对）。另外：
   - 任意粒度可区分的有 42 对（含待审核 47 对）；
   - 有直接对比的库内类型对有 11 个，都还是待审核。
7. **哪些资料对当前 94 类贡献最大？**
   - S09、S08（兽医外科课程，有逐个器械的形态描述和直接对比）和 S03 贡献最大。
   - 教材中 T02 最多。它的器械清单逐项附有描述，首轮因输出被截断几乎没有结果，重跑后新增 27 条。T03、T01 次之。
   - 图册（T05、T07）和眼科托盘清单（S15）的陈述针对具体产品，按产品级记录，对类型级知识贡献很少。
   - 运行前的前置信号如下：
     - 规则基线：S15 和 S08 的新增最多（应用适用范围规则后，S15 为 0）；
     - 结构术语的绝对数量（入选正文）：S08 362、S15 265、S09 254、T02 207、T06 177、T01 163；
     - 结构术语密度（每百词）：T05 13.5、T01 8.8、S15 8.1、T02 6.3、T06 5.6；
     - T08 只有 1.7，因为它的器械章节以通道器械和保养为主。
8. **是否存在知识错误、类型映射错误或适用范围冲突？**
   - **LLM 版本：**
     - 抽查的视觉事实中，首轮 39/45、重跑 40/40 与原句一致；
     - 类型映射错误涉及 5 个库内类型：T06 的牙挺、S15 的睫状体分离铲、S15 的探针头剪和 Bowman 泪道探针、T02 的 Lane 组织钳、S15 的 Dean 骨膜剥离器；
     - S15 托盘清单中的产品规格被记成了类型典型值（重跑抽查 12 条中有 9 条）；
     - S08 页面本身有 1 处错误（Backhaus 段落重复了 Edna/Lorna 的内容）；
     - KB v3 新增的取值名称与 KB v1 不一致（hook 与 prong 等），产生了虚假的可区分对和冲突；
     - 以上都已在生成发布版本时修正（第 4 节）。
     - 冲突 30 处：11 处是来源分歧，18 处是自由文本措辞不同，1 处是产品级取值。
   - **冲突（规则基线）：** 2 处，都已保留为待审核：Adson 有齿与无齿；Babcock 有齿与无齿。此前的 Graefe 肌肉钩 prong 与 hook 来自 S15 托盘条目，应用适用范围规则后已不再是类型级冲突。
   - **类型映射：** KB v3 qwen4-max 有 842 个实体（unmapped 813、ambiguous 29）和 61 个产品组尚未解决。
     - 实体最多的来源是 S15 354、T02 84、S01 83、S09 52；
     - 大多是不在 94 类中的器械，例如 EyeRounds 的眼科器械、Karlmed 的"Micro Tweezer"等组名。
     - 按规定保留为独立记录，不扩大检索空间。
   - 已修正的处理错误（ELMED 的英寸分数、PDF 标题空格、EyeRounds 的"(Enlarged)"后缀）列在提交说明中。
9. **新增图片中，有多少同时具备可靠身份和使用许可？** 66 张：属于单一库内类型、许可允许本地保存、且未被多个类型复用。全部 pending、未激活。另外有 430 张 EyeRounds 图片只记录元数据。
10. **KB v3 是否比 KB v2 更有潜力支持可靠性感知的 ADR？** 从资料和结构上看有潜力，理由如下：
    - 新增了约 11.1 万 token 的专业文本，其中包括两本 CC BY 教材；
    - 有了 SKU 级的变体证据；
    - 有了证据分层、佐证和冲突机制；
    - 有了 66 张身份可靠的参考图候选。

    LLM 结果（来源支持口径，与 KB v3 pre-LLM 相比）：
    - 有宏观结构知识的类型增加（36 → 46）；
    - 有了 11 个库内类型对的直接对比；
    - 可区分的同家族对增加 6 对（36 → 42），可由宏观或中等粒度区分的增加 4 对（18 → 22）。

    但增量有限：313 对中仍有 271 对没有可用的判别知识，所有新增 claim 都还没有人工确认。是否真能改善 ADR，要在人工审核之后，由你决定是否用它做实验来回答；本阶段没有运行任何识别实验。
