# Phase 10B.4：VLM 辅助的语义定位与视觉证据诊断（冻结协议）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b4-vlm-grounding`，从 Phase 10B.3 最新提交 `ea959a3` 建立的独立 worktree |
| 原则 | **Qwen locates, SigLIP2 compares**：Qwen3.5-9B 只做定位和可见性判断，不预测类别，不判断属性取值 |
| 数据 | UFG-SIC dev_v2 TopCam-only（94 张唯一查询图像）、冻结 F-T02 Top-10、KB v1 / FineG KB v1、373 张原始参考图、冻结 SigLIP2 384 |
| 禁止 | 训练、微调、扩充知识库；test_v2、HOSPI、SideView；prompt 或解码参数搜索；在 Mac 上下载模型权重 |
| 执行 | Qwen 推理在 A100 服务器上运行（复用已有权重和环境，由用户执行）；Mac 负责代码、协议、缓存审计、可视化与汇总 |
| 分两步 | **第一步**：代码、协议、60 张图像的定位 pilot、人工审查页面。**第二步**：获得真实人工标注后，按第 7 节冻结的进入条件决定是否继续 |
| 性质 | 全部为 development-set exploratory evidence；人工辅助的结果一律登记为 DIAGNOSTIC，不作为自动识别 Benchmark |
| 提交时间 | 本协议提交于任何 Qwen 定位调用之前 |

## 1. Stage 0：审计

### 1.1 Phase 10B.3 案例页面

核查两个展示问题：

| 问题 | 结论 |
|---|---|
| F-T02 Top-1 被错误显示为当前候选对的干扰项 | **确认，只影响展示。** 10B.3 的案例选择扩展到全部 GT 候选对后，HTML 把每个干扰候选都标为 "F-T02 Top-1"。Evaluator 的 `top1` 标志另行计算（`other == head[0]` 且 Top-1 错误），各表格的 "GT vs 错误 Top-1" 不受影响 |
| 最终识别未执行时，fallback 被显示为已完成分类决策 | **确认，只影响展示。** 类别名 "fallback (no part evidence, F-T02 kept)" 暗示做出了识别决策。实际上最终识别没有执行，evaluator 的 `final_recognition` 记为未运行 |

- 本分支修正 `phase10b3_html.py` 的标签，并在本地重新生成 10B.3 案例页面。
- 历史评价 JSON、报告数字和结论都不变，修正在 pilot 报告中单独说明。

### 1.2 Qwen3.5-9B 适配器

复用 `surgir_bench.models.local_qwen.LocalQwenClient`，即 E1 / E3 / ADR / E4-New 使用的同一个接口。

**主推理配置（冻结）：**

| 项目 | 设置 |
|---|---|
| 模型 | 服务器上的本地 Qwen3.5-9B 快照（`local_files_only`）；运行时记录 checkpoint 指纹（config / weights index sha256、HF snapshot commit） |
| 精度与加载 | bf16，`device_map: auto` |
| Chat template | checkpoint 自带模板，`enable_thinking = false`，实际状态从渲染后的 prompt 读回并记录 |
| 解码 | greedy（`do_sample = false`），`max_new_tokens = 512`，batch size 1 |
| 图像输入 | 原始分辨率图像（`max_side`、`max_pixels` 都不设置），处理器使用默认 min / max pixels。实际送入视觉编码器的分辨率从 `image_grid_thw` 读回并记录。**已由第 9 节修订 1 替代：统一补边并缩放到 1000×1000。** |

**坐标约定：**
- 主约定：`bbox_2d = [x1, y1, x2, y2]`，相对坐标，范围 0–1000（Qwen3-VL 官方文档的定位格式）。换算回原图：x = x_rel / 1000 × W，y = y_rel / 1000 × H。
- 备选约定（只用于 smoke test 诊断）：相对于处理器缩放后图像的绝对像素坐标（Qwen2.5-VL 格式）。

**Smoke test（正式运行之前，不涉及任何类别 GT）：**
- 用 8 张确定性生成的合成图像：不同宽高比的浅色背景上，一个已知位置的红色矩形。
- 用固定的 smoke prompt 要求定位红色矩形。
- **通过条件：** 主约定下换算后与真实矩形的 IoU 中位数 ≥ 0.8，且 ≥ 7 / 8 的输出可解析、坐标合法。
- 若主约定未通过而备选约定通过，则在 pilot 之前写协议修订，改用备选约定。两者都未通过时，第一步停止。
- **结果：两种约定都未通过，见第 9 节修订 1。**

## 2. Stage 1：通用 VLM 定位接口

`ground_instrument(image) -> {instrument, fixture, working_end, handle, joint}`

- 每个字段：`bbox_2d`（或 null）、`visibility`（`visible` / `partially_visible` / `not_visible` / `not_applicable`）、`reason`（缺失或歧义的原因）。
- 每张图像一次调用，使用冻结的通用 prompt（见 `kdver/grounding.py` 的 `GENERIC_PROMPT`，SHA256 记录在 manifest 中）。
- Prompt 只使用通用的器械部件语义：工作端、手柄、关节、支架或托盘。不含候选类别名称、器械 GT 或专业属性值。

**解析与合法性：**
- 从响应中提取 JSON（允许 \`\`\`json 围栏），无法解析 → `PARSE_FAILURE`。
- bbox 不是 4 个数、x2 ≤ x1、y2 ≤ y1，或任一坐标超出 [0, 1000] 超过 5% → `COORDINATE_FAILURE`。
- 轻微越界（≤ 5%）的坐标裁剪到图像范围内。
- 所有 bbox 都换算回原始图像坐标。

**缓存与记录：**
- 缓存键：图像 SHA256 + prompt SHA256 + 模型指纹 + 解码配置。
- 保存原始响应和结构化结果。
- 记录：调用次数、每张图推理耗时、GPU 峰值显存、输入 / 输出 token、parse failure、coordinate failure、缓存命中率。

**解释限制：**
- 模型输出的 bbox 不自动等于准确定位，也不是像素级分割。
- 模型的置信表述不当作校准过的置信度。

## 3. Stage 2：定位 pilot（60 张图像）

**样本：** 沿用 Phase 10B.3 审查页面的固定抽样（seed 0）：30 张查询（`numpy.random.default_rng(0).choice(94, 30)`）和 30 张参考图（随后 `choice(373, 30)`）。

**方法：**

| ID | 方法 | 器械框 | 工作端 / 手柄 / 关节框 |
|---|---|---|---|
| G00 | R03 + PCA | 前景掩膜外接框 | PCA 区间 END_A / END_B / CENTER 内前景像素的外接框；工作端和手柄按 10B.3 的两套 SigLIP2 模板分配 |
| G01 | P02 / fgp_v2 + PCA | 同上，fgp_v2 掩膜 | 同上 |
| G02 | Qwen 整体器械定位 | Qwen `instrument` | — |
| G03 | Qwen 通用语义部件定位 | Qwen `instrument` | Qwen `working_end` / `handle` / `joint` |

- 查询的 G00 即 10B.3 的 R03 掩膜；参考图的 G00 用同一 R03 前景掩膜（`foreground_mask`，不套用 ROI 框的大小回退规则）。
- 查询的 G01 用 fgp_v2 查询掩膜；参考图的 G01 即 10B.3 的 fgp_v2 参考掩膜。
- 角色歧义时，工作端和手柄框为空，并记录原因。

**人工审查页面** `phase10b4_grounding_review.html`（本地，不提交）：
- 展示原图、历史定位结果、Qwen 定位结果、实际裁剪、支架和托盘区域、部件缺失与不确定状态。
- 方法叠加层默认隐藏，标注时可以切换显示。
- **只显示不透明的图像编号**，不显示类别 GT、候选排名或识别结果。

**标注内容**（`phase10b4_annotation_schema.json`）：
- 每张图像在原始坐标中的器械框、工作端框、手柄框、关节框，以及可选的支架 / 托盘框；
- 部件完整性（`complete` / `partial` / `not_visible`）；
- 关键结构是否可见；
- 对每个方法的错误区域类型（多选）：
  - 落在支架或托盘上；
  - 工作端与手柄颠倒；
  - 只覆盖部分器械；
  - 落在背景上；
  - 其他。
- 导出 JSON。

不把 Qwen 的自我评价当作人工 GT。

## 4. Pilot 评价（获得真实人工标注之后，查询和参考图分别报告）

| 指标 | 定义 |
|---|---|
| Instrument / Working-end / Handle IoU | 预测框与人工框的 IoU；预测缺失记 0 |
| 定位成功率 | IoU ≥ 0.5 的图像比例（分母为人工标注了该部件的图像） |
| 工作端与手柄混淆率 | 预测工作端框与人工手柄框的 IoU 大于其与人工工作端框的 IoU 的比例 |
| 支架误定位率 | 预测的器械框或工作端框与人工支架框的交集占预测框面积 ≥ 0.5 的比例，或者人工标为"落在支架或托盘上"的比例 |
| 有效覆盖率 | 方法给出合法框的比例 |
| 部件完整性 | 人工工作端框被预测框覆盖的比例（交集 / 人工框面积）≥ 0.9 的比例 |

## 5. Stage 3：知识引导的精细定位（第二步，只有通过第 7 节的进入条件才执行）

- **复用 10B.3 的候选判别知识索引**，把有来源支持的判别维度转换为具体的视觉区域描述，不新增类别事实：

  | 判别维度 | 区域描述 |
  |---|---|
  | serration_extent | complete jaw gripping surface |
  | teeth | distal jaw tip |
  | working_end_form / fenestrated | fenestrated working-end structure |
  | working_end_geometry | working-end contour |
  | gripping_surface | jaw gripping surface |
  | tip_profile | distal tips of both jaws or blades |
  | jaw_to_shank_length_ratio | jaw and shank together, preserving relative scale |

- **给 Qwen 的信息：** 只有属性维度和需要定位的区域描述。不给 GT、正确答案，也不说明哪个候选具有哪个取值。
- **Qwen 返回：** 相关证据框、可见性和缺失原因。不判断类别，不验证属性取值。
- **一致性要求：**
  - 同一候选对的查询和双方参考图使用同一段区域描述；
  - 比例或空间关系的区域保留完整上下文。
- **缓存：** 按图像哈希 + 区域 prompt 哈希缓存。

## 6. Stage 4：视觉证据匹配（第二步）

冻结 SigLIP2 pooled（必要时补充同一区域的冻结 S00）。所有裁剪都来自原始分辨率图像。同一候选对使用同一个查询区域，与双方语义对应的参考区域匹配；不根据相似度反向选择查询区域。

| ID | 区域 |
|---|---|
| V00 | 完整器械 ROI |
| V01 | 10B.3 自动工作端 |
| V02 | Qwen 通用工作端 |
| V03 | Qwen 知识引导的精细区域 |
| V04 | 人工正确区域（只作诊断） |
| V05 | 固定工作端对照：区域描述始终为 working end |

**重点比较：**
- V02 − V01；
- V03 − V02；
- V04 − V03；
- V03 − V00；
- V03 − V05。

**报告：**
- GT vs other、同家族、GT vs 错误 Top-1 的胜率；
- 覆盖率和唯一图像结果；
- 配对 bootstrap 95% CI。

主要比较只在共同有效候选对、相同参考图身份上进行，另报告全量覆盖。

**退化报告：** 不同属性给出的区域高度一致（区域框两两 IoU 中位数 ≥ 0.7）时，报告动态区域选择退化。

GT 只在全部证据生成后由独立 evaluator 使用。本阶段不开发新的最终融合算法。

## 7. 第二步的进入条件（冻结于任何定位调用之前）

**扩大定位范围（94 张查询 + 373 张参考图）并执行 Stage 3 / 4**，需要人工标注的 pilot 上同时满足：

1. 查询的 G03 工作端定位成功率 ≥ 60%，且比 G00 和 G01 中较好者至少高 20 pp；
2. 查询的 G03 工作端与手柄混淆率 ≤ 10%，支架误定位率 ≤ 10%；
3. 参考图的 G03 工作端定位成功率 ≥ 60%；
4. G02 / G03 的有效覆盖率 ≥ 90%，parse failure 加 coordinate failure ≤ 5%。

**停止条件：**
- 不满足 → Qwen 定位没有明显超过历史方法，第二步停止。
- 满足但正确定位后视觉匹配仍不改善 → 进一步诊断视觉表示和原始图像的可辨识性（V04 与 V00 的对比，以及人工区域的分辨率统计）。

## 8. 交付与登记

**第一步交付：**
- 协议；
- `kdver/grounding.py`（prompt、解析、坐标换算、合法性、IoU、缓存键）；
- `run_phase10b4_grounding.py`（服务器端 smoke / pilot，GT-free）；
- `phase10b4_pilot_prepare.py`（Mac 端：pilot 清单与 G00 / G01）；
- `phase10b4_review.py`（审查与标注页面）；
- `eval_phase10b4_grounding.py`（标注导入与评价）；
- `docs/phase10b4_annotation_schema.json`；
- 自动化测试；
- pilot 返回后的 `reports/phase10b4_grounding_pilot.md`。

**登记：**
- 实际完成的实验以 `surgir-experiment-result/v1` 摘要登记到 Experiment Registry，角色为 DIAGNOSTIC。
- 在定位能力验证之前，不运行 test_v2 或 HOSPI。

## 9. 修订记录

### 修订 1（A1）：图像统一为 1000×1000 后重做 smoke test

提交于 2026-12-11，在任何人工标注之前，也在任何重跑之前。

**触发：** 原 smoke test（`retrieval/phase10b4_dev_v2/grounding/smoke.json`）两种约定都未通过。

| 约定 | IoU 中位数 | 可解析且坐标合法 | 结论 |
|---|---|---|---|
| 相对 0–1000（主约定） | 0.7075 | 7 / 8 | 未通过 |
| 缩放后绝对像素（备选） | 0.1265 | 4 / 8 | 未通过 |

- 两张 1000×1000 的图像定位准确（IoU 0.95 和 0.93）。在这个尺寸上，两种约定在数值上重合。
- 非方形图像上，模型在两种约定之间不一致：800×1200 的图给出绝对像素，1000×400 的图给出相对坐标，300×900 的图 x 和 y 各用一种约定。
- 按第 1.2 节，第一步本应在此停止。

**偏离记录：**
- 原 runner 在运行 pilot 之前没有检查 smoke 结论，因此 60 张图像的 pilot 在门槛失败后仍被运行了，结果在 `grounding/pilot.json`。
- 这份结果不进入评价，不在审查页面中展示，也不用于任何决定。
- 写本修订之前，我看过它的 GT-free 内容：调用统计、坐标越界计数、图像尺寸和原始 bbox 文本。没有人工标注，也没有读取任何类别 GT。修订只依据 smoke 结果和图像尺寸：30 张查询图像全部是 1000×1000。

**修改：**
1. **图像输入：** 每张图像居中补白边，补成边长为 max(W, H) 的正方形，再用 LANCZOS 缩放到 1000×1000 后送入 Qwen。本来就是 1000×1000 的图像原样送入。在这个画面上，相对 0–1000 与绝对像素两种约定在数值上一致，差异只来自处理器缩放（< 1%）。
2. **坐标换算：** 先在 1000×1000 画面上按 relative_1000 和第 2 节的合法性规则读取 bbox，再去掉缩放和补边，映射回原图坐标，并裁剪到图像范围。完全落在补边里的框（裁剪后边长 < 2 px）记为 `COORDINATE_FAILURE`（`outside_image`）。
3. **门槛强制执行：**
   - pilot 在同一输出目录中找不到通过门槛的修订 1 smoke.json（同一模型指纹、同一后端）时拒绝运行。
   - 审查页面和评价脚本只接受修订 1、且 smoke 已通过的 pilot 结果。
4. **输出位置：** 新结果写入 `retrieval/phase10b4_dev_v2/grounding_a1/`；原结果留在 `grounding/`，不做改动。
5. **缓存：**
   - 两次运行共享调用缓存。缓存键包括送入图像的标识、prompt、模型指纹和解码设置。
   - 原样送入的图像（30 张查询图像和两张 1000×1000 的 smoke 图像）输入完全相同，会命中原运行的缓存。缓存命中率如实报告。

**不变：**
- 通用 prompt 和 smoke prompt（文本及 SHA256）、8 张 smoke 图像、smoke 通过门槛（主约定 IoU 中位数 ≥ 0.8，且 ≥ 7 / 8 合法）；
- 模型和解码配置、pilot 抽样、G00 / G01、标注 schema、评价指标、第 7 节的第二步进入条件。

**解释限制：** prompt 里的 "relative to the image" 现在指送入的 1000×1000 画面。补边区域是纯白的，不含器械或支架。模型如果把补边当作支架或器械的一部分，人工审查时会记为错误。

**修订 1 的 smoke test 未通过时：** 第一步停止，本阶段不再做任何与坐标相关的修订。

### 修订 2（A2）：格式容错解析与审查页面隔离

提交于 2026-12-11，在任何人工标注之前。

**性质：** 这是一项**事后修订**。研究者是在看到修订 1 pilot 的 GT-free 自动统计（包括格式容错读取的敏感性计数）之后批准的。当时还没有任何人工标注，所以这个决定不受定位准确率影响。所有结果同时报告两种解析器：

- **P0**：冻结解析器（第 2 节加修订 1）；
- **P2**：本修订的解析器。

**触发：** 修订 1 的 pilot 中有两类格式偏差，按冻结规则都算失败：
- 21 个区域槽位给出 `[null, null, null, null]`：参考图上的支架 17 个、关节 4 个；模型标注的可见性为 not_visible、not_applicable，或者没有标注。
- 3 张参考图（R10、R18、R25）用了 Qwen 原生的带标签框列表格式，P0 从中读不出任何区域。

在 P0 下，每张图的失败率为 21 / 60 = 35%，第 7 节第 4 项无论人工标注结果如何都无法通过。

**P2 解析规则：**
1. **四个 null：** bbox 为 `[null, null, null, null]` 时视为 null，区域状态记为 `MISSING`（原因 `all_null_box`），模型给出的可见性原样保留。只有部分为 null 的框（例如 `[null, 10, 20, 30]`）仍记为 `COORDINATE_FAILURE`。
2. **带标签框列表**（`[{"bbox_2d": [...], "label": "...", ...}, ...]`）：
   - **标签映射固定、显式：** 标签转为小写，去掉首尾空格，空格和连字符换成下划线；只接受 `instrument`、`fixture`、`working_end`、`handle`、`joint` 五个值，各自映射到同名区域。不做同义词匹配或模糊匹配。
   - **未知标签：** 缺失标签、非字符串标签和其他标签都记一次标签失败（`UNKNOWN_LABEL`），不映射到任何区域。
   - **重复标签：** 框和可见性完全相同的重复条目只算一次。内容不同时，该区域记为 `LABEL_CONFLICT`（失败），不采用其中任何一个框。
   - **列表中没有出现的区域：** 记为 `MISSING`（原因 `not_in_list`）。
   - 每个框都按第 2 节和修订 1 的合法性规则检查，非法时记为 `COORDINATE_FAILURE`。
3. **对象格式**（包括外面包了一层列表的对象）：按原规则解析，只增加规则 1。
4. **不改动预测：**
   - 不修改任何坐标数值；
   - 不用人工判断修正预测框；
   - 不重新推理（P2 只从已保存的原始响应重新解析）。

   原始响应、P0 解析结果和 P2 解析结果全部保存，放在 `grounding_a1/pilot_parsed_a2.json`，并记录 `pilot.json` 的 sha256。
5. **失败计数：** 每张图的失败数 = parse failure + coordinate failure + 标签失败（`UNKNOWN_LABEL` + `LABEL_CONFLICT`）。第 7 节第 4 项的公式和阈值不变：失败数之和 / 图像数 ≤ 5%。

**三类指标分开报告，不混用。** P0 和 P2 都要报告，查询和参考图也分开报告：
1. **解析成功率：** 解析器从响应中读到区域结构的图像比例。区域结构指至少一个区域字段，框或显式 null 都算。同时报告失败数和每张图的失败率。
2. **有效部件覆盖率：** 每个部件给出合法框的图像比例。覆盖率不代表框是对的。
3. **定位准确率：** 与人工框的 IoU、IoU ≥ 0.5 的成功率、工作端与手柄混淆率、支架误定位率、完整性（第 4 节）。只有获得人工标注后才计算。

**第二步进入条件：**
- 第 7 节的四项条件和阈值都不变。
- P0 和 P2 下各算一次。是否进入第二步按 P2 判断，同时报告 P0 的判断。
- 任何"进入第二步"的结论都要注明它依赖修订 2 这项事后修订。
- 其他实验的进入门槛都不变。

**审查与标注页面（本修订同时规定）：**
- **标注前：** 每张图默认只显示原始图像。该图的人工标注标记为完成之前，所有算法预测都不能查看，包括框、裁剪、状态和失败代码。页面任何时候都不显示模型的自由文本说明。
- **查看预测：** 标注完成后才能查看预测，并标注各方法的错误类型。G02 / G03 显示 P2 的预测框。
- **锁定：** 查看预测后，该图的人工框、部件完整性、不适用和可见性标记全部锁定。如需修改，必须显式解锁，导出时会记为 `gt_modified_after_reveal = true`。这类图像不进入主定位准确率，只单独报告数量。
- **错误类型计入规则：** 某方法在某个解析器下给出了框，它的错误类型标签才计入该解析器下的支架误定位率。
- **标注 schema：** 升级为 `phase10b4-annotation/v2`。每张图增加 `predictions_revealed` 和 `gt_modified_after_reveal`；导出的坐标仍是原始图像像素坐标。
