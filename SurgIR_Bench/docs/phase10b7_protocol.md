# Phase 10B.7：语义定位增强的多模态检索（冻结协议）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b7-grounded-multimodal-retrieval`，从 Phase 10B.6 最新提交 `8304606` 建立的独立 worktree |
| 历史结论（保留不改） | 10B.4：STOP；10B.5：INCONCLUSIVE；10B.6 H1：整体语义定位有一致的正向趋势，但未确立；10B.6 H2：不支持区域 token 选择；S00 不再作为语义定位路线的默认匹配方式 |
| 目标 | 1. 语义定位增强的视觉分支能否替换原 I2I 分支；2. 能否改善 F-T02 的候选重排序；3. 两侧都定位是否优于只定位查询图；4. 上述效果能否在开发集之外保持 |
| 冻结 | KB v1 / FineG KB v1；94 类候选空间；373 张参考图；Qwen3.5-9B checkpoint、grounding prompt、P2 解析器、bbox 校验与回退规则；SigLIP2 编码器、图像预处理、旋转增强、类别分数聚合；T02 文本表示；RRF k = 60；F-T02 原始实现；T10-Qwen 原始重排序规则 |
| 复用 | 10B.6 的全部参考图 grounding 结果（373 张，不重新调用 Qwen） |
| 禁止 | 训练、微调、新增 KB 事实、更换编码器；优化工作端定位、知识引导部件定位、开发新的 Agent；搜索融合权重、调整候选数量；HOSPI；SideView |
| 允许 | 方法、协议和代码冻结之后，运行 UFG-SIC test_v2 TopCam-only |
| 性质 | 冻结方法的 test_v2 评价（DIAGNOSTIC 登记）。不宣称在完全未使用过的盲测集上评价 |
| 提交时间 | 本协议和 `configs/phase10b7.yaml` 提交于 Stage 0 审计输出、任何 test_v2 Qwen 调用、任何 test_v2 方法输出和任何 test_v2 GT 读取之前 |

## 0. test_v2 的使用历史（如实说明）

test_v2 在本研究中已经使用过，这里不把它当作完全未使用过的盲测集：

| 阶段 | 用途 |
|---|---|
| §10k | 一次性的预注册确认，之后 test_v2 已解盲 |
| §10r Benchmark phase 1 | 各方法的比较评价 |
| §10t HOSPI phase 3 | 匹配的 UFG-SIC TopCam 子集 |
| §10w Phase 10B.0 | 冻结最优方法的回顾性评价，含 TopCam-only 结果 |

**本阶段的两个新方法（C10、C11）没有在 test_v2 上开发或选择：**
- 它们在 10B.6 中由 dev_v2 上的描述性结果提出（A04 和 T10-Qwen 的整合方式）；
- 10B.4–10B.6 都没有使用 test_v2；
- 本阶段在读取任何 test_v2 结果之前冻结 C10、C11。

如果之后还要调整算法，当前的 test_v2 就不再能作为调整后方法的独立确认集，需要另外准备未使用过的评价样本。

## 1. Stage 0：协议与完整性审计（GT-free）

由 `scripts/phase10b7_audit.py` 生成，写入 `reports/phase10b7_integrity_audit.json`（本地），并整理为 `reports/phase10b7_integrity_audit.md`。

1. **列表：** test_v2 列表的 sha256 与历史冻结版本一致（10B.0 登记的 `177712d3…`）；记录数，图像对数，唯一 TopCam 图像数，以及记录与图像的重复关系。
2. **泄漏：**
   - 共享的 sample id；
   - 共享的图像 sha256（TopCam 与 SideView）；
   - dev 与 test 之间 TopCam 的近重复，沿用数据集审计的 4096-bit dHash，Hamming ≤ 200；
   - test 内部的近重复分组，作为 Stage 3 敏感性分析的聚类单位；
   - 器械实例：没有标注。v2 划分在每个类别内按图像对分配，同一物理器械可能同时出现在 dev 和 test。这是冻结 benchmark 的设计，在 Stage 3 用按类别聚类的敏感性分析来处理。
3. **参考图 grounding 缓存：**
   - 参考图清单与 KB 文件（顺序、路径、sha256）一致；
   - 10B.4 A1、10B.6 查询图、10B.6 参考图三次运行的模型指纹、prompt sha256、解码设置和归一化方式都相同；
   - 373 个 Qwen 参考图框及其回退情况。
4. **候选空间：** A04 与 F-T02 使用相同的 94 类和相同的参考图身份。Stage 1 检查。
5. **T10-Qwen：** 准确的重排序实现（`candidates.rrf_topk`，Top-10，c = 60）。Stage 1 检查。
6. **回退与非法 bbox：** 查询图和参考图使用同一个函数 `run_phase10b6_trackA.qwen_box`。
7. **test_v2 查询图定位：** 唯一 TopCam 图像的清单（不透明编号 X000..）、已缓存数、实际新增的 Qwen 调用数和预计资源消耗。

## 2. 方法（冻结）

| ID | 方法 | 规则 |
|---|---|---|
| C00 | SigLIP2 name-only zero-shot | K00（10B.2 B00） |
| C01 | T02 name + alias I2T | T02（Phase 8 文本表示，mean embedding） |
| C02 | A00 原始 I2I | 原始查询 × 原始参考图（R12b），pooled |
| C03 | A01 R03 查询 + 原始参考图 | R03 ROI 查询 × 原始参考图（P00 pooled），pooled |
| C04 | A03 Qwen 查询 + 原始参考图 | Qwen 器械框查询 × 原始参考图，pooled |
| C05 | A04 Qwen 查询 + Qwen 参考图 | Qwen 器械框查询 × 10B.6 的 Qwen 参考图框，pooled |
| C06 | R14 SurgIR-R（TopCam） | `views.r14_rows(R12b, R13)` |
| C07 | F-T02 | RRF(C02, C01, k = 60)，等于冻结的 B04 |
| C08 | F-Qwen | RRF(C04, C01, k = 60) |
| C09 | T10-Qwen | `candidates.rrf_topk(F-T02, C04 分数, top_k = 10, c = 60)` |
| **C10** | **F-Qwen-QR**（本阶段新增） | RRF(C05, C01, k = 60)：在完整 94 类空间中用 A04 替换 I2I 分支，T02 不变 |
| **C11** | **T10-Qwen-QR**（本阶段新增） | `candidates.rrf_topk(F-T02, C05 分数, top_k = 10, c = 60)`：与 C09 完全相同的算法，只把 A03 分数换成 A04；候选集为 F-T02 Top-10，Top-10 之外不变 |

**共同设置：**
- 94 类，373 张参考图；
- 参考图取 0 / 90 / 180 / 270 度；
- 类别分数先在旋转上取最大，再在同类参考图上取最大；
- 按框裁剪后直接缩放到 384×384；
- TopCam-only：同一张 TopCam 图的各条记录，排名相同。

## 3. Stage 1：实现验证（Mac；synthetic、已有缓存和必要的 dev 工程验证）

- **统一实现：** `scripts/run_phase10b7.py` 在 dev 和 test 上使用同一套代码。
- **dev 上的复现（排名逐条相等，GT-free）：**
  - C00、C01、C06、C07 等于冻结的 10B.2 排名（B00、T02、B03、B04）；
  - C02–C05、C08、C09 等于 10B.6 的排名（A00、A01、A03、A04、F-Qwen、T10-Qwen）；
  - R03 ROI 的重新定位与 10B.1 的框相同，查询特征与历史缓存相同。
- **C10、C11 的结构检查：**
  - C10 的 RRF 与独立的参考实现一致；
  - C11 的 Top-10 集合与 F-T02 Top-10 完全相同，Top-10 之外的排序不变；
  - 所有方法使用同一个 94 类列表和同一个参考图身份顺序。
- **dev 上不计算 C10、C11 的准确率：** test 评价之前不计算，也不据此保留或移除任何方法。test 评价之后，可以作描述性报告。
- **合成数据测试：** RRF、`rrf_topk`、回退、聚类 bootstrap、Holm。
- 在读取任何 test_v2 结果之前冻结代码和配置。

## 4. Stage 2：test_v2 查询图定位（A100 服务器，研究者确认后运行）

- 按图像 sha256 去重后的唯一 TopCam 查询图清单：`retrieval/phase10b7_test_v2/grounding/query_manifest.json`。
- **运行方式：**
  - 用不变的 `run_phase10b4_grounding.py` 先跑 smoke，再跑 pilot；
  - 共享 10B.4 的调用缓存：有效缓存直接复用；
  - 可断点续跑，原始响应保存在 `pilot.json`。
- **解析与回退：** P2 解析（`phase10b4_reparse.py`），冻结的回退规则。不根据识别结果或 GT 修改 bbox。
- **参考图：** 复用 10B.6 的 373 张参考图结果，不重新调用 Qwen。
- **分母：** 所有查询图都留在评价分母中，包括回退为整幅图的图像。

## 5. Stage 3：冻结的 test 评价

**读取 GT 之前的 GT-free 检查：**
- C02、C06、C01、C07 在 test 上的排名，要与 10B.0 冻结的 TopCam-only test 排名（T01__top、T03__top、T04__top、T05__top）逐条相等；
- C09、C11 的 Top-10 集合等于 C07 的 Top-10，Top-10 之外不变。

**指标（12 个方法都报告）：**
- L1、L2、Macro-F1、Macro Recall、MRR、Recall@3 / 5 / 10 / 20、唯一图像 L2；
- 每类的 Precision / Recall / F1 / Support、混淆矩阵（评价类型）；
- 纠正数与破坏数；
- 定位覆盖率与回退率；
- 在线延迟（每张查询图的 Qwen 定位和 Mac 编码）与离线开销（参考图定位，来自 10B.6）。

**单位与统计推断：**
- 报告记录数、唯一 TopCam 图像数和重复关系；
- 主分析以唯一 TopCam 图像（sha256）为聚类单位做配对 bootstrap，10,000 次，seed 0；
- 敏感性分析的聚类单位：
  - duplicate_group（沿用历史 §10k、10B.0 的设置）；
  - 类别（作为共享器械实例的保守替代）；
  - test 内部的近重复组（Stage 0 计算）；
  - 排除 TopCam 图像与 dev 相同的 test 记录（修订 A1）。

## 6. 主要比较与次要消融

**主要比较（主要终点 L2；Holm 校正，共 2 个）：**
- **P1：** C10 − C07
- **P2：** C11 − C07

报告：绝对提升（百分点）、配对 95% CI、配对 bootstrap 检验、Holm 校正后的 p、纠正数与破坏数、唯一图像准确率差。

**实际意义的目标提升：** +3 pp（在任何 test 结果之前登记）。统计显著性和效果大小分开判断：

| 结论 | 条件 |
|---|---|
| 确立且有实际意义 | 差 ≥ +3 pp，95% CI 下限 > 0，并且 Holm p < 0.05 |
| 确立但效果小 | CI 下限 > 0，Holm p < 0.05，但差 < +3 pp |
| 有实际意义的趋势，未确立 | 差 ≥ +3 pp，但 CI 包含 0 或 Holm p ≥ 0.05 |
| 小的正向趋势 | 0 < 差 < +3 pp，未确立 |
| 无改善或下降 | 差 ≤ 0 |

**次要消融（全部报告，不只报告正向结果；Holm 校正，共 5 个，作参考）：**

| 比较 | 问题 |
|---|---|
| C04 − C03 | Qwen 查询定位的价值 |
| C05 − C04 | 参考图定位的额外价值 |
| C10 − C08 | 两侧定位对直接融合的贡献 |
| C11 − C09 | 两侧定位对重排序的贡献 |
| C05 − C02 | 整体语义定位对纯视觉检索的贡献 |

## 7. 互补性分析（基于冻结排名的诊断，不新增模型调用，不开发新规则）

- F-T02 与 A04 的 Top-1 正确结果：交集与差集；
- Top-5、Top-10 候选并集：召回率和平均大小；
- GT 不在 F-T02 Top-10 内、但在 A04 Top-10 内的数量；
- F-T02 Top-10 内 A04 的判别能力（GT vs 其他候选的胜率）；
- 同家族错误与跨家族错误；
- 各方法预测的类别集中度，以及 Macro-F1 改善来自哪些类；
- GT-conditioned oracle：只作诊断，不作为可部署算法的性能。

不根据 test_v2 的分析结果开发新的融合规则或候选扩展策略。

## 8. 决策

| 问题 | 依据 |
|---|---|
| 1. C10 是否提高最终 L2？ | P1，按第 6 节的结论用语 |
| 2. C11 是否提高最终 L2？ | P2，同上 |
| 3. 两侧定位在 test 上是否优于单侧？ | C05 − C04、C10 − C08、C11 − C09 |
| 4. A04 的 Macro-F1 和候选召回优势能否保持？ | C05 相对 C02、C04 的 Macro-F1 和 R@10；互补性分析（描述性） |
| 5. 语义定位是否减少特定类别的识别偏差？ | 逐类 F1 的变化、预测集中度、同家族错误（描述性） |
| 6. 收益是否足以支撑 Qwen 的推理成本？ | 每张查询图的在线延迟与 L2 收益（按每提升 1 pp 计）；参考图的离线开销 |
| 7. 是否值得做 HOSPI G1 / G3 跨域评价？ | 只有 P1 或 P2 达到"确立"（有实际意义或效果小）时才建议；本阶段不启动 |

- 主要比较未达到确立标准时，如实报告为正向趋势、无改善或不确定。
- 不在事后修改主要终点或阈值。

## 9. 交付与执行顺序

**交付：**
- `phase10b7_protocol.md`（本文件）
- `reports/phase10b7_integrity_audit.md`
- `reports/phase10b7_test_results.md`
- `reports/phase10b7_ablation_results.md`
- `reports/phase10b7_complementarity_analysis.md`
- `reports/phase10b7_per_class_analysis.md`
- `reports/phase10b7_final_summary.md`
- `reports/phase10b7_registry_summary.json`
- 本地页面 `phase10b7_cases.html`（含图像，不提交）
- README 与 Experiment Registry 的更新

**执行顺序：**
1. Stage 0、Stage 1：冻结方法实现和评价协议，给出 test_v2 实际新增的 Qwen 调用数和预计资源。然后停止，等研究者确认。
2. Stage 2、Stage 3：研究者确认后运行。
3. 不自动启动 HOSPI。

## 10. 修订记录

### 修订 A1（2026-12-14；Stage 0 之后，任何 test_v2 方法输出、Qwen 调用和 GT 读取之前）

**触发：** Stage 0 发现有 4 条 test 记录的 TopCam 图像与 dev_v2 的 TopCam 图像逐字节相同。
- 这 4 对图像的 SideView 不同。v2 划分只把"两个视角都相同"的重复组放在一起，所以它们分到了 dev 和 test 两边。
- 4 张图都在本研究 dev 阶段的 Qwen 缓存中。

**修订内容：**
- 增加一项敏感性分析：主要比较在排除这 4 条记录后重新计算，聚类单位仍为唯一图像。
- 主分析不变：全部 516 条记录。主要终点、阈值和方法都不变。
- 这 4 张图的 Qwen 定位直接复用缓存（相同图像，相同响应），与其他图像处理方式相同。

**其他记录：** test 内部没有近重复组（dHash ≤ 200 的配对数为 0），所以近重复组的敏感性分析与唯一图像的主分析相同。
