# Phase 10A+：局部表示与判别式匹配改进，总结与 go / no-go

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10aplus-local-matching-refinement`，从 Phase 10A 结果提交 f7b6957 建立的独立 worktree；共享工作区、HOSPI G3 worktree 和服务器都未改动 |
| 协议 | `SurgIR_Bench/docs/phase10aplus_protocol.md`：915b8a2（2026-12-10 21:03 +08:00），早于任何新方法的准确率计算；修订 A1 与代码一起提交（b4e2572，21:26），同样早于任何准确率计算 |
| 数据 | 只用 UFG-SIC dev_v2：124 条记录、94 个唯一图像对、188 张查询图像 |
| 未做 | 不训练、不微调，不调用 LLM / VLM，不读取 test_v2 或 HOSPI，推理不读 GT，不新增参考图，不修改任何知识库；只用原生 384 |
| 计算 | 全部在 Mac（MPS）上完成，未占用服务器 |
| 证据性质 | **development-set exploratory evidence**。dev_v2 已多轮用于研发；本轮的模块选择也在 dev_v2 上进行，结果不是独立验证 |

**判定：GO（只针对最简单的方法）。** 按冻结的 Gate 规则：
- Gate C 全部通过，Gate A 通过，Gate B 不通过。
- 新增模块中只有 **Safe Foreground Crop（P02）** 通过了进入规则。
- 最终方法 A05 是"R14 + P02 Uniform Patch 的固定 RRF"，没有用到任何新的匹配机制。
- 保持长宽比的 Padding、Soft Foreground、Mutual NN、几何约束和 CCLM 都没有通过；其中 Padding、Mutual NN 和 CCLM 经 Holm 校正后显著变差。
- 按协议，收益来自简单预处理加普通 RRF 时，应采用简单方法，不继续开发复杂的 CCLM。

**详细报告**（仓库根目录 `reports/`）

| 报告 | 内容 |
|---|---|
| `phase10aplus_baseline_audit.md` | 冻结资产、复现、缓存完整性、测试 |
| `phase10aplus_fusion_results.md` | 表 A、重复视觉证据控制（Stage 1） |
| `phase10aplus_view_analysis.md` | 表 B、双视角机制（Stage 2） |
| `phase10aplus_preprocessing_results.md` | 表 C（Stage 3） |
| `phase10aplus_foreground_results.md` | 表 D 前景部分、前景质量（Stage 4） |
| `phase10aplus_correspondence_results.md` | 表 D 对应部分、hubness（Stage 5） |
| `phase10aplus_candidate_contrast_results.md` | 表 E（Stage 6） |
| `phase10aplus_final_ablation.md` | 链条决策、表 F、Gate、表 G、单视角、参考图形式、逐家族 |
| `phase10aplus_efficiency.md` | 表 H |

**只保存在本地、不提交的文件**
- `SurgIR_Bench/reports/phase10aplus_eval.json`（含逐样本结果）和 `phase10aplus_cases.html`（含 benchmark 与厂商图像，20 张卡片）。
- `SurgIR_Bench/retrieval/phase10aplus_dev_v2/`：
  - 预处理信息、P01–P03 token 缓存（各 2.8 GiB）；
  - 逐对分数（即逐参考图分数）、CCLM 逐 Patch 支持度与成对矩阵；
  - 146 个排序、`selection.json`、`predictions.csv`、各类 manifest、审计快照。

## 1. Stage 0：冻结基线

- KB v1、FineG KB v1、R12b / R13 缓存和 dev 列表的指纹都与 Phase 10A 审计一致，冻结的 R12b / R13 / R14 在 124 条记录上逐样本复现。
- 从缓存重算的 L03 / L04 / L05 类型分数与 Phase 10A 逐位相等。L08-U、L08-F 和全部 RR-* 排序逐样本一致。L00、L01、L02、L03、L04、L05、L08-U、L08-F 的 L2 / F1 / MRR 与 Phase 10A 报告相同。
- 新引擎在 P00 上重算 S00 和 M01，与 `pairs.npz` 的最大差分别为 1.2e-7 和 1.5e-7，排序完全相同。
- P01 的查询 token 与 P00 逐位相同（查询图像都是正方形）；P02 中未被裁剪的参考图 token 也与 P00 逐位相同。
- 结束时重新计算 Phase 10A 缓存（206 个文件）和 Phase 8 缓存（75 个文件）的 sha256，与开始前的快照完全一致。
- 修订 A1（评分前）：
  - 15 张参考图的 Patch 前景比例恰好是 0.25，新的通用公式与 Phase 10A 的浮点舍入不同。
  - 修正：无 Padding 时直接调用 Phase 10A 的函数。
- 实现核对：在真实 token 上随机抽取配对，比较批量实现与 numpy 单对参考实现，S00、S01、S02、P01 加权 S00、CCLM 支持度的误差都 ≤ 5e-8。
- 测试：
  - 新增 31 个测试全部通过，Phase 10A 的 32 个测试全部通过。
  - 全量回归：427 passed、13 skipped、1 failed。唯一的失败是 `test_hospi_phase3::test_topcam_training_smoke_in_test_mode`，它需要 test_v2 列表，而本 worktree 有意不链接该列表。

## 2. 主要结果（dev_v2，L2 / Macro-F1 / MRR）

| 方法 | L2 | F1 | MRR |
|---|---:|---:|---:|
| R14 | 34.7 | 24.1 | 0.511 |
| Name + Alias RRF（F-T02） | 38.7 | 34.7 | 0.534 |
| F-A07 | 39.5 | 31.9 | 0.552 |
| L08-F（R14 + Foreground，Phase 10A） | 41.1 | 31.0 | 0.561 |
| **A05（R14 + P02 Uniform）** | **45.2** | **37.3** | **0.585** |
| 次要：F-T02 + P02 Uniform | 51.6 | 45.6 | 0.630 |
| 次要：F-A07 + P02 Uniform | 46.0 | 38.3 | 0.601 |

后两行是协议中的次要比较（F-T02 + A04、F-A07 + A04），不是预先登记的最终方法，只作为探索性线索。

**主要比较（Holm 校正，共 8 个，ΔL2）**

| # | 比较 | ΔL2 [95% CI dup] | Holm p | 证据等级 |
|---|---|---|---|---|
| H1 | C02-F vs F-A07 | +3.2 [−5.3, +11.8] | 1.00 | consistent_positive_signal |
| H2 | L08-F vs C05（R14 + Global I2I） | +9.7 [+2.3, +18.2] | 0.11 | consistent_positive_signal |
| H3 | P01 Uniform vs P00 Uniform | **−16.9** [−25.8, −8.9] | **0.001** | clearly_negative |
| H4 | M03 Soft vs M01 Hard | +4.0 [−4.2, +12.4] | 1.00 | consistent_positive_signal |
| H5 | S01 Mutual vs S00 | **−23.4** [−35.5, −10.8] | **0.027** | clearly_negative |
| H6 | S02 Geometry vs S00 | −1.6 [−8.8, +5.3] | 1.00 | no_substantive_improvement |
| H7 | D01 CCLM 局部单独 vs 普通局部重排 | **−18.5** [−30.5, −6.3] | **0.026** | clearly_negative |
| H8 | A05 vs L08-F | +4.0 [−5.0, +13.1] | 1.00 | consistent_positive_signal |

8 个主要比较中，没有一个正向结果经 Holm 校正后显著；显著的三个都是负向。

## 3. 各阶段要点

**Stage 1：强基线融合**
- 原有的 Uniform 局部分数加到更强的生成器上仍有正增益：
  - F-T02：38.7 → 43.5；
  - F-A07：39.5 → 42.7；
  - R13：27.4 → 37.9；
  - K00：18.5 → 29.0。
  - 前两者不显著，后两者 CI 不含 0。
- Foreground 版本在 F-T02 上下降（−1.6）。
- **局部证据不是视觉分支加权的副作用。** 用 Global I2I 替换局部分支后（C05），L2 从 34.7 降到 31.5（纠正 0、破坏 4）。重复加入全局视觉证据（C07）也降到 29.8。直接三分支 RRF（C06）与嵌套 RRF（C00）没有差别（ΔL2 = 0）。

**Stage 2：双视角机制（Uniform）**
- 单视角很弱：TopCam 15.3、SideView 5.6，但双视角达到 33.1。有 25 条记录两个单视角都错、双视角对。
- 在 TopCam 错、双视角对的 27 条记录中，SideView 自己把 GT 排第 1 的只有 2 条。其余 25 条中，SideView 把 TopCam 的错误 Top-1 排到 GT 之后（GT 名次中位数 5，干扰项 20）。
- **因此 SideView 主要起"抑制错误类别"的作用，不是提供正向类别证据。**
- 其他聚合方式：
  - 名次平均和视角 RRF（V01 / V02）与 V00 相同，都是 33.1；
  - z-score（V03）降到 23.4；
  - 同参考图联合（V04）降到 27.4。两个视角各自选择最佳参考图（只有 63% 选中同一张）本身是增益来源之一。
- 类型参考图数量与最大匹配分数正相关（Spearman：TopCam +0.29、SideView +0.43），存在参考图数量偏置。

**Stage 3：预处理**

| 预处理 | Global | Local | Local TopCam |
|---|---:|---:|---:|
| P00 直接 resize | 21.8 | 33.1 | 15.3 |
| P01 保持长宽比 + Padding | 23.4 | **16.1** | 18.5 |
| P02 Safe Crop + 直接 resize | 27.4 | **37.1** | **29.8** |
| P03 Safe Crop + Padding | 29.8 | 25.0 | 16.9 |

- 查询图像都是 1000 × 1000 的正方形，所以 P01 只改变参考图。
- 参考图在 Padding 后有效 Patch 的中位数只有 240 / 576，局部匹配显著变差，同时 hubness 加重（towel clamp 占 Top-1 的 28%）。
- P02 的收益来自对查询图像的**放大**：topCam 查询的裁剪从不回退，器械在输入中的占比从 2.8% 升到 4.6%；84% 的参考图不裁剪。P02 反而给查询图像引入了长宽比失真（中位数 1.67）。
- **结论：起作用的是器械区域的分辨率（放大），不是保持长宽比。**
- P02 的裁剪依赖 UFG-SIC 专用的蓝色托盘前景和支架检测，不能直接迁移到 HOSPI。

**Stage 4：前景**
- 各方法 L2：M00 Uniform 33.1、M01 Hard 24.2、M02 Dilated 32.3、M03 Soft 28.2、M04 Soft + 背景抑制 19.4。
- Soft 优于 Hard（+4.0，不显著），但没有一种前景方案超过 Uniform。
- M02 的 Macro-F1 提高 6.4 个百分点（30.7），但 L2 低 0.8，因此未通过进入规则。

**Stage 5：对应关系**
- **Mutual NN（S01）几乎崩溃**（L2 9.7，SideView 0.0）。
  - 互匹配只覆盖约 5.7% 的 Patch（中位数 33 对）。
  - 在中性值 ν = 0 的规则下，分数几乎只由少数背景 / 高相似 Patch 决定，hubness 也没有降低。
- **几何约束（S02）确实减少了跨部位对应**：跨区域对应比例的中位数从 0.50 降到 0.20，成对胜率 +1.7 [+0.2, +3.3]。
  - 但只有 33.7% 的 TopCam 配对能启用几何（参考图主轴可靠率仅 44%），L2 −1.6，最大单类型占比从 20.2% 升到 21.8%。
- S03 因 S01 未通过而没有运行。

**Stage 6：CCLM**
- 局部单独 L2：D00（等价性控制）8.1，D01 16.9；与 R14 融合后 30.6，低于 L08-U 的 41.1。在 F-T02 和 F-A07 上同样变差。
- 对比加权确实优于单纯平均（D01 vs D00，+8.9）。但两者都远低于对称最近邻（H7 −18.5），成对胜率 −8.6 [−14.7, −2.9]。
- 原因：CCLM 只用查询到参考的单向支持度，又只对应一张代表参考图，继承了 Phase 10A 中单向匹配的 hub 问题（towel clamp、mayo scissors、probe 频繁成为 Top-1）。
- 中性比较从未被触发（n_eff 阈值过低，起不到作用）；三元环平均每条记录 0.6 个。
- D02–D04 因前置模块未通过，标记为 GATE_NOT_PASSED，未运行。

**Stage 7：组合**
- 链条只保留 A01（P02）。A02–A04 跳过，A05 = R14 + A01。
- 相对 R14：纠正 15、破坏 2（破坏率 4.7%），净纠正分布在 10 个类型上，最大的是 Metzenbaum 剪刀，占 20%。
- 相对 L08-F：唯一图像对净纠正 +3，ΔF1 +6.3，ΔMRR +0.024。

## 4. Gate 与判定依据

| Gate | 结果 | 依据 |
|---|---|---|
| A 表示 | 通过 | P02 通过进入规则（ΔL2 +4.0、ΔMRR +0.065、唯一对净 +6、6 个类型净纠正为正），TopCam 15.3 → 29.8；同预处理下 Local − Global = +9.7 |
| B 判别匹配 | 不通过 | S01、D01 的成对胜率显著下降；S02 的成对胜率提高、止血钳家族也改善，但 hubness 略升（B2 不满足） |
| C 最终识别 | 全部通过 | A05 45.2 ≥ 41.1 + 3.0；高于 Stage 1 最强简单融合 C01-U 的 43.5；相对 L08-F 唯一对净 +3；F1 / MRR 未下降；纠正 15 ≥ 2 × 破坏 2；破坏率 4.7%；最大单类型占比 20%；链条局部 TopCam 29.8 ≥ 15.3；完整 94 类 ≤ 1.07 s / 记录，Top-10 ≤ 0.17 s / 记录 |

Gate C 是研发门槛，不是统计显著性。必须同时看到以下几点：
- H8 的 CI 为 [−5.0, +13.1]，Holm p = 1.0；
- P02 是在同一个 dev_v2 上选出来的，存在选择带来的乐观偏差；
- A05 比 L08-F 只多 5 条记录（51 → 56）。

## 5. 失败机制诊断

- **止血钳家族（30 条）**：R14 6.7、F-A07 20.0、L08-F 16.7、A05 20.0。P02 局部在该家族的成对胜率为 70.1 → 81.2（参照 L04）。绝对水平仍很低，Kelly 只对 1 / 8。
- **针持与组织钳（38 条）**：R14 39.5、L08-F 60.5、A05 57.9。
  - A05 在 Mayo-Hegar 上 10 / 10，Allis 只有 2 / 6（L08-F 为 5 / 6）。
  - Phase 10A 中 L08-F 的 11 个纠正，A05 保留了 5 个；3 个破坏全部恢复。
  - **Phase 10A 的 Allis 集中问题已不存在**（最大单类型占比从 50% 降到 20%）。
- **退步**：Scalpel handle 在 A05 中为 0 / 6（R14 为 2 / 6）；CAKI stable-but-wrong 子集仍是 0 / 17。
- **参考图形式**：在共同覆盖的 110 条记录上，按数量对齐后，链条局部用照片为 36.4，用线图为 23.6，差 +12.7 [−0.9, +26.1]。厂商、型号和数量都是混杂因素，不能解释为单一因果效应。
- **单视角**：P02 局部的 TopCam-only 达到 29.8，高于原 Global I2I（22.6）和同预处理的 Global I2I（27.4）。在 Phase 10A 中，局部方法的 TopCam-only 最多只与 Global 持平。但 A05 的融合依赖双视角的 R14，TopCam-only 融合没有评价。

## 6. 对规定问题的回答

1. **局部特征能否改善更强的全局基线？** 部分能。
   - 原 Uniform 局部分数使 F-T02 +4.8、F-A07 +3.2，都不显著；Foreground 版本在 F-T02 上下降。
   - 换成 P02 局部后，F-T02 + 局部达到 51.6（+12.9，CI 不含 0），但这是次要、探索性的结果。
2. **双视角收益来自什么机制？** 主要是 SideView 对 TopCam 错误类别的抑制（25 / 27），加上两个视角各自独立选择最佳参考图；SideView 很少提供正向证据。
3. **保持长宽比是否有效？** 否。Padding 使局部匹配显著变差（H3）。有效的是放大器械区域（P02），而 P02 本身会造成失真。
4. **Soft Foreground 是否优于 Hard Mask？** 优于 Hard（+4.0，不显著），但不优于 Uniform；没有前景方案进入链条。
5. **Mutual NN 是否缓解错误对应和 hubness？** 否。覆盖率太低，识别崩溃（H5），hubness 也没有降低。
6. **几何约束是否提高局部判别能力？** 结论不确定。它减少了跨部位对应，成对胜率小幅提高，但 L2 不升，适用范围也有限（33.7% 的 TopCam 配对）。
7. **CCLM 是否优于普通局部匹配？** 否。当前形式显著劣于对称最近邻（H7）。
8. **是否改善止血钳等困难类别？** 有改善（成对胜率 70 → 81，L2 6.7 → 20.0），但绝对水平仍低，Kelly 几乎全错。
9. **是否有向单视角迁移的潜力？** 有初步迹象：P02 局部的 TopCam-only 从 15.3 升到 29.8。但裁剪依赖 UFG 专用的前景和托盘规则，HOSPI 上需要换一个与域无关的器械定位来源，目前没有验证。
10. **保留哪些模块，停止哪些？**
    - 保留：对称 Uniform 最近邻、固定 Top-10 RRF、器械区域放大（目前是 UFG 专用实现）。
    - 停止：保持长宽比的 Padding、Soft / 背景抑制前景、覆盖感知 Mutual NN、当前形式的 CCLM。
    - 搁置：几何约束，只保留其诊断价值。
11. **是否值得进入 Phase 10B？** 值得，但只针对简单方法：区域放大 + 对称局部匹配 + 固定 RRF。
    - 进入前，应在独立数据上确认 A05 的增益（dev_v2 上不显著，且有选择偏差）。
    - 不建议继续开发复杂的 CCLM。
12. **下一阶段最有价值的问题：** 局部证据的增益在多大程度上来自"器械区域分辨率"。
    - 能否用与数据集无关的器械定位方法（而不是蓝色托盘颜色规则）得到同样的放大效果？
    - 由此产生的 TopCam 单视角改进，能否在 HOSPI 式单视角场景中保持？
    - 其次，SideView 主要起"否定"作用，提示可以研究显式的负证据，而不是只累积正向相似度。

## 7. 未解决的问题与限制

- 所有结论都是 dev_v2 上的探索性证据。P02 的选择和最终评价使用同一份数据，没有独立验证。
- P02 依赖 UFG-SIC 专用的前景 / 托盘规则。报告中不把它描述为通用或跨域的方法。
- 固定尺寸 SigLIP2 的 Transformer 和 pooling 仍能感知 Padding。排除 Padding token 不等于模型内部不受影响，这可能是 P01 / P03 局部表现差的原因之一，本轮没有单独检验。
- CCLM 的中性证据阈值（n_eff ≥ 16）实际从未触发，说明该可靠性规则在这里没有起作用。
- **案例页面我没有查看。** `SurgIR_Bench/reports/phase10aplus_cases.html` 中的图像（预处理效果、掩膜、互最近邻、热图）需要你在本地检查，例如裁剪是否截掉了器械端部或环柄。Patch 相似度和候选差值不代表器械部件识别。
- 计时：完整 94 类打分（0.83–1.07 s / 记录）比 Phase 10A 报告的 0.54 s 慢，原因是计时脚本的分块设置不同，与方法本身无关。
