# Phase 10A：SigLIP2 局部 Patch 匹配可行性研究（冻结协议）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10a-siglip2-local-feasibility`，基于 `research/phase8-knowledge-utilization`（323b472），独立 worktree |
| 共享工作区 | 未改动；HOSPI G3 所在的 worktree 和服务器运行不受影响 |
| 提交时间 | 本协议提交于任何 dev_v2 局部匹配计算之前 |
| 性质 | **development-set exploratory evidence**：dev_v2 已经过多轮研发实验，本阶段结果不是独立的确认性验证 |
| 取代 | Phase 8 中的草案 `phase10_local_visual_feasibility_protocol.md`（未执行）由本协议取代；草案的 L02（DINOv2）不在本轮范围内 |

提交前已完成的只有 Stage 10A.0 审计：资产指纹、冻结排序复现、编码器结构，以及基于参考图和 4 条 dev 记录的特征一致性检查。这些检查都不计算任何准确率，也不读取 GT。详见 `../reports/phase10a_repository_audit.md` 和 `../reports/phase10a_siglip2_encoder_audit.md`。

## 1. 研究问题

**核心问题：** 冻结 SigLIP2 的空间 Patch 特征，能否在全局图像表示之外，为细粒度手术器械识别提供互补的判别视觉证据？

本阶段是可行性研究，不开发原创算法。匹配公式采用标准的双向最近邻集合匹配。

## 2. 数据与冻结资产

**数据**
- 只用 UFG-SIC dev_v2：124 条记录，94 个唯一图像对（188 张查询图像，按 view 和 sha256 去重）。
- 列表 `benchmark/splits/dev_v2_seed42.json`，sha256 `f0d98ddb…`。
- 不读取 test_v2、HOSPI G1、HOSPI G3。脚本拒绝名称中含 test 的列表；本 worktree 只链接 dev 文件。
- GT 只由独立的评价脚本读取，推理脚本不读取 GT。

**冻结资产**（由审计从实际 manifest 和文件核实）

| 资产 | 指纹 |
|---|---|
| KB v1 | `7ffc2306b2d3…`（133 个文件），运行前后各检查一次 |
| FineG KB v1 | `51316b15d85c…`：373 张参考图，94 个类型，其中照片 127 张、线图 246 张 |
| R12b 参考缓存 | key `9b91aa0b6a74e160`，npz `6c78253e…`，形状 1492 × 768（373 张 × 4 个旋转角） |
| R13 文本缓存 | key `bde838c081be7d99`，npz `37670185…`，94 个类型向量 |
| SigLIP2 | `google/siglip2-base-patch16-384`，revision `f775b65a…`，权重 sha256 `ed72c0ac…` |
| Phase 8 排序 | R12b、R13、R14、K00、F-T02、F-A07 的 sha256 与 Phase 8 manifest 一致 |

**一致性要求**
- 冻结的 R12b、R13、R14 在 124 条记录上与历史排序逐样本一致（审计已确认）。
- 不训练，不微调，不加监督分类头。
- 不新增参考图，不修改任何知识库。
- 不调用 LLM / VLM。
- 不重启 CAKI，不修改 VLM refinement。

## 3. 编码器与 Patch 特征（Stage 10A.0 的审计结论）

**原生输入**
- 处理器把整张图直接缩放到 384 × 384：双线性插值，不保持长宽比，不填充，不裁剪。
- Patch 为 16 像素，网格 24 × 24，共 576 个 token。
- 没有 CLS 等特殊 token，也没有填充 token，所以有效 Patch mask 全部为真。
- token 按行优先排列：token k 对应网格位置（k // 24, k % 24）。审计中扰动单个 Patch 后，只有对应的 token 改变。

**全局特征**
- 视觉塔的 `pooler_output`，即 MAP 注意力池化头的输出，再做 L2 归一化。SigLIP 没有单独的视觉投影层。
- 原有全局路径 `SigLIP2Encoder.encode_images` 保持不变，与冻结缓存逐位一致（差值 0.0）。

**Patch 特征**（预先固定，不搜索层）
- 取最后一层（第 12 层）`last_hidden_state`，即 post_layernorm 之后的输出；每个 token 单独做 L2 归一化。
- 不把池化头作用到单个 token 上。
- 同一次前向同时给出 pooled 和 tokens。新路径的 pooled 与冻结缓存的最大差为 9.2e-7（参考图）和 5.4e-7（查询图），用它替换后 R12b 和 R14 的排序都不变。

**高分辨率（L06 / L07）**
- 使用同一个 checkpoint，处理器缩放到 **768 × 768**，并设 `interpolate_pos_encoding=True`（对 24 × 24 位置编码做双三次插值），得到 48 × 48 = 2,304 个 token。
- MAP 头可以作用于任意数量的 token；没有填充，所以不需要 attention mask。
- 审计确认：在 384 下开启插值与不开启完全相同；768 下输出有限。768 下与 384 下全局特征的余弦为 0.94–0.98。
- **限制：** 该 checkpoint 只在 384 下训练过，768 属于对已有接口的分布外使用。
- 768 是本轮唯一的高分辨率设置，不遍历其他分辨率。选择依据：查询图为 1000 × 1000，768 仍是下采样；在 Mac M2 Max 上编码加匹配约 10 分钟，不占用服务器。

## 4. 方法臂

| ID | 方法 | 分辨率 | 说明 |
|---|---|---|---|
| L00 | Frozen R14 | 原生 | 冻结排序 |
| L01 | Name + Alias RRF | 原生 | Phase 8 的 F-T02（冻结排序副本） |
| L02 | F-A07 | 原生 | Phase 8 的 F-A07（冻结排序副本） |
| L03 | Global I2I | 原生 | 冻结 R12b |
| L04 | Uniform Patch Matching | 原生 | 全部 576 个 token |
| L05 | Foreground Patch Matching | 原生 | 只用前景 token；与 L04 使用同一次编码 |
| L06 | High-resolution Global I2I | 768 | pooled 特征，按 R12b 规则聚合 |
| L07 | High-resolution Foreground Patch | 768 | 与 L05 相同的前景规则和匹配公式 |
| L08-U / F / H | R14 + L04 / L05 / L07 | — | 在 R14 Top-10 内做固定的 RRF 融合，**L08-F 为主要对照** |
| 补充 | SigLIP2 零样本（K00）、R13 | 原生 | 作对照和补充候选来源 |
| 诊断 | L04-qr、L07-U | — | L04-qr 只用查询到参考的单向匹配；L07-U 为 768 下的均匀匹配。不进入主要比较 |

**匹配分数**（对每个查询图像和参考图像对）

    A[i, j] = cos(q_i, p_j)
    S_qr = mean_i max_j A[i, j]
    S_rq = mean_j max_i A[i, j]
    S_local = 0.5 * (S_qr + S_rq)

- 前景版本把 i 和 j 都限制在各自保留的 Patch 内，max 和 mean 都如此。
- 计算按查询块和参考块分块进行，不构造完整的四维张量。每对的结果与分块方式无关，有测试保证。

**参考图、旋转与视角聚合**（与 R12b 完全一致，代码复用 `stage2.rotation_max`、`diag.type_max` 和 `views.mean_views`）
- **topCam：** 先在同一参考图的 0 / 90 / 180 / 270 度四个旋转中取最大，四个旋转不算独立参考图；再在同一类型的参考图中取最大。
- **sideView：** 只用 0 度参考图，在同类型中取最大。
- **记录分数：** (topCam + sideView) / 2。
- **对齐情况：** 唯一的差别是 L04–L07 的对分数换成了局部分数或高分辨率的全局分数；不存在无法对齐的实现差异。

## 5. 前景提取（fgp_v1）

复用已有的 fg_v1 代码（`retrieval/foreground.py`），不引入可训练模型，不使用 GT，也不按类别设定规则。

**像素级 mask**
- **查询图：** fg_v1 的查询 mask，阈值按 topCam 和 sideView 分别固定，再填充孔洞。
- **参考图：** fg_v1 的参考 mask（像素与边框中位色的距离），再填充孔洞。这就是已有的 `domain_repr.silhouette`；照片和线图使用同一规则，线图的轮廓填充后得到器械整体。
- **旋转参考图：** mask 在旋转后的图像上直接计算。
- **表现形式：** 照片和线图按图像本身的表现形式处理，不依赖 GT 类型。

**映射到 Patch**
- 整图直接缩放，所以网格中 (i, j) 号 Patch 对应原图中的矩形：行 [i·H/g, (i+1)·H/g)，列 [j·W/g, (j+1)·W/g)。
- foreground_ratio 是 mask 在该矩形上按面积加权的均值，用 PIL BOX 重采样实现，并有逐像素暴力实现的测试作对照。
- ratio ≥ **0.25** 的 Patch 保留。0.25 是初始工程设置，不代表已验证的最优值，也不根据 dev 的准确率调整。

**失败处理**
- mask 为空，或没有任何 Patch 达到阈值时，该图像回退到全部 Patch，并记录原因。
- 不删除任何查询或参考图，评价分母不变。

**无标签 smoke 结果**（提交前，只用参考图和 4 条 dev 记录，不涉及任何准确率）

| 对象 | 结果 |
|---|---|
| 线图（原生网格） | 原始轮廓像素落在保留 Patch 内的比例：中位数 94.7%，第 10 百分位 82.5%；3 张回退 |
| 照片 | 同一比例的中位数为 96.8% |
| dev topCam | 器械约占 0.5–2.4% 的像素，原生网格下保留 5–21 个 Patch |

这些情况在诊断中按图像形式和视角分别报告。topCam 的 fg_v1 mask 已知会漏掉放在青色支架上的环柄（见 `stage2.py` 的说明），本轮不修改该规则。

**不做的次要实验：** 本轮不做 Foreground Crop（裁剪后重新编码）。主要的 L05 只在 token 层面过滤，与 L04 使用同一编码。

## 6. 候选受控重排（Stage 10A.5）

**候选生成器**
- **主要：** 冻结 R14 的 Top-10。
- **次要：** Name + Alias RRF（F-T02）的 Top-10、F-A07 的 Top-10。
- **补充诊断：** SigLIP2 零样本（K00）的 Top-10。

**重排规则**
- Top-10 内按局部类型分数重排，同分按原顺序；第 10 位之后保持原顺序。
- 候选集合不根据 GT 增减，各生成器之间不合并。
- 重排前后 R@10 必须完全相同，否则判为实现错误并停止。

**组合范围**
- R14 × {L04, L05, L07}，F-T02 × L05，F-A07 × L05 为表 B 的必报行。
- 其余组合作补充。
- 同时报告每个生成器自身的 Top-10 GT 覆盖率。

## 7. 全局–局部融合 L08（Stage 10A.6）

在 R14 Top-10 内：

    S_final(c) = 1 / (60 + rank_global(c)) + 1 / (60 + rank_local(c))

- `rank_global` 是候选在 R14 中的排名（1–10）。
- `rank_local` 是局部分数在同一 10 个候选中的排名。
- 同分按 R14 原顺序，第 10 位之后不变。
- 不用 GT 定权重，不按类别定权重，不搜索权重。
- L08-U、L08-F、L08-H 都报告，L08-F 预先指定为主要对照。

## 8. 评价

**指标**
- L1 Acc、L2 Acc（等于 R@1）、L2 Macro-F1、MRR、R@1 / 3 / 5 / 10 / 20、唯一图像对 L2。
- 评价类型沿用 unified_type_v1：两个合并的 forceps 类型视为同一类。

**纠正与改错**
- 报告 Both correct、Both wrong、Corrected、Corrupted、Net。
- Correction rate = Corrected / 原始错误。
- Corruption rate = Corrupted / 原始正确。
- Conditional correction rate = Corrected / 原始错误中 GT 在 Top-10 内的记录。

**配对判别诊断**（只在评价脚本中用 GT 构造）
- 对 GT 在 R14 Top-10 内的记录，比较 GT 与其余候选的类型分数，分别用全局 I2I（R12b）分数和局部分数：

      胜率 = 平均_记录 平均_c [score(GT) > score(c)]，c 为 Top-10 中评价类型不同于 GT 的候选

- 对 R14 Top-1 错误的记录，干扰项为 R14 的 Top-1。报告四格：Global wrong / Local correct、Global correct / Local wrong、两者都对、两者都错（此处的“对”指 GT 的分数高于干扰项）。
- 只比较排序或胜负，不直接比较两种分数的原始 margin。

**子集**
- 全部 dev_v2、唯一图像对。
- R14 原始正确 / 错误，GT 在 R14 Top-10 内。
- R14 Top-1 错误中的同家族混淆和跨家族混淆（L1 是否相同）。
- 历史 CAKI 的“稳定但错误”记录（17 条，来自 Phase 7A 失败分析，只作探索性诊断）。
- 止血钳家族与其他家族。

**视角**
- 对 L03–L07 分别报告 TopCam-only、SideView-only 和双视角的 L2。
- 单视角使用同一视角规则：topCam 用旋转参考图，sideView 用 0 度参考图。

**参考图形式**
- 限定 GT 类型同时有照片和线图参考图的记录，比较“只用照片”和“只用线图”的 L2 差距，对全局（L03）和局部（L05）分别计算，复用 Phase 8 I-photo / I-illus 的规则。
- 厂商、型号和参考图数量不匹配，属于混杂因素，只作诊断。

**效率**
- Patch 数、参考缓存大小、单张编码时间、单条记录的全类别匹配时间、Top-10 重排时间（只匹配候选类型的参考图）、峰值内存（MPS 驱动显存和进程 RSS）。

## 9. 统计

**方法**（复用 Phase 8 的 `knowledge_utilization.evaluation`）
- 对 L2 正确性和倒数排名做配对 bootstrap，按重复组和 GT 类别两种方式聚类，各 10,000 次，seed 0。
- 唯一图像对上做精确 McNemar 检验。

**主要比较**（预先登记，共 8 个，Holm 校正基于 McNemar p 值）

| # | 比较 | 问题 |
|---|---|---|
| 1 | L04 vs L03 | 局部 vs 全局特征 |
| 2 | L05 vs L04 | 前景过滤 |
| 3 | L06 vs L03 | 全局高分辨率 |
| 4 | L07 vs L05 | 局部高分辨率 |
| 5 | L07 vs L06 | 高分辨率下局部 vs 全局 |
| 6 | L08-F vs L00 | 局部对 R14 的增量 |
| 7 | L08-F vs L01 | 相对 Name + Alias RRF |
| 8 | L08-F vs L02 | 相对 F-A07 |

**证据分级**（对一个比较，Δ 为新方法减去对照）

| 等级 | 条件 |
|---|---|
| 有统计支持 | 主要比较的 Holm 校正 p < 0.05，且重复组 bootstrap 的 ΔL2 CI 不含 0；次要比较以 ΔL2 或 ΔMRR 的重复组 CI 不含 0 为准 |
| 一致正向信号、证据不足 | ΔL2 > 0、ΔMRR > 0、唯一图像对净纠正 > 0，但未达到统计支持 |
| 无实质改善 | 不满足上面两条，且 ΔL2 > −3 个百分点 |
| 明显负面 | ΔL2 ≤ −3 个百分点，或负方向有统计支持 |

置信区间跨 0 不等于“无价值”，少数样本的提升也不等于“显著优于”。

## 10. 研究问题判定规则

每个 RQ 的判定为 SUPPORTED、PARTIALLY_SUPPORTED、NOT_SUPPORTED、INCONCLUSIVE 或 NOT_EVALUATED（被阻塞时）。

| RQ | 依据的比较 | 规则 |
|---|---|---|
| RQ1 局部表示 | L04 vs L03（同时看 L05 vs L03） | 按 §9 分级：有统计支持且 Macro-F1 未降超过 1 个百分点、MRR 未降超过 0.01 → SUPPORTED；一致正向信号 → PARTIALLY；无实质改善或明显负面 → NOT_SUPPORTED；L2 与 MRR 方向相反 → INCONCLUSIVE |
| RQ2 前景 | L05 vs L04 | 同 RQ1 |
| RQ3 分辨率 | L06 vs L03 和 L07 vs L05 | 两者都有支持 → SUPPORTED；只有一个为正向 → PARTIALLY。同时报告 L07 vs L06，用于区分分辨率与局部匹配的贡献 |
| RQ4 判别信息 | 配对胜率（局部 vs 全局），以及 R14 Top-1 错误记录上的四格表 | 胜率差的重复组 CI 不含 0 且为正 → SUPPORTED；为正但 CI 含 0 → PARTIALLY；为负 → NOT_SUPPORTED |
| RQ5 候选消歧 | R14 Top-10 局部重排 vs R14（L04 / L05 / L07） | 以 L05 为主，按 §9 分级；同时报告 Conditional correction rate |
| RQ6 互补性 | L08-F vs L00、L05 重排 F-T02 / F-A07 vs 其生成器 | 三者都为正且至少一个有统计支持 → SUPPORTED；有正有负或都只有正向信号 → PARTIALLY；都不为正 → NOT_SUPPORTED |
| RQ7 错误保持 | L08-F 和 R14 Top-10 局部重排 | Net > 0 且 Corruption rate ≤ 10% → SUPPORTED；Net > 0 但 Corruption rate > 10% → PARTIALLY；Net ≤ 0 → NOT_SUPPORTED。10% 为预先固定的工程阈值 |
| RQ8 参考图域差 | 照片与线图之间的 L2 差距，全局 vs 局部 | 局部的差距比全局小至少 3 个百分点，且局部只用线图时的 L2 不低于全局 → PARTIALLY_SUPPORTED（混杂因素使其最高只能判为 PARTIALLY）；否则 NOT_SUPPORTED；可比记录少于 20 条 → INCONCLUSIVE |
| RQ9 视角敏感性 | Δ(局部 − 全局) 在 TopCam-only 与 SideView-only 上的比较 | 两者符号相反或相差至少 5 个百分点 → SUPPORTED（存在不同敏感性）；否则 NOT_SUPPORTED。描述性判断 |
| RQ10 实用性 | 效率表 | 原生：每条记录的全类别匹配不超过 1 秒（M2 Max），且参考 token 缓存不超过 5 GB → SUPPORTED；只有 Top-10 重排满足 → PARTIALLY；都不满足 → NOT_SUPPORTED。768 单独报告 |

## 11. Go / no-go（研发决策标准，不等同于统计显著性）

**Gate A：局部特征可行性**（L04 或 L05 对 L03）。两条路径满足其一即通过：

- **路径 A1，全部满足：**
  - ΔL2 ≥ +3 个百分点（初步效应量参考，不是唯一硬性条件）；
  - 唯一图像对上的方向相同；
  - ΔMacro-F1 ≥ −1 个百分点，ΔMRR ≥ −0.01；
  - 净纠正不集中于单一 GT 类别：去掉贡献最大的类别后 ΔL2 仍 > 0。
- **路径 A2：** 配对胜率（局部 − 全局）为正，且重复组 CI 不含 0；同时在 R14 Top-1 错误记录上，“Global wrong / Local correct” 多于 “Global correct / Local wrong”。

可视化检查作定性佐证，单独报告，不作硬性条件。

**Gate B：局部重排可行性**（主要看 L08-F，并参考 R14 Top-10 内的 L05 重排），全部满足才通过：

- 相对 R14 的 ΔL2 ≥ +3 个百分点；
- 唯一图像对的净纠正 > 0；
- Corrected ≥ 2 × Corrupted；
- ΔMacro-F1 ≥ −1 个百分点，ΔMRR ≥ −0.01；
- L08-F 的 L2 不低于 L01 和 L02 中较低者减 1 个百分点。

只有单一子集改善而全量明显下降，不算通过。

**Gate C：稳健性与实用性**，全部满足才通过：

- 净纠正中最大单一 GT 类别的占比 ≤ 50%；
- 收益不只来自单一视角，也不只来自单一参考图形式；
- 前景回退的图像不超过 5%；
- 收益可归因于局部匹配本身：L07 − L06 和 L05 − L03 不都 ≤ 0；
- RQ10 不为 NOT_SUPPORTED。

**最终判定**

| 判定 | 条件 |
|---|---|
| GO | A、B、C 都通过 |
| CONDITIONAL GO | A 通过，B 或 C 未通过；或 A 未通过，但 RQ4 / RQ5 / RQ6 中有 SUPPORTED |
| NO-GO | 其余情况 |

NO-GO 时：不开发复杂算法，不做大规模参数搜索；只分析失败来源（编码器、分辨率、前景提取、参考图质量或匹配机制），给出少量 DINOv2 backbone-matched 的局部对照方案，等待负责人决定。

## 12. 停止条件

出现以下任一情况，立即停止受影响的实验：
- 冻结基线无法复现；
- KB 哈希异常；
- 访问测试集；
- GT 进入推理；
- Patch 网格与图像区域不一致；
- 候选集合被意外修改（R@10 变化）；
- 原有全局行为改变。

## 13. 产出

**提交到 Git 的文件**（只含汇总，不含图像和厂商原文）
- `../reports/phase10a_*.md`：仓库审计、编码器审计、基线复现、直接识别、候选重排、融合、配对判别、效率、最终总结。
- 本协议、代码和测试。

**只保存在本地、不提交的文件**
- `retrieval/phase10a_dev_v2/`：Patch 缓存与 manifest、逐对分数、逐记录排序、预测和统计 JSON / CSV。
- `reports/phase10a_foreground_diagnostics.html` 和 `reports/phase10a_patch_matching_cases.html`：包含 benchmark 图像和厂商参考图。

**案例页面的抽样规则**（预先固定）
- 以 L08-F 对 R14 的结果分为四类：Global wrong / Local correct、Global correct / Local wrong、两者都对、两者都错。
- 每类在唯一图像对代表中按 sample_id 的 sha256 排序，取前 4 个。
- 页面不只展示成功案例，并注明 Patch 相似度不等于真实的部件对应关系。

## 14. 修订 1（在任何准确率计算之前）

**时间与状态**
- 在 142177f 之后、任何排序评价或准确率计算之前提交。
- 此前已跑完原生分辨率的逐对分数和约三分之二的 768 分数，用的是旧前景版本 fgp_v1。这些分数没有生成任何排序，也没有读取 GT，现已作废并全部重算。
- 编码缓存不受影响：token 缓存的键不含前景版本。

**修订 1a：Patch 前景比例的实现错误**
- §5 规定 foreground_ratio 是 mask 在源矩形上按面积加权的均值。
- 原实现用 PIL BOX 重采样，新增的逐像素暴力测试显示与定义不符：100 × 100 的图最大偏差 0.11，在 TAU = 0.25 处翻转 46 / 576 个 Patch 的取舍；1000 × 1000 的查询图偏差 ≤ 0.02。
- 现改为可分离的精确分数重叠权重，与暴力实现的差 < 1e-5（测试）。
- 定义不变，只修正实现。

**修订 1b：线图参考图不做 fg_v1 的开运算**
- 任务要求检查线图的 mask 是否误删细长轮廓。无标签检查（只用 373 张参考图，原始笔画像素即与边框中位色距离 > 0.10 的像素）显示：fg_v1 一次迭代的开运算会删除细的绘制线条。
- 被开运算删除超过 20% 原始笔画像素的线图：开运算后有 23 / 246 张，去掉开运算后有 2 张。照片几乎不受影响：中位 1.0%，没有超过 20% 的。
- 因此，线图参考图按其表现形式（KB 元数据 photo / illustration，与类型无关）采用固定规则：fg_v1 参考 mask 去掉开运算，闭运算、连通域过滤和孔洞填充都保持不变。照片参考图与查询图不变。
- 修订后的效果：

| 线图（246 张） | fgp_v1（已修正比例） | fgp_v2 |
|---|---|---|
| 原生网格：原始笔画落在保留 Patch 内的比例，第 10 百分位 | 71.9% | 87.4% |
| 原生网格：该比例低于 80% 的线图 | 44 张 | 11 张 |
| 原生网格：回退 | 3 张 | 0 张 |
| 768 网格：该比例的第 10 百分位 | 78.4% | 93.0% |

**版本：** 前景版本由 fgp_v1 改为 **fgp_v2**，配置文件同步更新。其余设置（TAU 0.25、匹配公式、聚合、候选、融合、统计、判定规则）都不变。

## 15. 结果（按本协议和修订 1 执行一次）

- **完成情况：** 全部可执行的实验都已完成，没有 BLOCKED。768 高分辨率可以运行，但属于分布外使用。
- **报告：** 总结见 `../reports/phase10a_final_summary.md`，各表见 `../reports/phase10a_*.md`。
- **最终判定：CONDITIONAL GO。** Gate A、B 通过，Gate C 未通过：融合的净纠正中，Allis 一个类别占 62.5%；只用照片参考图时，局部方法低于全局。
- **主要发现：**
  - 均匀 Patch 匹配比全局 I2I 高 11.3 个百分点，但 Holm 后不显著；
  - 配对胜率提升 8–11 个百分点，CI 不含 0；
  - R14 加局部的固定 RRF 为 41.1%，比 R14 高 6.5 个百分点；
  - 只用局部分数重排会带来净损失；
  - 前景过滤和 768 分辨率都没有带来整体收益。
