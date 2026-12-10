# Phase 10A+：局部表示与判别式匹配改进（冻结协议）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10aplus-local-matching-refinement`，基于 Phase 10A 结果提交 f7b6957，独立 worktree `.claude/worktrees/phase10aplus-local-refinement` |
| 共享工作区 | 未改动。HOSPI G3 的 worktree（phase8-knowledge-utilization）和服务器运行不受影响；本阶段只在 Mac MPS 上运行，不占用服务器 GPU |
| 提交时间 | 本协议提交于任何新方法的准确率计算之前（包括 Stage 1 的融合方法） |
| 性质 | **development-set exploratory evidence**。dev_v2 已被反复用于研发，本阶段的模块选择和组合都属于开发集研发，不是独立验证 |
| 范围外 | CDPS / RGCT 完整适配、DINOv2 / DINOv3、知识引导 ROI、LLM / VLM、新的可靠性估计器、自适应融合权重学习、test_v2、HOSPI G1 / G3 |

提交前已完成的只有审计：阅读 Phase 10A 的协议、修订、源码、配置和报告；为 Phase 10A 与 Phase 8 的缓存做 sha256 快照；读取图像尺寸、前景面积等无标签统计。这些步骤都不计算准确率，也不读取 GT。

## 1. 研究问题与原则

**核心问题：** 保持几何形态的表示、结构感知的对应关系、以候选为条件的对比式局部匹配，能否提高冻结 SigLIP2 Patch 特征的判别价值和互补价值？

**原则：** 先改善视觉表示，再建立可靠的对应关系，然后研究以候选为条件的判别证据。只有底层视觉证据被证明有用之后，才引入医学知识（本阶段不引入）。

**不做的事**
- 不训练、不微调，不新增模型参数，不加监督分类头。
- 不调用 LLM / VLM，不新增参考图，不修改任何冻结知识库。
- 不做 768 或其他高分辨率实验，只用原生 384。
- 不按准确率搜索参数。本协议中的每个数值参数都在评分前固定。

## 2. 数据、冻结资产与隔离

**数据**
- 只用 UFG-SIC dev_v2：124 条记录、94 个唯一图像对、188 张唯一查询图像（按 view 和 sha256 去重）。
- 列表 `benchmark/splits/dev_v2_seed42.json`。脚本拒绝名称含 test 的列表。worktree 只链接 dev 文件，不链接 test_v2，也不为回归测试重新链接。
- 不读取或运行 test_v2、HOSPI G1、HOSPI G3。不使用 HOSPI 错误案例。

**GT 隔离**
- 推理侧脚本 `phase10aplus_engine.py` 和 `phase10aplus_stage0.py` 不读取 GT。
- 只有评价脚本 `phase10aplus_eval.py` 读取 GT，读取前核对 dev GT 的 sha256 与其 manifest。
- 模块选择（§11）需要评价结果。评价脚本只把选中的模块 ID 写入 `selection.json`，不写任何逐样本 GT；推理侧读取这些 ID，计算下一轮排序。
- GT 不用于选择候选类别、参考图、前景、ROI 或 Patch，也不用于判断某条局部证据是否被采纳。

**冻结资产**（Phase 10A 审计中的指纹，本阶段的 Stage 0 重新核对）

| 资产 | 指纹 |
|---|---|
| KB v1 | `7ffc2306…`，每个推理阶段的前后各检查一次 |
| FineG KB v1 | `51316b15…`：373 张参考图、94 个类型，其中照片 127 张、线图 246 张 |
| R12b 参考缓存 | key `9b91aa0b…`；R13 文本缓存 key `bde838c0…` |
| SigLIP2 | `google/siglip2-base-patch16-384`，revision `f775b65a…`，权重 sha256 `ed72c0ac…`；只用原生 384 |
| Phase 10A 缓存 | `retrieval/phase10a_dev_v2`（只读，符号链接到 Phase 10A worktree）：`native/pairs.npz` sha256 `6ceab333…`，`native/query_3e983646c6fd6300.npz` `49f4c46d…`，`type_scores.npz` `bbe2ec3f…`，`native/ref_tokens/` 24 个 token 文件和 24 个 pooled 文件（2.5 GiB） |
| Phase 8 排序 | `retrieval/phase8_dev_v2/rankings`：R14 `6c1d096f…`、R13 `7164d129…`、K00 `e2e55f4c…`、F-T02 `1e8b6da2…`、F-A07 `0071d074…` |

- Phase 10A 与 Phase 8 缓存全部文件的 sha256 快照保存在 `retrieval/phase10aplus_dev_v2/audit/*_before.txt`。结束时重新计算，必须完全一致。
- 新结果只写入 `retrieval/phase10aplus_dev_v2/`。不同预处理的 embedding 缓存使用不同 key，互不共享（§13）。

## 3. 审计中得到的无标签事实（影响方法解释）

1. **查询图像全部是 1000 × 1000 的正方形。** 因此 P01（保持长宽比 + Padding）对查询图像没有任何作用。P01 只改变参考图，P02 / P03 的裁剪才会改变查询图像的长宽比。
2. **参考图长宽比差异很大。** 宽高比中位数 1.0，但 max(W/H, H/W) 的中位数为 2.45，66.8% 超过 2:1，最极端约 47:1。P00 把这些图直接压成正方形。
3. **SigLIP2 处理器的缩放**（transformers 5.24.1 `SiglipImageProcessor`）与 PIL bilinear 最多相差一个 8 位灰度级（0.0078）；输入已是 384 × 384 时为恒等变换（误差 6e-8）。因此 P01–P03 都用处理器自己的缩放：先缩放到目标尺寸，再在归一化空间做 Padding。正方形图像经 P01 后与 P00 完全相同（测试 `test_p01_square_equals_p00`）。
4. **前景面积**（fgp_v2）
   - topCam 前景像素占比中位数 2.8%，最小 0.39%；前景 Patch 面积和（Σf，单位为 Patch）中位数 16.0，最小 2.3。
   - sideView 前景像素占比中位数 8.6%。
   - 参考图前景像素占比中位数 23%。
   - 这些统计用于定义保守的前景可靠性回退（§7.2）。

## 4. Stage 0：冻结基线复现

- 从缓存复现 L00、L01（F-T02）、L02（F-A07）、L03、L04、L05、L08-U、L08-F，以及 R12b、R13、K00。
- 要求：
  - 逐样本排序与 Phase 10A 排序文件完全一致；
  - 由 `pairs.npz` 重算的类型分数与 `type_scores.npz` 一致（最大绝对差 ≤ 1e-12）；
  - Phase 10A 排序与 Phase 8 排序列表一致；
  - 评价脚本重算的 L2、Macro-F1、MRR 与 Phase 10A 报告一致。
- 核对资产哈希。新引擎用 P00 原生缓存重算 S00 和 M01，必须与 `pairs.npz` 的 L04 / L05 分数在 1e-5 内一致，且排序相同。正式结果中，M00 / M01 直接使用冻结的 `pairs.npz`。
- 运行 Phase 10A 的 32 个测试和全量回归测试。确认唯一的失败 `test_hospi_phase3::test_topcam_training_smoke_in_test_mode` 只是因为 worktree 未链接 test_v2 列表。不为此链接或读取 test_v2。
- **无法复现时先定位原因，不用近似结果替代冻结结果。**

## 5. Stage 1：用已有局部分数补齐强基线融合

只用 Phase 10A 已保存的类型分数和排序，不做新的编码。

**融合规则（与 Phase 10A L08 相同）**
- `rrf_topk`：在生成器冻结的 Top-10 内，`S(c) = 1/(60 + 生成器位置) + 1/(60 + 局部名次)`。
- 局部名次是 c 在同一组 10 个候选中按局部分数（Phase 10A dual 类型分数）的排名，并列时按生成器顺序。
- 最终按 S 降序排列，并列时按生成器顺序；Top-10 之外保持不变。

**方法**

| ID | 候选生成器 | 局部 / 第二分支 |
|---|---|---|
| C00-U / C00-F | R14（L00） | L04 Uniform / L05 Foreground（= L08-U / L08-F） |
| C01-U / C01-F | Name + Alias RRF（F-T02，L01） | L04 / L05 |
| C02-U / C02-F | F-A07（L02） | L04 / L05 |
| C03-U / C03-F | R13（I2T） | L04 / L05 |
| C04-U / C04-F | SigLIP2 zero-shot（K00） | L04 / L05 |
| C05 | R14 | Global I2I（L03 = R12b dual 类型分数），嵌套 RRF |
| C06-U / C06-F | R14 Top-10 | 直接三分支 RRF：`1/(60+r_I2I) + 1/(60+r_I2T) + 1/(60+r_loc)` |
| C07 | R14 Top-10 | 直接三分支 RRF，但第三分支仍是 I2I：`2/(60+r_I2I) + 1/(60+r_I2T)`（控制实验，不是推荐算法） |

- r_I2I、r_I2T、r_loc 是候选在同一组 10 个候选中的名次：
  - r_I2I 按冻结 R12b 排序中的相对位置；
  - r_I2T 按冻结 R13 排序中的相对位置；
  - r_loc 按局部分数排序，并列时按 R14 顺序。
- C06 / C07 的最终排序并列时按 R14 顺序，Top-10 之外不变。
- 每个融合方法与其自己的生成器比较，同时报告生成器的 R@10（GT 候选覆盖率）。
- 检查每个方法的 Top-10 集合和尾部都不变，且 R@10 不变。

## 6. Stage 2：双视角聚合诊断

**表示**：对 Global I2I（冻结 R12b 逐参考分数）、Uniform Patch（L04 的逐对分数）、Foreground Patch（L05）分别计算。

**单视角类型分数**
- topCam：每张原始参考图取 4 个旋转的最大值，再在类型内取最大值。
- sideView：只用 0° 参考图，类型内取最大值。

**聚合方式**

| ID | 聚合 |
|---|---|
| V00 | 两个视角的类型分数取平均（Phase 10A 原规则） |
| V01 | 两个视角的类型名次取平均（名次由 `diag.ranks` 给出，并列时按类型 id），升序；并列时先按 min(r_top, r_side)，再按类型 id |
| V02 | 视角级 RRF：`1/(60 + r_top) + 1/(60 + r_side)`，并列时按类型 id |
| V03 | 每个视角在 94 类上做 z-score（总体标准差），取平均；某视角标准差为 0 时该视角的 z 全部为 0（无信息） |
| V04 | 同一参考图联合：`S_joint(c) = max_{r∈c} [0.5·S_top(r) + 0.5·S_side(r)]`，其中 S_top(r) 是该参考图 4 个旋转的最大值，S_side(r) 是 0° 分数 |

- 主结果使用完整 94 类空间。
- 次要诊断在固定的 R14 Top-10 内：局部单独重排，以及 R14 + V-score 的 RRF。
- 三种表示都使用同一套规则，不为任何方法选择最优聚合。

**诊断**（评价侧）
- 四格表：topCam 与 sideView 各自对 / 错，以及两者都错但双视角正确的记录数；双视角破坏单视角正确预测的记录数。
- 两个视角的 GT 名次分布。
- 两个视角类型分数的方差，以及两者之间的 Spearman 相关。
- 对双视角 Top-1 类型（推理侧可得）和 GT 类型（评价侧）：两个视角是否选中同一参考图，是否同一产品（`product_ids`）、同一厂商（产品 id 冒号前的前缀）。
- 每个类型的参考图数量与该类型最大匹配分数（按记录平均）的 Spearman 相关。
- **SideView 的作用**：在 topCam 错误、双视角正确的记录中：
  - 如果 sideView 自己把 GT 排在第 1，记为"正向证据"；
  - 否则，如果 sideView 把 topCam 的错误 Top-1 排在 GT 之后，记为"抑制错误类别"；
  - 其余记为"仅靠分数叠加"。
  - 同时报告 sideView 中 GT 与该干扰类型的名次分布。

本阶段不开发动态视角权重。

## 7. Stage 3–4：预处理与前景

### 7.1 预处理（Stage 3）

所有预处理对查询图和参考图同样适用。参考图先做无损旋转（0 / 90 / 180 / 270），再在旋转后的图像上计算前景和预处理，与 Phase 10A 相同。

| ID | 定义 |
|---|---|
| P00 | 处理器直接 resize 到 384 × 384（Phase 10A，原生缓存） |
| P01 | **保持长宽比 + Padding** |
| P02 | **Safe Foreground Crop + 直接 resize** |
| P03 | **Safe Foreground Crop + P01** |

**P01**
- 缩放比 s = 384 / max(W, H)；w' = max(1, round(W·s))，h' = max(1, round(H·s))。
- 用处理器缩放到 (h', w')，放到 384 × 384 画布的中央：ox = (384 − w') // 2，oy = (384 − h') // 2。
- 填充值是原图 1 像素边框的逐通道中位数，按处理器的均值和方差归一化。这是固定的"边框中位色"策略，查询图像为托盘色，目录图为背景色。
- 保存仿射变换：x_model = (w'/W)·x + ox，y_model = (h'/H)·y + oy。
- 有效像素掩膜是矩形 [oy, oy+h') × [ox, ox+w')。每个 Patch 的有效比例 v_i 等于 16 × 16 Patch 落在矩形内的面积比例（精确计算）。

**P02 / P03 的 Safe ROI**
- 直接复用 `retrieval/stage2.roi_box`（safe_roi_v2）：前景框外扩 0.15 × 长边，面积 < 2% 或 > 90% 时回退为整图。
- 查询图：掩膜为 fgp_v2 查询掩膜（fg_v1 + 填洞），并用 `stage2.holder_mask` 把与器械相交的托盘支架框并入，以保留搁在支架上的环柄。
- 参考图：用 fgp_v2 参考掩膜（线图不做开运算），不用 holder。
- 裁剪保留原始 RGB 像素，**不做背景白化**。回退的样本保留在评价集中，回退率单独报告。

**掩膜映射到模型坐标**
- 前景掩膜在原图（或裁剪后的图）上计算，再按同一仿射映射到 384 网格。
- 每个 Patch 的前景比例 f_i 是该 Patch 面积中前景所占的精确比例（可分离的面积权重；Padding 区域的前景为 0）。
- 对 P00 / P02，v_i ≡ 1；f_i 与 Phase 10A 的 ratio 定义相同。

**局部匹配中的有效区域**
- 只有 v_j > 0 的 Patch 可以作为最近邻目标。
- 源端平均用 v_i 加权，所以完全位于 Padding 中的 Patch 不参与。
- 固定尺寸的 SigLIP2 Transformer 和 pooling 仍然能感知 Padding 区域。排除 Padding token **不**意味着模型内部不受 Padding 影响。

**评价**
- 每种预处理分别评价 Global I2I（同一前向传播的 pooled 输出，R12b 聚合）和 Uniform Patch Matching（S00 公式加有效权重）。
- 完整 94 类空间，topCam-only、sideView-only 和双视角分别报告。
- 描述性统计：原图长宽比、长宽比失真（P00 / P02 为 max(W/H, H/W)，P01 / P03 为 1）、裁剪前后前景像素占比、有效 Patch 与 Padding Patch 数量、裁剪回退率。

**适用范围**：前景（颜色 / 亮度阈值）与 Safe ROI 属于 UFG-SIC 专用的预处理；保持长宽比属于通用的几何预处理。报告中不把前者描述为具有 HOSPI 跨域能力。

### 7.2 前景加权（Stage 4，P00 特征）

**前景可靠性（无标签，评分前固定）**
- 图像的前景"可靠"需同时满足：
  - 掩膜非空；
  - 有效区域内前景像素占比在 [0.005, 0.90]；
  - Σ_i f_i ≥ 3.0（Patch 当量）。
- 不可靠时，M02–M04、几何约束和 CCLM 的前景权重都回退为均匀权重（w_i = v_i），状态记录在案。
- M01 保持 Phase 10A 的冻结回退：仅在没有任何 Patch 达到 τ 时回退。这样它才能与 L05 完全一致。

**方法**

| ID | 定义 |
|---|---|
| M00 | Uniform：S00（= L04） |
| M01 | 冻结 Hard Mask：f_i ≥ τ = 0.25（= L05） |
| M02 | Dilated Mask：在 24 × 24 网格上把 M01 的 keep 向 8 邻域扩一格，并与有效区域取交；源和目标都限制在扩展后的集合内 |
| M03 | Soft Weighting：w_i = ε·v_i + (1 − ε)·f_i，ε = 0.1；`S_qr = Σ_i w_i·max_j A_ij / Σ_i w_i`，目标为所有有效 Patch；反向对称；S = 0.5(S_qr + S_rq) |
| M04 | M03 + 目标端背景抑制：`A'_ij = A_ij − λ_bg·(1 − f_j/v_j)`，λ_bg = 0.1（qr 方向，目标是参考图 Patch j）；rq 方向对查询端 Patch i 同样处理；平均权重与 M03 相同 |

- M03 只改变平均权重，不改变最近邻目标。
- ε、λ_bg 是计算前固定的工程参数，不做网格搜索。

**前景质量审计**：前景像素占比、前景 Patch 占比、有效加权 Patch 数 Σw_i、连通分量数、沿主轴的覆盖范围（前景沿主轴的投影长度 / 图像对角线）、保留 Patch 极少（≤ 5）的图像、可靠性回退率。是否遗漏端部和环柄无法在无标签条件下自动判定，交由本地可视化人工检查。

**组合（7.4）**：只有当 Stage 3 选出 P*、Stage 4 选出 F*（§11）时，才计算 P* + F*。不做 P00–P03 与 M00–M04 的笛卡尔积。

## 8. Stage 5：结构感知匹配（P00 Uniform 特征）

**S00**：冻结的对称最近邻。A_ij = cos(q_i, p_j)，`S = 0.5[mean_i max_j A_ij + mean_j max_i A_ij]`（带有效权重时为加权平均）。

**S01 覆盖感知的互最近邻**
- NN_q(i) = argmax_{j: v_j>0} A_ij，NN_p(j) = argmax_{i: v_i>0} A_ij。并列时取最小下标（torch argmax 约定）。
- i 与 j = NN_q(i) 是互最近邻，当且仅当 NN_p(j) = i。互匹配构成一一对应。
- 分数：
  - `S_q = Σ_i v_i·mut_i·A_{i,NN_q(i)} / Σ_i v_i`
  - `S_r = Σ_j v_j·mut_j·A_{NN_p(j),j} / Σ_j v_j`
  - `S01 = 0.5·(S_q + S_r)`
- 非互匹配的 Patch 贡献固定的中性值 ν = 0（"无支持证据"）。
- 覆盖率 `coverage = 0.5·(Σ v_i mut_i / Σ v_i + Σ v_j mut_j / Σ v_j)`。
- 同时保存互匹配数、覆盖率和 mutual-only 平均相似度。mutual-only 只用于诊断，不作为识别分数。

**S02 几何感知匹配**
- **主轴**：在模型坐标中，以 f_i 为权重，对 Patch 中心做加权 PCA，得到特征值 λ1 ≥ λ2 和主方向 e1。各向异性 a = 1 − λ2/λ1。
- **长轴坐标**：t_i = (c_i − μ)·e1。范围 [t_min, t_max] 取 f_i ≥ 0.25 的 Patch 的投影最小值和最大值。u_i = clip((t_i − t_min)/(t_max − t_min), 0, 1)，所有 Patch 都有 u_i。
- **几何可靠**需同时满足：
  - 前景可靠（§7.2）；
  - a ≥ 0.5；
  - 至少一个 Patch 的 f_i ≥ 0.25；
  - t_max − t_min ≥ 16 像素。
- **启用条件**：只对 topCam 查询启用，且查询和参考图都几何可靠。sideView（工作端特写）和不可靠的配对使用 S00。
- **分数**：
  - `A^fwd_ij = A_ij − λ_geo·|u_i − u_j|`
  - `A^rev_ij = A_ij − λ_geo·|u_i − (1 − u_j)|`
  - λ_geo = 0.1。
  - 分别对 A^fwd、A^rev 计算 S00 公式，取较大者作为整体方向。每个 Patch 不单独选择方向。
- **诊断**：方向、启用状态、各向异性；跨区域对应比例（查询前景 Patch 中，最近邻目标的 |u_i − u_j| > 0.25 的比例），分别在普通 A 和几何 A' 下计算。
- 不使用 GT 定义手柄端或工作端。不把长轴位置称为已经识别出的器械部件。

**S03 几何感知互最近邻**：在 A'（所选方向）上计算 S01。只有 S01 和 S02 都通过进入规则（§11）时才运行。

**hubness 诊断**（所有局部方法）
- Top-1 预测分布：最大单类型占比、类型熵。
- 最佳参考图被选中的频次。
- 最常见的假阳性参考图（评价侧）。
- 每对图像中最近邻目标的去重比例。many-to-one = 1 − 不同目标数 / 有效源 Patch 数。
- 互匹配覆盖率。
- 候选内 Top-1 的集中度。

## 9. Stage 6：CCLM（Candidate-Contrastive Local Matching）

名称为暂定。本阶段不声称算法原创，后续需要与 CDPS、RGCT 等已有方法比较。

**候选**
- 主要：冻结 R14 Top-10。
- 次要：冻结 F-T02 Top-10、F-A07 Top-10。
- 候选集合之外的类型不参与重排，不根据 GT 添加候选。

**代表参考图（每张查询图像 × 每个候选类型，所有候选同一规则）**
- 用冻结 P00 Global I2I 的逐参考分数选代表图：
  - topCam 取 4 个旋转的最大值，并记住该旋转；
  - sideView 只用 0°。
- r*(c) 取类型内全局分数最高的原始参考图，并列时取下标最小者。
- 同一原始参考图的旋转不是独立参考；不把一个类型的所有参考 Patch 拼接后取最大。
- **次要敏感性分析**：每个类型取全局分数最高的 3 张参考图，不足 3 张时取全部，并报告参考图不足的候选比例；支持度取这些参考图上逐 Patch 支持度的平均值。

**逐 Patch 支持度**（查询 Patch i 对候选 c，只计 v_i > 0 的 Patch）
- 普通：s_i(c) = max_{j: v_j>0} A_ij（对 r*(c) 的选定旋转）。
- 互最近邻：s_i(c) = mut_i·A_{i,NN(i)}，非互匹配时为 0。
- 几何：在该配对的 S02 所选方向上取 max_j A'_ij；未启用几何时等于普通支持度。
- 几何互最近邻：在 A' 上计算互最近邻支持度。

**候选对比**
- d_i(A, B) = s_i(A) − s_i(B)。
- 每个视角：`D_v(A, B) = Σ_i ω_i·d_i / Σ_i ω_i`。

| ID | ω_i 与支持度 |
|---|---|
| D00 | ω_i = v_i，普通支持度（等价性控制：D00 的候选排序等价于按 mean_i s_i(c) 排序，即单向 q→r 平均支持度。它不是新的判别机制） |
| D01 | ω_i = v_i·\|d_i\|，普通支持度（对比加权） |
| D02 | ω_i = w_i·\|d_i\|，w_i 是 F* 的前景权重（M03 / M04 用软权重，M02 用扩展掩膜）；只在 Stage 4 选出 F* 时运行 |
| D03 | ω_i = v_i·\|d_i\|，支持度换成 S* 的对应约束版本（S01 互最近邻，S02 几何，S03 几何互最近邻）；只在 Stage 5 选出 S* 时运行 |
| D04 | ω_i = w_i·\|d_i\|，加对应约束的支持度；只有 D02 和 D03 都通过进入规则时才运行 |

**反对称与中性证据**
- d_i 反对称、|d_i| 对称，A / B 使用同一组查询 Patch，所以 D(A, B) = −D(B, A)。权重和有效区域不随比较顺序改变。
- 有效证据数 n_eff = (Σω)² / Σω²。Σω = 0 或 n_eff < 16 时，该视角的比较为**中性**（D_v = 0，记录状态）。
- 记录级 `D(A, B) = 0.5·(D_top + D_side)`。两个视角都中性时，该比较为中性。

**候选聚合**
- `S_contrast(c) = (1/9)·Σ_{b≠c} D(c, b)`。中性比较按 0 计入，分母固定为 9，所以有效比较少的候选不会获得虚假优势。
- 局部排序：按 S_contrast 降序，并列时按生成器顺序。所有比较都中性时保持原始排序。
- 保存：
  - 成对偏好矩阵；
  - 胜 / 负 / 平（平 = 中性或 |D| < 1e-9）；
  - 有效比较覆盖率；
  - 三元环数（非中性比较构成的锦标赛中 A>B>C>A 的个数）；
  - 局部排序。

**使用方式**
- CCLM 局部单独重排。
- R14 + CCLM、F-T02 + CCLM、F-A07 + CCLM：`rrf_topk`，k = 60，局部名次来自 S_contrast。
- 不搜索融合权重，不训练置信度估计器，不开发新的 CAKI。
- 检查 Top-10 集合、尾部和 R@10 不变。

## 10. Stage 7：受控组合

| ID | 定义 |
|---|---|
| A00 | 冻结 Phase 10A 强基线：融合为 L08-F，局部为 L04（P00 S00） |
| A01 | P* 上的 Uniform S00；没有 P* 时跳过，链条沿用 P00 |
| A02 | A01 + F*（P* ≠ P00 时就是 7.4 的组合）；没有 F* 时跳过 |
| A03 | A02 + S*，在链条当前的特征和权重上计算；没有 S* 时跳过 |
| A04 | A03 + 选中的 CCLM 臂 D*，在链条的预处理上重算；没有 D* 时跳过 |
| A05 | R14 + 链条最后保留的局部（A04 用 S_contrast 名次，A01–A03 用完整类型分数），`rrf_topk`；没有任何模块保留时等于 L08-U |

- 每一步必须相对其直接父步骤通过进入规则（§11）才保留，否则跳过并记录原因。
- A01–A03 在完整 94 类直接识别上比较；A04 在 R14 Top-10 中比较 R14 + A04 与 R14 + A03。
- 最终方法需要报告：
  1. 完整模块消融（表 F）；
  2. 相对直接父方法的增量；
  3. 相对冻结强基线 L08-F 的比较；
  4. 链条局部与同预处理 Global I2I 的比较。
- 次要：F-T02 + A04、F-A07 + A04。

## 11. 模块进入规则与选择规则（评分前固定）

**进入规则 E**：候选模块 X 相对其直接父方法 Y，在同一评价单元上满足以下全部条件：

| 条件 | 内容 |
|---|---|
| E1 | 唯一图像对净纠正 > 0（unique_gained − unique_lost） |
| E2 | ΔL2 > 0，或 ΔMRR ≥ +0.010；并且 ΔMRR ≥ −0.010 |
| E3 | ΔMacro-F1 ≥ −0.020 |
| E4 | 收益不完全来自单一类型：至少两个评价类型的记录级净纠正 > 0 |
| E5 | 有效性：124 条记录全部有排序；需要的分数全部有限；分母不变 |

**评价单元与比较**
- Stage 3–5 的模块（P、M、S）：完整 94 类、双视角、局部单独直接识别。
  - P01 / P02 / P03 与 P00 的 Uniform（L04）比较。
  - M02 / M03 / M04 与 M00（L04）比较。
  - S01 / S02 与 S00（L04）比较；S03 也与 S00 比较。
- Stage 6：R14 Top-10 内的融合排序。
  - D01 与 L08-U 比较（R14 + 同输入的普通 Uniform 局部）。
  - D02、D03 与 D01 比较；D04 与 D01 比较。
  - 只有 D01 相对 L08-U 通过时，CCLM 才有资格进入链条。
- Stage 7：如 §10。

**选择规则**
- 多个候选同时通过时，选 ΔMRR 最大者。如果更简单的候选与它的 ΔMRR 差 ≤ 0.010、且 ΔL2 差 ≤ 1 条记录，改选最简单的那个。
- 复杂度顺序：P01 < P02 < P03；M02 < M03 < M04；S01 < S02 < S03；D01 < D02 < D03 < D04。
- 都不通过时，该阶段的选择为空。依赖它的臂标记为 `GATE_NOT_PASSED`，不计算。

不以单一最高准确率作为模块选择依据。选择只用上述规则，选择结果写入 `selection.json`。

## 12. 评价

**指标**（Phase 8 / Phase 10A 的统一评价器，评价类型为 unified_type_v1）
- L1 准确率、L2 准确率、L2 Macro-F1、Macro Recall、MRR、R@1 / 3 / 5 / 10 / 20、唯一图像对 L2。
- 逐类型、逐家族（L1 家族和 KB 家族）的结果。
- 纠正 / 破坏、净纠正、唯一图像对净纠正、破坏率、条件纠正率（原始错误且 GT 在 Top-10 内）、候选覆盖率（R@10）。
- 成对判别（R14 Top-10 内 GT 与其他评价类型候选的胜率，并列计 0.5）、运行时间。

**统计**
- 重复组聚类 bootstrap 和类别级 bootstrap（10,000 次，seed 0），95% CI。
- 唯一图像对的精确 McNemar 检验。

**主要比较（Holm 校正，共 8 个，ΔL2）**

| # | 比较 | 研究点 |
|---|---|---|
| H1 | C02-F vs F-A07（L02） | 局部 RRF vs 最强全局基线 |
| H2 | C00-F（L08-F）vs C05 | 局部融合 vs 重复 Global I2I 融合 |
| H3 | P01-U vs P00-U（L04） | 保持长宽比 vs 原始 resize |
| H4 | M03 vs M01（L05） | Soft vs Hard Foreground |
| H5 | S01 vs S00（L04） | 互最近邻 vs 对称最近邻 |
| H6 | S02 vs S00 | 几何感知 vs 对称最近邻 |
| H7 | D01 局部单独重排 vs RR-R14-L04 | CCLM vs 同输入的普通局部重排（R14 Top-10） |
| H8 | A05 vs L08-F | 最终组合 vs Phase 10A 强基线 |

其余比较一律标为 secondary 或 exploratory，不因比较数量多而选择性报告显著结果。

**证据等级**（沿用 Phase 10A 协议 §9，`local_visual_matching.evaluation.evidence`）
- 主要比较：
  - Holm p < 0.05 且 CI 不含 0：为正时 statistically_supported，为负时 clearly_negative；
  - 否则 ΔL2 > 0、ΔMRR > 0 且唯一对净纠正 > 0 → consistent_positive_signal；
  - ΔL2 ≤ −0.03 → clearly_negative；
  - 其余 → no_substantive_improvement。
- 次要比较：ΔL2 的 CI 下界 > 0（或 ΔMRR 的 CI 下界 > 0）且 ΔL2 ≥ 0 → statistically_supported，其余同上。

## 13. Gate 与最终判定

**Gate A（表示）通过**，需同时满足：
- A1：P* 或 F* 至少有一个进入（§11）；
- A2：该模块的 topCam-only 局部 L2 不低于其父方法 topCam-only 减 2 条记录（0.0161）。

同预处理下 Local − Global 的差、唯一对净纠正、Macro-F1、单视角表现、前景覆盖都要报告。

**Gate B（判别匹配）通过**：至少一个判别臂 X ∈ {S01, S02, S03, D01, D02, D03, D04}（已运行的）同时满足：

| 条件 | 内容 |
|---|---|
| B1 | R14 Top-10 内成对胜率高于其同输入参照，且重复组 bootstrap 95% CI 下界 > 0。参照：S 臂用 S00 的完整类型分数；D 臂用 L04 的类型分数 |
| B2 | hubness 不变差：最大单类型 Top-1 占比 ≤ 参照的占比。S 臂比较完整空间直接识别；D 臂比较局部单独重排 |
| B3 | 止血钳 KB 家族的成对胜率 ≥ 参照 |
| B4 | D 臂的中性比较占比 ≤ 25% |
| B5 | 相对参照的记录级净纠正来自至少两个评价类型（不只是 Allis） |

**Gate C（最终识别，A05）**，研发门槛，不等同于统计显著：

| 条件 | 内容 |
|---|---|
| C1 | L2 ≥ L08-F + 3.0 个百分点（即 ≥ 55/124 = 44.4%） |
| C2 | L2 高于 Stage 1 所有简单融合臂（C00–C07）中的最高值 |
| C3 | 相对 L08-F 的唯一图像对净纠正 > 0 |
| C4 | 相对 L08-F，ΔMacro-F1 ≥ −0.01 且 ΔMRR ≥ −0.01 |
| C5 | 相对 R14：纠正 ≥ 2 × 破坏 |
| C6 | 相对 R14：破坏率 ≤ 10% |
| C7 | 相对 R14：最大单一类型在正净纠正中的占比 ≤ 50% |
| C8 | 链条局部的 topCam-only L2 ≥ L04 topCam-only − 0.0161 |
| C9 | 成本：Mac MPS 上、参考图 token 已缓存时，完整 94 类局部打分 ≤ 2 s/记录，Top-10 重排 ≤ 1 s/记录 |

**判定**
- **GO**：Gate C 全部通过。
- **CONDITIONAL GO**：未达到 GO，但 Gate A 或 Gate B 通过；或 A05 的 L2 高于 L08-F 且 C3–C7 通过。
- **NO-GO**：其余情况。

如果最终收益主要来自简单预处理或普通 RRF（A04 未进入），报告推荐更简单的方法，不继续开发复杂的 CCLM。每项判定都要给出依据和未解决的问题。

## 14. 研究问题与判定依据

| RQ | 问题 | 主要依据 |
|---|---|---|
| 1 | 局部特征能否改善更强的全局基线 | H1；次要：C01-x vs F-T02，C03-x vs R13，C04-x vs K00 |
| 2 | 双视角收益来自什么机制 | Stage 2 诊断（描述性） |
| 3 | 保持长宽比是否有效 | H3；次要：P03 vs P02、Global P01 vs P00 |
| 4 | Soft Foreground 是否优于 Hard Mask | H4；次要：M03 vs M00 |
| 5 | Mutual NN 是否缓解错误对应和 hubness | H5、hubness 诊断 |
| 6 | 几何约束是否提高局部判别能力 | H6、成对胜率、跨区域对应比例 |
| 7 | CCLM 是否优于普通局部匹配 | H7；次要：D01 vs D00，R14 + D01 vs L08-U |
| 8 | 是否改善止血钳等困难类别 | §15 子集（探索性） |
| 9 | 是否有向单视角迁移的潜力 | 所有主要方法的 topCam-only |
| 10–12 | 保留 / 停止的模块、是否进入 Phase 10B、下一个问题 | 由 §11 的选择和 §13 的 Gate 决定 |

单一比较的判定沿用 Phase 10A 的 `decide`：
- statistically_supported：ΔF1 ≥ −0.01 且 ΔMRR ≥ −0.01 时为 SUPPORTED，否则为 PARTIALLY_SUPPORTED；
- consistent_positive_signal → PARTIALLY_SUPPORTED；
- ΔL2 与 ΔMRR 方向相反 → INCONCLUSIVE；
- 其余 → NOT_SUPPORTED。

## 15. 失败机制诊断、可视化与效率

**子集**（评价侧，只作探索性机制诊断，不据此构造类别专用规则或调参）
- 止血钳 KB 家族（Crile、Kelly 等）：同家族成对胜率、GT 与 R14 Top-1 干扰项的比较、L2、GT 名次、纠正 / 破坏。
- 针持与组织钳：Mayo-Hegar、Allis、Backhaus、Kelly、Mixter、Webster，逐类型净纠正。
  - Phase 10A 中 L08-F 纠正的 11 条、破坏的 3 条，在新方法下是否保留 / 恢复。
  - Allis 的贡献占比。
- hubness：同 §8。
- **参考图形式**：在共同覆盖类型上（GT 类型同时有照片和线图），比较 Photo-only、Illustration-only、All。
  - 数量对齐版本：每个类型两种形式各取 k_c = min(n_photo, n_illus) 张（按 KB 的 `rank_in_type`）。
  - 同时保留 Phase 10A 的未对齐版本。
  - 报告厂商、型号、参考图数量这些混杂因素，不把照片与线图的差异解释为单一因果效应。
- 所有主要方法都报告 topCam-only、sideView-only 和双视角。如果收益只来自双视角聚合，不能声称具有 HOSPI 单视角迁移潜力。

**可视化**（本地 `SurgIR_Bench/reports/phase10aplus_cases.html`，不提交，不发送给任何外部 API）
- 固定抽样：每个类别按 sha256(sample_id) 排序取前 3 条。
- 类别：
  - R14 错 / A05 对；
  - R14 对 / A05 错；
  - 两者都对；
  - 两者都错；
  - 止血钳失败；
  - 前景不可靠（无标签：可靠性回退，或前景占比最低的 topCam 图像）；
  - hubness（局部 Top-1 为最常见预测类型的记录）。
- 每个案例展示：
  - 原始查询图像、P00–P03 预处理结果、原始与新前景掩膜、Patch 网格；
  - Global、原 Uniform / Foreground、新局部的排序；
  - 正确与错误候选的代表参考图；
  - 互最近邻对应、长轴位置与几何对应；
  - CCLM 热图：同时显示支持 A 的区域、支持 B 的区域和无区分力的区域；
  - 最终排序变化。
- Patch 相似度或候选差值不等于器械部件识别，不凭热图声称识别了钳口锯齿或尖端。

**效率**
- 编码时间（每种预处理）、完整 94 类局部打分时间、Top-10 局部匹配时间、候选对比计算时间、峰值内存、缓存大小。
- 候选对比复用每个候选的逐 Patch 支持度，不对每个候选对重复编码。相似度分块计算。

## 16. 工程

**新增模块**（`src/surgir_bench/local_visual_matching/`）
- `preprocessing.py`、`spatial_coordinates.py`、`foreground_weighting.py`、`mutual_matching.py`、`geometry_matching.py`、`candidate_contrast.py`、`view_aggregation.py`、`diagnostics_v2.py`。
- Phase 10A 的模块和 VERSION 不变，因此 Phase 10A 缓存 key 不变。

**缓存**：key 包含模型与处理器指纹、图像 sha256、原始参考 id、旋转、预处理 ID、仿射参数、有效像素掩膜、Patch 网格、前景版本、token 层和匹配配置。不同预处理不共享 embedding 缓存。M02–M04、S01–S03 和 CCLM 复用已有 token。

**脚本**
- `scripts/phase10aplus_stage0.py`：复现与审计，不读 GT。
- `scripts/phase10aplus_engine.py`：编码、匹配、支持度、排序、计时，不读 GT。
- `scripts/phase10aplus_eval.py`：唯一读取 GT 的脚本。
- `scripts/phase10aplus_html.py`：本地可视化。

**配置**：`configs/phase10aplus.yaml`。

**测试**（`tests/test_phase10aplus.py`，用人工构造的 token 和几何验证公式与边界，不代替真实实验）
- 长宽比保持、仿射坐标映射、Padding 排除、Safe crop 回退。
- 软权重归一化、空掩膜处理、均匀权重等价性。
- 互最近邻正确性、覆盖感知匹配。
- 几何方向歧义、几何回退。
- 候选对比的反对称性、候选顺序不变性、中性证据、参考数量控制。
- Top-10 包含、R@10 不变、缓存隔离、冻结 KB 保护、推理不依赖 GT、基线回归、排序确定性。

## 17. 执行顺序、停止条件与修订

**执行顺序**
1. Stage 0。
2. Stage 1、Stage 2（只用已有缓存）。
3. P00 引擎（M、S 变体）与 P01–P03 编码 / 匹配。
4. CCLM D00 / D01。
5. 第一轮评价：选出 P*、F*、S*，判定 D01。
6. 按选择计算 S03、P* + F*、D02 / D03；第二轮评价。
7. 按选择计算 D04 和链条 A01–A05。
8. 最终评价、Holm、Gate、报告、可视化。
9. 提交并推送新分支。

各阶段之间不等待负责人确认。

**停止条件**（只有这些情况才停止，其余继续完成可执行的实验）
- 数据隔离失败（访问 test_v2 或 HOSPI）；
- 冻结资产哈希异常，或 Phase 10A / Phase 8 缓存被修改；
- GT 进入推理；
- 严重实现错误，包括：
  - 冻结基线无法复现；
  - Patch 网格与实际图像区域不一致；
  - 候选集合被意外修改；
  - 新实现改变原有全局模型的行为。

**修订**
- 允许在无标签 smoke test 中修正实现错误。修订记录在 §18 中，写明是否早于评分；受影响的结果重新计算。
- 评分之后发现的实现错误同样修正、记录，并重算所有受影响的结果。

**提交**
- 提交协议、代码、配置、测试和汇总报告（仓库根目录 `reports/phase10aplus_*.md`，只含汇总表，不含逐样本 GT）。
- 不提交：
  - Benchmark 图像、厂商参考图和含图像的 HTML；
  - 缓存、逐样本 GT、模型权重、API 密钥；
  - 硬编码的绝对路径。

## 18. 修订记录

**修订 A1（2026-12-10，早于任何新方法的准确率计算，与代码一同提交）**

1. **P00 / P02 的 Patch 前景比例改用 Phase 10A 的同一函数。**
   - 无标签的 P00 几何复现检查发现：15 张参考图（4 个旋转组）有恰好 0.25 的 Patch 前景比例。新写的通用面积公式与 Phase 10A `patch_ratio` 的浮点舍入不同，使这些 Patch 落在 τ 的另一侧，hard keep 不再与 L05 逐位一致。
   - 修正：无 Padding 时（P00、P02）直接调用 Phase 10A 的 `foreground_patches.patch_ratio`，v ≡ 1；有 Padding 时（P01、P03）用 §7.1 的仿射面积公式。
   - 修正后，P00 前景比例与 Phase 10A 缓存的最大差为 3e-8（缓存为 float32），keep 完全一致。
2. **P03 的填充色**取被 Padding 的那张图（即裁剪后的图）的 1 像素边框中位数。§7.1 中的"原图"，对 P01 指整图，对 P03 指裁剪图。
3. **实现位置**：S01 / S02 / S03 的批量实现在 `matching_v2.py`。`mutual_matching.py` 和 `geometry_matching.py` 是单对 numpy 参考实现，测试中与批量实现逐对比较。

## 19. 结果（按本协议执行后追加）

- 全部结果见仓库根目录 `reports/phase10aplus_*.md`，总结在 `reports/phase10aplus_final_summary.md`。
- 选择结果：P* = P02；F*、S*、D* 均为空（未通过 §11 的进入规则）；D02–D04 与 S03 标记为 GATE_NOT_PASSED，未运行。
- 链条：A01（P02 Uniform）保留，A02–A04 跳过，A05 = R14 + A01。
- Gate A 通过、Gate B 不通过、Gate C 全部通过，判定为 **GO（只针对简单方法）**。
- H8（A05 vs L08-F）：+4.0 [−5.0, +13.1]，Holm p = 1.0。
