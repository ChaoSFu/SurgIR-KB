# Phase 10B.3：知识引导的判别性视觉证据获取（KDVER，冻结协议）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b3-knowledge-guided-evidence`，从 Phase 10B.2 结果提交 `4bb6db7` 建立的独立 worktree（已核实为 10B.2 远端分支最新提交） |
| 科学问题 | 在相同视觉模型、候选类别、参考图及区域预算下，知识引导的部件选择是否优于不使用专业知识的部件选择 |
| 流程 | Single TopCam image → F-T02 Top-10 → 候选条件判别知识 → 部件获取 → 对比式部件匹配 →（门槛通过后）识别 |
| 数据 | 只用 UFG-SIC dev_v2 TopCam：124 条记录、94 张唯一 TopCam 图像、94 类候选 |
| 禁止 | SideView 的像素、特征、分数和排名；test_v2；HOSPI；训练或微调；LLM / VLM；新模型；增加知识库事实；融合权重、阈值或参数搜索 |
| 允许 | 从冻结 KB 派生属性索引和参考图部件索引；从原始分辨率图像裁剪局部区域，用冻结 SigLIP2 重新编码 |
| 提交时间 | 本协议和配置 `configs/phase10b3.yaml` 提交于任何新方法的成对判别结果或识别结果计算之前 |
| 性质 | 全部结果都是 **development-set exploratory evidence**。dev_v2 已被反复使用 |

## 1. 冻结资产

- **知识库：** KB v1（`7ffc2306…`）和 FineG KB v1（`51316b15…`），94 类，373 张参考图。运行前后核对 SHA256，不写入任何 KB 文件。
- **编码器：** SigLIP2 `google/siglip2-base-patch16-384`，revision `f775b65a`。原生 384 输入、原有处理器（双线性缩放到 384 × 384、原有均值和方差），特征为 pooled embedding（`vision_model.pooler_output`，L2 归一化）。
- **候选：** Phase 10B.2 冻结的 TopCam-only F-T02 排名（`B04`，sha256 前缀 `db9b851cf1bd`）的前 10 个 KB 类型。部件方法不增加候选，不改变 Top-10 之外的顺序。
- **定位：**
  - 查询用 Phase 10B.1 的 R03（`gfg_v2`，`configs/phase10b1_localization.yaml`，参数不变）；
  - 参考图用 Phase 10A+ 已验证的 `fgp_v2` 参考图前景（照片与线图规则只依据 KB 中的图像形式，不依据类型）。
- **历史对照：** Phase 10B.2 的 TopCam 排名与类型分数（R03 ROI Global = `G-H00`，R03 ROI Local = `L-H00`，H01 Local = `L-H01`），只读。H01 作为历史探索性结果保留，不进入本轮算法。

## 2. Stage 0：基线复现

从 10B.2 缓存复现以下 TopCam L2，并核对排名文件 SHA256：

| 方法 | 10B.2 ID | 预期 L2 |
|---|---|---:|
| R14 | B03 | 42.7 |
| F-T02 | B04 | 41.9 |
| SurgIR-MG-v1 | B05 | 41.9 |
| R03 ROI Global | B06 | 27.4 |
| R03 ROI Local | B07 | 29.8 |
| F-T02 + R03 Local | B09 | 41.9 |

同时用 10B.2 的成对判别定义复现历史参考值：
- F-T02 排名的同家族胜率 80.3%；
- R03 Global 79.1% / 37.3%（同家族 / GT 对错误 Top-1）；
- R03 Local 75.7% / 37.3%；
- H01 Local 76.3% / 59.3%。

不一致时停止。

## 3. Stage 1：候选条件判别知识

### 3.1 属性索引

**来源：** KB v1 的 `instrument_type_cards.jsonl`（94 个 FineG 类型）和 `facts.jsonl`（冲突与范围字段）。只读，不新增事实。

**每条属性记录的字段：**
- Type ID；
- 属性维度（第 3.3 节的同义组）；
- 规范化取值：小写字符串，布尔值写作 `true` / `false`；
- 部件槽位（KB 的 `configs/observability.yaml`）和映射区域；
- 范围；
- 来源 fact IDs；
- 冲突状态；
- 是否可视觉观察。

**范围分类：**

| 范围 | 来源 | 能否用于类型间判别 |
|---|---|---|
| `TYPE_STATEMENT` | `common_attributes` 中 `manufacturer_type_statement` 为真：厂商对整个类型的陈述 | 可以 |
| `PRODUCT_CONSENSUS` | `common_attributes` 中记录该属性的全部产品取值相同，且至少 2 个产品记录了它 | 可以 |
| `PRODUCT_SINGLE` | 只有 1 个产品记录 | 不可以：这是未经支持的类型级推广 |
| `VARIANT` | `variable_attributes`，不同产品或变体取值不同 | 不可以：变体相关，不是确定性属性 |
| `MANUFACTURER` | `manufacturer_specific_attributes` | 不可以 |

**排除的情况：**
- **冲突：** 任一来源 fact 在 `facts.jsonl` 中 `conflicts_with` 非空，或 `evidence_status` 为 `conflicting`；或者同一类型的同一属性在可用条目中出现不同取值（整个属性都排除）。
- **不可视觉观察：** 属性不在 `attribute_part` 中，或属于 `non_visual`。`non_visual` 包括绝对尺寸、尺寸代号和材料；observability 规则 obs.len / obs.dim / obs.sub 要求有公制参照，托盘级 TopCam 图像无法提供。
- **未知：** 没有记录的属性一律视为未知，**不等于不存在**。只有两类都有明确取值时才比较。

**审计时与 KB 自带的 `discriminative_cards.jsonl` 对照：** 对两者都覆盖的类型对，比较"不同"属性的一致率。只作为审计，不参与选择。

### 3.2 属性到区域的映射（只按属性语义，没有任何类别规则）

| KB 部件槽位（observability.yaml） | 区域 |
|---|---|
| `working_end`、`tips`、`jaws` | WORKING_END |
| `handles`、`ratchet`（"位于指环附近的柄部"，obs.lock.1） | HANDLE |
| `jaws_and_shanks`（比例）、`whole_instrument` | FULL_INSTRUMENT |
| — | CENTRAL_REGION：KB v1 中没有描述关节或中部的属性 |

- 比例属性（`jaw_to_shank_length_ratio`）只映射到 FULL_INSTRUMENT，不转化为单个局部区域的任务。
- **TIP 不实现：**
  - KB v1 中尖端属性很少，而且大多只出现在单侧（只有 `true`，或取值都相同）；
  - TopCam 托盘图像中尖端只有几十个像素；
  - R03 的定位没有尖端粒度。

  因此 `tips` 并入 WORKING_END。

### 3.3 成对差异与知识选择

**同义 / 细化组**（只计一次）：
- `working_end_geometry` = {curvature, angle_deg}
- `teeth` = {toothed, teeth_pattern}
- `gripping_surface` = {jaw_surface, serration_pattern}
- `working_end_form` = {jaw_design, working_end_type, fenestrated}
- `prongs` = {prong_count, prong_pattern, prong_tip}
- `handle` = {handle_design, handle_number}

其余属性各自成为一个维度。同一维度内的属性总映射到同一区域。

**候选对 (a, b) 的有效判别属性**
- 条件：同一属性在 a、b 上都有可用的确定性取值（TYPE_STATEMENT 或 PRODUCT_CONSENSUS），且取值集合不相交。
- 排除：共享取值、任一方未知、冲突、不可观察、变体相关和单产品取值。
- 一个维度只要有一个成员属性不同，就算一个有效判别维度。同一事实的重复来源不重复计数。

**知识选择**（对每个查询 q 和候选对 (a, b)，在任何视觉匹配之前完成）
1. 可用局部区域：WORKING_END、CENTRAL_REGION、HANDLE 中，查询部件有效，且 a、b 各至少有一个有效参考部件（第 4 节）。
2. 对每个可用局部区域，统计映射到它的有效判别维度数。
3. 最大值 ≥ 1 且唯一 → 选中该区域。
4. 最大值并列 → `KNOWLEDGE_AMBIGUOUS`，不用视觉结果或 GT 解除。
5. 只有 FULL_INSTRUMENT 有差异 → `FULL_ONLY`，没有局部选择。
6. 没有任何差异 → `NO_KNOWLEDGE`。

选择只依赖 KB 和部件可用性。这是简单的计数启发式，不声称维度数等于真实的判别重要性。

### 3.4 覆盖审计（报告）

- 有效属性的类别覆盖率；
- 可比较的候选对覆盖率：94 类全部类型对、同家族类型对、F-T02 Top-10 内的候选对；
- 各区域的选择频率，以及知识选择与固定 WORKING_END 一致的比例；
- 有 ≥ 2 个可用局部部件的候选对数量；
- 知识选择不同于 WORKING_END 的候选对数量。

**退化判定：** 如果知识选择几乎总是 WORKING_END，就报告"知识粒度不足"，不再声称实现了有独立贡献的动态区域选择。

## 4. Stage 2：部件提议与语义定位

### 4.1 查询部件

1. **前景：** 在原始 TopCam 图像上按冻结参数计算 R03 前景掩膜，工作分辨率最长边 512。R03 回退（`fallback_full_image:*`）或掩膜像素少于 200 → `LOCALIZATION_FAILED`。
2. **主轴：** 掩膜像素坐标换算回原始分辨率后做 PCA。λ2 / λ1 > 0.25 → `AXIS_UNSTABLE`。PCA 只给几何方向，不给语义。
3. **区域：** 全部前景像素在主轴上的投影范围为 [t_min, t_max]，长度 L。固定的归一化区间：

   | 区域 | 区间 |
   |---|---|
   | END_A | [0.00, 0.45] |
   | CENTER | [0.275, 0.725] |
   | END_B | [0.55, 1.00] |
   | FULL | [0.00, 1.00] |

   每个区间两侧各加 0.05 L 的安全边距。
4. **裁剪：** 在旋转坐标系中取正方形：边长等于含边距的区间长度，中心位于主轴上。用仿射变换**直接从原始分辨率 RGB 图像**采样，没有中间缩放；超出图像的部分用该图像边界带的中位颜色填充。保存原始坐标、旋转角和变换矩阵。之后由冻结处理器缩放到 384。
5. **方向：** END_A 是 PCA 方向投影较小的一端，END_B 是较大的一端。CENTER 只是几何中段，不代表已经识别出关节。

### 4.2 参考图部件

- KB v1 的部件记录（`parts.jsonl`）没有任何边界框或裁剪，所以**没有真实部件标注**。
- 参考图用 `fgp_v2` 前景掩膜和与查询完全相同的轴向分割；不用 10B.1 的 R03，它在参考图上回退率高。原始参考图不修改。
- 每个参考部件编码两个方向（0°、180°），匹配时取最大值。
- **参考图定位审计**（按照片 / 线图分别报告）：掩膜为空或过小、主轴不稳定、角色歧义的比例。
- 只展示部分器械（目录裁图）的参考图无法自动检测，在审查页面中供人工判断。
- 定位失败的参考图没有部件，不把整图回退当成有效语义部件。

### 4.3 语义角色

用冻结 SigLIP2 的 pooled 图像 / 文本 embedding 判断两端的角色。两套措辞独立的模板，都不含类别名称或型号：

| 模板组 | 工作端 | 手柄 |
|---|---|---|
| A | "a photo of the working end of a surgical instrument" | "a photo of the handle of a surgical instrument" |
| B | "the business end of a steel medical device, where it grasps or cuts" | "the end of a steel medical device that is held in the hand" |

- 每组计算 d = cos(END_A, WE) + cos(END_B, H) − cos(END_B, WE) − cos(END_A, H)。
- 两组 d 同号且都不为 0 → 暂定角色：d > 0 时 END_A 为工作端，否则 END_B 为工作端。另一端为手柄，CENTER 为中部区域。
- 两组不一致 → `PART_ROLE_AMBIGUOUS`：WORKING_END 和 HANDLE 不可用，CENTRAL_REGION 仍可用。
- 不使用"哪个方向更容易识别正确"来决定方向。不对任何类别强制分配角色：歧义的器械就保持歧义。

### 4.4 定位验证

- **180° 一致性：** 把图像旋转 180° 后重新运行 4.1–4.3，检查工作端是否落在同一物理端。对全部查询和参考图报告一致率。
- **人工审查页面** `phase10b3_part_review.html`（本地，不提交）：
  - 固定抽样（seed 0）30 张查询和 30 张参考图；
  - 展示原图、前景、PCA 主轴、区域边界、语义角色，以及无效或歧义的原因；
  - 不展示类别 GT 或识别结果。
- **没有人工评价时，明确标记 semantic grounding 未经独立验证。** 模板一致率不等于定位准确率。

## 5. Stage 3：部件表示与匹配

- **特征：** 每个区域裁剪的 SigLIP2 pooled embedding（第 1 节的冻结设置）。不搜索模型、分辨率、层或参数。
- **匹配：** 对候选对 (a, b) 和部件 p，用**同一个**查询区域 q_p：
  ```text
  score_c(p) = max cos(q_p, r)，r 取类型 c 的全部有效参考部件 p，0° 与 180° 两个方向
  delta_p(a, b) = score_a(p) − score_b(p)
  ```
  - 只有 a、b 都有有效参考部件时才计算，否则为 missing evidence：不给分，不计入分母。
  - 天然满足 delta_p(a, b) = −delta_p(b, a)，并有单元测试。
  - 不同候选不会选择不同的查询端点。
- **参考图数量差异：** 作为混杂因素报告（每类有效参考部件数）。另报告 matched-reference 诊断：每个类型只用一个参考部件（FineG rank 最小的有效参考图），重算主要胜率。
- **含义：** 部件相似度只提供类别偏好证据，不等于验证了齿数、锯齿或其他医学属性。
- **预先登记的 token 对照：**
  - 触发条件：在共同子集上，M04 的同家族胜率（唯一图像）≤ M00 在相同候选对上的同家族胜率。
  - 内容：对 M03、M04 的同一批区域计算冻结的 S00（对称最近邻、uniform、576 个 token），作为表示对照。不搜索参数。

## 6. Stage 4：受控对照

全部方法使用相同的候选集合、参考图身份和余弦相似度：

| ID | 方法 | 候选对 delta |
|---|---|---|
| M00 | Whole ROI | 冻结的 R03 ROI pooled 对 P00 参考图（4 个旋转取最大）的类型分数之差，即 R03 ROI Global |
| M01 | 固定网格区域 | 前景掩膜的轴对齐外接框，沿长边用同样的 3 个区间和同样的正方形裁剪规则。区域对应：同区域 0°，或对端 180°。3 个区域的 delta 等权平均（只平均双方都可用的区域） |
| M02 | 轴向几何区域 | 同 M01，但用 PCA 主轴（END_A、CENTER、END_B），不用语义角色 |
| M03 | 均匀语义部件 | 共同可用的语义部件（WORKING_END、CENTRAL_REGION、HANDLE）的 delta 等权平均 |
| M04 | 固定工作端 | WORKING_END 的 delta |
| M05 | 随机可用语义部件 | 在共同可用的语义部件中均匀随机选择；成对胜率用全部部件枚举得到的**精确期望**，不用随机种子 |
| M06 | 知识引导语义部件 | 第 3.3 节选中的部件的 delta。知识选择在视觉匹配之前产生；歧义、只有 FULL、没有知识时为 missing evidence |

- M01 与 M02 区域数、相对面积和编码数量相同。
- **打乱知识对照：** 只在至少 2 个可用部件、且知识选择不同于 WORKING_END 的候选对上做。用该子集内其他候选对的知识选择的经验分布（只取本候选对可用的部件）计算精确期望。子集为空时不运行，也不人为制造。

## 7. Stage 5：机制优先的评价

推理侧不读 GT。全部候选对证据冻结（带 SHA256 manifest）后，独立的 evaluator 才读取 dev GT。

**GT 代表类型：** F-T02 Top-10 中评价类型等于 GT 的 KB 类型里排名最靠前的那个。

**成对指标**（与 10B.2 相同的胜负记法：赢 1、平 0.5、输 0）：

| 指标 | 定义 |
|---|---|
| GT vs other（主要） | GT 代表类型对 Top-10 中其他全部候选 |
| GT vs wrong Top-1 | F-T02 Top-1 错误时，GT 对该 Top-1 |
| Same-family | GT 对同家族候选 |
| 覆盖率 | 各方法在 GT 相关候选对中有证据的比例 |

- 聚合：每张唯一图像先在其候选对上取平均，再在图像间平均（唯一图像层面为主），同时报告记录层面。
- **历史对照**（F-T02 排名、R03 Global、R03 Local、H01 Local）在**相同候选对和子集**上重新计算，不直接引用不同分母的结果。

**主要比较**（GT vs other 胜率，Holm 校正 4 项）：

| 比较 | 检验内容 |
|---|---|
| M02 vs M01 | 结构感知裁剪，两者共同可评价的候选对 |
| M06 vs M05 | 知识引导 vs 随机部件 |
| M06 vs M04 | 知识引导 vs 固定工作端 |
| M06 vs M03 | 知识引导 vs 均匀部件 |

- 后三项都在 M06 有证据、且对照方法也有证据的候选对上比较。
- 区间：以唯一图像为聚类单位的 bootstrap（10 000 次，seed 0），95% 百分位区间，双侧 p 值下限 1 / 10 000。
- **四个子集分别报告：**
  1. 全部查询及覆盖率；
  2. 全部主要方法（M00–M06）共同可评价的候选对；
  3. 有 ≥ 2 个可用部件的可选择子集；
  4. 知识选择与固定工作端不一致的子集。
- covered-only 的结果不与基线的全量结果直接比较。

**可行性门槛**（预先登记）
- 至少 20 张唯一查询图像同时满足：
  - F-T02 Top-1 错误；
  - GT 在 Top-10 内；
  - （GT, F-T02 Top-1）这一对有 ≥ 2 个共同可用的局部语义部件，且知识选择有效（唯一选中）。
- 另外要求：这些图像中至少 20 张的知识选择不同于 WORKING_END（**知识变化门槛**）。只有这时 M06 才可能与 M04 不同。
- 任一项不满足 → 知识引导结论为 **INCONCLUSIVE**，但仍报告全部结果。
- 20 张只是最低的探索门槛，不代表统计功效充足。

**证据门槛**（全部满足才把知识引导视为有潜力的模块）
1. M06 − M04 > 0 且 M06 − M05 > 0（GT vs other，共同子集，唯一图像层面）；
2. 记录层面同样为正；
3. 同家族胜率 M06 高于 M04 和 M05；
4. 按 GT 类别统计 M06 相对 M04 的正向净胜：单一类别占比 ≤ 50%；
5. M06 在 GT 相关候选对上的覆盖率 ≥ M04 覆盖率的 50%。

**瓶颈判别**（描述性，可同时成立）

| 瓶颈 | 条件 |
|---|---|
| 知识 | 可评价候选对中知识选择非 WORKING_END 的比例 < 10%，或可行性 / 知识变化门槛不满足 |
| 定位 | 查询或参考图部件有效率 < 70%，或角色歧义率 > 30% |
| 视觉表示 | M04 和 M03 的同家族胜率都不高于 M00（相同候选对） |

## 8. 最小最终识别（只在证据门槛通过后执行）

- **部件分数：** part_score(c) = Σ 有效的成对偏好 / (K − 1)。赢 +1、输 −1，平局和 missing 记 0，K 为候选数。同分按 F-T02 原顺序。报告每个候选的有效比较次数。
- **融合：** 部件排名与 F-T02 做固定 RRF（k = 60），只重排 Top-10，尾部不变；没有有效部件证据时保持 F-T02。
- **比较：** R14、F-T02、SurgIR-MG-v1、F-T02 + R03 Local、F-T02 + Uniform Parts、F-T02 + Working End、F-T02 + Knowledge-guided Parts。
- **指标：** L1、L2、Macro-F1、MRR、唯一图像 L2、纠正 / 破坏、破坏率、运行时间。
- **门槛**（相对 R14 和 F-T02）：
  - ΔL2 ≥ 3 pp；
  - 唯一图像净纠正 > 0；
  - 纠正数 ≥ 2 × 破坏数；
  - 破坏率 ≤ 10%；
  - ΔMacro-F1 ≥ −1 pp；
  - ΔMRR ≥ −0.01。
- 不新增投票、margin 门控或权重搜索。

## 9. 决策

| 结论 | 条件 |
|---|---|
| GO | 证据门槛通过，并且最终识别通过全部门槛 |
| CONDITIONAL GO | 证据门槛通过，但最终识别或工程条件未全部满足 |
| NO-GO | 可行性和知识变化门槛都满足（覆盖充分），但证据门槛未通过 |
| INCONCLUSIVE | 可行性门槛或知识变化门槛不满足：知识覆盖、部件定位或样本规模不足以检验假设 |

无论结论如何，本轮结束后停止。不运行 test_v2、HOSPI，不换模型，不做参数搜索。

## 10. 工程

- **新模块**（`src/surgir_bench/kdver/`）：
  - `knowledge.py`：属性索引、区域映射、成对差异、知识选择；
  - `parts.py`：PCA 轴向区域、正方形仿射裁剪、语义角色；
  - `matching.py`：对比式部件匹配、M00–M06、精确随机期望、打乱知识对照、部件分数聚合。
- **脚本：**
  - `run_phase10b3.py`：audit / knowledge / parts / encode / evidence / timing，不读 GT；
  - `eval_phase10b3.py`：stage0 / full；
  - `phase10b3_reports.py`；
  - `phase10b3_html.py`：本地页面，不提交。
- **保证与测试：** KB 不变、无 SideView、推理不读 GT、部件选择确定、候选对交换反对称、同一查询区域、missing 不产生负分、候选集合和尾部不变、拒绝 test 列表。
- **提交：** 只提交代码、配置、测试和汇总报告。部件索引、特征、逐候选对证据、评价 JSON 和 HTML 只保留在本地。
- **报告**（`reports/`）：
  - `phase10b3_knowledge_audit.md`
  - `phase10b3_part_representation.md`
  - `phase10b3_knowledge_contribution.md`
  - `phase10b3_final_summary.md`

  另有本地的 `phase10b3_evidence_cases.html`。

## 11. 修订记录

（提交时为空。）
