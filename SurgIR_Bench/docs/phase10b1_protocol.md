# Phase 10B.1：通用器械定位与单视角检索（冻结协议）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b1-domain-independent-localization`，从 Phase 10B.0 结果提交 `b94a4f4` 建立的独立 worktree |
| 隔离 | 不修改 Phase 10A / 10A+ / 10B.0 / HOSPI G3 工作区，不修改 SurgIR-MG-v1 的预测、排名、代码、参数和结果；全部在 Mac MPS 上运行，不占用服务器 GPU |
| 数据 | 只用 UFG-SIC dev_v2（124 条记录，94 个唯一图像对，188 张查询图像）。主要终点为 TopCam-only，SideView-only 和 Dual-view 为次要诊断 |
| 提交时间 | 本协议提交于任何新方法的识别准确率计算之前。Stage 0 的冻结基线复现和候选覆盖口径审计已完成，见第 3 节 |
| 性质 | 本轮全部识别结果都是 **development-set exploratory evidence**。dev_v2 已被反复使用，统计显著性不表示独立确认 |
| 不宣称 | 不宣称已实现跨域泛化。这里的 domain-independent 只表示算法不使用某个数据集的托盘颜色、相机视角或器械类别规则；真正的跨域泛化需要后续外部数据验证 |
| 原则 | Improve instrument localization and single-view visual evidence before developing more complex matching or fusion mechanisms |

## 1. 冻结方法与资产

**SurgIR-MG-v1（Phase 10B.0，不修改）**
- 组成：
  - F-T02：R12b Global I2I 与 Phase 8 T02 Name + Alias I2T 的 RRF，k = 60。
  - P02 Safe Foreground Crop。
  - S00 Uniform Patch Matching，即全部 576 个 token 上的对称最近邻。
  - F-T02 Top-10 内的嵌套 RRF，k = 60。
  - 原有的旋转规则与参考图聚合规则。
- 本轮所有新方法使用独立实验 ID，输出写入 `retrieval/phase10b1_dev_v2/`，不覆盖任何历史缓存。

**知识库**
- 与历史 UFG-SIC 实验相同：KB v1（`7ffc2306…`）、FineG KB v1（`51316b15…`）、94 类候选、373 张参考图（127 张照片、246 张线图）。
- 运行前后核对完整 SHA256。
- 允许为原有参考图生成新的 ROI 和特征缓存，但不新增、删除或替换参考图。
- 不加载 KB v2、KB v3、Text KB 1.0 或 HOSPI G3 Extension。

**识别编码器**
- `google/siglip2-base-patch16-384`，revision `f775b65a`。
- 冻结项：image processor（384 × 384 bilinear resize）、`last_hidden_state`（576 个 token，逐 token L2 归一化）、pooled 输出（MAP pooling head）。
- 不训练，不使用 768 分辨率，不调用 LLM / VLM。

**单视角构造**
- TopCam-only 的 F-T02 从单视角重新开始：
  - `views.r12b_view(topCam, rotated_refs)`；
  - `scoring.text_scores([topCam])`；
  - 两者 RRF。
- SideView-only 同理，使用 `upright_refs`。
- 不使用双视角候选集冒充单视角检索。

## 2. 研究问题

| RQ | 问题 |
|---|---|
| RQ1 | 能否不用数据集专用的背景或支架规则实现以器械为中心的 ROI 定位？ |
| RQ2 | 通用定位能否改善器械的有效视觉表示？ |
| RQ3 | 基于 ROI 的局部 patch 匹配能否在单视角下改善强全局图文检索基线？ |
| RQ4 | 局部匹配能否提供同一裁剪图全局嵌入之外的信息？ |
| RQ5 | 改善时破坏率是否可控？ |
| RQ6 | 收益是否不依赖双视角互补？ |
| RQ7 | 剩余错误分别来自定位、表示、参考图覆盖还是全局–局部融合？ |

## 3. Stage 0（已完成，均为冻结方法）

**3.1 基线复现**

运行 `scripts/run_phase10b1_retrieval.py baselines` 与 `scripts/eval_phase10b1.py stage0`，在 dev_v2 上分别按 TopCam-only、SideView-only 和 Dual-view 复现以下 33 个排名：
- R12b、R13、R14、T02、F-T02；
- P00 Uniform、P02 Global、P02 Uniform；
- SurgIR-MG-v1；
- F-T02 + P00 Local、F-T02 + P02 Global。

复现结果：
- 与 `diag_dev_v2`、Phase 8、Phase 10A+ 和 Phase 10B.0 dev 的冻结排名逐条一致；
- SurgIR-MG-v1 的 Dual-view L2 为 51.6，相对 F-T02 纠正 16 条、破坏 0 条。

本轮的主要参照是 dev TopCam-only：

| 方法 | L2 |
|---|---:|
| F-T02 | 41.9 |
| SurgIR-MG-v1 | 41.9 |
| R14 | 42.7 |
| R12b | 22.6 |
| P02 Local | 29.8 |
| P00 Local | 15.3 |

**3.2 候选覆盖口径**

运行 `scripts/audit_phase10b0_coverage.py`，对冻结的 10B.0 test 排名做独立只读审计，只输出汇总，不向研发传递逐样本信息。
- 10B.0 中的 R@10 84.7% 与“GT 在 Top-10 内 431/516”是两种定义：
  - 前者按去重后的评价类型序列计算（437/516）；
  - 后者是前 10 个 KB 类型映射后的重排序候选集（431/516）。
- 两者的差异来自分类体系中“standard dressing forceps + toothed tissue forceps”的合并，不是评价错误。
- 条件纠正率的分母 273 采用候选集口径。主要比较不受影响。
- 详见 `reports/phase10b1_candidate_coverage_audit.md`。

**3.3 单视角失败诊断（dev）**

TopCam 上 SurgIR-MG-v1 相对 F-T02 为：纠正 4、破坏 4、净 0。

参考图 hubness 明显：P02 下，94 张 TopCam 查询的最佳参考图只有 25 张不同图像，排名第一的一张占 20%，前 5 张占 57%。详见 `reports/phase10b1_baseline_audit.md`。

## 4. 定位方法（全部冻结）

**4.1 共同要求**
- 定位器只接收图像本身和自己的冻结配置。
- 不读取 GT、类别标签、候选名称、数据集名称或视角元数据。
- 不依赖蓝色托盘或支架检测，不设 TopCam / SideView 专用阈值。
- 输出统一为（`localization/base.make_result`）：
  - 原图坐标的 bbox；
  - 可选的 mask，没有就记为 None，不伪造；
  - status、fallback、ROI 面积比；
  - 无标签质量诊断；
  - 模型指纹和配置 hash。
- 不输出类别。

**4.2 共同 ROI 处理**（R01–R05）
- 在原始 RGB 上裁剪，不白化背景，不 padding；裁剪后由 processor 直接 resize 到 384 × 384，全部 576 个 patch 参与匹配。
- R03–R05 沿用 P02 的安全规则（`roi_safety.safe_box`，与 `stage2.roi_box` 去掉支架合并后的算术完全相同）：
  - 核心框四边各扩展 round(0.15 × 长边)，再裁到图像内；
  - 面积 < 2% 或 > 90% 时回退整图。
- 不按识别准确率搜索安全边距。

**4.3 实验臂**

| ID | 定位 | 说明 |
|---|---|---|
| R00 | 整图 | 复用 Phase 10A P00 查询 token |
| R01 | 固定中心裁剪 | 中央 round(0.8 W) × round(0.8 H)，偏移 floor((W − w)/2)，无回退 |
| R02 | 冻结 P02（仅查询侧） | `safe_roi_v2`，复用 Phase 10A+ P02 查询 token。UFG 专用对照，不属于通用方法；与历史“查询 + 参考”两端 P02（A04）分开命名 |
| R03 | 通用前景 ROI（`gfg_v1`） | 非学习方法，见 4.4 |
| R04 | SigLIP2 边界对比显著性 ROI（`sal_v1`） | 同模型特征，见 4.5 |
| R05 | SAM 非背景 ROI（`seg_v1`） | 额外的通用分割模型，见 4.6 |
| AMC-R03/R04/R05 | 面积匹配中心裁剪 | 机制诊断：取对应自动 ROI 的同样 w × h，放在图像中心（面积比和长宽比自动一致，w ≤ W、h ≤ H，不会越界）；自动 ROI 回退时取整图。用于区分单纯放大与定位质量，不是独立定位器 |

R03、R04、R05 是主要研究对象。

**4.4 R03 通用前景**（`generic_foreground.py`；颜色阈值加 Otsu 项和 3 × 3 去噪，见修订 A1）
1. 工作副本：长边 ≤ 512，转换到 CIE-Lab（D65）。
2. 背景模型：
   - 取边界带（短边的 4%，至少 2 px）中的像素，做 k = 3 的确定性 k-means：初始中心为 L* 的第 10、50、90 百分位，迭代 10 次。
   - 丢弃占边界带 < 5% 的簇，避免触及边界的器械被当作背景。
3. 前景线索：
   - 颜色：到最近背景中心的 Lab 距离 > max(12, 边界带中该距离的 P90)；
   - 边缘：σ = 1 的高斯平滑后，|Sobel(L*)| / 8 > max(8, 1.5 × 边界带 P95)；
   - 两者取或。
4. 清理：
   - 闭运算，半径为长边的 1%；不做开运算，以保留细长结构；
   - 填洞；
   - 去掉完全落在边界带内的连通区域；
   - 去掉面积小于 max(0.05% 图像, 5% × 最大区域) 的连通区域；
   - 其余区域全部保留，不采用“只留最大区域”的规则。
5. 可靠性：mask 为空，或占图像 > 60%（背景模型失败）时回退整图。
6. 输出框：mask 的紧致框按外扩取整映射回原图，再按 4.2 处理。

**4.5 R04 SigLIP2 边界对比显著性**（`siglip2_saliency.py`）
- 输入是整图的冻结 576 个 token，即 Phase 10A 的 P00 token；全局检索本来就需要这次前向，没有新增编码。
- 计算方法：
  - b_i：token i 与最外圈 92 个 ring token（不含自身）余弦相似度中最大 8 个的均值；
  - s_i = 1 − b_i；
  - 显著：s_i > max(s 的 Otsu 阈值, ring token 上 s 的 P95)；
  - 在网格上做 8 邻域连通，去掉小于 max(2 个 token, 10% × 最大区域) 的区域。
- 回退：没有显著 token，或显著 token 超过 60% 网格时回退整图。
- 坐标：网格框 × 16 px 得到模型坐标，按 W/384、H/384 外扩取整映射回原图，再按 4.2 处理。
- 依据是 boundary prior 的图形–背景对比。只实现这一种方法：
  - 不搜索 layer、head、PCA 分量或阈值；
  - 不使用文本或提示，不使用注意力图。
- 接口审计记录在 `retrieval/phase10b1_dev_v2/audit/audit.json`：
  - 当前 sdpa 实现不返回 encoder attentions；
  - pooling head 是 `SiglipMultiheadAttentionPoolingHead`；
  - 不假设注意力图等同于分割。

**4.6 R05 通用分割**（`generic_segmentation.py`）

模型：
- `facebook/sam-vit-base`，revision `70c1a07f894ebb5b307fd9eaaee97b9dfc16068f`，Apache-2.0。
- 约 93.7 M 参数，权重 sha256 `892c410e…`。
- 下载已获负责人同意，在本地 MPS 运行，不调用云端 API。

automatic mask generation：
- 使用 transformers 的 `mask-generation` pipeline，参数全部为库默认值：32 × 32 点阵，`pred_iou_thresh` 0.88，`stability_score_thresh` 0.95，`crops_nms_thresh` 0.7，不使用 crop layer。
- 唯一的空间提示是固定点阵：没有类别、文本或 GT 框。

mask 选择规则：
- 背景类：面积 ≥ 80%，或覆盖 ≥ 20% 的图像边界像素，或接触 ≥ 3 条边。
- 碎片：面积 < 0.1%。
- 其余为物体 mask，取它们的并集。这样一个器械的多个部件可以合并；不采用最大 mask 规则或长宽比规则。
- 并集中小于最大连通区域 5% 的部分丢弃。
- 回退：没有物体 mask，或并集超过 60% 时回退整图。
- 输出框按 4.2 处理。

整轮只用这一个分割模型，不做模型排行榜。

**4.7 参考图 ROI**（只用于 Stage 4）

每张原始参考图只在 0° 图像上定位一次，ROI 随图像做无损直角旋转（`roi_safety.rotate_box`，与 `stage2.rotate` 一致），四个旋转都裁剪同一内容。

## 5. 无标签定位检查（准确率计算之前）

**5.1 统计项**

逐个方法统计：
- 成功裁剪率、回退率及回退原因；
- ROI 面积分位数、宽高；
- 自身 mask 的前景占比（没有 mask 时记为 NOT_AVAILABLE）；
- 裁剪中心、尺度、贴边率；
- 无效或空 ROI 数；
- 每张图耗时和峰值内存。

**5.2 截断代理**

指标为：UFG 专用 fgp_v2 查询 mask 落在 ROI 外的比例，以及与冻结 P02 框的 IoU。
- 两者都只是无标签的**代理**，不是 GT，也不作为任何定位器的输入。
- Gate A6 规定：TopCam 上“fgp_v2 mask 超过 10% 在 ROI 外”的图像比例 ≤ 10%。

**5.3 审计页面与定位质量表述**

本地审计页面：`SurgIR_Bench/reports/phase10b1_localization_audit.html`。
- 固定抽样：随机样本、细长、小前景、高反光、回退、方法间差异大的样本。
- 页面只在本地查看，图像不发送给任何外部服务；Agent 本身不查看图像。
- 报告写明：Localization quality is assessed using engineering diagnostics, not annotated segmentation ground truth.

**5.4 实现修订规则**

允许在这一阶段修正**实现错误**，例如坐标映射或越界。修订必须：
- 记入第 12 节；
- 作废受影响的缓存。

看到识别结果之后不修改任何参数。

## 6. Stage 3：查询侧定位对照

**6.1 参考侧固定**

所有 R00–R05、AMC 只改变查询图像。参考侧固定为冻结的整图参考表示：
- Phase 10A P00 token 与 pooled 特征；
- 373 张参考图，原有旋转与类别聚合；
- TopCam 对 4 个旋转取最大值，SideView 只用 0°，类型内取最大值，Dual-view 取两视角平均。

**6.2 表示比较**

同一个 ROI、同一次 SigLIP2 前向同时得到 pooled 和 token：
- `Q-Rxx-G`：裁剪图 Global I2I；
- `Q-Rxx-L`：裁剪图 S00 Uniform Patch。

两者都在完整 94 类空间上直接识别。

**6.3 融合**

候选生成器统一为原图冻结 F-T02（G0），即 TopCam-only 主分析中的单视角 F-T02。所有记录的候选集合完全一致，不用 ROI 图像重建 F-T02。
- `G1-Rxx`：F-T02 + ROI Global；
- `G2-Rxx`：F-T02 + ROI Local。

两者都是 Top-10 内等权 RRF（`candidates.rrf_topk`），k = 60，沿用原有并列规则、候选集和尾部顺序。
- 不开发可靠性门控，不搜索局部 / 全局权重。
- 检查项：Top-10 集合、尾部顺序和 R@10 / R@20 不变，否则视为实现错误。

## 7. Stage 4：参考侧定位消融（最多一个通用定位器）

**7.1 进入规则**（预先登记，`eval_phase10b1.py select`，只输出方法 ID）
- 合格：通过 Gate A。
- 默认选择最简单的合格方法，顺序为 R03（无模型）→ R04（同一模型）→ R05（额外模型）。
- 更复杂的合格方法只有同时满足以下两条时才替换：
  - G2 TopCam L2 至少高 3 个百分点；
  - 相对 G0 的破坏率不更高。
- 没有合格方法时，本阶段记为 GATE_NOT_PASSED。

**7.2 消融设计**

| ID | 查询 | 参考 |
|---|---|---|
| A00 | 整图 | 整图 |
| A01 | 通用 ROI | 整图 |
| A02 | 整图 | 通用 ROI |
| A03 | 通用 ROI | 通用 ROI |
| A04 | 冻结 P02 | 冻结 P02（= 历史两端 P02；A04-FL 必须与 SurgIR-MG-v1 逐条一致） |

每一行都评价 Global、Local、F-T02 + Global、F-T02 + Local 四种方式。

## 8. Stage 5 / 6：诊断

**8.1 Stage 5**
- 所有诊断都固定同一个 F-T02 Top-10。内容：
  - GT 在 Top-10 的比例，融合前后 GT 的排名；
  - Local-only 排名，全局–局部一致性；
  - 纠正、破坏、都对、都错。
- 成对判别：
  - GT 对全部竞争者，以及 GT 对 F-T02 Top-1 干扰项；
  - 同家族对跨家族（taxonomy L1）、止血钳家族；
  - Crile / Kelly、Metzenbaum / Mayo、Allis / Babcock、持针器 / 止血钳。
  - 这些只作事后探索，不用于类别专用设计。
- Oracle：Oracle(F-T02, ROI Global)、Oracle(F-T02, ROI Local)、Oracle(F-T02, ROI Global, ROI Local)。
  - 同时报告无限制口径和候选集内口径：备选方法只有在 F-T02 Top-10 内排名最高的候选是 GT 时才算正确。
  - Oracle 不是可部署算法，推理时不使用 GT。
- 可靠性变量只做描述：局部 margin、全局–局部一致性、ROI 回退和面积、参考图 hubness。不拟合任何模型。

**8.2 Stage 6（可选）**

TopCam 查询图像上预先登记三种统一颜色扰动：
- 亮度 × 0.75；
- 色温：R × 1.12、B × 0.88；
- 色偏：RGB +12、+12、−24。

只比较 ROI 稳定性，包括与原 ROI 的 IoU 和回退翻转，不做识别。这些扰动不是临床跨域数据。

## 9. 统计

- 主要终点：TopCam-only L2 准确率。
- 同时报告：L1、L2 Macro-F1、MRR、唯一图像对准确率、纠正 / 破坏、破坏率、成对判别胜率、回退率、端到端延迟。
- 方法：沿用项目统一框架。
  - 重复组聚类 bootstrap 与类别级 bootstrap，各 10000 次，seed 0；
  - 唯一图像对配对精确 McNemar；
  - 95% CI；
  - 不把重复记录当作独立样本。
- **主要比较族**（TopCam，只对实际评价的比较做 Holm）：
  1. G2-R03 vs G2-R02；
  2. G2-R04 vs G2-R02；
  3. G2-R05 vs G2-R02；
  4. G2-R03 vs G0；
  5. G2-R04 vs G0；
  6. G2-R05 vs G0。
- 次要比较（预先登记）：
  - Q-Rxx-L vs Q-R00-L、Q-Rxx-L vs Q-Rxx-G；
  - G1-Rxx vs G0、G2-Rxx vs G1-Rxx、G2-Rxx vs G2-R00、G2-Rxx vs G2-R01、G2-Rxx vs G2-AMC-Rxx；
  - SideView-only 与 Dual-view 的 G2-Rxx vs G0、G2-Rxx（Dual）vs SurgIR-MG-v1；
  - Stage 4 各行。
- 证据等级用 `local_visual_matching.evaluation.evidence`。

## 10. Go / No-Go（工程门槛，不是统计标准）

**Gate A：通用定位可行性**（每个 R03 / R04 / R05，TopCam）

| 条件 | 内容 |
|---|---|
| A1 | 不依赖 UFG 专用托盘或支架规则 |
| A2 | 不依赖类别标签或视角元数据。A1 和 A2 由构造与单元测试保证 |
| A3 | Q-Rxx-L 的 L2 高于 Q-R00-L |
| A4 | A3 这一比较的唯一图像对净纠正 > 0 |
| A5 | 没有无效或越界 ROI，单元测试全部通过 |
| A6 | 截断代理比例 ≤ 10% |

没有人工框或 mask 标注时，定位完整性只能是 preliminary。回退率单独报告，不以低回退率证明定位质量。

**Gate B：单视角识别**（G2-Rxx vs G0，TopCam）
- ΔL2 ≥ 3 个百分点；
- 唯一对净纠正 ≥ 1；
- ΔF1 ≥ −1 个百分点，ΔMRR ≥ −0.01；
- 纠正数 ≥ 2 × 破坏数，且纠正数 > 0；
- 破坏率 ≤ 10%；
- 至少 2 个类型净纠正为正，且单一类型占正向净纠正的比例 ≤ 50%。

**Gate C：局部表示贡献**（同一 ROI，同一候选集）
- G2-Rxx 的 L2 高于 G1-Rxx；
- 唯一对净纠正 > 0；
- F-T02 Top-10 内的成对判别胜率：Local 高于 Global；
- G2 相对 G0 的破坏率不超过 G1 相对 G0 的破坏率 + 2 个百分点。

如果 ROI Global 已经足够而 Local 没有独立增益，保留简单的 ROI Global，不强行使用 patch matching。

**决策**

| 结论 | 条件 |
|---|---|
| GO | 某个通用定位器同时通过 A、B、C，可冻结一个通用单视角候选，进入后续独立的外部评价阶段 |
| NO-GO | 没有通用定位器通过 A；或者没有通用定位器的 G2 TopCam L2 同时超过 G2-R00 与 G2-R01，且都没有通过 B |
| CONDITIONAL GO | 其余情况。根据 Oracle 与错误诊断决定下一阶段研究定位、表示还是融合 |

多个方法都通过时，按顺序优先：更简单、不需要额外模型、成本更低、回退更合理、单视角纠错更稳定。不只按最高 L2 选择。

无论哪种结论，本轮都不自动开始新的大规模参数搜索，也不开启下一轮研发。

## 11. 工程与交付

**代码**
- `local_visual_matching/localization/`：`base`、`roi_safety`、`center_crop`、`generic_foreground`、`siglip2_saliency`、`generic_segmentation`、`diagnostics`。
- 配置：`configs/phase10b1_localization.yaml`。
- 脚本：
  - `run_phase10b1_localization.py`：audit / localize / encode / refs / perturb；
  - `run_phase10b1_retrieval.py`：baselines / match / rank / timing；
  - `eval_phase10b1.py`：stage0 / select / full；
  - `audit_phase10b0_coverage.py`；
  - `phase10b1_reports.py`、`phase10b1_html.py`。
- 测试：`tests/test_phase10b1.py`。

**缓存与效率**
- 每个查询 ROI 只编码一次，同一次前向同时取 pooled 和 token。
- 缓存键包含：图像 sha256、定位方法与配置 hash、bbox hash、模型指纹、SigLIP2 身份（特征层、预处理）。
- 冻结缓存只读。分割模型完成定位后即释放。
- 端到端延迟不把缓存命中后的重排序时间当作完整推理时间。

**提交与本地保留**
- 只提交代码、配置、测试和汇总报告。
- 不提交 benchmark 图像、厂商参考图、GT 明细、含图像的 HTML 或模型权重。
- 本地保留：审计与案例 HTML、ROI 元数据、特征缓存、逐查询排名、predictions.csv、成对诊断、评价 JSON、模型和配置 manifest。

**停止条件**
- 本轮只研究通用定位、以器械为中心的表示和单视角全局 / 局部检索。
- 不实施：多尺度部件裁剪、知识引导 ROI、CDPS、RGCT、CCLM v2、Mutual NN v2、几何匹配、复杂可靠性估计、自适应 RRF 权重、新知识库、LLM / VLM。
- 不运行新的 test_v2 或 HOSPI G1/G3 识别实验。
- 得到正向结果时，冻结候选方法后停止；外部评价作为独立阶段进行。

## 12. 修订记录

**A1（R03：`gfg_v1` → `gfg_v2`；无标签，在任何识别准确率计算之前）**

*发现问题（只看数值，不看图像）*
- 在 dev 188 张查询图像上，v1 的颜色阈值（中位数 12 个 Lab 单位）落在托盘自身的颜色变化范围内：
  - 内部背景到边界颜色模型的距离，中位数为 6.8；
  - 边界带的 P90 约为 11。
- 结果：
  - TopCam 约 17% 的像素超过阈值，且散布在全图；
  - 颜色 mask 的外接框覆盖了几乎整张图，核心框面积中位数为 0.84；
  - 113/188 个 ROI 因 `box_too_large` 回退整图（TopCam 81/94）。
- 这是阈值设计缺陷，不是数据集特性。

*修订（只试了一个方案，没有搜索）*
- 颜色阈值改为 max(12, 边界带 P90, **整幅距离图的 Otsu 阈值**)，让阈值适应图像自身的图形–背景分离。
- 原始线索并集后加一个 **3 × 3 多数（中值）滤波**，去掉孤立像素；宽度 ≥ 2 px 的结构保留，仍然不做开运算。
- 其余参数、安全规则和回退条件不变。

*修订后*
- 回退 23/188（TopCam 4/94）。
- ROI 面积中位数 0.57。
- TopCam 截断代理比例为 0。
- 与 P02 框的 IoU 中位数为 0.96。这只是代理一致性，没有被当作优化目标。

*处理与记录*
- v1 的定位输出移到 `loc/superseded/`，没有用于任何编码或识别。
- SideView 的截断代理比例为 0.43，作为次要视角的局限如实报告。
- R04（`sal_v1`）回退率为 69%（TopCam 79/94），按协议 4.5 保持冻结，作为“显著性未能稳定定位”的结果报告，不做调整。

**R05：不修订（记录无标签失败）**

在任何准确率计算之前，SAM ViT-B 在 dev 188 张查询图像上的结果如下：
- 每张图约产生 15 个 mask，其中约 10 个属于“物体”类；
- 它们的并集只占约 9% 的像素，但分散在全图：TopCam 中位数为 5 个连通区域，最大区域只占并集的 46%，最大区域自身的外接框只占图像的 6%；
- 因此并集外接框过大，127/188 回退（TopCam 78/94）。

选择规则按设计执行，失败的是设计假设：在 UFG 托盘上，不是器械部件的物体同样会被提出。

可以考虑的替代规则（例如“只保留最大连通组”）会裁掉器械的一部分，而且相当于在第二个方法上做规则搜索。因此 R05 保持冻结，回退率与这一机制如实报告。

**作为诊断补充的无标签记录**
- AMC 截断代理：面积匹配中心裁剪的 TopCam 截断代理比例为：
  - AMC-R03 0.72，对应 R03 本身为 0；
  - AMC-R04 0.15；
  - AMC-R05 0.06。
- Stage 6 颜色扰动：
  - R03：三种扰动下 ROI 的 IoU 中位数均为 1.0，无回退翻转；
  - R04：亮度扰动下出现 15 次回退翻转。

