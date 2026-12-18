# Phase 11A.2 + 11B 协议：判别视觉证据可获得性，以及 KAVE 机制试点

分支 `research/phase11b-kave`，从 Phase 11A.1 结果提交 7721990 建立。配置 `configs/phase11b.yaml`，知识修订
`configs/phase11a2_knowledge_revision.yaml`。本协议、配置、代码和测试在任何 11B 推理之前提交；第一次服务器调用之后的任何修改都要写修订记录。

> **性质：RETROSPECTIVE MECHANISM PILOT。**
> - 28 道题曾在 10B.8 / 10B.9 带 GT 暴露；test_v2 不再是独立确认集。
> - 只有 7 个独立器械文件夹（P03 每类 1 个，P05 为 3 个 Babcock、2 个 Allis）。
> - 结果不能作为独立确认、跨域验证或新类别泛化的证据。
> - 本轮不运行完整 test_v2，不运行 HOSPI，不训练，不修改任何历史 KB，不使用 Oracle ROI 作为默认输入。

## 1. 研究问题

1. 有来源依据的对比判别知识，能否帮助 Qwen3.5-9B 区分相似器械（在**相同图像输入**下比较有无知识）？
2. 原始分辨率的工作端裁剪或同一器械的 SideView，能否提供 TopCam 原图难以观察的判别证据？
3. 按当前证据是否充分、按需获取补充输入（KAVE），能否以较少调用改善识别？

## 2. 输入与审计

### 2.1 研究者的审查文件

`phase11a1_ai_assisted_human_review.json`（研究者 F 导出，本地，不提交）。

- 性质：**AI_DRAFT_WITH_HUMAN_REVIEW**，即人工审查 AI 草稿，不是独立盲标。
  - 文件自己声明：没有独立的阶段 A，没有正式的阶段 B 锁定，没有 VERIFIED，没有修改白名单。
  - 本阶段不补造这些记录，不把它改写成人工盲标。
- 审计（`scripts/phase11a2_prepare.py audit-review`，结果 `reports/phase11a2_review_audit.json`）检查：
  - schema、来源、知识版本哈希（= KB v1.1 `cdc5babc5eac…`）、白名单 sha256；
  - 8 个知识条目、28 道题，每条都有人工审查状态；
  - 每个属性哈希与 KB v1.1 一致；
  - 60 条 TopCam 观察全部满足一致性规则。

### 2.2 E01 复用

TopCam 原图（E01）的人工观察直接取自该文件，不重新标注。它在 11A.2 中作为 E01，在 11B 中作为 AO1 的人工参照。

## 3. 知识 v1.2

KB v1.2 = KB v1.1（只读）+ 修订覆盖层。哈希方法与 11A.1 相同，审查字段不进入属性哈希。

| 属性 | 审查决定 | v1.2 角色 | 决策用法 | 试点 |
|---|---|---|---|---|
| P03 serration_extent | 确认 | primary_typical | 双向：取值支持对应候选，并标记另一候选为非典型（CONTRADICT），但不是绝对排除 | 是 |
| P05 tip_teeth | 确认 | primary_supportive | 只支持：teeth_present 支持 Allis，no_teeth 支持 Babcock；保留 Beasley-Babcock 例外；看不清 ≠ 无齿 | 是 |
| P05 jaw_closure_shape | 要求修订 | conditional_supportive | 只在 jaw_state = closed 时使用；gap_between_bowed_jaws 支持 Babcock；no_visible_gap 只记录，不映射到 Allis | 是 |
| P05 grasping_end_geometry | 暂缓 | exploratory_observation | 只观察、只记录，不进入任何决策或知识提示 | 只观察 |
| P03 jaw_to_shank_length_ratio | — | not_in_pilot | 不进入任何条件（单一厂商来源） | 否 |
| P06 / P07 / P09 的 4 个属性 | 已审查 | not_in_pilot | 审查意见单独记录于 `reports/phase11a2_knowledge_review_record.json`，不自动纳入本试点 | 否 |

- 没有任何属性为 VERIFIED。
- 修订依据：审查者 F 的决定，以及本阶段规格中研究者的明确指示（闭合形态的修订内容即审查文件中提出的修订补丁）。
- B02 的一般类型知识：
  - 来自 KB v1 类型卡的器械家族和"所有记录产品共有"的属性；
  - 删除所有试点判别属性、被排除属性及其近似代理（横纹、齿、开窗、钳口宽度、钳口表面、弯直、长度比）；
  - 文本只保存在本地推理清单中；规则在修订覆盖层中冻结。

## 4. Phase 11A.2：判别视觉证据可获得性

### 4.1 数据

11A.1 已审查的 P03（12 题）+ P05（16 题）共 28 题。题号、候选对、A / B 顺序和 GT 都不变。

- **SideView 配对：**
  - 只使用数据集自己的配对记录（`benchmark/questions.jsonl` 中同一样本的 sideView），并逐项检查：
    - 同一托盘和类别文件夹；
    - 相同的成对前缀（`<id>_topCam.png` ↔ `<id>_sideView.png`）；
    - 文件 sha256 一致，可以完整解码；
    - TopCam sha256 与 10B.9 题目记录一致。
  - 不使用 GT、类别信息、答案键或跨样本近邻检索。
- **原始分辨率与截断：**
  - 记录分辨率；
  - 工作端框距离图像边缘 3 px 以内时，标记为"可能截断"。

### 4.2 四种视觉输入

| ID | 输入 | 说明 |
|---|---|---|
| E01 | TopCam 原图 | 复用 11A.1 审查 |
| E02 | TopCam 工作端裁剪 | 见下 |
| E03 | SideView 原图 | 不做定位，不做裁剪 |
| E04 | TopCam + SideView | 联合观察 |

**E02 的裁剪规则：**
- 裁剪框来自已缓存的 Qwen 工作端框（10B.6 dev / 10B.7 test，按 TopCam sha256 匹配，修订 A1 坐标），四周各扩展框宽 / 高的 25%。
- 在**原始像素**上裁剪；保持长宽比；送给模型前用 LANCZOS 把长边缩放到 1000 px。
- 审查页面显示原始像素的裁剪。
- 不从任何已缩放的模型输入中裁剪。
- 裁剪不能恢复原图中不存在的信息。

**其他约定：**
- 本轮没有 Oracle ROI 条件，因为 11A.1 的审查没有画 ROI。以后如果加入，只能作为单独标注的诊断条件。
- SideView 的结构级进一步裁剪只预留接口，不作为本轮实验条件。

### 4.3 人工审查页面

页面 `reports/phase11a2_multiview_review_{P03,P05}.html`（本地，自包含，不提交）。

- 每道题依次记录 E02、E03；两者保存后才能记录 E04。
- 每个条件分别记录：钳口开合状态、每个属性的可见性、观察值、UNKNOWN 原因和说明，并检查一致性规则；违反规则不能保存。
- 支持自动保存、导入和导出；导入时拒绝其他知识版本、属性哈希不一致或非人工的文件。
- 页面不显示候选名称、GT、模型预测或答案键。

### 4.4 指标（`scripts/eval_phase11a2_visibility.py`）

1. 每个条件、属性的可观察率：人工给出满足一致性规则的确定值。
2. UNKNOWN 转为确定值的比例：E01 → E02 / E03 / E04，E02 → E03，E03 → E04。
3. TopCam 原图与裁剪的差异：E01 vs E02。
4. TopCam 与 SideView 的互补率：恰有一个条件可观察；并集可观察率。
5. 两个条件都给出确定值、但取值不同的冲突率。
6. UNKNOWN 原因分布，分为五组：
   - 原图细节不足：resolution_insufficient、ambiguous_appearance；
   - 视角不合适：viewpoint_unsuitable、partial_view；
   - 器械状态不适用：state_not_applicable；
   - 遮挡或截断：occluded、region_out_of_frame；
   - 其他。
   "模型输入分辨率限制"只能由 11B 测出：同一条件下人工给出确定值、模型却给出 UNKNOWN。
7. 按器械对、属性、独立文件夹分组统计，并报告各条件的钳口开合状态分布。

人工可见子集在任何 11B 推理之前，由导出文件确定（记录其 sha256），之后不能修改。

## 5. Phase 11B：KAVE

流程：候选检索 → 判别知识检索 → 视觉属性观察 → 按需获取证据 → 知识一致性验证 → 候选重排序。

1. **候选检索：**
   - 冻结的 F-T02（10B.7 C07 排名）给出两个候选的原始顺序。
   - 当前是预先定义器械对的 **pairwise 机制试点**，不是完整类别识别。
   - 接口接收 Top-K 候选：知识检索按候选对进行。
2. **判别知识检索：** 按候选对（不按 GT）取 KB v1.2 中角色属于试点的属性。每条知识包含：
   - 判别属性、视觉区域、每个候选的典型取值；
   - 观察条件、所需视角、UNKNOWN 条件、变体例外；
   - 规则强度、来源 ID 和属性哈希。
3. **视觉属性观察：**
   - Qwen3.5-9B 输出结构化 JSON：jaw_state，以及每个属性的 attribute_id、visibility、observed_value、applicable_state、evidence_region、evidence_sufficiency、unknown_reason。
   - 观察 prompt **不显示候选名称和取值到候选的映射**。
   - 每次调用只看一个输入（TopCam、裁剪或 SideView），以便与 AO1–AO3 共享缓存。
   - 一致性规则把下列情况都判为无效观察（等同 unknown）：只看到部分横纹却判为仅远端；钳尖不清楚却判为无齿；钳口张开时判断闭合形态。
4. **按需获取证据（规则冻结）：**

   | 当前情况 | 动作 |
   |---|---|
   | 证据充分（验证已能给出决定） | 停止，进入验证 |
   | 未解决属性的原因是 resolution_insufficient / ambiguous_appearance | 取 TopCam 原始分辨率裁剪 |
   | 原因是 viewpoint_unsuitable / partial_view / region_out_of_frame / occluded / state_not_applicable | 取同一器械的 SideView（若可用）；状态是否适用由该视角自己的 jaw_state 决定 |
   | 其他原因、无效或缺失的观察 | 按"裁剪 → SideView"取尚未使用的输入 |
   | 所有可用输入都已使用 | 停止，保留 UNKNOWN |

   - 每个输入最多观察一次，每题最多 3 次观察调用，不会循环。
   - 模式：
     - `ufg_dual_view`（裁剪 + SideView，本轮主模式）；
     - `ufg_single_view`（只有裁剪）；
     - `hospi`（只有裁剪）。
   - HOSPI 没有成对的 SideView，不允许用其他测试样本、厂商参考图或同类样本替代。本轮只实现接口，不运行 HOSPI。
5. **知识一致性验证与重排序（规则冻结）：**
   - 各视角的确定值必须一致；不一致记为该属性的跨视角冲突。
   - 每个决策属性按候选给出 SUPPORT / CONTRADICT / UNKNOWN：
     - primary_typical 双向；
     - supportive 只给 SUPPORT；
     - 只记录的取值不产生任何状态。
   - **决定条件：** 恰好一个候选得到 SUPPORT，它没有被 CONTRADICT，并且没有跨视角冲突。此时把该候选排到第一。
   - 否则回退到 F-T02 顺序：包括没有证据、两候选都被支持、无法解释的冲突，或只能得到 UNKNOWN。
   - 支持性属性永远不作为排他规则。
   - 不根据试点结果调整任何参数。
   - 每个结果保留所用的属性、图像、知识（属性哈希）和证据状态。

## 6. 方法

| ID | 方法 | 视觉输入 | 知识 | 调用 |
|---|---|---|---|---|
| B01 | Qwen Direct | TopCam | 无 | 2 / 题 |
| B02 | General Knowledge | TopCam | 一般类型知识 | 2 / 题 |
| B03 | Contrastive Knowledge | TopCam | 对比判别知识 | 2 / 题 |
| B04 | Visual Detail | TopCam + 固定裁剪 | 无 | 2 / 题 |
| B05 | Knowledge-guided Local | 与 B04 相同 | 对比判别知识 | 2 / 题 |
| B06 | Fixed Multi-view | TopCam + SideView | 无 | 2 / 题 |
| B07 | Knowledge Multi-view | 与 B06 相同 | 对比判别知识 | 2 / 题 |
| B08 | Ours (KAVE) | 按需：TopCam → 裁剪 / SideView | 对比知识 + 显式证据验证 | 1–3 次观察 / 题（复用 AO1–AO3） |
| R08 | Matched-input replay | B08 实际获取的输入，一次看全部 | 无 | 2 / 题（与 B01 / B04 / B06 相同的请求直接复用） |
| AO1–AO4 | 属性观察（不显示名称和映射） | E01 / E02 / E03 / E04 | 只给属性定义 | 1 / 题 |

**共同设置：**
- 同一 Qwen3.5-9B checkpoint（服务器配置 `model.*`），thinking off；
- greedy 解码：判别调用 max_new_tokens 256，观察调用 768；batch 1；不因内容重试；
- prompt 版本 `kave_prompts_v1`，解析器 `kave_parse_v1`。

**判别方法（B01–B07、R08）：**
- 两种候选顺序 AB / BA 各运行一次；
- 输出 `{"choice": A | B | UNKNOWN, "reason": …}`；
- 无法解析时记为 UNKNOWN，并报告解析失败率。

**名称无关的方法：**
- 观察方法与 B08 不显示名称，与顺序无关，只运行一次；
- AO1–AO4 额外报告用同一验证规则得到的"观察 + 规则"判别结果（UNKNOWN 不回退；另报回退后的结果）。

## 7. 评价（`scripts/eval_phase11b.py`，只在 Mac 上读取答案键）

**主指标：**
- 判别方法：两种顺序都正确，UNKNOWN 计为错误；
- B08：最终选择正确。

**每个方法另报：**
- 每种顺序的准确率、顺序一致率、覆盖率、UNKNOWN 比例、答出部分的准确率；
- UNKNOWN 用 F-T02 回退后的准确率；
- Macro-F1，以及相对比较对象的纠正 / 破坏数。

**B08 另报：**
- 证据决定率、回退率、证据决定的准确率；
- 裁剪调用率、SideView 调用率；
- 每题观察调用数和耗时；
- 相对 F-T02 的纠正 / 破坏数，以及停止原因分布。

**AO1–AO4 另报：**
- 属性覆盖率；
- 人工给出确定值时与人工的一致率；
- 人工为 UNKNOWN 时模型仍给确定值的比例；
- UNKNOWN 原因分组。

**子集：**
- 全部 28 题；
- 人工可见子集：E01（冻结，3 题），以及纳入 11A.2 条件后的"任一条件可见"子集及其补集；
- 按器械对，按独立文件夹。

**比较与统计：**
- 主要比较：B03 vs B01、B05 vs B04、B07 vs B06、B08 vs B07。精确 McNemar（题目为单位），Holm 校正。
- 次要比较：B02 vs B01、B03 vs B02、B04 vs B01、B06 vs B01、B08 vs R08。
- 准确率给出精确二项区间，另做按独立文件夹的 cluster bootstrap（10,000 次，seed 11）。只有 7 个簇，仅作敏感性分析。
- 检验力：28 题的最小可达显著净差异为 21.4 pp（6 : 0）。

**解读规则（预先固定）：** 只有同时满足以下三条，才写"观察到知识的机制信号"：
1. 主要比较经 Holm 校正后 p ≤ 0.05；
2. P03、P05 方向一致；
3. 人工可见子集中的净纠正不小于补集。

否则写"没有明显效应"。不宣称小增益，不作为确认性证据。

P03 每类只有一个文件夹，Crile 文件夹为弯型。P03 的任何差异都不能与弯直线索区分，只作描述。

## 8. 调用量、耗时与显存

| 部分 | 新调用（上限） |
|---|---|
| AO1–AO4 | 112（28 × 4） |
| B01–B07 | 392（28 × 2 × 7） |
| B08 | 0（全部复用 AO1–AO3 的缓存；单独运行需 28–84 次） |
| R08 | ≤ 56（只有"TopCam + 裁剪 + SideView"三图组合是新请求） |
| smoke | 10（大部分之后被复用） |
| **合计** | **≤ 570** |

- **耗时：** 在旧 A100 上实测为单图 6.0–13.3 s / 次。每多一张图按 +0.5 倍计，观察调用按 ×1.5 计；约 805 个单图等效调用，约 1.3–3.0 GPU 小时。
  新服务器的 GPU 型号不同，以 smoke 实测为准。
- **显存：** 旧服务器单图定位调用峰值约 18 GB。三图调用会更高，没有实测，不作保证；smoke 包含三图调用，会报告峰值。建议可用显存 ≥ 40 GB。

## 9. 运行顺序

1. Mac：
   - `phase11a2_prepare.py all`（审查审计、KB v1.2、配对审计、裁剪、推理清单）；
   - 生成审查页面；运行测试。
2. 研究者完成 11A.2 审查（E02 → E03 → E04），导出两个 JSON。
   在 Mac 上运行 `eval_phase11a2_visibility.py`，提交 `reports/phase11a2_visibility.{json,md}`（冻结人工可见子集）。**必须在任何 11B 推理之前完成。**
3. 服务器：
   - `run_phase11b.py preflight` → `smoke`（必须 PASS）→ `run`；
   - 命令见 `reports/phase11_server_runbook.md`。
4. Mac：同步结果，运行 `eval_phase11b.py` 和 `phase11b_cases_html.py`；只提交汇总结果。

## 10. 已知限制

- 审查是 AI 辅助的人工审查，不是独立盲标。
- 闭合形态只有 T02 一个来源。
- 抓持端形态只作探索。
- 题目已暴露，独立器械很少。
- 裁剪框来自 Qwen 定位缓存，可能偏移；P03 有 1 题的框贴近图像边缘。
- 新服务器的 GPU 与旧服务器不同：即使库版本对齐，也不与旧服务器的运行结果做配对比较。
