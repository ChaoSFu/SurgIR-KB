# Phase 11A.1 知识修订与来源审查报告（KB v1.1）

> **性质：**
> - 修订线索来自研究者转来的 AI 辅助审查意见，不是专业人工金标准；
> - 每条修订都回到本地原文重新核对；
> - 本阶段只读来源文本，没有查看任何查询图、GT 或模型输出；
> - 没有任何属性被标为 VERIFIED，所有专业知识仍待研究者或专业人员审核批准。

协议见 `SurgIR_Bench/docs/phase11a1_protocol.md`。

## 1. 产物与版本

| 产物 | 位置 | 提交 |
|---|---|---|
| 修订覆盖层（P03 / P05 修订、排除的证据、可见性 / 状态 / 一致性规则） | `SurgIR_Bench/configs/phase11a1_revision.yaml` | 是 |
| KB v1.1 公开版（来源编号、定位、原文 sha256、本项目转述；没有第三方原文） | `reports/phase11a1_contrastive_kb.jsonl` | 是 |
| 版本文件（knowledge_version_hash、每个属性的 attribute_sha256） | `reports/phase11a1_knowledge_version.json` | 是 |
| 知识白名单（绑定版本哈希和属性哈希；全部 pending） | `SurgIR_Bench/configs/phase11a1_knowledge_whitelist.yaml` | 是 |
| KB v1.1 完整版（含原文） | `SurgIR_Bench/reports/phase11a1_contrastive_kb_full.jsonl` | 否（本地） |

- `knowledge_version_hash = cdc5babc5eacf3599cfc710cf894661a49a3b0a740d04939a501e79683bcdbaf`。
- 哈希计算方法：按器械对顺序，对公开知识卡的规范 JSON（键排序，去掉构建时间和哈希字段本身）做 sha256。重新构建得到同一个哈希（已验证）。
- 11A 的草稿、知识卡、页面、样本 manifest 和答案键都没有修改。KB v1.1 = 11A 草稿 + 覆盖层。
  其余 9 对的属性与 11A 完全相同（逐字段比较）。

## 2. 状态总览

| | 11A | 11A.1 |
|---|---|---|
| 器械对 / 属性 | 11 / 14 | 11 / 15（新增 P05 抓持端形态） |
| NEEDS_HUMAN_REVIEW | 8 | 9（含 1 个暂缓） |
| VARIANT_DEPENDENT | 6 | 6 |
| VERIFIED | 0 | 0 |
| 白名单条目 | — | 8，全部 pending（暂缓的长度比不收录） |

P03 / P05 的属性：

| 属性 | 自动状态 | 拟定角色 | A 侧来源组 | B 侧来源组 | 对比证据 |
|---|---|---|---|---|---|
| P03 serration_extent | NEEDS_HUMAN_REVIEW | primary | Kelly：S08、S09、Sklar | Crile：S08、S09、Sklar | S08 |
| P03 jaw_to_shank_length_ratio | NEEDS_HUMAN_REVIEW | **暂缓（excluded）** | Sklar | Sklar | 无 |
| P05 jaw_closure_shape | NEEDS_HUMAN_REVIEW | primary | Babcock：T02 | Allis：T02 | T02 |
| P05 tip_teeth | NEEDS_HUMAN_REVIEW | primary | Babcock 无齿：T02 | Allis 有齿：S02、S03、S08、T03 | T02（"有的有齿，有的无齿"，变体层级） |
| P05 grasping_end_geometry（新增） | NEEDS_HUMAN_REVIEW | exploratory | Babcock：S02、S03、Sklar（T01 第 11 页见 4.3） | Allis：S02、S03 | Sklar（厂商比较说法） |

## 3. P03 Kelly / Crile

### 3.1 serration_extent（保留为主要属性）

1. **来源重新核对：**
   - Kelly 横纹只在远端约一半：S08、S09，以及 Sklar 的类型陈述（"横纹为钳口长度的 1/2"）。
   - Crile 横纹覆盖全长：S08、S09、Sklar。
   - S08 直接对比了两者。
   - 每侧三个独立来源组，自动检查全部通过。
2. **移除 1 条引用：** S05 的"Kelly 横纹较短"（`ev:ac56e7ba0648`）。
   - 原文上下文是 Kelly 与 Rochester 的比较，不是与 Crile 的比较；
   - "较短"也没有说明覆盖范围。
3. **表述修订：** 视觉区域和验证问题中的"从关节到钳尖"改为"整个有效夹持面"。
   - 验证问题：钳口内侧的横纹是覆盖整个有效夹持面，还是只在靠近钳尖的远端部分？
   - 观察值保持 `full_jaw_length / distal_half_only / other / unknown`。
4. **横纹可见性四分类** `serration_visibility`：

   | 取值 | 含义 |
   |---|---|
   | complete_extent_visible | 完整覆盖范围可见 |
   | partial_visible | 仅部分横纹可见 |
   | not_reliably_identifiable | 横纹不可可靠辨认 |
   | truncated_or_occluded | 钳口被截断或遮挡 |

5. **一致性规则：**
   - 只有 `complete_extent_visible` 时才能选全长、仅远端或其他分布；
   - 其余三种可见性下，观察值必须是 `unknown`，并给出原因；
   - 所以只看到部分横纹时，不能判为 `distal_half_only`。
   - 部分可见时可以另记看到的位置（靠近关节也有横纹 / 只看到远端 / 不清楚），只用于诊断，不映射到候选。

### 3.2 jaw_to_shank_length_ratio（暂缓）

- 每侧只有一家厂商（Sklar）的一条类型陈述。
- 设为 `deferred: true`：不进入白名单，不出现在视觉页面的任何阶段，不进入任何知识贡献条件。
- 白名单加载时，如果它被标为 approved，会直接报错。

## 4. P05 Babcock / Allis

### 4.1 jaw_state（新增状态变量）

- 取值：`open`（明显张开）、`partially_open`（钳尖分开但开口较小）、`closed`（闭合或基本闭合，钳尖相触或几乎相触）、`unknown`。
- 它不对应任何候选，只决定闭合形态规则是否适用。
- 页面对 P03 和 P05 的每一题都记录它；P03 只作诊断。
- 同时增加诊断用状态变量 `jaw_curvature`（直型 / 弯型 / 无法判断）。它同样不对应任何候选，
  用于检查弯直是否与类别混杂（见 `phase11a1_pilot_composition.md` 第 1 节：P03 的 Crile 只有一件弯型器械）。

### 4.2 jaw_closure_shape（修订）

1. **T02 原文能支持的内容：**
   - Babcock 的钳口呈弓形，两片之间有间隙；
   - Allis 的钳口合在一起。
2. **11A 表述中超出来源的部分已删除：**
   - "只有尖端接触"；
   - "沿长度贴合"。
3. **其他调整：**
   - T02 另说 Babcock 每片钳口上的横杆轻柔地合在一起，但没有说明横杆位置，所以不推断接触位置。
   - S02 的"中空三角形钳臂"描述的是钳臂形态，不是闭合间隙，已移到 4.4。
4. **新的问题和取值：**
   - 问题：钳口闭合时，两片弓形钳口之间是否可见间隙？
   - 取值：`gap_between_bowed_jaws` → Babcock，`no_visible_gap` → Allis。
5. **映射说明：** T02 没有说明 Allis 钳尖后方是否也有空隙，所以 `no_visible_gap` → Allis 这一映射需要人工确认。
   证据缺口记为 `contact_extent_not_stated`。
6. **适用条件：** 只在 `jaw_state = closed` 时适用。
   - 其他状态下观察值必须是 `unknown`，原因必须是 `state_not_applicable`；
   - 只有两片钳口之间的区域完整可见时，才能给出确定的取值。
7. **注意：** 这一属性两侧都只有 T02 一本教材（有直接对比句）。与 P03 长度比的"单一来源"情况类似，是否作为主要属性由研究者决定。

### 4.3 tip_teeth（修订）

1. **两侧证据：**
   - 保留"典型 Allis 钳尖末端有一排短的咬合齿"：四个独立的教育 / 教材来源（S02、S03、S08、T03）；
   - Babcock 无齿只有 T02 一本教材。
2. **变体例外：** 保留 Beasley-Babcock 变体：
   - Sklar 的类型陈述说它"宽而有细齿"；
   - KB v1 的 19 个 Babcock 产品中有 2 个为 5×5 齿。
3. **规则强度** `rule_strength`：
   - `teeth_present` → Allis 只作支持（`supportive_not_exclusive`），不能据此排除 Babcock；
   - `no_teeth` → Babcock 为 `supportive`。
4. **区分 `no_teeth` 和 `unknown`：**
   - 只有钳尖末端清楚可见（`tip_end_clear`）时才能判为无齿；
   - 看不到钳尖末端时必须选 `unknown`；
   - 部分可见时可以判为有齿，但不能判为无齿。

### 4.4 抓持端自身形态（grasping_end_geometry，新增，exploratory）

按 11A.1 要求另行核查，只检索来源文本：

| 一侧 | 来源 | 内容（转述） |
|---|---|---|
| Babcock | S02 | 钳臂为弯曲、中空的三角形，两个三角形的底边相对 |
| Babcock | S03 | 中等长度，末端加宽 |
| Babcock | Sklar 类型陈述 | 钳尖为三角形、开窗 |
| Babcock | T01 第 11 页 | 钳叶弯曲且开窗（见下面的说明） |
| Allis | S03 | 细长的钳，带尖齿 |
| Allis | S02 | 相对的钳尖带齿纹和短齿 |
| 比较 | Sklar 类型陈述 | Babcock 与 Allis 相似，但抓持面更宽、更圆 |

**结论：** 写成候选属性，问题是"抓持端是加宽、中空（开窗）的三角形结构，还是细窄、不开窗的钳尖"。

**局限：**
- Babcock 一侧有较好的支持；
- Allis 一侧没有任何来源描述其抓持端是否开窗或加宽（`absence_not_stated`）。"细长"是 S03 对整把器械的描述；
- 直接比较只有一条厂商陈述。

所以拟定为 exploratory，不作为主要属性。

**T01 第 11 页：**
- 我读过该页，那句话位于 BABCOCK FORCEP 一节。
- 但句子本身没有提到器械名称，按 11A 的自动规则（原文必须提到或映射到该类型）不计入支持。规则没有放宽，由审查者决定是否接受。

**冲突（写入未知或冲突列表）：** S01 把 Allis 和 Babcock 放在同一条目下，描述为"钳口略圆"。
- 所以"圆"不能作为区分点；
- Sklar 的"更圆"只是厂商的比较说法。

### 4.5 未知或冲突（P05）

- **齿纹方向：**
  - Babcock：纵向（S08、S09、Sklar）与横向（另一条 Sklar 陈述）冲突；
  - T01 第 11 页也写了"一侧横向齿纹"，但自动原文核对因连字符后的空格没有通过，所以没有引用；
  - Allis 没有记载。
- **钳口圆度：** 见 4.4。

## 5. 来源二次核对中发现的抽取错误

T01 第 13 页是 SPONGE HOLDING FORCEP（海绵钳）一节。KB v3 规则抽取（`kb_v3_rules_baseline`）沿用了上一节的标题，把该页 6 条事实标成了 Babcock：

| 证据 | 内容（转述） |
|---|---|
| ev:8ee10666ad7d、ev:6135534afc5d、ev:3d17fcfa2f89 | 钳尖椭圆、开窗、内侧横纹 |
| ev:b630f2fae255、ev:8d8a3683de60 | 钳叶可弯可直 |
| ev:883c9bac0315 | 棘轮 |

- 11A 的知识卡没有引用这 6 条，11A 的结果不受影响。
- 11A.1 把它们写入 `excluded_evidence`，构建脚本拒绝任何属性引用它们。
- KB v3 本身是只读的，没有修改。建议在 KB v3 的下一次修订中修正章节归属，并检查同一抽取器在其他教材分节处的类似错误。

## 6. 版本绑定与白名单

- 白名单绑定 `knowledge_version_hash` 和每个属性的 `attribute_sha256`。
  - 版本不同，或者属性在批准后被修改：页面构建和白名单加载都会拒绝。
  - 修改过的属性在重新绑定时退回 pending。
- 研究者在 `phase11a1_knowledge_review.html` 审查并导出（`phase11a1-knowledge-review/v1`，带版本哈希和属性哈希），然后运行：

  ```bash
  python scripts/phase11a1_whitelist.py apply --review <导出的 JSON>
  ```

  更新规则：
  - 确认，且填写了核验方式和审查者 → `approved`；
  - 修改 → `needs_revision`；
  - 拒绝 → `rejected`；
  - 其他 → `pending`。
- 脚本拒绝 AI 辅助文件、其他版本的导出和没有审查者的导出。它不修改知识库的 `review_status`。
- 视觉页面的阶段 C 和 Phase 11B 的知识条件只使用 `approved` 的属性。

## 7. 仍需人工决定的问题

1. **P03 serration_extent：** 来源足够，但需要确认"整个有效夹持面"的界定（关节以远的哪一段算有效夹持面）。
2. **P05 jaw_closure_shape：** 只有一本教材；`no_visible_gap` → Allis 的映射需要确认。
3. **P05 tip_teeth：** Babcock 无齿只有一本教材。是否接受"看到齿只作支持、不排除 Babcock"的规则强度？
4. **P05 grasping_end_geometry：**
   - Allis 一侧缺少描述；
   - 是否接受 T01 第 11 页；
   - 是否作为 exploratory 进入 11B（不进入主要比较）。
5. **补充资料：** Allis 抓持端形态的类型级描述；第二个描述 Babcock / Allis 闭合间隙的来源；Babcock 齿纹方向的权威来源。
