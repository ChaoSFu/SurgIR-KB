# Phase 11A.1 总结：针对性的知识与视觉证据复核

> **性质：**
> - 只修订知识和审查工具，没有运行新的 Qwen 推理，没有训练，没有修改历史 KB，没有运行 HOSPI；
> - 修订线索来自研究者转来的 AI 辅助审查意见，不是专业人工金标准；
> - 没有任何属性被标为 VERIFIED；
> - 所有专业知识仍待研究者或专业人员审核批准。

协议 `SurgIR_Bench/docs/phase11a1_protocol.md`（含修订 R1）。分支 `research/phase11a-contrastive-knowledge`。

## 1. 交付物

| 停止条件要求 | 产物 |
|---|---|
| 修订后的知识卡及来源审查报告 | `reports/phase11a1_contrastive_kb.jsonl`（KB v1.1）、`reports/phase11a1_knowledge_version.json`、`reports/phase11a1_knowledge_revision.md` |
| AI 辅助视觉审查草稿 | `reports/phase11a1_ai_assisted_visual_review_draft.json` |
| 与核验知识版本绑定的视觉审查页面 | 本地页面（见第 4 节）、`SurgIR_Bench/configs/phase11a1_knowledge_whitelist.yaml`、`reports/phase11a1_annotation_schema.json` |
| Phase 11B 最小试点协议 | `reports/phase11a1_minimal_pilot_protocol.md` |
| 样本构成及预计推理成本 | `reports/phase11a1_pilot_composition.md`、`reports/phase11a1_pilot_composition.json` |

## 2. 知识修订（详见 `phase11a1_knowledge_revision.md`）

- KB v1.1 = 11A 草稿 + 修订覆盖层。
  - `knowledge_version_hash = cdc5babc5eacf3599cfc710cf894661a49a3b0a740d04939a501e79683bcdbaf`；
  - 11 对、15 个属性：9 个 NEEDS_HUMAN_REVIEW（含 1 个暂缓），6 个 VARIANT_DEPENDENT，0 个 VERIFIED；
  - 其余 9 对与 11A 相同。
- **P03 Kelly / Crile：**
  - 保留 `serration_extent` 作为主要属性：每侧三个独立来源组，S08 有直接对比；
  - 问题改为"整个有效夹持面"；
  - 增加横纹可见性四分类和一致性规则：只看到部分横纹时只能选 unknown，不能判为 distal_half_only；
  - 移除一条不说明覆盖范围的引用（S05 是 Kelly 与 Rochester 的比较）；
  - 长度比暂缓：只有一家厂商来源，不进入白名单、页面或任何知识条件。
- **P05 Babcock / Allis：**
  - 增加 `jaw_state`；
  - 闭合形态只保留 T02 能支持的表述（弓形、有间隙 / 合在一起），只在 closed 时适用；
  - 钳尖齿保留 Beasley-Babcock 例外：看到齿只支持 Allis，不排除 Babcock；区分 no_teeth 与 unknown；
  - 抓持端自身形态：Babcock 一侧有来源（加宽、中空三角形、开窗），Allis 一侧没有描述，S01 还说两者"钳口略圆"。拟定为 exploratory，不作为主要属性。
- **来源核对发现的抽取错误：** KB v3 规则抽取把 T01 第 13 页（海绵钳一节）的 6 条事实标成了 Babcock。
  - 11A 没有引用它们；
  - 11A.1 把它们列为排除证据；
  - KB v3 未修改，建议下次修订时修正。
- **白名单：**
  - 8 个属性，全部 pending；
  - 绑定版本哈希和属性哈希；
  - 只能由研究者的知识审查导出更新（`scripts/phase11a1_whitelist.py apply`）。

## 3. AI 辅助视觉审查草稿

- 逐条转录研究者给出的意见，核对了每个题号属于对应器械对：
  - P03 12 题全部有具体意见（5 题横纹明显、1 题部分可见且远端截断、6 题覆盖范围不确定）；
  - P05 有 5 题有具体意见（2 题短齿样结构、2 题接近闭合、1 题轻度张开），其余 11 题记为"重点检查张开状态和末端结构可见性"。
- 草稿中：
  - 只有"建议核查"的类别，不转换成正式取值，不对照答案键；
  - `annotation_source = ai_assisted`，没有审查者、锁定记录或 VERIFIED；
  - 记录了 AI 辅助审查所用 11A 可移植页的清单哈希。
- 审查页面拒绝导入它，也不嵌入它。人工应独立复核，最好在阅读草稿之前完成。

## 4. 审查页面（本地，不提交）

| 页面 | 内容 |
|---|---|
| `SurgIR_Bench/reports/phase11a1_knowledge_review.html` | KB v1.1 全部 11 对、15 个属性和原文；显示版本哈希、属性哈希、修订、暂缓、角色、可见性和一致性规则、白名单状态；可按试点 / 修订 / 已批准 / 待审筛选；导出带哈希 |
| `SurgIR_Bench/reports/phase11a1_visual_review_P03_P05.html` | 28 题，相对链接，阶段 A–E |
| `SurgIR_Bench/reports/phase11a1_review_portable_P03.html`（21 MB）、`_P05.html`（28 MB） | 图像嵌入，阶段 A–D，可在其他环境打开 |

视觉页面的主要变化（相对 11A）：
- **版本绑定：** 页面嵌入知识版本哈希和白名单哈希。白名单绑定的是另一个版本时，页面拒绝生成；导入时版本必须一致。
- **阶段 B 新增：**
  - 记录 `jaw_state` 和诊断用的 `jaw_curvature`；
  - 每个属性有自己的可见性分类、观察值和 UNKNOWN 原因（8 类，"其他"必须写明）；
  - 一致性规则实时执行，不一致的题不能锁定；
  - 可选画工作端 Oracle ROI（原图像素坐标）。
- **阶段 C** 只显示白名单中已批准的属性。现在没有已批准属性，所以阶段 C 不开放，D / E 也不开放。
- **白名单批准后重新生成页面：**
  - 已锁定的 A / B 可以导入；
  - 某个属性在导出后被修改时，导入会被拒绝，需要重新观察。
- 原始的 11A 页面、10B.9 manifest 和答案键都保留不变。

## 5. 样本构成与试点设计（详见对应报告）

- **样本构成：**
  - 28 题、28 张唯一图像，4 个真实类别各 6 或 8 题，dev 12 / test 16；
  - **P03 的 Kelly 和 Crile 各只有一个独立文件夹**，很可能只是两件器械；Crile 文件夹标为 curved；
  - P05 为 3 件 Babcock 对 2 件 Allis；
  - 共 7 个独立文件夹；所有 test 题目的文件夹也有 dev 题目；
  - 28 / 28 有缓存的 Qwen 工作端框，自动 ROI 不需要新的定位调用。
- **检验力：** 28 题时，精确 McNemar 最小可达显著的净差异为 21.4 pp；P03 单独为 50 pp，P05 单独为 37.5 pp。题目不独立，真实检验力更低。
- **成本：** 主实验 352–368 次 Qwen 调用（约 43–100 分钟），Oracle ROI 诊断至多 172 次；全部至多 540 次，约 1.2–2.6 GPU 小时。
- **方法：**
  - 第一轮（全图）：名称、一般知识、对比知识、不看名称的属性观察 + 确定性映射；
  - 第二轮（全图 + ROI）：无知识、判别知识、属性验证 + 确定性映射；
  - Oracle ROI 只作诊断。
- **主要比较：** 相同图像下有 / 无知识（M03 − M01、M06 − M05）。
  - 报告全体和预先由人工定义的属性可见子集；
  - 保留 UNKNOWN，报告覆盖率和把 UNKNOWN 计为错误的准确率。

## 6. 检查

| 检查 | 结果 |
|---|---|
| `tests/test_phase11a1.py` + `tests/test_phase11a.py` | 16 passed |
| 版本哈希可复现；属性哈希与文件一致；白名单校验通过 | 通过 |
| 公开 KB 中的第三方原文 | 没有 quote 字段；与原文相同的 25 字符片段只有器械名称 |
| 公开文件中的绝对路径 | 无 |
| 页面数据泄露检查 | 不含样本编号、答案、GT 字段、类别文件夹名称或 AI 草稿 |
| 浏览器 JS 检查：本地视觉页 | 28 题，93 个图像资源全部可访问 |
| 浏览器 JS 检查：阶段 A | UNKNOWN 无原因时拒绝锁定 |
| 浏览器 JS 检查：阶段 B | 一致性规则与协议一致，例如：部分可见 + distal_half_only 被拒绝；钳口部分张开时闭合形态必须为 unknown 且原因为"状态不适用"；钳尖部分可见时不能判为无齿 |
| 浏览器 JS 检查：Oracle ROI | 坐标与原图像素一致 |
| 浏览器 JS 检查：阶段 C 门控 | 没有批准属性时不开放 |
| 浏览器 JS 检查：导入 | 拒绝 AI 草稿和其他知识版本 |
| 用临时白名单（假批准，测试后删除）检查阶段 C | 只显示已批准属性；取值到候选的映射随每题 A / B 顺序翻转；A / B 跨页面导入正常；属性哈希改变时拒绝导入 |
| 浏览器 JS 检查：知识页 | 11 对、15 个属性、145 条原文；筛选正常 |
| 浏览器 JS 检查：知识页导出 → 白名单 | 导出带版本哈希和属性哈希；导出文件经白名单逻辑在副本上得到 approved，提交的白名单未改动 |
| 浏览器 JS 检查：可移植 P05 | 16 题、34 个嵌入资源，阶段 A–D |
| 测试数据清理 | 测试用的浏览器存储已清除 |

## 7. 待研究者完成

1. 在知识审查页审查 P03 / P05 的 4 个白名单属性（以及其他 4 个），导出后运行 `phase11a1_whitelist.py apply`。
   需要决定的问题见 `phase11a1_knowledge_revision.md` 第 7 节。
2. 在视觉审查页（或可移植页）独立完成阶段 A、B 并锁定（可选画 Oracle ROI）。
   白名单批准后重新生成页面，再做阶段 C。
3. 补充资料：
   - Allis 抓持端形态；
   - 第二个描述闭合间隙的来源；
   - Babcock 齿纹方向。
4. 以上完成后，冻结 prompt 并写 Phase 11B 预登记文件，由研究者批准并在服务器上运行。本阶段没有启动任何推理。
