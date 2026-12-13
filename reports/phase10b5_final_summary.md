# Phase 10B.5 Stage 1 总结：VLM 定位的视觉证据检索

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b5-vlm-evidence-retrieval`，从 10B.4 最新提交 `5adf848` 建立 |
| 提交 | 协议和配置 7b321f5、代码 cf31cd3：都早于任何 Stage 0 计数、编码和配对结果 |
| 样本 | 10B.4 的 60 张 pilot 图像：30 张 dev_v2 TopCam 查询图，30 张 FineG 参考图 |
| 冻结复用 | P2 解析、Qwen 原始坐标、AI 预标注 + 人工审查标注、F-T02 Top-10、SigLIP2、R03 ROI |
| 没有做的事 | 新的 Qwen 调用、修改 prompt 或标注、增加 KB 事实、训练、参数搜索；test_v2 / HOSPI / SideView；KB v1 不变 |
| 性质 | 在已用过的 dev 样本上的 exploratory diagnostic evidence；人工审查区域不是独立专家 GT，也不是 oracle upper bound |
| 10B.4 | STOP 结论不变 |

## 结论：INCONCLUSIVE（可评价样本不足）

- **Stage 0：**
  - 30 张查询图中，18 张有共同的 GT-vs-other 配对（54 个配对），低于预先登记的 20 张；
  - 另外 12 张不可评价：9 张的 GT 类型没有 pilot 参考图，3 张的 GT 不在冻结 Top-10 内。
- 按协议，第 7 节的决策问题都回答"证据不足"。视觉匹配结果只作描述，没有区间。

## 描述性结果（18 张图，54 个配对；不是决策）

| 比较 | 胜率差 | 纠正 / 破坏 |
|---|---|---|
| V02 − V01：Qwen 器械框 vs R03 ROI | +0.061 | 8 / 3 |
| V03 − V05：Qwen 工作端 vs 人工工作端 | −0.025 | 8 / 9 |
| V05 − V04：人工工作端 vs 人工器械 | −0.235 | 4 / 16 |
| V06 − V01：R03 + Qwen 工作端 vs R03 | −0.056 | 0 / 3 |
| V07 − V01：R03 + 人工工作端 vs R03 | −0.119 | 1 / 6 |

- **各方法的 GT vs other 胜率：**
  - 整体区域：V00 0.661，V01 0.712，V02 0.773，V04 0.745；
  - 只有工作端：V03 0.485，V05 0.510，接近随机；
  - 组合：V06 0.657，V07 0.594。
- **定位诊断：**
  - 查询图上，Qwen 工作端框能覆盖人工框的大部分（Coverage 中位数 0.90），但面积是人工框的 1.6 倍，无关节器械上是 4.0 倍；
  - 参考图上方向相反，框偏小（0.76 倍）；
  - 有关节器械的定位明显更好：查询图成功率 0.59 对 0.13。

## 对第 7 节各问题的回答

| 问题 | 正式回答 | 描述性方向（18 张图） |
|---|---|---|
| 当前 Qwen 定位有没有下游视觉匹配价值？ | 证据不足 | 只有整体器械框（V02）略好于 R03；工作端证据没有补充全局证据（V06） |
| 主要瓶颈是什么？ | 证据不足 | 不像是定位精度：Qwen 与人工工作端的匹配结果接近，而人工工作端本身也不如完整器械。更像是小区域 pooled 表示或原始图像信息不足。本设计不能区分这两者，与 10B.3 的结论一致 |
| 值得针对无关节器械优化 prompt 吗？ | 证据不足 | 不支持：即使是人工审查的工作端，也没有改善匹配（V07 − V01 < 0） |
| 值得继续知识引导的精细区域定位吗？ | 证据不足 | 不支持：Qwen 工作端没有补充全局证据 |
| 需要扩大参考图的定位范围吗？ | 只有在需要正式结论时 | 最少补充 2 个 KB 类型各 1 张参考图，即可达到 20 张；补充 11 个类型可达到 27 张（这批查询图的上限）。都需要新的 Qwen 调用和人工审查 |

## 建议（研究者决定）

1. **我的建议：不继续投入部件定位优化。** 理由：
   - 描述性方向一致：人工审查和 Qwen 的工作端区域都没有改善视觉匹配；人工工作端在 18 张图中有 12 张不如完整器械；
   - 这与 10B.3 的独立结论一致（部件级 pooled 匹配远低于整体 ROI）；
   - 这符合协议第 6 节"都不能改善 → 不建议继续投入"的分支方向。但这是描述性判断，不是正式结论。
2. **如果需要正式结论：** 在同一冻结协议下补充参考图后重跑 Stage 1，不改阈值和方法：
   - 最少的做法：2 个类型、2 张参考图，在服务器上做 Qwen 定位，再人工审查；
   - 更稳的做法：11 个类型。

   补充的参考图编号在本地 `SurgIR_Bench/reports/phase10b5_stage0.json`。即使达到 20 张，区间仍然会很宽。
3. **本轮完成 Stage 1 后停止。** 没有启动新的 Qwen 推理、prompt 优化、知识引导定位或最终识别实验。

## 报告与文件

| 文件 | 内容 | 是否提交 |
|---|---|---|
| `SurgIR_Bench/docs/phase10b5_protocol.md`、`SurgIR_Bench/configs/phase10b5.yaml` | 冻结协议与配置 | 是 |
| `reports/phase10b5_feasibility_audit.md` | Stage 0 审计 | 是 |
| `reports/phase10b5_localization_diagnosis.md` | 定位质量诊断 | 是 |
| `reports/phase10b5_visual_matching_results.md` | 视觉匹配（描述性） | 是 |
| `reports/phase10b5_registry_summary.json` | Experiment Registry 摘要 | 是 |
| `SurgIR_Bench/scripts/run_phase10b5.py`、`eval_phase10b5.py`、`phase10b5_html.py`、`phase10b5_registry.py`；`SurgIR_Bench/tests/test_phase10b5.py` | 代码与测试 | 是 |
| `SurgIR_Bench/retrieval/phase10b5_dev_v2/` | 框、特征、分数 | 只在本地 |
| `SurgIR_Bench/reports/phase10b5_{stage0,eval,localization_diagnosis}.json`、`phase10b5_cases.html` | 评价输出与可视化页面（含图像） | 只在本地 |
