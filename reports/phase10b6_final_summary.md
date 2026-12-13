# Phase 10B.6 总结（第一步）：语义整体定位与区域感知视觉检索

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b6-semantic-visual-retrieval`，从 10B.5 最新提交 `6ca5eba` 建立 |
| 提交 | 协议、配置和缓存审计 fc1f44c → Track B 代码 f4510c1 → Track A 代码 363893b → 结果（本次） |
| 前两阶段 | 10B.4 STOP、10B.5 INCONCLUSIVE 都不变 |
| 本轮完成 | 第一步：冻结协议、缓存审计、Track B（Mac）、Track A 查询图定位的代码和测试、GT-free 基线复现 |
| 本轮没做 | 没有新的 Qwen 调用（第二步在服务器上做），没有读取 Track A 的 GT，没有启动参考图推理；没有训练，没有新增 KB 事实；test_v2 / HOSPI / SideView 都没有运行；KB v1 不变 |
| 性质 | dev 集上的 exploratory evidence，DIAGNOSTIC |

## Track B：区域感知 token 匹配（18 张图，54 个配对；只作描述）

| 方法 | GT vs other 胜率（Qwen 区域 / 人工区域） |
|---|---|
| B00 整体 ROI pooled | 0.773 |
| B02 工作端裁剪 pooled | 0.485 / 0.510 |
| B04 整体 ROI 中的工作端 tokens（S00） | 0.644 / 0.674 |
| B06 等面积随机区域 tokens | 0.683 / 0.663 |
| B05 手柄 tokens（面积约为工作端的 3.5 倍） | 0.777 / 0.777 |
| B07 整体 + 工作端 tokens（z 分数等权） | 0.759 / 0.732 |

- **问题 5：保留完整器械上下文的局部 token 是否优于直接裁剪？** 是（描述性）。B04 − B02 = +0.16 / +0.16。
- **问题 6：工作端 token 是否优于等数量随机区域和手柄？** 否。与随机区域持平（−0.04 / +0.01），低于手柄 tokens。
- **补充全局证据？** 没有：B07 − B00 = −0.01 / −0.04。
- **按协议第 3 节，Track B 没有显示额外判别能力** → 停止知识引导的部件定位和局部 token 选择研发。这是基于 18 张图的描述性判断，下一阶段不考虑基于判别属性的动态区域 token 选择。
- **整体 ROI 依然最强。** 加上 10B.5 的结果来看：工作端证据之所以弱，一部分原因是"裁剪后单独编码"。但即使在整体上下文中选取工作端，也不比随机区域好。所以工作端位置本身没有显示出特别的判别信息。

## Track A：语义整体定位（第一步准备完成，第二步待运行）

- **缓存审计：** 历史特征与本协议的预处理完全一致。94 张查询图中 30 张已有 Qwen 缓存，64 张需要在服务器上推理。
- **GT-free 复现：** A00 等于冻结的 R12b，F-T02 = RRF(A00, T02) 等于冻结的 B04，A01 和 A05r 与 10B.2 的类型分数相同。
- **参考图扩展门槛：** G2 已满足（33% 的 pilot 参考图的 Qwen 器械框小于整幅图的 90%）。G1 在第二步之后计算；只有 G1 也满足，才对剩余 343 张参考图做定位。
- **问题 1–4 都等第二步之后回答。** 服务器命令见 `phase10b6_global_grounding_results.md` 第 3 节。

## 下一步（需要研究者在服务器上执行）

1. **服务器：** 把本地的 `retrieval/phase10b6_dev_v2/grounding/query_manifest.json` 同步到服务器 checkout，然后用本分支运行 `run_phase10b4_grounding.py` 的 smoke 和 pilot。共享 10B.4 的调用缓存：smoke 全部命中缓存，pilot 新增 64 次调用。
2. **Mac：** 同步 `pilot.json` 回来，然后依次运行 `phase10b4_reparse.py`、`run_phase10b6_trackA.py qwen`、`eval_phase10b6_trackA.py`。
3. **第三步：** 只在 G1 通过后，才做参考图定位和 A04 / A07。

## 文件

| 文件 | 内容 | 是否提交 |
|---|---|---|
| `SurgIR_Bench/docs/phase10b6_protocol.md`、`SurgIR_Bench/configs/phase10b6.yaml` | 冻结协议与配置 | 是 |
| `reports/phase10b6_global_grounding_results.md` | Track A 第一步（审计、复现、服务器命令） | 是 |
| `reports/phase10b6_region_token_results.md` | Track B 结果（描述性） | 是 |
| `reports/phase10b6_registry_summary.json` | Experiment Registry 摘要 | 是 |
| `SurgIR_Bench/scripts/phase10b6_cache_audit.py`、`run_phase10b6_trackA.py`、`eval_phase10b6_trackA.py`、`run_phase10b6_trackB.py`、`eval_phase10b6_trackB.py`、`phase10b6_html.py`、`phase10b6_registry.py`；`SurgIR_Bench/tests/test_phase10b6.py` | 代码与测试 | 是 |
| `SurgIR_Bench/retrieval/phase10b6_dev_v2/` | 查询图清单、Track A 排名、Track B 分数和掩膜 | 只在本地 |
| `SurgIR_Bench/reports/phase10b6_{cache_audit,trackB_eval}.json`、`phase10b6_cases.html` | 审计、评价输出、可视化页面（含图像） | 只在本地 |
