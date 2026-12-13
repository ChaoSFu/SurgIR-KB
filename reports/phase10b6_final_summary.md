# Phase 10B.6 总结（第一步、第二步）：语义整体定位与区域感知视觉检索

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b6-semantic-visual-retrieval`，从 10B.5 最新提交 `6ca5eba` 建立 |
| 提交 | 协议、配置和缓存审计 fc1f44c → Track B 代码 f4510c1 → Track A 代码 363893b → 第一步结果 59ae58a → 第二步结果（本次） |
| 前两阶段 | 10B.4 STOP、10B.5 INCONCLUSIVE 都不变 |
| 已完成 | 第一步：协议、缓存审计、Track B、Track A 代码。第二步：服务器上 64 张查询图的 Qwen 整体定位，以及 Track A 的查询图定位评价 |
| 没做的事 | 参考图定位（第三步）；训练；新增 KB 事实；更换编码器；修改 prompt 或标注；test_v2 / HOSPI / SideView。KB v1 不变 |
| 性质 | dev 集上的 exploratory evidence，DIAGNOSTIC，不宣称最终泛化能力 |

## Track A：语义整体定位（124 条记录，94 张唯一查询图，94 类）

**定位：**
- 94/94 有效，回退率 0；
- 64 次新的 Qwen 调用，每次中位数 15.3 s；没有错误或截断；
- Qwen 器械框面积是整幅图的 25%（中位数），R03 ROI 是 60%。

| 方法 | L1 | L2 | Macro-F1 | MRR | R@5 | R@10 |
|---|---|---|---|---|---|---|
| A01 R03 查询 ROI（pooled） | 0.758 | 0.274 | 0.170 | 0.456 | 0.629 | 0.871 |
| **A03 Qwen 查询框（pooled）** | **0.871** | **0.306** | **0.255** | **0.485** | **0.710** | **0.984** |
| F-T02（= 冻结的 B04） | 0.839 | 0.419 | 0.280 | 0.588 | 0.806 | 0.911 |
| F-Qwen = RRF(A03, T02) | 0.911 | 0.395 | 0.385 | 0.589 | 0.903 | 0.935 |
| T10-Qwen（次要：F-T02 Top-10 重排序） | 0.927 | 0.460 | 0.392 | 0.623 | 0.871 | 0.911 |

**主要比较（Holm 校正，共 4 个）：** 都没有确立。

| 比较 | L2 差 [95% CI] | 结论 |
|---|---|---|
| A03 − A01 | +0.032 [−0.080, +0.146] | 正向趋势 |
| A06 − A05r（S00） | −0.032 | 无 |
| F-Qwen − F-R03 | +0.016 | 正向趋势 |
| F-Qwen − F-T02 | −0.024 | 无 |

**对问题 1–4 的回答：**

| 问题 | 回答 |
|---|---|
| 1. Qwen 整体定位是否优于 R03？ | pooled 下是正向趋势，未确立。Top-1 只有 +3.2 pp，但 L1 +11.3 pp、R@10 +11.3 pp、Macro-F1 +8.5 pp 更明显（描述性）。S00 下没有 |
| 2. 只做查询图定位是否已经足够？ | 冻结的参考图扩展门槛通过了（G1：唯一图像 L2 +5.3 pp，MRR +0.028；G2：33%），按协议应检验参考图定位。注意 G1 是点估计门槛，P1 的区间包含 0 |
| 3. 参考图定位是否有额外价值？ | 未检验，等第三步 |
| 4. 对 F-T02 最终识别有没有正向贡献？ | 按主要比较，没有：F-Qwen 的 L2 比 F-T02 低 2.4 pp，MRR 持平。但 Macro-F1、R@5、L1 更高。次要的 Top-10 重排序 T10-Qwen 的 L2 为 0.460，比 F-T02 高 4.0 pp，CI 包含 0，不能代替主要比较 |

## Track B：区域感知 token 匹配（18 张图，54 个配对；只作描述）

| 方法 | GT vs other（Qwen 区域 / 人工区域） |
|---|---|
| B00 整体 ROI pooled | 0.773 |
| B02 工作端裁剪 | 0.485 / 0.510 |
| B04 整体 ROI 内的工作端 tokens | 0.644 / 0.674 |
| B06 等面积随机 tokens | 0.683 / 0.663 |
| B07 整体 + 工作端 | 0.759 / 0.732 |

- **问题 5：** 保留完整器械上下文的工作端 token 优于直接裁剪，+0.16（描述性）。
- **问题 6：** 工作端 token 不优于等面积随机区域，也低于手柄 token。
- 按协议，Track B 没有显示额外判别能力 → 停止知识引导的部件定位和局部 token 选择研发。

## 后续方向（协议第 3 节）

- **Track A 有正向趋势（未确立）。** 按规则，优先完善语义定位的视觉检索分支：
  - 下一个冻结的步骤是第三步，即参考图的 Qwen 定位（约 343 次新调用）和 A04 / A07。需要研究者决定并在服务器上执行。
  - 从描述性结果看，Top-10 重排序的整合方式可能比替换完整 RRF 的 I2I 分支更合适。但这需要新的预注册比较和独立样本，不能在本 dev 集上选定。
- **Track B 没有显示额外判别能力。** 停止工作端 token 选择和知识引导的部件定位，不做基于判别属性的动态区域选择。
- **两项本阶段都不做：** 不开发新的知识引导 Agent，不做无关节器械的 prompt 优化。

## 报告与文件

| 文件 | 内容 | 是否提交 |
|---|---|---|
| `SurgIR_Bench/docs/phase10b6_protocol.md`、`SurgIR_Bench/configs/phase10b6.yaml` | 冻结协议与配置 | 是 |
| `reports/phase10b6_global_grounding_results.md` | Track A 结果 | 是 |
| `reports/phase10b6_region_token_results.md` | Track B 结果（描述性） | 是 |
| `reports/phase10b6_registry_summary.json` | Experiment Registry 摘要 | 是 |
| `SurgIR_Bench/scripts/phase10b6_*.py`、`run_phase10b6_track{A,B}.py`、`eval_phase10b6_track{A,B}.py`；`SurgIR_Bench/tests/test_phase10b6.py` | 代码与测试 | 是 |
| `SurgIR_Bench/retrieval/phase10b6_dev_v2/` | 定位清单与结果、排名、分数、掩膜 | 只在本地 |
| `SurgIR_Bench/reports/phase10b6_*.json`、`phase10b6_cases.html` | 评价输出与可视化页面（含图像） | 只在本地 |
