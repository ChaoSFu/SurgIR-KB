# HANDOFF（2026-12-19）

给下一个会话或下一位研究者的交接说明。详细记录在 `SurgIR_Bench/README.md` 的 §10 各节，以及 `reports/*_registry_summary.json`。

## 当前分支

| 分支 | 状态 |
|---|---|
| `research/phase11b-kave` | 11A.2 / 11B 已完成，结果已归档（deb9afe） |
| `research/phase12-v2k-semantic-retrieval` | **当前工作分支。** Phase 12 V2K 已运行（370 次 Qwen 调用），Phase 12.1 失败分析已完成 |
| `research/phase12-ckar` | 另一套 Phase 12 方案（CKAR）。工作区里有审查、12A、12B 的结果，未提交；按研究者决定保留不动 |
| `research/hospi-g3-benchmark` | HOSPI G3 的 22 个方法。这条分支早于 10A，没有 MG-v1 代码 |

## 最新结论

- **检索基线：** F-T02 / MG-v1 仍是最强的冻结检索基线。在 TopCam 单图上，MG-v1 没有超过 F-T02。
- **11B（28 道已暴露题，只是机制试点）：**
  - Qwen 直接选择时按类别名称选，不看图像；
  - P03 的横纹知识不符合本数据集里的 Kelly（事后发现）；
  - KAVE 因为 Qwen 在 TopCam 上过度自信，一次都没有去获取补充视角；
  - SideView 上的钳尖齿观察可靠（事后诊断）。
- **Phase 12 V2K：** 在 dev_v2 上没有任何方法超过 F-T02（M00 52/124，最好的融合方法 M09 40/124）。
- **Phase 12.1 失败分析：**
  - 修复了一个评价错误：合并类别排第一时被记为错误。修复前的结果保留为 `reports/phase12v2k_results_prefix.*`。
  - V03 基线偏低是因为它用了另一套第一阶段（双视角 T05），不是数据错误。
  - 失败主要来自文本匹配（知识数量偏置、部件组合偏置、BGE 对单个属性值不敏感）和等权 RRF 融合，其次是 TopCam 描述缺少判别信息，以及知识覆盖不足。
  - 详见 `reports/phase12_1_failure_analysis.md`。
- **dev / test 不独立：** dev_v2 与 test_v2 是同一批器械，test_v2 已多次使用，不能作为独立的确认集。

## 下一步（需研究者决定）

- Phase 12.1 建议停止 S01 / S02 语义检索、等权 RRF、SigLIP2 长文本匹配和自由文本查询。
- 可以保留的方向：S03 作为可弃权的模块，只用于 SideView 工作端上可靠的少数属性。这需要新的协议，并在未暴露的数据上验证。
- 不需要为 V03 再做 GPU 运行：现有缓存已经覆盖全部 dev_v2。
- Stage C（test_v2 / HOSPI）不建议进入。

## 规则提醒

- **不提交的文件：** API key、数据集图像、含图像的 HTML、第三方原文、逐题答案，以及绝对路径。
- **只读的历史资产：** KB v1、FineG KB 和全部历史结果。
- **提交顺序：** 先提交协议和代码，再出结果；结果不得编造。
- **Python 路径：** Mac 用仓库根目录的 `.venv`；服务器用 `SurgIR_Bench/.venv`。
