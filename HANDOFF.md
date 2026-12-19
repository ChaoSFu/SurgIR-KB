# HANDOFF（2026-12-19，Phase 13）

给下一个会话或下一位研究者的交接说明。详细记录在 `SurgIR_Bench/README.md` 的 §10 各节，以及 `reports/*_registry_summary.json`。

## 当前分支

| 分支 | 状态 |
|---|---|
| `research/phase11b-kave` | 11A.2 / 11B 已完成，结果已归档（deb9afe） |
| `research/phase13-candidate-contrastive-matching` | **当前工作分支。** Phase 13 CCEM 的代码已实现，Stage A 服务器调用尚未运行 |
| `research/phase12-v2k-semantic-retrieval` | Phase 12 V2K 已运行，Phase 12.1 失败分析已完成（b526e09） |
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

## Phase 13 CCEM 的下一步

1. 按 `reports/phase13_server_runbook.md` 在服务器上执行：同步代码，传清单，必要时传参考图，然后预检和 smoke。smoke 共 4 次调用，分别是 1 图、2 图、2 图和 3 图。
2. 运行 Stage A 的 V01：C01、C02、C03 共 837 次调用。需要时再加对照，共 200 次。
3. 在 Mac 上运行 `phase13_score.py`、`eval_phase13.py` 和 `phase13_cases_html.py`。
4. 根据 Stage A 的结果，由研究者决定是否运行 V02（加 SideView）和 Stage B（dev_v2）。不运行 test_v2 / HOSPI。

## 规则提醒

- **不提交的文件：** API key、数据集图像、含图像的 HTML、第三方原文、逐题答案，以及绝对路径。
- **只读的历史资产：** KB v1、FineG KB 和全部历史结果。
- **提交顺序：** 先提交协议和代码，再出结果；结果不得编造。
- **Python 路径：** Mac 用仓库根目录的 `.venv`；服务器用 `SurgIR_Bench/.venv`。
