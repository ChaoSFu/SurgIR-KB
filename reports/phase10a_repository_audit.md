# Phase 10A：仓库与冻结资产审计（Stage 10A.0 / 10A.1）

审计脚本 `SurgIR_Bench/scripts/phase10a_audit.py`，结果在本地 `SurgIR_Bench/retrieval/phase10a_dev_v2/audit/audit.json`。审计不读取 GT，不计算准确率。

## 1. 工作区隔离

| 项目 | 状态 |
|---|---|
| 新分支 | `research/phase10a-siglip2-local-feasibility`，从 `research/phase8-knowledge-utilization`（323b472）创建 |
| 新 worktree | `.claude/worktrees/phase10a-siglip2-local`，独立于共享工作区 |
| 共享工作区 | `bench/multigranular-retrieval`，未改动，其中另一会话的 Phase 7A 未跟踪文件保持原样 |
| HOSPI G3 | 在 `phase8-knowledge-utilization` worktree（`research/hospi-g3-benchmark`）中进行，未改动；本阶段只复制了其中的 `retrieval/phase8_dev_v2`（Phase 8 dev 排序），sha256 与 Phase 8 manifest 一致 |
| 计算资源 | 全部在 Mac（Apple M2 Max，MPS）上完成，不占用服务器 GPU |

**数据链接方式**
- 本 worktree 只链接 dev 相关文件：dev_v2 列表、questions（只取图像路径）、dev GT（只给评价脚本）、taxonomy 和 FineG KB v1。
- 冻结的 dev 检索目录（`diag_dev_v2`、`mg_dev_v2`、`p2text_dev_v2`）以只读方式链接。
- 没有链接 test_v2 的列表或缓存。

## 2. 冻结资产指纹

| 资产 | 实测 |
|---|---|
| KB v1 | `7ffc2306b2d328a30b3b55e8762a4669c428a6091d9171e64542018b1ecad190`（133 个文件），审计前后相同 |
| FineG KB v1 | `51316b15d85cf5d2b49c16f15a1e11832bfec28e503a7d38f9cb561e645b49c6`：373 张参考图，94 个类型，照片 127 张，线图 246 张 |
| R12b 参考缓存 | key `9b91aa0b6a74e160`，npz sha256 `6c78253ec34f5fdb…`，1492 × 768 |
| R13 文本缓存 | key `bde838c081be7d99`，npz sha256 `3767018545ba0503…`，94 个类型向量 |
| dev_v2 列表 | `f0d98ddbd224ae58…`，124 条，与 Phase 8 使用的列表相同 |
| 旋转角 | 0 / 90 / 180 / 270 度，版本 `rot_lossless_v1` |

## 3. 冻结排序复现

| 检查 | 结果 |
|---|---|
| R12b 由冻结缓存重算，与 `diag_dev_v2/R12b` 比较 | 124 / 124 逐样本一致 |
| R13 | 124 / 124 一致 |
| R14（R12b 与 R13 的 RRF，k = 60） | 124 / 124 一致 |
| Phase 8 的 R12b / R13 / R14 副本与 `diag_dev_v2` 比较 | 一致 |
| Phase 8 的 K00、F-T02、F-A07 排序 sha256 与 Phase 8 manifest 比较 | 一致 |
| Phase 8 manifest 中的全部检查 | 通过 |

历史 dev 结果（L2）：R14 34.7%、F-T02 38.7%、F-A07 39.5%、R12b 21.8%（来自 Phase 8 报告）。这些数字只用于一致性核对，本阶段的表格由评价脚本重新计算。

## 4. 可复用的已有实现

| 功能 | 复用 |
|---|---|
| SigLIP2 加载 | `retrieval/encoders.SigLIP2Encoder`（未修改） |
| 冻结资产 | `retrieval/frozen_r14.load_assets` |
| 旋转与聚合 | `retrieval/stage2.rotation_max`、`diag.type_max`、`views.mean_views` |
| 前景 | `retrieval/foreground.py`（fg_v1）和孔洞填充（与 `domain_repr.silhouette` 相同） |
| 评价与统计 | `knowledge_utilization/evaluation.py`（Phase 8：指标、重复组和类别 bootstrap、McNemar） |
| 评价类型 | `bp1/taxonomy`、`bp1/unified` |

**新代码** 只放在 `src/surgir_bench/local_visual_matching/`，以及 `scripts/phase10a_*.py`，不改动 R14 流水线。
