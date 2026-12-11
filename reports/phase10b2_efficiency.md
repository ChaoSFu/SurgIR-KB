# Phase 10B.2：计算成本（Mac MPS）

> UFG-SIC dev_v2 **TopCam-only**（124 条记录，94 张唯一 TopCam 图像，94 类候选）。**development-set exploratory evidence**：dev_v2 已被反复使用，统计显著性不代表独立确认。主要终点为 TopCam-only L2。由 `SurgIR_Bench/scripts/eval_phase10b2.py` / `phase10b2_reports.py` 生成（2026-12-11T03:13:33Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b2_protocol.md`。

## 表 I

| 方法 | 离线成本 | 在线延迟 / 张 | 峰值内存 | 额外存储 |
|---|---|---|---|---|
| KB-only 参考图 prior（Global + Local） | Global 0.001 s；Local 64.5 s（556516 对 S00） | 约 0.001 s（查表 + 减法） | 5.859 GiB RSS / 1.008 GiB MPS | 两个 373 × 1492 矩阵 + prior（本地缓存） |
| 完整在线路径（原图编码 + F-T02 + R03 + ROI 编码 + ROI Global + Top-10 S00 + 校正 / 融合 / 规则） | - | 0.305 s | 6.118 GiB RSS / 2.506 GiB MPS | 无新增查询缓存 |

## 在线分项（前 10 张 dev TopCam 图像的中位数）

| 步骤 | 秒 |
|---|---|
| encode_original | 0.0374 |
| stage1_ft02 | 0.0017 |
| localize_r03 | 0.1104 |
| encode_roi | 0.0386 |
| roi_global | 0.0001 |
| roi_local_top10 | 0.1159 |
| aggregate_fuse_rules | 0.0011 |
| total_online_s | 0.3052 |

- 本阶段没有重新编码任何查询图像或参考图：识别实验复用冻结的 pooled / token 缓存（TopCam 行），计时单独对 10 张图像从像素重算完整路径。
- 融合、校正和一致性规则本身每张图约 1 ms；在线延迟主要来自 R03 定位（CPU）与 Top-10 局部匹配。
- Phase 10B.1 的效率记录已在其结果提交 71f80e4 中补齐（单张 TopCam：R00 0.15 s、R03 0.33 s、R04 0.20 s、R05 SAM 5.29 s），本阶段未修改其历史结果。
