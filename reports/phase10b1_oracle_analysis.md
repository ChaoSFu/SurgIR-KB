# Phase 10B.1：Oracle 分析（仅诊断，不是可部署算法）

> UFG-SIC dev_v2（124 条记录，94 个唯一图像对，188 张查询图像，94 类候选空间）。**development-set exploratory evidence**：dev_v2 已被反复使用，统计显著性不代表独立确认。主要终点为 TopCam-only L2。由 `SurgIR_Bench/scripts/eval_phase10b1.py` / `phase10b1_reports.py` 生成（2026-12-11T02:34:44Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b1_protocol.md`。

## 表 H（TopCam）

| ROI | 组合 | Oracle L2（无限制） | Oracle L2（候选集内） | 实际融合 | 实际 L2 | 剩余差距（候选集内 − 实际） |
|---|---|---|---|---|---|---|
| R00 | F-T02 + ROI Global | 46.8 | 49.2 | G1-R00@top | 39.5 | +9.7 |
| R00 | F-T02 + ROI Local | 46.0 | 48.4 | G2-R00@top | 37.1 | +11.3 |
| R00 | F-T02 + ROI Global + ROI Local | 50.8 | 55.6 | G1-R00@top | 39.5 | +16.1 |
| R01 | F-T02 + ROI Global | 43.5 | 47.6 | G1-R01@top | 37.9 | +9.7 |
| R01 | F-T02 + ROI Local | 45.2 | 46.0 | G2-R01@top | 30.6 | +15.3 |
| R01 | F-T02 + ROI Global + ROI Local | 46.8 | 51.6 | G1-R01@top | 37.9 | +13.7 |
| R02 | F-T02 + ROI Global | 50.0 | 51.6 | G1-R02@top | 37.1 | +14.5 |
| R02 | F-T02 + ROI Local | 50.8 | 50.8 | G2-R02@top | 41.9 | +8.9 |
| R02 | F-T02 + ROI Global + ROI Local | 57.3 | 58.9 | G2-R02@top | 41.9 | +16.9 |
| R03 | F-T02 + ROI Global | 50.0 | 51.6 | G1-R03@top | 40.3 | +11.3 |
| R03 | F-T02 + ROI Local | 49.2 | 50.8 | G2-R03@top | 41.9 | +8.9 |
| R03 | F-T02 + ROI Global + ROI Local | 55.6 | 58.9 | G2-R03@top | 41.9 | +16.9 |
| R04 | F-T02 + ROI Global | 46.8 | 49.2 | G1-R04@top | 39.5 | +9.7 |
| R04 | F-T02 + ROI Local | 44.4 | 47.6 | G2-R04@top | 36.3 | +11.3 |
| R04 | F-T02 + ROI Global + ROI Local | 49.2 | 54.8 | G1-R04@top | 39.5 | +15.3 |
| R05 | F-T02 + ROI Global | 47.6 | 50.0 | G1-R05@top | 37.9 | +12.1 |
| R05 | F-T02 + ROI Local | 45.2 | 46.0 | G2-R05@top | 41.1 | +4.8 |
| R05 | F-T02 + ROI Global + ROI Local | 50.0 | 53.2 | G2-R05@top | 41.1 | +12.1 |
| AMC-R03 | F-T02 + ROI Global | 43.5 | 47.6 | G1-AMC-R03@top | 40.3 | +7.3 |
| AMC-R03 | F-T02 + ROI Local | 43.5 | 43.5 | G2-AMC-R03@top | 33.9 | +9.7 |
| AMC-R03 | F-T02 + ROI Global + ROI Local | 45.2 | 49.2 | G1-AMC-R03@top | 40.3 | +8.9 |
| AMC-R04 | F-T02 + ROI Global | 46.8 | 49.2 | G1-AMC-R04@top | 39.5 | +9.7 |
| AMC-R04 | F-T02 + ROI Local | 44.4 | 46.0 | G2-AMC-R04@top | 36.3 | +9.7 |
| AMC-R04 | F-T02 + ROI Global + ROI Local | 49.2 | 53.2 | G1-AMC-R04@top | 39.5 | +13.7 |
| AMC-R05 | F-T02 + ROI Global | 45.2 | 47.6 | G1-AMC-R05@top | 37.1 | +10.5 |
| AMC-R05 | F-T02 + ROI Local | 43.5 | 44.4 | G2-AMC-R05@top | 37.1 | +7.3 |
| AMC-R05 | F-T02 + ROI Global + ROI Local | 46.8 | 50.0 | G1-AMC-R05@top | 37.1 | +12.9 |

- 无限制口径：任一方法 Top-1 正确即算对（备选方法可能选到 F-T02 Top-10 之外的类型，融合不可能做到）。
- 候选集内口径：备选方法在 F-T02 Top-10 内排名最高的候选是 GT 才算对，是嵌套 Top-10 融合可达到的上限。
