# Phase 10B.2 Stage 2：参考图 hubness 审计

> UFG-SIC dev_v2 **TopCam-only**（124 条记录，94 张唯一 TopCam 图像，94 类候选）。**development-set exploratory evidence**：dev_v2 已被反复使用，统计显著性不代表独立确认。主要终点为 TopCam-only L2。由 `SurgIR_Bench/scripts/eval_phase10b2.py` / `phase10b2_reports.py` 生成（2026-12-11T03:13:33Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b2_protocol.md`。

## 表 C：无 GT 的集中度（94 张唯一 TopCam 图像；原始参考图身份，旋转先取最大）

| 表示 | 不同 top-1 参考图 | 最频繁 top-1 占比 | 前 5 集中度 | 前 10 集中度 | top-1 熵（bit） | N10 Gini | N10 最大 | N10 = 0 的参考图 |
|---|---|---|---|---|---|---|---|---|
| original_global | 15 | 39.4 | 81.9 | 94.7 | 2.88 | 0.898 | 80 | 273 |
| roi_global | 15 | 41.5 | 78.7 | 93.6 | 2.86 | 0.899 | 75 | 278 |
| roi_global_H01 | 13 | 30.9 | 79.8 | 96.8 | 2.97 | 0.917 | 68 | 286 |
| roi_global_H01* | 6 | 48.9 | 98.9 | 100.0 | 1.43 | 0.956 | 94 | 327 |
| roi_local | 29 | 19.1 | 54.3 | 74.5 | 4.17 | 0.828 | 52 | 239 |
| roi_local_H01 | 21 | 35.1 | 75.5 | 88.3 | 3.26 | 0.878 | 55 | 265 |
| roi_local_H01* | 3 | 91.5 | 100.0 | 100.0 | 0.51 | 0.961 | 94 | 331 |

H01 / H01* 为 λ = 0.5 / 1.0 的 KB-only 背景校正。

## 与 GT 的关系（evaluator）

| 表示 | top-1 参考图类型错误率 | 其中同家族 | 有错误匹配的参考图数 | 单张参考图最多错误匹配 | 单张参考图被几个 GT 类别选中（最多） | 类别归一化 hubness（均值） |
|---|---|---|---|---|---|---|
| original_global_H00 | 76.6 | 58.3 | 12 | 36 | 12 | 0.676 |
| roi_global_H00 | 73.4 | 66.7 | 12 | 38 | 12 | 0.684 |
| roi_global_H01 | 72.3 | 50.0 | 9 | 29 | 8 | 0.564 |
| roi_local_H00 | 70.2 | 71.2 | 23 | 10 | 8 | 0.713 |
| roi_local_H01 | 76.6 | 52.8 | 15 | 31 | 10 | 0.650 |

## 最频繁的错误参考图（参考图身份来自 KB，非样本 GT）

| 表示 | 参考图 | 类型 | modality | top-1 次数 | 错误次数 | 不同 GT 类别 |
|---|---|---|---|---|---|---|
| original_global_H00 | `img:2eb3d09f10c0d0a5b1fb` | crile_hemostatic_forceps | photo | 37 | 36 | 12 |
| original_global_H00 | `img:59d9076548eac96ef327` | mayo_hegar_needle_holder | photo | 14 | 11 | 7 |
| original_global_H00 | `img:8e913c339cc3cfcfee03` | towel_clamp_general | photo | 7 | 7 | 5 |
| roi_global_H00 | `img:2eb3d09f10c0d0a5b1fb` | crile_hemostatic_forceps | photo | 39 | 38 | 12 |
| roi_global_H00 | `img:0d02316a1e2125f72360` | debakey_atraumatic_forceps | photo | 17 | 9 | 5 |
| roi_global_H00 | `img:59d9076548eac96ef327` | mayo_hegar_needle_holder | photo | 8 | 6 | 5 |
| roi_global_H01 | `img:2eb3d09f10c0d0a5b1fb` | crile_hemostatic_forceps | photo | 29 | 29 | 8 |
| roi_global_H01 | `img:59d9076548eac96ef327` | mayo_hegar_needle_holder | photo | 15 | 10 | 7 |
| roi_global_H01 | `img:28f5befcd52babf38893` | gelpi_retractor | photo | 10 | 8 | 7 |
| roi_local_H00 | `img:2eb3d09f10c0d0a5b1fb` | crile_hemostatic_forceps | photo | 11 | 10 | 8 |
| roi_local_H00 | `img:0d02316a1e2125f72360` | debakey_atraumatic_forceps | photo | 18 | 10 | 5 |
| roi_local_H00 | `img:3fb1b337562c97a56870` | allis_tissue_forceps | illustration | 9 | 6 | 5 |
| roi_local_H01 | `img:2eb3d09f10c0d0a5b1fb` | crile_hemostatic_forceps | photo | 33 | 31 | 10 |
| roi_local_H01 | `img:ae35a8c5c8926f768f8c` | scalpel_handle | photo | 10 | 10 | 7 |
| roi_local_H01 | `img:6025efb1679e32c94da0` | babcock_tissue_forceps | photo | 14 | 9 | 6 |

## 混杂因素（N10 = 出现在多少张查询图像的前 10 个参考图中）

| 表示 | 照片 / 线图（N10 均值） | 厂商（N10 均值） | Spearman：图像尺寸 | 前景占比 | 每类参考图数 | 组大小 |
|---|---|---|---|---|---|---|
| original_global_H00 | 4.76 / 1.36 | aesculap 2.02, klsmartin 1.55, sklar 5.63 | +0.377 | -0.192 | +0.187 | +0.101 |
| roi_global_H00 | 4.96 / 1.26 | aesculap 2.30, klsmartin 1.47, sklar 5.37 | +0.321 | -0.147 | +0.152 | +0.024 |
| roi_global_H01 | 5.47 / 1.00 | aesculap 1.46, klsmartin 1.10, sklar 7.59 | +0.380 | -0.185 | +0.170 | +0.097 |
| roi_local_H00 | 2.09 / 2.74 | aesculap 1.25, klsmartin 3.18, sklar 2.95 | +0.091 | -0.184 | +0.011 | -0.001 |
| roi_local_H01 | 4.09 / 1.71 | aesculap 1.27, klsmartin 1.87, sklar 6.07 | +0.212 | -0.149 | +0.171 | -0.014 |

- 高频参考图不等于错误知识：本轮不删除任何参考图，也不根据 dev 查询的错误频率设定推理惩罚。
