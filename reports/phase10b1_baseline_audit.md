# Phase 10B.1 Stage 0：冻结资产审计、基线复现与单视角失败诊断

> UFG-SIC dev_v2（124 条记录，94 个唯一图像对，188 张查询图像，94 类候选空间）。**development-set exploratory evidence**：dev_v2 已被反复使用，统计显著性不代表独立确认。主要终点为 TopCam-only L2。由 `SurgIR_Bench/scripts/eval_phase10b1.py` / `phase10b1_reports.py` 生成（2026-12-11T02:34:44Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b1_protocol.md`。

## 冻结资产

| 检查 | 结果 |
|---|---|
| kb_v1_sha256_prefix | 通过 |
| kb_v1_equals_phase10a | 通过 |
| fineg_content_hash_prefix | 通过 |
| fineg_equals_phase10a | 通过 |
| references_373 | 通过 |
| photos_127 | 通过 |
| illustrations_246 | 通过 |
| types_94 | 通过 |
| angles | 通过 |
| records_124 | 通过 |
| query_images_188 | 通过 |
| unique_pairs_94 | 通过 |
| dev_list_equals_phase10a | 通过 |
| r12b_reference_cache_key | 通过 |
| r13_text_cache_key | 通过 |
| phase10b0_dev_rankings_unchanged | 通过 |
| phase10b0_test_rankings_unchanged | 通过 |
| siglip2_576_tokens | 通过 |
| sam_weights_present | 通过 |
| kb_v1_unchanged | 通过 |

- KB v1 sha256 `7ffc2306b2d328a3…`（运行前后一致），FineG KB v1 `51316b15d85cf5d2…`，参考图 373 张（照片 127，线图 246），94 类。
- Phase 10B.0 的 dev / test 冻结排名逐文件 sha256 未变（dev 25 个，test 25 个）。
- SigLIP2 接口审计：`last_hidden_state` [1, 576, 768]，`pooler_output` [1, 768]，池化头 `SiglipMultiheadAttentionPoolingHead`（内部 `MultiheadAttention`），attn 实现 `sdpa`，encoder attentions：unavailable: IndexError。R04 只用 576 个 token，不用注意力图。
- R05 模型：`facebook/sam-vit-base` @ `70c1a07f894e`，权重 sha256 `892c410e496344e5…`，375 MB，许可 apache-2.0 (model card)；`transformers pipeline('mask-generation'): fixed point grid, no class label`。

## 基线复现（dev_v2，所有视角）

每个排名都与冻结排名逐条一致（`diag_dev_v2`、Phase 8、Phase 10A+、Phase 10B.0 dev）：36 项检查全部通过；指标检查 14/14 通过。

| 方法 | TopCam L2 | SideView L2 | Dual L2 | TopCam MRR | Dual MRR | TopCam F1 |
|---|---|---|---|---|---|---|
| R12b Global I2I | 22.6 | 4.0 | 21.8 | 0.408 | 0.376 | 14.6 |
| R13 I2T | 20.2 | 13.7 | 27.4 | 0.402 | 0.446 | 19.9 |
| R14 / SurgIR-R | 42.7 | 8.9 | 34.7 | 0.582 | 0.511 | 27.7 |
| T02 Name + Alias I2T | 16.9 | 8.1 | 21.8 | 0.357 | 0.375 | 16.6 |
| F-T02 | 41.9 | 13.7 | 38.7 | 0.588 | 0.534 | 28.0 |
| P00 Uniform（整图局部） | 15.3 | 5.6 | 33.1 | 0.365 | 0.460 | 9.0 |
| P02 Global（裁剪图全局） | 27.4 | 6.5 | 27.4 | 0.457 | 0.443 | 16.6 |
| P02 Uniform（裁剪图局部） | 29.8 | 8.9 | 37.1 | 0.460 | 0.525 | 26.0 |
| SurgIR-MG-v1 | 41.9 | 12.9 | 51.6 | 0.586 | 0.630 | 27.7 |
| F-T02 + P00 Local | 37.1 | 12.1 | 43.5 | 0.551 | 0.568 | 23.9 |
| F-T02 + P02 Global | 37.1 | 11.3 | 37.9 | 0.569 | 0.535 | 22.2 |

## SurgIR-MG-v1 相对 F-T02 的纠正与破坏（dev）

| 比较 | 纠正 | 破坏 | 净 | 破坏率 | 唯一对净 |
|---|---|---|---|---|---|
| B-MGv1-vs-B-FT02 | 16 | 0 | +16 | 0.0 | +10 |
| B-MGv1@top-vs-B-FT02@top | 4 | 4 | +0 | 7.7 | +0 |
| B-MGv1@side-vs-B-FT02@side | 2 | 3 | -1 | 17.6 | +0 |
| B-FT02+P00L@top-vs-B-FT02@top | 4 | 10 | -6 | 19.2 | -4 |
| B-FT02+P02G@top-vs-B-FT02@top | 4 | 10 | -6 | 19.2 | -5 |
| B-P02L@top-vs-B-R12b@top | 21 | 12 | +9 | 42.9 | +7 |

## 单视角失败诊断（TopCam，SurgIR-MG-v1 vs F-T02，dev；只做诊断）

| 类别 | n | P02 裁剪成功 | ROI 面积中位数 | 局部 Top-1 = 全局 Top-1 | 局部 Top-1 的全局排名（中位数） | 最佳参考图为照片 | 最佳参考图 hub 次数（中位数） | 局部分数 margin（中位数） |
|---|---|---|---|---|---|---|---|---|
| corrected | 4 | 100.0 | 0.40 | 0.0 | 2.0 | 0.0 | 2.0 | 0.0008 |
| corrupted | 4 | 100.0 | 0.56 | 0.0 | 3.5 | 75.0 | 5.5 | 0.0043 |
| both_correct | 48 | 100.0 | 0.60 | 70.8 | 1.0 | 39.6 | 4.0 | 0.0045 |
| both_wrong | 68 | 100.0 | 0.54 | 39.7 | 2.0 | 30.9 | 7.0 | 0.0036 |

- 参考图 hubness（P02 局部，TopCam）：94 张查询图像的最佳参考图只有 25 张不同的图，最集中的一张占 20.2%，前 5 张占 57.5%。
- 被破坏的记录中，局部 Top-1 从不等于 F-T02 Top-1，并且局部分数的 margin 与正确记录相当：局部证据在这些记录上“有把握地选错”，不是低置信度的噪声。
- 纠正与破坏数量都很小（dev TopCam 各 4 条），这些描述只作诊断，不用于设计规则。
