# SurgIR Experiment Registry — final summary

> 本文件由 `SurgIR_Bench/scripts/build_experiment_registry.py` 生成，所有数字来自本次实际扫描与核验（不手填、不估算）。
> 分支 `research/experiment-registry`；注册表文件在 `reports/experiment_registry/`；交互页面 `reports/experiment_registry/index.html`（worktree `.claude/worktrees/experiment-registry/` 内，file:// 直接打开）。

## 1. 规模

| Item | Count | Definition |
|---|---|---|
| 评价记录（evaluation records） | 1315 | 方法配置 × 数据集/子集 × 视角 × 评价口径；含未执行 / 未同步占位 |
| 已完成评价记录 | 1306 | status = COMPLETED |
| 去重后的独立评价 | 1153 | 同一结果被多个阶段 / 来源报告时只计一次 |
| 独立运行（run identity） | 1121 | 数据 manifest + 方法配置 + 视角 + KB + 候选空间 (+ VLM / 监督运行目录) 唯一 |
| 算法配置（method_config_hash） | 654 | 组件配置的确定性哈希 |
| 规范方法名 | 548 | 其中跨阶段复用的规范方法 60 个 |
| 研究阶段 | 33 | 有记录的阶段；另有 KB 构建阶段 KB1 / KB2 / KB3 / KBG3 / P9A 只在 method_evolution 中 |
| 来源文件 | 503 | source_manifest.json：路径、checkout、commit、sha256、状态 |

## 2. 覆盖的数据集（已完成记录数）

| Dataset · group | Completed records |
|---|---|
| UFG-SIC · dev_v2 | 868 |
| HOSPI-Tools · G3 | 121 |
| UFG-SIC · test_v2 | 114 |
| HOSPI-Tools · G1 | 81 |
| SurgIR-KB v1 (KB-only) · kb_query_groups | 29 |
| HOSPI-Tools · G2 | 28 |
| UFG-SIC · test_v2_hospi_matched | 27 |
| HOSPI-Tools · G1+G2 | 20 |
| UFG-SIC · small_30 | 7 |
| UFG-SIC · full_1130 | 5 |
| SurgIR-KB (FineG KB v1 reference images) · fineg_kb_v1_references | 3 |
| synthetic (8 red-rectangle images) · phase10b4_smoke | 2 |
| UFG-SIC dev_v2 TopCam + FineG KB v1 references · phase10b4_pilot60 | 1 |

## 3. TopCam-only

| Item | Count |
|---|---|
| 严格 TopCam-only 记录（去重后，全部数据集） | 234 |
| 其中完整 test_v2（516 条记录） | 16 |
| 完整 test_v2 TopCam-only 方法数（规范方法） | 12 |
| dev_v2 TopCam-only 记录 | 191 |
| dev_v2 TopCam-only 方法数（规范方法） | 191 |
| HOSPI 匹配 UFG TopCam 子集（288）记录 | 27 |

完整 test_v2 TopCam-only 方法：DINOv2 direct retrieval (R2) 6.6；EfficientNet-B7 Fine-tuning (TopCam-trained) 82.6；EfficientNet-B7 Linear Probe (TopCam-trained) 71.4；Name + Alias Global RRF (F-T02) 38.2；Name + Alias I2T (T02) 14.7；P02 Uniform Local Direct 26.4；SigLIP2 I2I + rotation (R12b) 20.5；SigLIP2 I2T KB v1 texts (R13) 21.5；SurgIR-MG-v1 37.6；SurgIR-R (R14) 36.4；ViT-B/16 Fine-tuning (TopCam-trained) 86.3；ViT-B/16 Linear Probe (TopCam-trained) 77.2

## 4. HOSPI

- HOSPI G1（1,010 张单器械图像）已完成记录 39 条，覆盖 phase 2 的 H01–H04 与 phase 3 的 B01–B17（另有领域子集、24 类敏感性、双视角训练对照）。
- HOSPI G3 已完成记录 121 条，22 个方法（B01–B22）全部已同步并评分（另有 Oracle 记录），没有 SERVER_RESULT_NOT_SYNCED 占位。

## 5. B01–B17、B16S / B17S 的 TopCam-only 状态（完整 test_v2）

| Method | Existing TopCam Result (full test_v2) | Dataset Scope | Missing Metrics | Required Action |
|---|---|---|---|---|
| B01 EfficientNet-B7 LP | L2 71.4 (HOSPI3:B01) | test_v2 full (516) + matched 288 | none | NONE |
| B02 EfficientNet-B7 FT | L2 82.6 (HOSPI3:B02) | test_v2 full (516) + matched 288 | none | NONE |
| B03 ViT-B/16 LP | L2 77.2 (HOSPI3:B03) | test_v2 full (516) + matched 288 | none | NONE |
| B04 ViT-B/16 FT | L2 86.3 (HOSPI3:B04) | test_v2 full (516) + matched 288 | none | NONE |
| B05 CLIP zero-shot | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B06 SigLIP2 zero-shot | none | matched 288, dev_v2 | all | RECALCULATE_FROM_CACHED_FEATURES |
| B07 Qwen3.5-9B zero-shot | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B08 qwen4-max zero-shot | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B09 Text RAG | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B10 FineG-RAG | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B11 SurgIR-V | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B12 DINOv2 | L2 6.6 (HOSPI1:D01) | test_v2 full (516) + matched 288 | none | NONE |
| B13 SigLIP2 I2I (R12b) | L2 20.5 (HOSPI1:V01) | test_v2 full (516) + matched 288 + dev_v2 | none | NONE |
| B14 SigLIP2 I2T (R13) | L2 21.5 (HOSPI1:V04) | test_v2 full (516) + matched 288 + dev_v2 | none | NONE |
| B15 SurgIR-R (R14) | L2 36.4 (HOSPI1:V07) | test_v2 full (516) + matched 288 + dev_v2 | none | NONE |
| B16 RAR | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B17 G2D | none | matched 288 | all | NEW_INFERENCE_REQUIRED |
| B16S RAR-SigLIP2 | none | none | all | NEW_INFERENCE_REQUIRED |
| B17S G2D-SigLIP2 | none | none | all | NEW_INFERENCE_REQUIRED |
| F-T02 Name + Alias Global RRF | L2 38.2 (P10B0:T05@top) | test_v2 full (516) + dev_v2 | L1, Macro-F1, R@5 | REEVALUATE_EXISTING_PREDICTIONS |
| T02 Name + Alias I2T | L2 14.7 (P10B0:T04@top) | test_v2 full (516) + dev_v2 | L1, Macro-F1, MRR, R@5 | REEVALUATE_EXISTING_PREDICTIONS |
| SurgIR-MG-v1 | L2 37.6 (P10B0:T07@top) | test_v2 full (516) + dev_v2 | L1, Macro-F1, R@5 | REEVALUATE_EXISTING_PREDICTIONS |
| P02 uniform local direct | L2 26.4 (P10B0:T06@top) | test_v2 full (516) + dev_v2 | L1, Macro-F1, R@5 | REEVALUATE_EXISTING_PREDICTIONS |
| 10B.1 G2-R03 (F-T02 + R03 local) | none | dev_v2 | all | NEW_INFERENCE_REQUIRED |
| 10B.2 FH-G-H01 (F-T02 + corrected ROI global) | none | none | all | NEW_INFERENCE_REQUIRED |

- 已有完整 test_v2 TopCam-only 结果：B01 EfficientNet-B7 LP、B02 EfficientNet-B7 FT、B03 ViT-B/16 LP、B04 ViT-B/16 FT、B12 DINOv2、B13 SigLIP2 I2I (R12b)、B14 SigLIP2 I2T (R13)、B15 SurgIR-R (R14)、F-T02 Name + Alias Global RRF、T02 Name + Alias I2T、SurgIR-MG-v1、P02 uniform local direct。
- 只在 HOSPI 匹配的 288 条 TopCam 子集上做过：B05 CLIP zero-shot、B06 SigLIP2 zero-shot、B07 Qwen3.5-9B zero-shot、B08 qwen4-max zero-shot、B09 Text RAG、B10 FineG-RAG、B11 SurgIR-V、B16 RAR、B17 G2D。
- 只需复用 / 重新评分 / 用缓存重算：B06 SigLIP2 zero-shot、F-T02 Name + Alias Global RRF、T02 Name + Alias I2T、SurgIR-MG-v1、P02 uniform local direct。
- 必须新推理：B05 CLIP zero-shot、B07 Qwen3.5-9B zero-shot、B08 qwen4-max zero-shot、B09 Text RAG、B10 FineG-RAG、B11 SurgIR-V、B16 RAR、B17 G2D、B16S RAR-SigLIP2、B17S G2D-SigLIP2、10B.1 G2-R03 (F-T02 + R03 local)、10B.2 FH-G-H01 (F-T02 + corrected ROI global)；必须新训练：无（B01–B04 已有 TopCam 训练模型）。

## 6. 各可比条件下当前最好的方法（L2，去重后、非 Oracle）

只在 condition_key 相同（数据、split、manifest、视角、训练条件、候选空间、评价协议、type basis、record 层级）时比较；跨 KB 的排序见 comparable_leaderboards.md 中的 KB 分组。

| Condition | Records | Best (KB) | L2 | Runner-up | L2 |
|---|---|---|---|---|---|
| UFG-SIC test_v2/all (N 516) · DUAL_VIEW · FULL_FINE_TUNING DUAL_TRAIN_DUAL_TEST · SUP24 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 2 | EfficientNet-B7 Fine-tuning [BP1:B02] · KB none | 91.0 | ViT-B/16 Fine-tuning [BP1:B04] | 90.1 |
| UFG-SIC test_v2/all (N 516) · DUAL_VIEW · LINEAR_PROBE DUAL_TRAIN_DUAL_TEST · SUP24 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 2 | ViT-B/16 Linear Probe [BP1:B03] · KB none | 85.7 | EfficientNet-B7 Linear Probe [BP1:B01] | 85.5 |
| UFG-SIC test_v2/all (N 516) · DUAL_VIEW · no task training · KB94 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 21 | SurgIR-MG-v1 [P10B0:T07] · KB KB v1 | 38.8 | P02 Uniform Local Direct [P10B0:T06] | 33.7 |
| UFG-SIC test_v2/all (N 516) · DUAL_VIEW · no task training · KB94_DEV_SEEN24 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 2 | SigLIP2 Zero-shot [BP1:B06] · KB none (type names only) | 38.2 | CLIP Zero-shot [BP1:B05] | 10.3 |
| UFG-SIC test_v2/all (N 516) · DUAL_VIEW · no task training · OPEN_GENERATIVE · strict_v1 (aliases_v2 answer mapping) | 2 | qwen4-max Zero-shot (provider default) [TV2:E1-qwen4max] · KB none | 30.6 | Qwen3.5-9B Zero-shot [TV2:E1] | 3.9 |
| UFG-SIC test_v2/all (N 516) · DUAL_VIEW · no task training · OPEN_GENERATIVE · unified_type_v1 (eval types, bp1_taxonomy_v1) | 5 | qwen4-max Zero-shot (provider default) [BP1:B08-provider_default] · KB none | 30.6 | FineG-RAG (adapted, E3 01500004) [BP1:B10] | 10.3 |
| UFG-SIC test_v2/all (N 516) · DUAL_VIEW · no task training · TOPK_CANDIDATES · strict_v1 (aliases_v2 answer mapping) | 9 | SurgIR-V + fixed reference images (D0) [TV2:D0] · KB KB v1 | 34.1 | SurgIR-V + text + images (C), R14-TopText candidates [TV2:C-B1] | 32.2 |
| UFG-SIC test_v2/all (N 516) · SIDEVIEW_ONLY · no task training · KB94 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 8 | SurgIR-MG-v1 [P10B0:T07@side] · KB KB v1 | 8.5 | SigLIP2 I2T KB v1 texts (R13) [HOSPI1:V05] | 7.9 |
| UFG-SIC test_v2/all (N 516) · TOPCAM_ONLY · FULL_FINE_TUNING TOPCAM_TRAIN_TOPCAM_TEST · SUP24 · hospi_phase3_eval_v1 | 2 | ViT-B/16 Fine-tuning (TopCam-trained) [HOSPI3:B04] · KB none | 86.3 | EfficientNet-B7 Fine-tuning (TopCam-trained) [HOSPI3:B02] | 82.6 |
| UFG-SIC test_v2/all (N 516) · TOPCAM_ONLY · LINEAR_PROBE TOPCAM_TRAIN_TOPCAM_TEST · SUP24 · hospi_phase3_eval_v1 | 2 | ViT-B/16 Linear Probe (TopCam-trained) [HOSPI3:B03] · KB none | 77.2 | EfficientNet-B7 Linear Probe (TopCam-trained) [HOSPI3:B01] | 71.4 |
| UFG-SIC test_v2/all (N 516) · TOPCAM_ONLY · no task training · KB94 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 8 | Name + Alias Global RRF (F-T02) [P10B0:T05@top] · KB KB v1 | 38.2 | SurgIR-MG-v1 [P10B0:T07@top] | 37.6 |
| UFG-SIC dev_v2/all (N 124) · DUAL_VIEW · no task training · KB94 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 247 | SurgIR-MG-v1 [P10B1:B-MGv1] · KB KB v1 | 51.6 | P10B1 G2-R02: F-T02 (original image) + query R02 frozen P02 (query side only, UFG-specific control) ROI local (S00), top-10 RRF [P10B1:G2-R02] | 49.2 |
| UFG-SIC dev_v2/all (N 124) · DUAL_VIEW · no task training · KB94_DEV_SEEN24 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 67 | P8 F-K00: RRF(R12b, SigLIP2 names-only I2T (K00)) [P8:F-K00[24]] · KB KB v1 (names only) | 53.2 | Discriminative-attribute Global RRF (F-A07) [P8:F-A07[24]] | 51.6 |
| UFG-SIC dev_v2/all (N 124) · DUAL_VIEW · no task training · OPEN_GENERATIVE · strict_v1 (aliases_v2 answer mapping) | 11 | qwen4-max Zero-shot (provider default) [NG5:R:M0] · KB none | 29.8 | AD-VRAG generic-parts (E4) [E4:E4-generic-parts] | 19.4 |
| UFG-SIC dev_v2/all (N 124) · DUAL_VIEW · no task training · TOPK_CANDIDATES · strict_v1 (aliases_v2 answer mapping) | 48 | qwen4-max provider default + H4 top-5 [NG5:R:M3] · KB KB v1 | 54.0 | qwen4-max thinking + H4 top-5 [NG6:6B:T3R2] | 51.6 |
| UFG-SIC dev_v2/all (N 124) · SIDEVIEW_ONLY · no task training · KB94 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 81 | P10B1 A03-FG: reference-ROI ablation: query R03 generic ROI / reference R03 generic ROI, F-T02 + ROI global RRF [P10B1:A03-FG@side] · KB KB v1 | 14.5 | P10B1 G1-R05: F-T02 (original image) + query R05 SAM ViT-B non-background ROI (seg_v1) ROI global, top-10 RRF [P10B1:G1-R05@side] | 14.5 |
| UFG-SIC dev_v2/all (N 124) · TOPCAM_ONLY · no task training · KB94 · unified_type_v1 (eval types, bp1_taxonomy_v1) | 136 | P10B2 FH-L-H01: R03 ROI local, H01 KB-only cross-class background prior correction (lambda 0.5), class max, F-T02 + corrected branch RRF (k = 60) [P10B2:FH-L-H01@top] · KB KB v1 | 47.6 | P10B2 FH-G-H01: R03 ROI global, H01 KB-only cross-class background prior correction (lambda 0.5), class max, F-T02 + corrected branch RRF (k = 60) [P10B2:FH-G-H01@top] | 45.2 |
| UFG-SIC test_v2_hospi_matched/T_shared (10 shared types, TopCam) (N 288) · TOPCAM_ONLY · FULL_FINE_TUNING TOPCAM_TRAIN_TOPCAM_TEST · SUP24 · hospi_phase3_eval_v1 | 4 | ViT-B/16 Fine-tuning (TopCam-trained) [HOSPI3:B04] · KB none | 90.5 | EfficientNet-B7 Fine-tuning (TopCam-trained) [HOSPI3:B02] | 86.6 |
| UFG-SIC test_v2_hospi_matched/T_shared (10 shared types, TopCam) (N 288) · TOPCAM_ONLY · LINEAR_PROBE TOPCAM_TRAIN_TOPCAM_TEST · SUP24 · hospi_phase3_eval_v1 | 4 | ViT-B/16 Linear Probe (TopCam-trained) [HOSPI3:B03] · KB none | 85.0 | EfficientNet-B7 Linear Probe (TopCam-trained) [HOSPI3:B01] | 83.1 |
| UFG-SIC test_v2_hospi_matched/T_shared (10 shared types, TopCam) (N 288) · TOPCAM_ONLY · no task training · KB94 · hospi_phase3_eval_v1 | 8 | SurgIR-R (R14) [HOSPI3:B15] · KB KB v1 | 54.9 | SigLIP2 I2I + rotation (R12b) [HOSPI3:B13] | 31.2 |
| UFG-SIC test_v2_hospi_matched/T_shared (10 shared types, TopCam) (N 288) · TOPCAM_ONLY · no task training · KB94_DEV_SEEN24 · hospi_phase3_eval_v1 (protocol B) | 6 | SurgIR-R (R14) [HOSPI3:B15] · KB KB v1 | 60.8 | SigLIP2 I2T KB v1 texts (R13) [HOSPI3:B14] | 58.3 |
| UFG-SIC test_v2_hospi_matched/T_shared (10 shared types, TopCam) (N 288) · TOPCAM_ONLY · no task training · OPEN_GENERATIVE · hospi_phase3_eval_v1 | 4 | Qwen3.5-9B Zero-shot [HOSPI3:B07] · KB none | 9.0 | Text RAG (E2) [HOSPI3:B09] | 8.7 |
| HOSPI-Tools G1/all (N 1010) · SINGLE_IMAGE · FULL_FINE_TUNING TOPCAM_TRAIN_TOPCAM_TEST · SUP24 · hospi_phase3_eval_v1 · hospi_mapping_v1 + amendment 1 | 4 | ViT-B/16 Fine-tuning (TopCam-trained) [HOSPI3:B04] · KB none | 21.9 | ViT-B/16 Fine-tuning (dual-view-trained, single image) [HOSPI3:B04-legacy] | 17.2 |
| HOSPI-Tools G1/all (N 1010) · SINGLE_IMAGE · LINEAR_PROBE TOPCAM_TRAIN_TOPCAM_TEST · SUP24 · hospi_phase3_eval_v1 · hospi_mapping_v1 + amendment 1 | 4 | EfficientNet-B7 Linear Probe (TopCam-trained) [HOSPI3:B01] · KB none | 38.7 | ViT-B/16 Linear Probe (TopCam-trained) [HOSPI3:B03] | 28.1 |
| HOSPI-Tools G1/all (N 1010) · SINGLE_IMAGE · no task training · KB94 · hospi_phase2 unified (eval type) · hospi_mapping_v1 + amendment 1 (single-instrument frames) | 4 | SurgIR-R (R14) [HOSPI2:H04] · KB KB v1 | 55.1 | SigLIP2 I2T KB v1 texts (R13) [HOSPI2:H03] | 51.8 |
| HOSPI-Tools G1/all (N 1010) · SINGLE_IMAGE · no task training · KB94 · hospi_phase3_eval_v1 · hospi_mapping_v1 + amendment 1 | 8 | SigLIP2 Zero-shot [HOSPI3:B06] · KB none (type names only) | 57.4 | SurgIR-R (R14) [HOSPI3:B15] | 55.1 |
| HOSPI-Tools G1/all (N 1010) · SINGLE_IMAGE · no task training · KB94_DEV_SEEN24 · hospi_phase3_eval_v1 (protocol B) · hospi_mapping_v1 + amendment 1 | 6 | SigLIP2 Zero-shot [HOSPI3:B06] · KB none (type names only) | 70.1 | SigLIP2 I2T KB v1 texts (R13) [HOSPI3:B14] | 69.4 |
| HOSPI-Tools G1/all (N 1010) · SINGLE_IMAGE · no task training · OPEN_GENERATIVE · hospi_phase3_eval_v1 · hospi_mapping_v1 + amendment 1 | 4 | qwen4-max Zero-shot (controlled) [HOSPI3:B08] · KB none | 15.7 | FineG-RAG (adapted, E3 01500004) [HOSPI3:B10] | 13.6 |
| HOSPI-Tools G1/all (N 1654) · SINGLE_IMAGE · no task training · KB94 · hospi_phase2 unified (eval type) · hospi_mapping_v1, folder labels (pre-amendment frame set) | 4 | SurgIR-R (R14) [HOSPI2:H04-folder] · KB KB v1 | 46.7 | SigLIP2 I2T KB v1 texts (R13) [HOSPI2:H03-folder] | 45.0 |
| HOSPI-Tools G1+G2/all (N 2185) · SINGLE_IMAGE · no task training · KB94 · hospi_phase2 unified (eval type) · hospi_mapping_v1 + amendment 1 (single-instrument frames) | 4 | SigLIP2 I2T KB v1 texts (R13) [HOSPI2:H03] · KB KB v1 | 34.1 | SurgIR-R (R14) [HOSPI2:H04] | 30.8 |
| HOSPI-Tools G1+G2/all (N 3324) · SINGLE_IMAGE · no task training · KB94 · hospi_phase2 unified (eval type) · hospi_mapping_v1, folder labels (pre-amendment frame set) | 4 | SigLIP2 I2T KB v1 texts (R13) [HOSPI2:H03-folder] · KB KB v1 | 30.1 | SurgIR-R (R14) [HOSPI2:H04-folder] | 27.2 |
| HOSPI-Tools G3/G3-All (N 5531) · SINGLE_IMAGE · no task training · G3_112 · hospi_g3 evaluator (G3 eval types) · G3 single-instrument amendment (5,531 frames) | 10 | SigLIP2 I2T KB v1 texts (R13) + G3 extension [g3_llm_clean_v1 texts] [G3:B14] · KB KB v1 + G3 extension (g3_llm_clean_v1 texts) | 39.7 | SigLIP2 I2T KB v1 texts (R13) + G3 extension [g3_rules_clean_v1 texts] [G3:B22] | 39.6 |
| HOSPI-Tools G3/G3-All (N 5531) · SINGLE_IMAGE · no task training · G3_112 · hospi_g3 evaluator (G3 eval types), protocol B (112 indexed types) · G3 single-instrument amendment (5,531 frames) | 2 | SigLIP2 Zero-shot [G3:B06] · KB none (type names only) | 43.2 | CLIP Zero-shot [G3:B05] | 2.6 |
| HOSPI-Tools G3/G3-All (N 5531) · SINGLE_IMAGE · no task training · G3_125 · hospi_g3 evaluator (G3 eval types) · G3 single-instrument amendment (5,531 frames) | 3 | SigLIP2 Zero-shot [G3:B06] · KB none (type names only) | 41.5 | G2D (CLIP) [G3:B17] | 2.9 |
| HOSPI-Tools G3/G3-All (N 5531) · SINGLE_IMAGE · no task training · OPEN_GENERATIVE · hospi_g3 evaluator (G3 eval types) · G3 single-instrument amendment (5,531 frames) | 4 | FineG-RAG (adapted, E3 01500004) + G3 extension [57 G3 references] [G3:B10] · KB FineG KB v1 + G3 references | 22.1 | Qwen3.5-9B Zero-shot [G3:B07] | 16.6 |
| HOSPI-Tools G3/G3-Covered (N 4570) · SINGLE_IMAGE · no task training · G3_112 · hospi_g3 evaluator (G3 eval types) · G3 single-instrument amendment (5,531 frames) | 10 | SigLIP2 I2T KB v1 texts (R13) + G3 extension [g3_llm_clean_v1 texts] [G3:B14] · KB KB v1 + G3 extension (g3_llm_clean_v1 texts) | 48.0 | SigLIP2 I2T KB v1 texts (R13) + G3 extension [g3_rules_clean_v1 texts] [G3:B22] | 47.9 |
| HOSPI-Tools G3/G3-Covered (N 4570) · SINGLE_IMAGE · no task training · G3_112 · hospi_g3 evaluator (G3 eval types), protocol B (112 indexed types) · G3 single-instrument amendment (5,531 frames) | 2 | SigLIP2 Zero-shot [G3:B06] · KB none (type names only) | 52.2 | CLIP Zero-shot [G3:B05] | 3.1 |
| HOSPI-Tools G3/G3-Covered (N 4570) · SINGLE_IMAGE · no task training · G3_125 · hospi_g3 evaluator (G3 eval types) · G3 single-instrument amendment (5,531 frames) | 3 | SigLIP2 Zero-shot [G3:B06] · KB none (type names only) | 46.7 | CLIP Zero-shot [G3:B05] | 2.0 |
| HOSPI-Tools G3/G3-Covered (N 4570) · SINGLE_IMAGE · no task training · OPEN_GENERATIVE · hospi_g3 evaluator (G3 eval types) · G3 single-instrument amendment (5,531 frames) | 4 | FineG-RAG (adapted, E3 01500004) + G3 extension [57 G3 references] [G3:B10] · KB FineG KB v1 + G3 references | 26.7 | Qwen3.5-9B Zero-shot [G3:B07] | 20.1 |
| UFG-SIC full_1130/all (N 1130) · DUAL_VIEW · no task training · OPEN_GENERATIVE · strict_v1 (aliases_v2 answer mapping) | 5 | qwen4-max Zero-shot (provider default) [E1:E1-API] · KB none | 19.3 | FineG-RAG (E3 47f53c7e) [E3:E3-47f53c7e] | 6.9 |

## 7. 缺失、冲突、未验证

| Item | Count |
|---|---|
| 未执行 / 未同步 / 门槛停止的占位记录 | 9 |
| 本机缺失资产（报告引用、未同步） | 11 |
| 冲突与定义差异（全部类型） | 68 |
| 其中“同条件不同数值” | 0 |
| VERIFIED_ARTIFACT | 1291 |
| VERIFIED_REPORT（只有报告，原始运行未同步） | 15 |
| CONFLICT | 0 |
| UNVERIFIED | 0 |
| NOT_AVAILABLE | 2 |
| 由逐样本预测重算 L2 一致 / 不一致 | 142 / 0 |
| 随机 20 条来源交叉核验（必需检查通过） | 20 / 20 |
| 构建前后历史结果文件哈希变化 | 0 |

冲突类型：LABEL_MISMATCH_BETWEEN_REPORTS 3；SAME_LOCAL_ID_DIFFERENT_METHODS 40；TAXONOMY_DEFINITION_DIFFERENCE 25（详见 result_conflicts.md）。

## 8. 不需要重复的负面实验

相对本阶段对照 L2 下降 ≥ 5 个百分点的负面记录共 53 条（按阶段：RS2 1、RS3 1、ADR 2、MG1 6、MG2 2、MG3 2、TV2 1、NG1 3、NG2 7、NG3 1、NG4 1、P10A 10、P10AP 12、P10B1 4）；门槛未通过而停止的实验 7 项（NG2:2B-rerank、P7A:CAKI-ablations、P7A:CAKI-fusion、P7A:CAKI-robustness、P10B3:FT02+KnowledgeParts@top、P10B3:FT02+UniformParts@top、P10B3:FT02+WorkingEnd@top）。
这些结论只在其数据集（大多是 UFG-SIC dev_v2）上成立：在相同条件下无需重复；换数据域（如 HOSPI）时不能直接推广。完整清单见 negative_results.md（“Worth revisiting?” 列）。

典型的明确负面结果（≤ −5 pp）：

| Experiment | Condition | L2 | Baseline | Δ (pp) |
|---|---|---|---|---|
| R-series R8: gallery hubness calibration [R8] | dev_v2 / DUAL_VIEW | 2.4 | R2 8.9 | -6.5 |
| R-series R13-v0: R13 without lowercasing the texts (chance level on KB images; kept on record) [R13-v0] | dev_v2 / DUAL_VIEW | 0.0 | R2 8.9 | -8.9 |
| ADR A2 (adr_v2): ADR candidate-aware plan [A2] | dev_v2 / DUAL_VIEW | 25.0 | A0 34.7 | -9.7 |
| ADR A3 (adr_v2): ADR observability-aware plan [A3] | dev_v2 / DUAL_VIEW | 25.8 | A0 34.7 | -8.9 |
| MG1 F-T2: R12b + T2 [F-T2] | dev_v2 / DUAL_VIEW | 15.3 | T0 27.4 | -12.1 |
| MG1 T2: structure only (no names) [T2] | dev_v2 / DUAL_VIEW | 6.5 | T0 27.4 | -21.0 |
| MG1 T3-neutral: T3 with neutral fallback [T3-neutral] | dev_v2 / DUAL_VIEW | 11.3 | T0 27.4 | -16.1 |
| MG1 T3: multi-granular morphology texts [T3] | dev_v2 / DUAL_VIEW | 9.7 | T0 27.4 | -17.7 |
| MG1 T4-neutral: T4 with neutral fallback [T4-neutral] | dev_v2 / DUAL_VIEW | 12.1 | T0 27.4 | -15.3 |
| MG1 T4: view-aware texts [T4] | dev_v2 / DUAL_VIEW | 9.7 | T0 27.4 | -17.7 |
| SurgIR-V + KB v1 text (B) [B-B0] | dev_v2 / DUAL_VIEW | 23.4 | A-B0 40.3 | -16.9 |
| MG2 N: N: names repeated as many times as K1 texts (no structure) [N] | dev_v2 / DUAL_VIEW | 16.1 | K1 27.4 | -11.3 |
| SurgIR-V top-20 (A20) [A20] | dev_v2 / DUAL_VIEW | 21.8 | A1 40.3 | -18.6 |
| SurgIR-V + KB v1 text (B) [B] | dev_v2 / DUAL_VIEW | 23.4 | A1 40.3 | -16.9 |
| SurgIR-V top-20 (A20) [A20] | test_v2 / DUAL_VIEW | 21.3 | A 29.3 | -7.9 |
| NG1 P2: choose a candidate number or Unknown among the R14 top 5 [P2] | dev_v2 / DUAL_VIEW | 1.6 | P0 40.3 | -38.7 |
| NG1 P3: pairwise comparison of the 10 candidate pairs [P3] | dev_v2 / DUAL_VIEW | 24.2 | P0 40.3 | -16.1 |
| NG1 P4: R14 top 20 in 4 groups: group winner, then open recognition [P4] | dev_v2 / DUAL_VIEW | 32.3 | P0 40.3 | -8.1 |
| NG2 L0+L1+L2: global + working end + handle [L0+L1+L2[pool_H]] | kb_query_groups / NOT_APPLICABLE | 31.5 | L0[pool_H] 45.1 | -13.5 |
| NG2 L1: working-end ROI matching [L1[pool]] | kb_query_groups / NOT_APPLICABLE | 35.1 | L0[pool] 47.3 | -12.1 |
| NG2 L1: working-end ROI matching [L1[pool_H]] | kb_query_groups / NOT_APPLICABLE | 33.3 | L0[pool_H] 45.1 | -11.7 |
| NG2 L2: handle ROI matching [L2[pool_H]] | kb_query_groups / NOT_APPLICABLE | 11.7 | L0[pool_H] 45.1 | -33.3 |
| NG2 L3: non-corresponding part control [L3[pool_H]] | kb_query_groups / NOT_APPLICABLE | 2.7 | L0[pool_H] 45.1 | -42.4 |
| NG2 L3b: non-corresponding part control (b) [L3b[pool_H]] | kb_query_groups / NOT_APPLICABLE | 2.7 | L0[pool_H] 45.1 | -42.4 |
| NG2 L4: DINOv2 working-end matching [L4[pool]] | kb_query_groups / NOT_APPLICABLE | 33.1 | L0[pool] 47.3 | -14.2 |
| NG3 G2: edge-map matching [G2[main]] | kb_query_groups / NOT_APPLICABLE | 39.3 | G0[main] 47.3 | -8.0 |
| SurgIR-V H3 candidates [e2e:H3] | dev_v2 / DUAL_VIEW | 34.7 | e2e:P0 40.3 | -5.6 |
| P10A L06: High-resolution (768) Global I2I [L06@top] | dev_v2 / TOPCAM_ONLY | 8.9 | L03@top 22.6 | -13.7 |
| P10A L06: High-resolution (768) Global I2I [L06] | dev_v2 / DUAL_VIEW | 5.6 | L03 21.8 | -16.1 |
| P10A L07: High-resolution (768) Foreground Patch Matching [L07@top] | dev_v2 / TOPCAM_ONLY | 10.5 | L03@top 22.6 | -12.1 |
| P10A RR-F-A07-L04: local-only re-ranking (L04) inside the F-A07 top 10 [RR-F-A07-L04] | dev_v2 / DUAL_VIEW | 33.1 | L02 39.5 | -6.5 |
| P10A RR-F-A07-L05: local-only re-ranking (L05) inside the F-A07 top 10 [RR-F-A07-L05] | dev_v2 / DUAL_VIEW | 28.2 | L02 39.5 | -11.3 |
| P10A RR-F-A07-L07: local-only re-ranking (L07) inside the F-A07 top 10 [RR-F-A07-L07] | dev_v2 / DUAL_VIEW | 31.5 | L02 39.5 | -8.1 |
| P10A RR-F-T02-L05: local-only re-ranking (L05) inside the F-T02 top 10 [RR-F-T02-L05] | dev_v2 / DUAL_VIEW | 31.5 | L01 38.7 | -7.3 |
| P10A RR-F-T02-L07: local-only re-ranking (L07) inside the F-T02 top 10 [RR-F-T02-L07] | dev_v2 / DUAL_VIEW | 28.2 | L01 38.7 | -10.5 |
| P10A RR-R14-L05: local-only re-ranking (L05) inside the R14 top 10 [RR-R14-L05] | dev_v2 / DUAL_VIEW | 28.2 | L00 34.7 | -6.5 |
| P10A RR-R14-L07: local-only re-ranking (L07) inside the R14 top 10 [RR-R14-L07] | dev_v2 / DUAL_VIEW | 29.0 | L00 34.7 | -5.6 |
| P10AP D01-FA07-F: D01 candidate-contrast weighting (CCLM) inside the F-A07 top 10, foreground local [D01-FA07-F] | dev_v2 / DUAL_VIEW | 33.9 | L02 39.5 | -5.6 |
| P10AP D01-FA07-L: D01 candidate-contrast weighting (CCLM) inside the F-A07 top 10, uniform local [D01-FA07-L] | dev_v2 / DUAL_VIEW | 13.7 | L02 39.5 | -25.8 |
| P10AP D01-FT02-F: D01 candidate-contrast weighting (CCLM) inside the F-T02 top 10, foreground local [D01-FT02-F] | dev_v2 / DUAL_VIEW | 33.1 | L01 38.7 | -5.6 |

## 9. 今后每个阶段结束后如何更新

1. 阶段的评价脚本额外写一个标准化 summary JSON（`docs/experiment_result_schema.md`，`schema: surgir-experiment-result/v1`），放在该阶段 checkout 的 `SurgIR_Bench/reports/` 或 `reports/` 下，并在结果提交里提交阶段报告。
2. 在 registry worktree 运行：`python SurgIR_Bench/scripts/build_experiment_registry.py`，再运行 `python SurgIR_Bench/scripts/validate_experiment_registry.py`。
3. 构建会自动发现新 summary 并导入；与上一版相比的新增 / 变化来源、数值变化、被保留的旧记录都写进 source_manifest.json 和 result_conflicts.md；新实验 ID 不会覆盖已有记录。
4. 没有标准 summary 的历史格式，在 `src/surgir_bench/experiment_registry/adapters/` 增加解析器（只读、不改历史代码）。
5. 检查 `missing_experiments.md` 与 `topcam_only_results.md` 表 E，确认缺口是否被新阶段填上；提交 `reports/experiment_registry/` 的更新。
