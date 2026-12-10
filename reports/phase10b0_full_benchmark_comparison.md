# Phase 10B.0：与历史 17 组方法的比较（UFG-SIC test_v2）

> UFG-SIC test_v2（516 条记录，394 个唯一图像对，23 个评价类型，94 类候选空间）。**Retrospective evaluation of a frozen development-selected method**：test_v2 已在历史 benchmark 中使用，被评价的方法在 dev_v2 上经多轮研发选出，不是首次盲测或独立确认。由 `SurgIR_Bench/scripts/eval_phase10b0_test.py` 生成（2026-12-10T15:42:02Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md`。历史数字取自 `reports/benchmark_phase1_results.json`，没有重跑；SurgIR-MG-v1 用同一评价器口径计算。

| ID | 方法 | 条件 | 任务训练样本 | 外部 KB | 输入 | L1 Acc | L2 Acc | L2 Macro-F1 | L1 Macro-F1 | 唯一对 L2 |
|---|---|---|---|---|---|---|---|---|---|---|
| B01 | EfficientNet-B7 Linear Probe | 监督闭集（24 类训练头，dev_v2 训练） | dev_v2 | 否 | 双视角 | 96.0 ± 0.3 | 85.5 ± 0.3 | 83.3 ± 0.3 | 96.1 ± 0.3 | 85.4 ± 0.1 |
| B02 | EfficientNet-B7 Fine-tuning | 监督闭集（24 类训练头，dev_v2 训练） | dev_v2 | 否 | 双视角 | 99.5 ± 0.4 | 91.0 ± 1.3 | 89.2 ± 2.3 | 99.2 ± 0.5 | 90.9 ± 1.3 |
| B03 | ViT-B/16 Linear Probe | 监督闭集（24 类训练头，dev_v2 训练） | dev_v2 | 否 | 双视角 | 97.3 ± 0.2 | 85.7 ± 0.1 | 83.6 ± 0.3 | 96.7 ± 0.3 | 85.4 ± 0.1 |
| B04 | ViT-B/16 Fine-tuning | 监督闭集（24 类训练头，dev_v2 训练） | dev_v2 | 否 | 双视角 | 98.4 ± 0.4 | 90.1 ± 0.4 | 87.9 ± 1.5 | 98.0 ± 0.4 | 89.8 ± 0.5 |
| B05 | CLIP Zero-shot | 零样本，94 类名称 | 0 | 否 | 双视角 | 14.1 | 3.1 | 1.5 | 6.1 | 2.0 |
| B06 | SigLIP2 Zero-shot | 零样本，94 类名称 | 0 | 否 | 双视角 | 46.1 | 15.9 | 16.7 | 60.0 | 16.8 |
| B07 | Qwen3.5-9B Zero-shot | 生成式 VLM，自由文本映射到 94 类 | 0 | 否 | 双视角 | 22.5 | 3.9 | 3.4 | 24.7 | 4.3 |
| B08 | qwen4-max Zero-shot | 生成式 VLM，自由文本映射到 94 类 | 0 | 否 | 双视角 | 43.8 | 8.3 | 8.9 | 59.6 | 8.9 |
| B09 | Text RAG | 生成式 VLM，自由文本映射到 94 类 | 0 | 是 | 双视角 | 49.0 | 6.8 | 7.4 | 49.6 | 7.6 |
| B10 | FineG-RAG (Adapted) | 生成式 VLM，自由文本映射到 94 类 | 0 | 是 | 双视角 | 63.8 | 10.3 | 12.5 | 40.1 | 11.4 |
| B11 | SurgIR | 生成式 VLM，自由文本映射到 94 类 | 0 | 是 | 双视角 | 78.9 | 30.8 | 22.0 | 70.0 | 33.0 |
| B12 | DINOv2 Direct Retrieval | 免训练检索，94 类 | 0 | 是 | 双视角 | 63.8 | 8.7 | 9.3 | 39.9 | 9.4 |
| B13 | SigLIP2 I2I Direct Retrieval | 免训练检索，94 类 | 0 | 是 | 双视角 | 61.8 | 19.0 | 11.5 | 52.3 | 19.0 |
| B14 | SigLIP2 I2T Direct Retrieval | 免训练检索，94 类 | 0 | 是 | 双视角 | 71.3 | 18.2 | 15.9 | 71.4 | 19.0 |
| B15 | R14 Direct Retrieval | 免训练检索，94 类 | 0 | 是 | 双视角 | 77.1 | 30.8 | 23.8 | 71.8 | 30.7 |
| B16 | RAR (Adapted) | 检索 + VLM，94 类 | 0 | 是 | 双视角 | 26.4 | 8.3 | 3.5 | 29.0 | 7.4 |
| B17 | G2D (Adapted) | 检索 + VLM，94 类 | 0 | 否 | 双视角 | 17.1 | 0.0 | 0.0 | 13.2 | 0.0 |
| B16S | RAR (Adapted, SigLIP2) | 检索 + VLM，94 类 | 0 | 是 | 双视角 | 65.1 | 23.4 | 15.2 | 56.1 | 23.4 |
| B17S | G2D (Adapted, SigLIP2) | 检索 + VLM，94 类 | 0 | 否 | 双视角 | 56.6 | 14.3 | 14.4 | 63.2 | 15.5 |
| **T07** | **SurgIR-MG-v1** | 免训练检索 + 局部匹配，94 类 | 0 | 是 | 双视角 | 88.6 | **38.8** | 33.8 | 76.4 | 38.8 |

- 监督方法（B01–B04）在 dev_v2 上用任务标签训练，分类头只有 24 个类型，是闭集条件；与 94 类免训练检索不是相同的识别条件，数字不能直接等同比较。
- B08 取受控设置（主协议）；Provider Default 只作描述性参照，未列入。B16S / B17S 是补充 3 的探索性臂。
- SurgIR-MG-v1 的方法是在 dev_v2 上研发选择的；test_v2 此前已用于历史评价，本表是回顾性比较。

