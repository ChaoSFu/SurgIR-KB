# Phase 10B.0：冻结最佳方法在 UFG-SIC test_v2 上的评价（冻结协议）

| 项目 | 内容 |
|---|---|
| 分支 | `research/phase10b0-frozen-test-evaluation`，从 Phase 10A+ 结果提交 d9c3f61 建立的独立 worktree |
| 隔离 | 不修改 Phase 10A / 10A+ / HOSPI G3 的工作区，不修改历史 test_v2 结果，不占用服务器；全部在 Mac MPS 上运行 |
| 提交时间 | 本协议提交于任何 test_v2 推理之前 |
| 性质 | **Retrospective evaluation of a frozen development-selected method**。test_v2 已在历史 benchmark 和确认实验中使用过；被评价的方法是在 dev_v2 上经过多轮研发选出的。本轮不是首次盲测，也不是独立的确认性验证 |
| 原则 | Evaluate the frozen best method, not optimize another method on the test set |

## 1. 被评价的方法：SurgIR-MG-v1（= Phase 10A+ A05-FT02）

名称只用于本轮记录，不表示算法已经定稿。每一步都复用产生 dev_v2 51.6% 的实际代码和缓存，不按报告重新实现。

**Stage 1：冻结的 F-T02**（Phase 8，`scripts/phase8_rank.py`）
1. **Global I2I（R12b）**：
   - 原始未裁剪图像的 pooled 特征，用冻结缓存：test 为 `retrieval/confirm_test_v2/_cache`，dev 为 `diag_dev_v2/_cache/stage3`。
   - `views.r12b_scores`：topCam 取 4 个旋转的最大值，sideView 只用 0°；类型内取最大值；两个视角平均。
2. **Name + Alias I2T（T02）**：
   - 文本：Phase 8 `texts.json` 中的 T02，即 canonical name 和 verified aliases 各自一句模板，lowercase。
   - 嵌入：直接用 Phase 8 的冻结 SigLIP2 文本嵌入缓存（key `d853e66a8737d8ff`），不重新编码。
   - 打分：`scoring.text_scores`，每个类型取 mean embedding 再 L2 归一化，两个视角平均。
   - 不加入形态、功能或判别属性，不用 F-A07 的 Top-3 聚合。
3. **融合**：
   - 完整 94 类上 `S(c) = 1/(60 + rank_I2I) + 1/(60 + rank_T02)`。
   - 排名缺失时记为 95，与 R14 相同的规则（`retrieval_mg.rrf`）。
   - `diag.rankings` 排序，并列时按类型 id。

**Stage 2：P02 Safe Crop + Uniform Patch Matching**（Phase 10A+，`preprocessing.py`、`matching_v2.py`）
- 查询图像与参考图都按 P02 处理：
  - safe_roi_v2：fgp_v2 掩膜，查询图并入支架框，外扩 0.15 × 长边，面积 < 2% 或 > 90% 时回退整图；
  - 保留原始 RGB，不做白化；
  - 用处理器直接 resize 到 384 × 384，不做 Padding。
- 特征：`last_hidden_state`，576 个 token，逐 token L2 归一化。
- 匹配：S00，全部 576 个 Patch，`S_local = 0.5·(mean_i max_j A_ij + mean_j max_i A_ij)`。
  - 不用前景过滤或加权、Mutual NN、几何约束、CCLM。
- 聚合：topCam 取同一参考图 4 个旋转的最大值；sideView 只用 0°；类型内取最大值；两个视角平均（`aggregation.record_scores`）。
- 参考图 token：复用 Phase 10A+ 的 P02 参考缓存（`prep_P02/ref_tokens.npy`）。使用前做两项核对：
  - 计算 sha256；
  - 抽取参考图重新编码，与缓存逐位比较。
- 查询图像按 (view, sha256) 去重后编码，评价分母仍是全部记录。

**Stage 3：嵌套融合**
- 只在 F-T02 的 Top-10 内用 `candidates.rrf_topk`：`S_final(c) = 1/(60 + rank_FT02(c)) + 1/(60 + rank_local(c))`。
- 两个名次都在同一组 10 个候选内计算，并列时按 F-T02 顺序；Top-10 之外不变。
- 不改写为三分支直接 RRF。
- 最终输出 Top-1 类型，按冻结 taxonomy 映射为 L1 家族。

**冻结资产**
- KB v1（运行前后核对 sha256）、FineG KB v1（373 张参考图，94 个类型）、原始 canonical names / aliases / taxonomy、SigLIP2 checkpoint 与 revision。
- 不使用 HOSPI G3 扩展知识库。
- 不训练、不微调、不调用 LLM / VLM。

## 2. 数据

- test：`benchmark/splits/test_v2_seed42.json`（sha256 `177712d3…`，516 条）。
  - 由 runner 核对 sha256，只接受这个文件和 dev_v2（回归用）。
  - 唯一图像对数、L2 类型数等在运行时由 manifest 和评价器核实，不硬编码。历史报告为 394 对、23 个评价类型。
- 候选空间：完整 94 类，不限制到测试集出现的类型。不删除任何记录。
- 评价：沿用历史 benchmark 的统一评价（unified_type_v1、`phase1_taxonomy_v1.json`、合并规则）。

## 3. GT 隔离

- 推理脚本 `run_phase10b0_test.py` 只读：冻结 sample list、questions.jsonl 中的图像路径与 sha256、知识库、参考图和冻结缓存。不读 GT。
- 推理结束后，写出全部排名和 sha256 清单。
- 独立的评价脚本 `eval_phase10b0_test.py` 读取 `benchmark/ground_truth.jsonl` 中的 test 记录，读取前核对其 sha256 与 `benchmark_manifest.json`。
- 结果揭示后不修改任何参数。如发现实现错误，记录错误、原因和受影响的实验，保留原始运行记录。

## 4. 执行顺序与 dev_v2 回归（正式运行的前提）

1. 审计：资产指纹，test manifest，P02 / P00 参考缓存；用新 runner 重算 test 的 R12b / R13 / R14，与历史 B13 / B14 / B15 排名逐样本比较。
2. **dev_v2 回归**：用同一个 runner 在 dev_v2 上运行，要求：
   - F-T02 与 Phase 8 排名逐样本一致；
   - P02 查询 token 与 Phase 10A+ 缓存一致；
   - P02 局部类型分数与 Phase 10A+ 一致（数值差不改变排序）；
   - A05-FT02 最终排名逐样本一致；
   - 评价得到 L2 51.6%、Macro-F1 45.6%、MRR 0.630，相对 F-T02 纠正 16、破坏 0。
   - **任何一项不满足，停止 test_v2 正式运行。**
3. test_v2 推理，冻结排名（sha256）。
4. 统一评价、消融、单视角、纠正分析、与历史 17 组方法比较、报告。

## 5. 方法与比较

| ID | 方法 | 来源 |
|---|---|---|
| T00 | SigLIP2 zero-shot（B06） | 复用历史 benchmark 评价结果，不重跑 |
| T01 | R12b Global I2I（B13） | 本 runner 重算，必须与历史排名一致 |
| T02 | R13 I2T（B14） | 同上 |
| T03 | R14 / SurgIR-R（B15） | 同上 |
| T04 | Name + Alias I2T（T02 单独） | 本 runner |
| T05 | F-T02 | 本 runner |
| T06 | P02 Uniform Patch（完整 94 类直接识别） | 本 runner |
| **T07** | **SurgIR-MG-v1 = F-T02 + P02 Uniform，Top-10 RRF** | 本 runner |
| T08 | F-T02 + P00 Uniform（无裁剪，Phase 10A 原生参考 token） | 消融 |
| T09 | F-T02 + P02 裁剪图的 pooled 全局特征（R12b 聚合） | 消融 |

- T07 / T08 / T09 使用相同的 F-T02 Top-10、相同的第二阶段 RRF 和相同的参考图集合。
- T09 使用与 T07 完全相同的 P02 裁剪图，只换成 pooled 全局特征。

**主要比较（Holm 校正，共 4 个；ΔL2，唯一图像对精确 McNemar，重复组 bootstrap 95% CI）**
1. T07 vs T03：相对原始 SurgIR-R 的总体变化；
2. T07 vs T05：局部视觉分支的增量；
3. T07 vs T08：Safe Crop 的额外贡献；
4. T07 vs T09：局部 Patch 表示相对同 ROI 全局表示的额外贡献。

其余比较都是次要比较，类别级 bootstrap 一并报告。不根据 test_v2 结果在 T07–T09 中挑选新的最终方法。

## 6. 指标与分析

- **指标**：L1 / L2 准确率、L1 / L2 Macro-F1（评价器的标签集合 = 测试集 GT 类型，与历史 benchmark 相同）、Macro Recall、MRR、R@1 / 3 / 5 / 10 / 20、Top-10 GT 覆盖率、唯一图像对准确率、逐类型 P / R / F1、逐家族准确率、混淆矩阵。
- **纠正分析**：对 T07 vs R14、T07 vs F-T02、T07 vs T08、T07 vs T09 分别报告：
  - 都对、都错、纠正、破坏、净纠正、唯一对净纠正；
  - 纠正率、破坏率、条件纠正率。
- **候选上限**：核对 T07 与 F-T02 的 Top-10 集合相同、Top-10 之外完全相同、R@10 / R@20 相同。统计：
  - GT 在 Top-10 内的记录数；
  - F-T02 错且 GT 在 Top-10 内的记录数；
  - 实际纠正数、剩余候选内错误、不可恢复错误。
- **单视角（次要诊断）**：TopCam-only / SideView-only 都从第一阶段开始重算，依次为：
  - 单视角 R12b；
  - 单视角 T02；
  - 单视角 F-T02 及其 Top-10；
  - 单视角 P02 局部；
  - 在单视角 Top-10 内做最终 RRF。
  - 不用双视角候选集合冒充单视角，也不调整视角权重。
- **历史比较**：把 T07 加入 B01–B17（含 B16S / B17S）汇总表，历史数字取自 `reports/benchmark_phase1_results.json`，不重跑。表中标注训练数据、候选空间和输入视角的差异；不把监督闭集分类器与 94 类免训练检索描述为相同条件。
- **可视化**：本地 `reports/phase10b0_test_v2_cases.html`，不提交、不外发。类别：
  - R14 错 / T07 对；
  - F-T02 错 / T07 对；
  - F-T02 对 / T07 错；
  - 两者都错。
  - 每类按 sha256(sample_id) 排序取前 3 条。

## 7. 停止条件

**本轮完成 test_v2 评价后停止。** 禁止：
- 根据 test_v2 结果调整 Top-K、RRF 常数或权重、Safe Crop、Patch Matching；
- 新增器械知识、更换 SigLIP2、重新开发 CCLM、引入其他模型、调用 LLM / VLM；
- 运行 HOSPI G1 / G3 新实验。

发现以下任一情况时，停止受影响的正式实验并报告：
- GT 泄漏；
- 冻结知识库异常；
- 最佳方法无法在 dev_v2 上复现。

## 8. 提交

- 提交：协议、配置、runner、评价器、测试和汇总报告（仓库根目录 `reports/phase10b0_*.md`，只含汇总表）。
- 不提交：benchmark 图像、厂商参考图、含图像的 HTML、GT 明细、缓存、逐样本预测。

## 9. 修订记录

无修订。dev_v2 回归一次通过；test_v2 推理后没有修改任何参数。

## 10. 结果（按本协议执行后追加）

- 详见仓库根目录 `reports/phase10b0_*.md`，总结在 `reports/phase10b0_final_summary.md`。
- SurgIR-MG-v1 在 test_v2 上：L1 88.6%、L2 38.8%、L2 Macro-F1 33.8%、MRR 0.546。
- 4 个主要比较经 Holm 校正后均显著为正：相对 R14 +7.9、相对 F-T02 +8.1、相对 T08 +5.4、相对 T09 +5.6。
