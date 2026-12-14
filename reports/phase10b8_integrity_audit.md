# Phase 10B.8 Stage 0：数据完整性

> **性质：** RETROSPECTIVE DIAGNOSTIC。只用已保存的结果，没有任何模型推理。
>
> **提交顺序：** 协议、配置、分析代码和测试 6c36f31，早于任何新增指标的计算。
>
> **来源：** `scripts/phase10b8_analysis.py` → `SurgIR_Bench/reports/phase10b8_{dev,test}.json`（本地）。

| 检查 | dev_v2 | test_v2 |
|---|---|---|
| 10B.7 的排名、类别分数和查询特征（sha256 与冻结值一致） | 通过 | 通过 |
| 所有排名对应相同的记录、相同的 94 类候选空间，没有缺失类型 | 通过 | 通过 |
| 类别分数矩阵与排名的类型列表相同 | 通过 | 通过 |
| 预测的 L1 严格由预测 L2 映射得到 | 通过（12 个方法、全部记录） | 通过 |
| GT 的 L1 与 taxonomy 一致 | 通过 | 通过 |
| 每条记录的 GT 评价类型都在候选空间内 | 通过 | 通过 |
| 各分支的类别分数完整（全部是有限值） | 通过 | 通过 |
| 用缓存文本嵌入重算的 T02 分数与 10B.7 已保存的一致（≤ 1e-5） | 通过 | 通过 |
| 记录 / 唯一 TopCam 图像 | 124 / 94（30 张图各有 2 条记录） | 516 / 382（134 张图各有 2 条记录） |
| duplicate group | 94 | 394 |
| GT 中的评价类型数 | 23 | 23 |
| GT 家族（唯一图像数） | Clamps 40、Forceps 16、Needle Holders 10、Scissors 12、Retractors 12、Scalpel Handles 4 | Clamps 166、Forceps 64、Needle Holders 40、Scissors 48、Retractors 48、Scalpel Handles 16 |

**taxonomy：**
- 94 个 KB 类型中有 11 个没有 L1 家族，都是骨科器械，例如 bone_curette、osteotome、periosteal_elevator。
- 预测落到这些类型时，L1 一定判错。
- 合并的评价类型有 1 个：`merged:standard_dressing_forceps+standard_tissue_forceps_toothed`。

**参考图：**
- 373 张，每类 1–5 张，身份顺序与 10B.6 / 10B.7 相同（10B.7 Stage 0 已核实）；
- 10B.6 的 Qwen 参考图框 373 张，其中 15 张回退为整幅图。

**重复图像：**
- test 中有 4 条记录的 TopCam 图像与 dev 逐字节相同（10B.7 修订 A1）；
- test 内部没有近重复组；
- 器械实例没有标注。

**统计单位：** 以唯一 TopCam 图像为主要聚类单位；duplicate group 作敏感性分析（D03 探针两者都报告）。
