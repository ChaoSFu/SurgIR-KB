# Phase 11A Stage C：知识覆盖

> **性质：** 只统计知识，不涉及任何模型准确率，也不评估图像中是否看得见。
>
> **来源：** `SurgIR_Bench/scripts/phase11a_coverage.py`，输出 `SurgIR_Bench/reports/phase11a_coverage.json`（本地）。
>
> **口径：** "有知识支持"指该器械对至少有一个状态为 NEEDS_HUMAN_REVIEW 或 VERIFIED 的判别属性。目前 VERIFIED 为 0。

## 1. 总体

| 指标 | 数值 |
|---|---|
| 器械对 | 11 |
| 有候选判别知识的器械对 | **5**：P03、P05、P06、P07、P09 |
| 没有有效知识的器械对 | 6：P01、P02、P04、P08、P10、P11 |
| 已整理的判别属性 | 14：NEEDS_HUMAN_REVIEW 8，VARIANT_DEPENDENT 6 |
| 候选属性中有直接对比句的 | 3 / 8（P03 横纹覆盖范围、P05 闭合形态、P05 钳尖齿） |
| 候选属性中两侧都是类型级证据的 | 8 / 8 |
| 候选属性中有一侧只有 qwen4-max 抽取的 | 5 / 8 |
| 候选属性中依赖"没有写明不存在"（absence_not_stated）的 | 3 / 8（P06 钳尖齿、P07、P09） |
| 候选属性中至少一侧只有一个独立来源的 | 4 / 8（P03 长度比的两侧、P05 闭合形态的 Allis 侧、P05 钳尖齿的 Babcock 侧、P06 横纹的 Kocher 侧） |
| 已整理属性中可以用图像判断的比例 | 14 / 14（长度、宽度、用途等非视觉属性另列，不计入） |
| VERIFIED | 0（需要人工审查） |

**来源类型：**
- 候选属性的证据全部是类型级或对比级；
- VARIANT_DEPENDENT 的 6 个属性，都至少有一侧只有产品级证据，或者有已知的变体。

## 2. 每个器械对

| 器械对 | 状态 | 候选属性 | 对比句 | 题目数（唯一图像） | 题目中 GT 为 A / B |
|---|---|---|---|---|---|
| P01 Mayo-Hegar / Webster | NO_VALID_KNOWLEDGE | 0（2 个依赖变体） | 0 | 14（14） | 8 / 6 |
| P02 DeBakey / 合并类 | NO_VALID_KNOWLEDGE | 0（1 个依赖变体） | 0 | 16（16） | 8 / 8 |
| **P03 Kelly / Crile（优先）** | NEEDS_HUMAN_REVIEW | 2 | 1 | 12（12） | 6 / 6 |
| P04 Mayo / Kelly 剪刀（ONE_SIDED） | NO_VALID_KNOWLEDGE | 0（1 个依赖变体） | 0 | 7（7） | 7 / 0 |
| **P05 Babcock / Allis（优先）** | NEEDS_HUMAN_REVIEW | 2 | 2 | 16（16） | 8 / 8 |
| **P06 Kocher / Kelly（优先）** | NEEDS_HUMAN_REVIEW | 2 | 0 | 8（8） | 4 / 4 |
| **P07 Kelly / Allis（优先）** | NEEDS_HUMAN_REVIEW | 1 | 0 | 16（16） | 8 / 8 |
| P08 Tonsil / Kelly | NO_VALID_KNOWLEDGE | 0 | 0 | 8（8） | 4 / 4 |
| P09 海绵钳 / Allis | NEEDS_HUMAN_REVIEW | 1 | 0 | 12（12） | 6 / 6 |
| P10 Adson / DeBakey | NO_VALID_KNOWLEDGE | 0（1 个依赖变体） | 0 | 4（4） | 2 / 2 |
| P11 Ferris-Smith / DeBakey | NO_VALID_KNOWLEDGE | 0（1 个依赖变体） | 0 | 4（4） | 2 / 2 |

**题目的构成（来自 10B.9 的冻结题目）：**
- GT 一侧：10B.8 页面中被误判为混淆类型的图像；
- 另一侧：同样数量、GT 为混淆类型的对照；
- 所以 GT 两侧基本平衡，只有 P04 例外，因为 Kelly 剪刀没有查询样本。
- 这里的 GT 分布只用于实验设计，审查页面中不包含。

## 3. 117 道题中有知识支持的题目

| 范围 | 题目 | 唯一图像 |
|---|---|---|
| 全部 | 117 | 104 |
| 有候选判别知识支持（P03、P05、P06、P07、P09） | **64** | **54** |
| 4 个优先器械对（P03、P05、P06、P07） | 52 | 45 |
| 没有知识支持 | 53 | 51（其中 1 张图像同时出现在有知识支持的器械对中） |

dev / test 的分布：有知识支持的 64 题中，dev 24 题、test 40 题。

## 4. 知识覆盖与图像可见性要分开

- 上表只说明"来源中有判别知识"，不说明查询图中看得见对应结构。
- 10B.9 Stage C 的数据：查询原图中工作端的短边约 110 px，经 SigLIP2 缩放后约 45 px；钳口横纹、钳尖齿等细节在 TopCam 原图中是否可辨，还没有经过人工判断。
- 可见性要由 `phase11a_visual_discrimination_review.html` 的阶段 B（属性观察：observed_value、visibility）来回答。
- 那之前，"有知识支持的 64 题"只是上界。

## 5. 优先器械对

| 器械对 | 候选属性 | 主要风险 |
|---|---|---|
| P03 Kelly / Crile | 横纹覆盖范围（来源最强）、钳口 / 钳杆长度比（只有 Sklar） | 横纹在 TopCam 中可能很细，闭合时看不到 |
| P05 Babcock / Allis | 闭合形态（有对比句）、钳尖齿（有变体例外） | Babcock 侧只有 T02，并且只有 qwen4-max 抽取 |
| P06 Kocher / Kelly | 钳尖齿（absence_not_stated）、横纹范围（Kocher 只有 S02） | Kocher 参考图含甲状腺钳和持线钳（10B.9） |
| P07 Kelly / Allis | 夹持结构（absence_not_stated） | 没有直接对比句 |

P09（海绵钳 / Allis）虽然不在优先列表中，但有清楚的整体形态差异（环形钳头）。可以作为"知识应当容易起作用"的正对照。
