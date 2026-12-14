# Phase 10B.8 D05：易混淆器械

> **性质：** RETROSPECTIVE DIAGNOSTIC。
>
> **失败标签：** 按协议第 7 节的规则打出。
> - 由数据直接判定：知识缺失、参考图、融合排序、taxonomy；
> - 只是假设，没有经过图像验证：原图信息可能不足、视觉表示未能区分。
>
> **本地页面：** `SurgIR_Bench/reports/phase10b8_cases_{test,dev}.html`（含图像，不提交）。每个重点混淆对展示查询图、两侧的全部参考图、各方法的排名、家族判断和知识属性。

## 1. 混淆的总体结构（test_v2）

| 方法 | 同家族错误 | 跨家族错误 | 最常见的同家族混淆（GT → 预测，记录数） |
|---|---|---|---|
| 原始 I2I（C02） | 233 | 177 | kelly → crile 36；babcock → crile 26；tonsil → crile 24；mixter → crile 22 |
| A04（C05） | 252 | 96 | mayo_hegar → webster 38；debakey → 合并的 dressing / toothed forceps 21；kocher → kelly 18 |
| F-T02（C07） | 248 | 71 | kelly → allis 20；mayo_scissors → kelly_scissors 20；mayo_hegar → webster 16；dressing → debakey 16 |
| C10 | 313 | 33 | mayo_hegar → webster 35；babcock → allis 26；debakey → dressing 24；mayo_scissors → kelly_scissors 22 |

**双向混淆最多的：**
- mayo_hegar ↔ webster：F-T02 22 条，C10 36 条；
- debakey ↔ 合并 dressing：F-T02 17 条，C10 35 条，A04 23 条；
- crile ↔ kelly：A04 22 条。

**A04 引入和纠正的错误：**

| 相对 | A04 纠正 | A04 引入 | 主要内容 |
|---|---|---|---|
| 原始 I2I | 129 条（dev 32） | 67 条（dev 13） | 纠正的主要是原始 I2I 的 "crile 塌缩"：kelly → crile 27、babcock → crile 18、metzenbaum → crile 11。引入的主要是 debakey → dressing 21、debakey → graefe 11、crile → kelly 8 |
| F-T02 | 85 条（dev 22） | 114 条（dev 27） | 纠正：kelly → allis 14、mayo_scissors → kelly_scissors 12、dressing → debakey 10。引入：mayo_hegar → webster 23、debakey → dressing 21、debakey → graefe 11、metzenbaum → potts 9 |

## 2. 重点混淆对（test_v2）

- 3 对是预先列出的，另外 6 对是 C07、C05、C10 合计错误最多的；
- 全部是同家族混淆；
- 表中"胜率"是 GT 对混淆类型的胜率，在 GT 为该类的查询上计算。

| GT → 混淆类型 | 查询数 | 错误数（F-T02 / A04 / C10） | 胜率（A00 / A04 / T02 / T06 / F-T02） | KB：可用的差异属性；判别卡的 different 属性 | 参考图（GT / 混淆类型：图像 / photo） | 标签 |
|---|---|---|---|---|---|---|
| mayo_hegar → webster（预先列出） | 40 | 16 / **38** / 35 | 0.68 / **0.00** / 0.50 / 0.43 / 0.58 | 无；locking_mechanism、overall_length | 5/3，5/2 | 融合排序 |
| debakey → 合并 dressing（预先列出） | 40 | 1 / 21 / 24 | **1.00** / 0.18 / 0.88 / 0.85 / 0.98 | 无；jaw_surface | 5/1，6/1 | taxonomy（合并类型）、融合排序 |
| kelly → crile（预先列出） | 42 | 0 / 8 / 0 | 0.00 / 0.81 / 1.00 / 1.00 / 0.90 | jaw_to_shank_length_ratio、serration_extent；同左 | 5/2，5/4 | 原因不确定 |
| mayo_scissors → kelly_scissors | 32 | 20 / 8 / 22 | 0.63 / 0.69 / 0.13 / 1.00 / 0.31 | tip_profile（细部）；同左 | 5/4，5/2 | 原图信息可能不足、融合排序 |
| babcock → allis | 32 | 12 / 6 / 26 | 1.00 / 0.78 / 0.06 / 0.06 / 0.38 | 无；teeth_pattern | 5/2，5/3 | 融合排序 |
| kocher → kelly | 26 | 11 / 18 / 13 | 0.00 / 0.00 / 0.23 / 0.38 / 0.08 | 无；无 | 5/2，5/2 | 知识缺失、融合排序（K00 为 0.96） |
| kelly → allis | 42 | 20 / 0 / 19 | 1.00 / 0.95 / 0.05 / 0.05 / 0.43 | 无；无 | 5/2，5/3 | 知识缺失、融合排序 |
| tonsil → kelly | 24 | 6 / 14 / 11 | 0.58 / 0.00 / 0.33 / 0.54 / 0.33 | 无；无 | 5/2，5/2 | 知识缺失、融合排序 |
| sponge → allis | 16 | 14 / 0 / 16 | 0.00 / 0.38 / 0.00 / 0.25 / 0.00 | 无；无 | 5/4，5/3 | 知识缺失、融合排序（T07 为 0.75） |

dev_v2 另外出现 2 对：adson → debakey、ferris_smith → debakey（标签都是"知识缺失"）。

**标签计数（dev 9 对、test 9 对，合计 11 个不同的对；一个对可以有多个标签）：**

| 标签 | dev | test |
|---|---|---|
| 融合排序 | 5 | 8 |
| 知识缺失 | 4 | 4 |
| taxonomy | 1 | 1 |
| 原图信息可能不足 | 1 | 1 |
| 原因不确定 | 1 | 1 |
| 视觉表示未能区分 | 0 | 0 |

## 3. KB 能提供什么

- **可观察、非细部的类型级差异：** 11 对中只有 1 对有，即 kelly vs crile 的 jaw_to_shank_length_ratio（1/3 对 1/2）。而 kelly → crile 恰好是 A04 和 F-T02 都已基本解决的一对。
- **知识存在，但被排除在可用知识之外：**
  - Mayo-Hegar vs Webster 在 KB 判别卡中有 locking_mechanism（ratchet 对 locking_catch）和长度的差异；
  - 但属性索引中，这些值在产品层级被排除（制造商或变体范围），没有成为两类共同可用的知识。
- **混淆类型这一侧的知识太少：**
  - Allis 只有 1 个可用属性（toothed），所以 kelly / babcock / sponge → allis 都无法形成可用的差异；
  - Babcock 有 jaw_design、fenestrated 等可用属性，但 Allis 这一侧没有对应取值，而缺失不算差异。
- **其他：**
  - 有几对的差异只在长度上（overall_length），在 TopCam 图像中不可视；
  - 产品变体冲突：只有 babcock → allis 涉及 4 条冲突记录；
  - 两侧参考图都有 3–6 张，没有一对触发"参考图不充分"，但 debakey 和合并的 dressing 类各只有 1 张 photo。

## 4. 结论（回顾性）

1. **高频混淆几乎都是同家族的。**
2. **在混淆对层面，不同分支擅长的方向相反：**
   - 视觉分支能区分 kelly / babcock → allis，但文本分支不能；
   - 文本分支能区分 kocher → kelly、kelly → crile、debakey → dressing（只用名称的 K00），但 A04 不能。
   - 这就是 8/11 对被标为"融合排序"的原因：存在答对的单分支，但 F-T02 没有选对。不过 D02 显示，没有一个分支在所有对上都可靠，所以这不能通过换一个分支来解决。
3. **Qwen 双端定位在两个高频对上明显变差：**
   - mayo_hegar → webster 的 GT 胜率为 0.00，原始 I2I 为 0.68；
   - debakey → dressing 为 0.18，原始 I2I 为 1.00。

   可能的原因是：去掉背景、只看器械后，持针器和镊子的整体外形更相似，或者参考图的框改变了比例。这只是假设，需要人工查看本地页面才能判断。
4. **现有 KB 对这些高频混淆的帮助很小：** 只有 1 对有可用、可观察的类型级差异；判别属性文本（T06）也没有改善家族内的判别（D02）。
