# Phase 10B.9 Stage A：参考图来源核验

> **性质：** AUDIT。本报告只用 KB 元数据、图像文件和缓存特征，没有模型推理，也没有读取检索结果。下面的"核验项"和"线索"都是提示，**不是结论**；参考图是否类别错误、是否只适合局部匹配，以人工审查页面的标注为准。
>
> **来源：**
> - 脚本 `scripts/phase10b9_reference_audit.py`，输出 `SurgIR_Bench/reports/phase10b9_reference_audit.json`（本地）；
> - 人工审查页面 `SurgIR_Bench/reports/phase10b9_reference_quality_review.html`（本地，不提交）。

## 1. 人工审查页面

- 覆盖全部 373 张参考图。6 个优先核验类型（共 30 张）排在最前：Standard Dressing、Adson、Babcock、Kocher、Allis、DeBakey。
- 每张图展示：
  - Reference ID、原始类别、评价映射、原始分辨率；
  - 可放大到原始像素的原图；
  - 来源 URL、PDF 页码与页内框、原始产品名和 SKU、名称规则；
  - 10B.6 缓存的 Qwen 器械框裁剪；
  - 经确认的重复图像。
- **不展示**任何检索错误、匹配分数、准确率、KB 图像角色启发式或本报告的核验项。
- 标注字段见 `reports/phase10b9_reference_annotation_schema.json`。进度保存在浏览器本地存储，支持 JSON 导出和导入。
- 已检查：373 张卡片、746 张图像全部加载，保存和完成状态正常。

## 2. 参考图的总体构成

| 项目 | 结果 |
|---|---|
| 来源类型 | PDF 内嵌 129；官网渲染 119；官网原图 125 |
| 制造商（按第一个产品） | KLS Martin 179；Aesculap 119；Sklar 75 |
| FineG 模态 | 示意图 246；照片 127 |
| KB 图像角色启发式 | 373 张全部是 global_photo / global_illustration；其中 232 张为"自动启发式、未审核"，141 张为"助手抽查" |
| 产品到类型的映射 | 涉及的 696 个产品链接全部是 `rule_matched_unreviewed`，没有人工审核；置信度 high 214、medium 285、low 197 |
| 每类参考图数 | 5 张 57 类；4 张 7 类；3 张 11 类；2 张 8 类；1 张 11 类 |
| 短边像素 | 中位数 247；P10 59；最小 11 |
| 长宽比（长边 / 短边） | 中位数 2.45；P90 10.4；最大 47.6 |

**含义：**
- KB 的角色标签把全部参考图都标成"整体图"，因此无法据此发现局部特写或组合图。假设 2（KB 混入局部和附加示意图）只能靠人工标注检验。
- 所有产品到类型的映射都没有经过人工审核。

## 3. 规则核验项（提示，不是结论）

| 核验项 | 参考图数 | 说明 |
|---|---|---|
| `mapping_low_confidence` | 202 | 映射置信度为 medium / low（多数是产品记录没有命名字段可供交叉核对） |
| `pdf_embedded` | 129 | 来自 PDF 内嵌图 |
| `extreme_aspect`（≥ 4） | 124 | 细长图像，见 Stage C：缩放到 384 × 384 时变形最大 |
| `low_resolution`（短边 < 128 px） | 95 | |
| `shared_by_multiple_skus` | 91 | 一张图被多个 SKU 共享 |
| `multi_type_name_match` | 19 | 产品名同时符合多个类型的命名规则，KB 按 taxonomy 顺序取第一个 |
| `cross_type_duplicate` | 10 | 与另一类型的参考图近乎相同，或可能同源（见第 4 节） |
| `generic_type_mapping` | 6 | 映射到通用类型（standard dressing / standard toothed） |
| `merged_eval_type` | 6 | 评价时与另一类型合并 |
| `kb_role_not_global` | 0 | 见第 2 节：KB 角色标签全部是整体图 |

**名称同时符合多个类型规则的例子（19 张中与评价有关的部分）：**

| Ref | KB 类型 | 同时符合的其他类型 | 产品名 |
|---|---|---|---|
| F005 | adson_forceps | debakey_atraumatic_forceps | Sklar Adson-Debakey Tissue Forceps |
| F164 | kelly_hemostatic_forceps | crile_rankin_forceps | KLS Martin Haemostatic Forceps, Kelly-Rankin |
| F299–F302 | sponge_holding_forceps | standard_dressing_forceps | Sponge/Dressing Forceps（4 张） |
| F304 | standard_dressing_forceps | bandage_dressing_scissors | Sinus Forceps, Dressing Forceps, Lister |
| F356 | webster_needle_holder | micro_needle_holder | Micro Needle Holders, Webster |

## 4. 重复与近重复（修订 R1）

**冻结规则的结果：** dHash ≤ 6 或 SigLIP2 余弦 ≥ 0.97，共给出 4,186 对候选，其中 4,119 对来自 dHash。白底细线示意图的 dHash 几乎相同，所以这条规则不具特异性（协议第 8 节 R1）。

**按 R1 确认后：**

| 档位 | 对数 | 跨类型 | 跨评价类型 |
|---|---|---|---|
| 完全相同（sha256 或像素相同） | 0 | 0 | 0 |
| 近乎相同（像素相关 ≥ 0.95，长宽比差 ≤ 10%） | 2 | 2 | 2 |
| 可能同源（像素相关 0.80–0.95） | 9 | 3 | 3 |
| 外观高度相似（只满足 SigLIP2 ≥ 0.97） | 262 | 224 | 224 |

**跨类型的近乎相同和可能同源（需人工确认）：**

| 对 | 档位 | 像素相关 | SigLIP2 | 来源 |
|---|---|---|---|---|
| F098 crile_rankin_forceps ↔ F164 kelly_hemostatic_forceps | 近乎相同 | 0.998 | 0.999 | 两张都是 KLS Martin PDF 内嵌图；F164 的产品名是"Kelly-Rankin" |
| F190 kocher_retractor ↔ F353 volkmann_rake_retractor | 近乎相同 | 0.987 | 0.992 | 两张都是 PDF 内嵌图 |
| F188 kocher_retractor ↔ F354 volkmann_rake_retractor | 可能同源 | 0.937 | 0.987 | |
| F001 adson_brown_forceps ↔ F003 adson_forceps | 可能同源 | 0.910 | 0.857 | KLS Martin PDF |
| F010 adson_hemostatic_forceps ↔ F238 mosquito_hemostatic_forceps | 可能同源 | 0.874 | 0.990 | |

**解读：**
- 目录中同一张示意图被用于不同的产品和类型，是可能的来源问题；
- 另有 224 对跨类型参考图在 SigLIP2 下"外观高度相似"，但像素并不相同。这说明许多目录示意图在该表示下几乎无法区分，与 10B.8"家族内判别不足"的结论一致。

## 5. 六个优先核验类型的来源追踪

下表"线索"列只根据产品名和来源推测可能的问题，**需要人工查看原图确认**。

### Standard Dressing Forceps（5 张；评价时与 standard tissue toothed 合并）

| Ref | 尺寸 | 来源 | 产品（置信度） | 线索 |
|---|---|---|---|---|
| F303 | 272×749 | KLS PDF 第 243 页 | Dressing Forceps, Collin（low） | 名称是 Collin 型；由通用规则归入 |
| F304 | 181×480 | KLS PDF 第 241 页 | Sinus Forceps, Dressing Forceps, Lister ×3 SKU（low） | Lister 窦腔镊，名称同时符合其他规则 |
| F305 | 47×700 | KLS 官网 | Dressing forceps, acc. to Waugh, 20 cm（medium） | Waugh 型；图像极细长（长宽比 14.9） |
| F306 | 900×900 | Sklar 官网 | Sklar Dressing Forceps（medium） | |
| F307 | 279×1201 | KLS PDF 第 242 页 | Dressing Forceps（low） | |

全部 5 张都经通用规则 `dressing forceps|anatomical forceps…` 映射，其中 3 张的产品名指向命名型变体（Collin、Lister、Waugh）。

### Adson Forceps（5 张）

| Ref | 尺寸 | 来源 | 产品 | 线索 |
|---|---|---|---|---|
| F003 | 54×360 | KLS PDF 第 162 页 | Tissue Forceps, Adson ×2 SKU | 与 F001（adson_brown）可能同源 |
| F004 | 104×700 | KLS 官网 | Dressing forceps, acc. to Adson | |
| F005 | 400×400 | Sklar 官网 | Adson-Debakey Tissue Forceps | DeBakey 式钳口；名称同时符合 DeBakey 规则 |
| F006 | 228×540 | KLS PDF 第 208 页 | Dissecting and Ligature Forceps, Adson-Baby ×2 SKU | 名称指向带环柄的分离 / 结扎钳，而 adson_forceps 是镊子（thumb forceps） |
| F007 | 722×110 | Aesculap 官网渲染 | ADSON Tissue Forceps, 2 × 3 teeth | 图像极细长 |

### Babcock Tissue Forceps（5 张）

| Ref | 尺寸 | 来源 | 产品 | 线索 |
|---|---|---|---|---|
| F018 | 212×476 | KLS PDF 第 581 页 | Intestinal and Tissue Grasping Forceps, Babcock | |
| F019 | 1000×442 | Aesculap 官网渲染 | BABCOCK Intestinal Grasping Forceps | |
| F020 | 900×900 | Sklar 官网 | Beasley-Babcock Tissue Forceps | Beasley-Babcock 变体 |
| F021 | 900×900 | Sklar 官网 | Babcock Forceps ×4 SKU | |
| F022 | 400×400 | Sklar 官网 | Babcock Forceps - 8 | |

名称上只有 F020 是变体。用户在 10B.8 视觉审查中提出的疑问，需要在页面上逐张查看原图确认。

### Kocher Hemostatic Forceps（5 张）

| Ref | 尺寸 | 来源 | 产品 | 线索 |
|---|---|---|---|---|
| F182 | 284×606 | KLS PDF 第 205 页 | Haemostatic Forceps, Kocher (Ochsner) | |
| F183 | 888×519 | Aesculap 官网渲染 | KOCHER Hemostatic Forceps, straight | |
| F184 | 45×444 | KLS PDF 第 572 页 | Goitre Enucleator, Goitre Grasping Forceps, Kocher | 名称指向甲状腺抓钳，是另一种以 Kocher 命名的器械 |
| F185 | 1000×510 | Aesculap 官网渲染 | KOCHER Hemostatic Forceps, curved | |
| F186 | 52×430 | KLS PDF 第 460 页 | Ligature Conductors … Thread forceps, Ochsner | 名称指向结扎导引 / 持线钳 |

规则 `\bkocher\b|\bochsner\b` 要求名称中有 forceps / clamp，但没有排除甲状腺钳和持线钳。

### Allis Tissue Forceps（5 张）

| Ref | 尺寸 | 来源 | 产品 | 线索 |
|---|---|---|---|---|
| F013 | 219×456 | KLS PDF 第 578 页 | Intestinal and Tissue Grasping Forceps, Allis ×3 SKU | |
| F014 | 1000×495 | Aesculap 官网渲染 | ALLIS Intestinal Grasping Forceps, 3 × 4 teeth | |
| F015 | 262×607 | KLS PDF 第 579 页 | Thoms-Allis | Thoms-Allis 变体 |
| F016 | 927×450 | Aesculap 官网渲染 | ALLIS, 4 × 5 teeth | |
| F017 | 1000×64 | Aesculap 官网渲染 | 与 F014 是同一产品（EA014R） | 长宽比 15.6，可能是侧面（边缘）视图 |

### DeBakey Atraumatic Forceps（5 张）

| Ref | 尺寸 | 来源 | 产品 | 线索 |
|---|---|---|---|---|
| F114 | 106×700 | KLS 官网 | Atraumatic forceps, acc. to DeBakey, 2 mm | |
| F115 | 114×700 | KLS 官网 | Atraumatic forceps, acc. to DeBakey, 2.7 mm | |
| F116 | 50×583 | KLS PDF 第 158 页 | Atraumatic Dissecting Forceps, DeBakey ×3 SKU | |
| F117 | 900×900 | Sklar 官网 | Gerald-DeBakey Forceps | Gerald 细尖变体 |
| F118 | 900×900 | Sklar 官网 | DeBakey Forceps - 7-3/4 | |

## 6. 可能的来源机制（待人工标注检验）

1. **产品名映射。** 命名规则把以同一人名命名、但形态不同的器械归入同一类型：Kocher 甲状腺钳、Ochsner 持线钳、Adson-Baby 结扎钳。通用规则（dressing forceps）则吸收了命名型变体（Collin、Lister、Waugh）。所有映射都没有经过人工审核。
2. **PDF 图片抽取。** 129 张来自 PDF 内嵌图，其中不少很小、很细长。是否包含附加示意图或局部图，需要人工判断。
3. **局部图或组合图混入。** KB 启发式把 373 张都标为整体图，无法据此排除。
4. **taxonomy 合并。** standard dressing 与 standard tissue toothed 在评价时合并。
5. **同一示意图跨类型复用。** 见第 4 节，F098 / F164 和 F190 / F353。

## 7. 后续

- 用户在页面上完成 373 张的标注并导出 JSON 后：
  - `scripts/phase10b9_reference_index.py --annotations …` 生成新的参考图索引（新文件），并记录每个类型和评价类型的覆盖率变化；
  - `scripts/phase10b9_matching.py --annotations …` 用人工的 image_scope 重算 Stage B 中"局部图胜出"的指标。
- 本阶段不修改 KB，也不删除任何参考图。
