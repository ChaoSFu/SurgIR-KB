# Phase 11A：Taxonomy 有效性审计

> **性质：** AUDIT。只读取 KB v1 产品、10B.9 的参考图来源审计和评价 taxonomy（`bp1_taxonomy_v1`），没有修改任何映射。
>
> **来源：** `SurgIR_Bench/scripts/phase11a_coverage.py`，输出 `SurgIR_Bench/reports/phase11a_coverage.json` 中的 `taxonomy_validity`。

## 1. 命名变体的映射

| 名称 | KB v1 产品数 | 映射到的 KB 类型 | 评价类型 | FineG 参考图 | 被对比知识卡引用 |
|---|---|---|---|---|---|
| Adson-DeBakey | 1（Sklar） | adson_forceps | adson_forceps | F005 | 否 |
| Adson-Baby（"Dissecting and Ligature Forceps"） | 2（KLS Martin） | adson_forceps | adson_forceps | F006 | 否 |
| Kelly-Rankin | 2（KLS Martin） | kelly_hemostatic_forceps | kelly_hemostatic_forceps | F164 | 否 |
| Kocher 甲状腺钳（"Goitre … Grasping Forceps, Kocher"） | 2 | kocher_hemostatic_forceps | kocher_hemostatic_forceps | F184 | 否 |
| Ochsner 持线钳（"Thread forceps, Ochsner"） | 1 | kocher_hemostatic_forceps | kocher_hemostatic_forceps | F186 | 否 |
| Collin | 2：1 把手术刀柄、1 把敷料镊 | scalpel_handle / standard_dressing_forceps | scalpel_handle / 合并类 | F303 | 否 |
| Lister | 7：3 把敷料镊、4 把绷带剪 | standard_dressing_forceps / bandage_dressing_scissors | 合并类 / bandage_dressing_scissors | F032、F304 | 否 |
| Waugh | 1 | standard_dressing_forceps | 合并类 | F305 | 否 |

**结论：**
1. **知识层面：** 这些命名变体都没有被对比知识卡引用。所有判别属性都来自教育来源或其他产品，所以知识本身不受这些映射影响。
2. **参考图层面（影响 Phase 11B 的参考图条件 D）：**
   - 10B.9 Stage B 中，Adson 类型的类别分数主要由 F006（Adson-Baby）决定；
   - F305（Waugh）在 A04 中错误胜出 26 次；
   - 在这些参考图完成人工审查之前，Phase 11B 中"参考图辅助"的条件应当：
     - 只使用人工确认为 correct 和 whole_image 的参考图；
     - 或者把可疑参考图单独列为一个变量。
3. **Kelly-Rankin 示意图：** 与 Crile-Rankin 的 F098 近乎相同（10B.9 R1，像素相关 0.998）。在参考图条件下，Kelly / Crile 这一对会受到同一示意图跨类型复用的影响。

## 2. 合并评价类型

- `standard_dressing_forceps` 与 `standard_tissue_forceps_toothed` 在评价时合并为一个类型。
- 合并类包含无齿的敷料镊和有齿的组织镊，所以：
  - "有无齿"不能区分 DeBakey 与合并类（P02 记为未知 / 冲突）；
  - 任何 P02 的判别属性都必须对两个成员分别有非产品级证据。构建脚本强制检查这一点：dressing 成员只有产品级证据，所以 P02 的夹持面纹路为 VARIANT_DEPENDENT。
- 结论：**在当前评价体系下，P02 不适合做知识贡献实验。** 除非把合并类拆开评价，或者补充敷料镊的类型级描述。

## 3. 其他映射问题

| 问题 | 影响 |
|---|---|
| Kelly Scissors 在 UFG-SIC 中没有查询样本（P04，ONE_SIDED_DIAGNOSTIC） | P04 只能单向诊断 |
| 命名规则 `\bkelly\b` 同时匹配 Kelly 剪刀和 Kelly 止血钳 | 关键词证据不能区分两者；P04 没有可用的 Kelly 剪刀类型级证据 |
| `tonsil_hemostatic_forceps` 的规则为 `tonsil\|schnidt`，教育来源中没有对应描述 | P08 没有知识 |
| 一些 T01 句子位于两个器械段落之间，只有关键词标签 | 按类型归属规则不作为证据 |

## 4. 建议（不在本阶段执行）

- 在 10B.9 参考图人工审查完成后，再决定 Phase 11B 的参考图集合。
- 如果要研究 P02，需要先决定评价 taxonomy 是否拆分合并类。这是评价规则的变化，必须在新的协议中预先登记。
