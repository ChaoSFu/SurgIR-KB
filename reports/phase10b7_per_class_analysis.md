# Phase 10B.7：逐类分析（test_v2 TopCam-only，516 条记录）

> 由 `SurgIR_Bench/scripts/phase10b7_reports.py` 从冻结评价的输出生成。评价类型 23 个，按 GT 支持数排序。
> 这些是描述性分析；逐类的数字支持数小，不做逐类的显著性检验。

## 1. 逐类 F1（括号内为 C07 F-T02 与 C11 的 Precision / Recall）

| 评价类型 | Support | A00 原始 I2I | A03 Qwen 查询 | A04 Qwen 双端 | F-T02 | C10 F-Qwen-QR | C11 T10-Qwen-QR | C07 P / R | C11 P / R |
|---|---|---|---|---|---|---|---|---|---|
| kelly_hemostatic_forceps | 42 | 0.00 | 0.29 | 0.49 | 0.42 | 0.32 | 0.47 | 0.41 / 0.43 | 0.37 / 0.64 |
| debakey_atraumatic_forceps | 40 | 0.70 | 0.29 | 0.20 | 0.64 | 0.32 | 0.26 | 0.48 / 0.97 | 0.28 / 0.25 |
| mayo_hegar_needle_holder | 40 | 0.13 | 0.00 | 0.00 | 0.55 | 0.12 | 0.38 | 0.52 / 0.57 | 0.52 / 0.30 |
| metzenbaum_scissors | 40 | 0.60 | 0.46 | 0.69 | 0.86 | 0.86 | 0.85 | 0.94 / 0.80 | 0.94 / 0.78 |
| babcock_tissue_forceps | 32 | 0.26 | 0.72 | 0.71 | 0.50 | 0.17 | 0.58 | 0.92 / 0.34 | 0.88 / 0.44 |
| mayo_scissors | 32 | 0.58 | 0.70 | 0.67 | 0.45 | 0.37 | 0.56 | 0.83 / 0.31 | 0.78 / 0.44 |
| kocher_hemostatic_forceps | 26 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| allis_tissue_forceps | 24 | 0.00 | 0.00 | 0.48 | 0.27 | 0.32 | 0.35 | 0.17 / 0.62 | 0.22 / 0.79 |
| backhaus_towel_clamp | 24 | 0.00 | 0.22 | 0.67 | 0.27 | 0.70 | 0.65 | 0.29 / 0.25 | 0.74 / 0.58 |
| mixter_right_angle_forceps | 24 | 0.00 | 0.00 | 0.00 | 0.24 | 0.36 | 0.21 | 0.29 / 0.21 | 0.27 / 0.17 |
| scalpel_handle | 24 | 0.00 | 0.15 | 0.00 | 0.50 | 0.50 | 0.29 | 1.00 / 0.33 | 1.00 / 0.17 |
| tonsil_hemostatic_forceps | 24 | 0.00 | 0.00 | 0.00 | 0.15 | 0.00 | 0.12 | 0.67 / 0.08 | 0.25 / 0.08 |
| volkmann_rake_retractor | 24 | 0.50 | 0.67 | 0.70 | 0.80 | 0.88 | 0.86 | 1.00 / 0.67 | 1.00 / 0.75 |
| merged:standard_dressing_forceps+standard_tissue_forceps_toothed | 16 | 0.00 | 0.21 | 0.29 | 0.00 | 0.18 | 0.19 | 0.00 / 0.00 | 0.13 / 0.38 |
| adson_forceps | 16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| crile_hemostatic_forceps | 16 | 0.07 | 0.14 | 0.00 | 0.20 | 0.00 | 0.21 | 0.50 / 0.12 | 0.67 / 0.12 |
| ferris_smith_forceps | 16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| sponge_holding_forceps | 16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| gelpi_retractor | 8 | 0.44 | 0.67 | 0.70 | 0.29 | 0.62 | 0.57 | 0.17 / 1.00 | 0.40 / 1.00 |
| mosquito_hemostatic_forceps | 8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| senn_retractor | 8 | 0.00 | 0.55 | 0.40 | 0.22 | 0.50 | 0.40 | 1.00 / 0.12 | 1.00 / 0.25 |
| webster_needle_holder | 8 | 0.00 | 0.22 | 0.26 | 0.08 | 0.20 | 0.35 | 0.06 / 0.12 | 0.21 / 1.00 |
| weitlaner_retractor | 8 | 0.00 | 0.00 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| **Macro-F1** | 516 | **0.143** | **0.230** | **0.289** | **0.280** | **0.279** | **0.317** | | |

## 2. 预测的类别集中度

| 方法 | 不同的预测类型数 | 归一化熵 | 前 5 个预测类型的占比 | 预测最多的类型（次数） |
|---|---|---|---|---|
| GT 分布 | 23 | 0.961 | 0.376 | kelly_hemostatic_forceps 42；debakey_atraumatic_forceps 40；mayo_hegar_needle_holder 40 |
| A00 原始 I2I | 17 | 0.696 | 0.806 | crile_hemostatic_forceps 220；debakey_atraumatic_forceps 71；mayo_hegar_needle_holder 67 |
| A03 Qwen 查询 | 24 | 0.742 | 0.702 | crile_hemostatic_forceps 180；merged:standard_dressing_forceps+standard_tissue_forceps_toothed 52；babcock_tissue_forceps 51 |
| A04 Qwen 双端 | 29 | 0.845 | 0.523 | kelly_hemostatic_forceps 93；merged:standard_dressing_forceps+standard_tissue_forceps_toothed 53；mayo_hegar_needle_holder 48 |
| F-T02 | 26 | 0.825 | 0.593 | allis_tissue_forceps 89；debakey_atraumatic_forceps 82；gelpi_retractor 47 |
| C10 F-Qwen-QR | 28 | 0.823 | 0.556 | allis_tissue_forceps 101；kelly_hemostatic_forceps 58；debakey_atraumatic_forceps 48 |
| C11 T10-Qwen-QR | 25 | 0.858 | 0.541 | allis_tissue_forceps 86；kelly_hemostatic_forceps 73；merged:standard_dressing_forceps+standard_tissue_forceps_toothed 46 |

## 3. 最常见的混淆（GT → 预测，错误记录数）

- **F-T02：** kelly_hemostatic_forceps → allis_tissue_forceps（20）；mayo_scissors → kelly_scissors（20）；merged:standard_dressing_forceps+standard_tissue_forceps_toothed → debakey_atraumatic_forceps（16）；mayo_hegar_needle_holder → webster_needle_holder（16）；ferris_smith_forceps → debakey_atraumatic_forceps（14）；sponge_holding_forceps → allis_tissue_forceps（14）
- **C11 T10-Qwen-QR：** mayo_hegar_needle_holder → webster_needle_holder（28）；debakey_atraumatic_forceps → merged:standard_dressing_forceps+standard_tissue_forceps_toothed（22）；babcock_tissue_forceps → allis_tissue_forceps（18）；mayo_scissors → kelly_scissors（16）；kocher_hemostatic_forceps → kelly_hemostatic_forceps（14）；sponge_holding_forceps → allis_tissue_forceps（14）
- **A04 Qwen 双端：** mayo_hegar_needle_holder → webster_needle_holder（38）；debakey_atraumatic_forceps → merged:standard_dressing_forceps+standard_tissue_forceps_toothed（21）；kocher_hemostatic_forceps → kelly_hemostatic_forceps（18）；sponge_holding_forceps → mayo_hegar_needle_holder（16）；adson_forceps → merged:standard_dressing_forceps+standard_tissue_forceps_toothed（14）；crile_hemostatic_forceps → kelly_hemostatic_forceps（14）
- **C10 F-Qwen-QR：** mayo_hegar_needle_holder → webster_needle_holder（35）；babcock_tissue_forceps → allis_tissue_forceps（26）；debakey_atraumatic_forceps → merged:standard_dressing_forceps+standard_tissue_forceps_toothed（24）；mayo_scissors → kelly_scissors（22）；kelly_hemostatic_forceps → allis_tissue_forceps（19）；sponge_holding_forceps → allis_tissue_forceps（16）

## 4. 错误的家族结构

| 方法 | 错误数 | 同家族错误 | 跨家族错误 | L1 准确率 |
|---|---|---|---|---|
| A00 原始 I2I | 410 | 233 | 177 | 0.657 |
| A03 Qwen 查询 | 375 | 304 | 71 | 0.862 |
| A04 Qwen 双端 | 348 | 252 | 96 | 0.814 |
| F-T02 | 319 | 248 | 71 | 0.862 |
| C10 F-Qwen-QR | 346 | 313 | 33 | 0.936 |
| C11 T10-Qwen-QR | 321 | 275 | 46 | 0.911 |

## 5. Macro-F1 变化来自哪些类（F1 差，最大的增加与减少）

- **C05-vs-C02：** 增加 backhaus_towel_clamp +0.67；kelly_hemostatic_forceps +0.49；allis_tissue_forceps +0.48；babcock_tissue_forceps +0.45；senn_retractor +0.40。减少 debakey_atraumatic_forceps -0.50；mayo_hegar_needle_holder -0.13；crile_hemostatic_forceps -0.07。
- **C10-vs-C07：** 增加 backhaus_towel_clamp +0.44；gelpi_retractor +0.32；senn_retractor +0.28；merged:standard_dressing_forceps+standard_tissue_forceps_toothed +0.18；webster_needle_holder +0.12。减少 mayo_hegar_needle_holder -0.43；babcock_tissue_forceps -0.33；debakey_atraumatic_forceps -0.32；crile_hemostatic_forceps -0.20；tonsil_hemostatic_forceps -0.15。
- **C11-vs-C07：** 增加 backhaus_towel_clamp +0.38；gelpi_retractor +0.28；webster_needle_holder +0.27；merged:standard_dressing_forceps+standard_tissue_forceps_toothed +0.19；senn_retractor +0.18。减少 debakey_atraumatic_forceps -0.38；scalpel_handle -0.21；mayo_hegar_needle_holder -0.17；mixter_right_angle_forceps -0.04；tonsil_hemostatic_forceps -0.02。
