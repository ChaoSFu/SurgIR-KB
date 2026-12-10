# Phase 10A+ Stage 5：结构感知匹配

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。λ_geo = 0.1，中性值 ν = 0，在评分前固定。

## 表 D（对应部分）

| 方法 | L2 | Macro-F1 | MRR | TopCam / SideView | 成对胜率（R14 Top-10，参照 → 方法） | 有效 Patch 覆盖 |
|---|---|---|---|---|---|---|
| M00 / S00 Uniform（L04） | 33.1 | 24.3 | 0.460 | 15.3 / 5.6 | 68.8 → 77.2（+8.4 [+2.4, +15.0]） | 576 / 576（均匀） |
| S01 | 9.7 | 9.1 | 0.245 | 11.3 / 0.0 | 77.2 → 68.4（-8.8 [-16.1, -1.2]） | 互匹配覆盖率中位数 0.057292 |
| S02 | 31.5 | 25.5 | 0.467 | 13.7 / 5.6 | 77.2 → 78.9（+1.7 [+0.2, +3.3]） | TopCam 配对启用几何 33.7 |
| S03 | GATE_NOT_PASSED | | | | | |

## 模块进入规则（相对 S00 = L04）

| 候选 | 父方法 | ΔL2 | ΔMRR | ΔF1 | 唯一对净 | 净纠正类型数 | E1 | E2 | E3 | E4 | E5 | 通过 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S01 | L04 | -23.4 | -0.216 | -15.3 | -17 | 4 | False | False | False | True | True | **False** |
| S02 | L04 | -1.6 | +0.007 | +1.2 | +1 | 4 | True | False | True | True | True | **False** |
| S03 | - | GATE_NOT_PASSED | | | | | | | | | | |

S03 资格：False；选择结果：S* = **None**。

## 对应关系诊断（无标签，所有计算过的配对）

| 量 | 值 |
|---|---|
| S00.nn_distinct_share_median | 0.21875 |
| S00.nn_distinct_share_p10 | 0.182292 |
| S01.coverage_median | 0.057292 |
| S01.coverage_p10 | 0.041667 |
| S01.mutual_count_median | 33.0 |
| S01.mutual_count_p10 | 24.0 |
| S01.mutual_only_mean_median | 0.753344 |
| S01.mutual_only_mean_p10 | 0.709649 |
| S02.geometry_active_share_topcam_pairs | 0.336775 |
| S02.reverse_share_of_active | 0.327723 |
| S02.cross_region_plain_median | 0.5 |
| S02.cross_region_plain_p10 | 0.321429 |
| S02.cross_region_geo_median | 0.2 |
| S02.cross_region_geo_p10 | 0.066667 |

## Hubness

| 方法 | 不同 Top-1 类型数 | 最大单类型占比 | 熵（bit） |
|---|---|---|---|
| L03 | 14 | 23.4（type:hohmann_retractor） | 3.12 |
| L04 | 14 | 20.2（type:crile_hemostatic_forceps） | 3.24 |
| L05 | 31 | 14.5（type:debakey_atraumatic_forceps） | 4.47 |
| M02 | 27 | 21.8（type:mayo_scissors） | 3.89 |
| M03 | 22 | 19.4（type:debakey_atraumatic_forceps） | 3.92 |
| M04 | 20 | 38.7（type:mayo_scissors） | 3.34 |
| S01 | 29 | 21.0（type:towel_clamp_general） | 4.00 |
| S02 | 20 | 21.8（type:towel_clamp_general） | 3.71 |
| P01-U | 9 | 28.2（type:towel_clamp_general） | 2.50 |
| P02-U | 20 | 22.6（type:crile_hemostatic_forceps） | 3.59 |
| P03-U | 19 | 21.8（type:towel_clamp_general） | 3.51 |
| A01 | 20 | 22.6（type:crile_hemostatic_forceps） | 3.59 |
| L00 | 16 | 25.8（type:debakey_atraumatic_forceps） | 3.13 |
| A05 | 19 | 19.4（type:debakey_atraumatic_forceps） | 3.59 |

## 比较

| 比较 | 类型 | ΔL2 [95% CI dup] | ΔMRR [CI] | ΔF1 | 纠正 / 破坏 | 唯一对 +/- | McNemar p | Holm p | 证据等级 |
|---|---|---|---|---|---|---|---|---|---|
| H5: S01 vs L04 | primary | -23.4 [-35.5, -10.8] | -0.216 [-0.312, -0.116] | -15.3 | 9 / 38 | 8 / 25 | 0.005 | 0.027 | clearly_negative |
| H6: S02 vs L04 | primary | -1.6 [-8.8, +5.3] | +0.007 [-0.043, +0.054] | +1.2 | 6 / 8 | 6 / 5 | 1.000 | 1.000 | no_substantive_improvement |

长轴位置 u 只是沿前景主轴的相对位置，不是已识别的器械部件。

