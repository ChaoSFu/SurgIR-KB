# Phase 10B.0：计算成本

> UFG-SIC test_v2（516 条记录，394 个唯一图像对，23 个评价类型，94 类候选空间）。**Retrospective evaluation of a frozen development-selected method**：test_v2 已在历史 benchmark 中使用，被评价的方法在 dev_v2 上经多轮研发选出，不是首次盲测或独立确认。由 `SurgIR_Bench/scripts/eval_phase10b0_test.py` 生成（2026-12-10T15:42:02Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10b0_frozen_test_protocol.md`。Mac（Apple Silicon，MPS），float32；与历史在其他硬件上的速度不直接比较。

## 表 G（每条记录，前 10 条 test 记录的中位数）

| 步骤 | 时间 |
|---|---|
| P02 掩膜 + 裁剪（2 张查询图） | 0.1986 s |
| P02 编码（2 张） | 0.0626 s |
| Stage 1：R12b + T02 + F-T02（全局特征来自缓存） | 0.0019 s |
| 局部匹配：只匹配 Top-10 候选的参考图 | 0.1541 s |
| 局部匹配：完整 94 类 | 0.894 s |
| 最终 RRF | 0.0 s |
| 合计（Top-10 路径，不含原图全局编码） | 0.4172 s |

峰值内存：5.03 GiB RSS。原图全局查询特征来自冻结缓存，此处未计时。

## 整轮运行

| 运行 | 量 | 时间 |
|---|---|---|
| 编码 P02 | 764 张查询图（裁剪回退 209） | 预处理 0.1164 s / 图，编码 0.0206 s / 图 |
| 匹配 P02（S00，完整 94 类） | 712430 对 | 84.2 s（0.1182 ms / 对） |
| 磁盘 P02 | - | 1.288 GiB |
| 编码 P00 | 764 张查询图（裁剪回退 0） | 预处理 0.0978 s / 图，编码 0.0207 s / 图 |
| 匹配 P00（S00，完整 94 类） | 712430 对 | 79.9 s（0.1122 ms / 对） |
| 磁盘 P00 | - | 1.288 GiB |

参考图 token 全部复用冻结缓存（P00：Phase 10A，P02：Phase 10A+），本轮没有重新编码参考图。

