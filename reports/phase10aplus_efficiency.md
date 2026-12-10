# Phase 10A+ 效率

> dev_v2（124 条记录，94 个唯一图像对），**development-set exploratory evidence**，不是独立确认。由 `SurgIR_Bench/scripts/phase10aplus_eval.py` 生成（2026-12-10T13:32:09Z，bootstrap 10000 次）。协议：`SurgIR_Bench/docs/phase10aplus_protocol.md`。Mac（Apple Silicon，MPS），float32。

## 表 H

| 方法 | 缓存大小 | 编码时间 | 检索时间（完整 94 类 / 记录） | 重排时间（Top-10 / 记录） | 峰值内存 |
|---|---|---|---|---|---|
| P00 Uniform | 2.5 GiB（Phase 10A 原生缓存，复用） | 0.021 s / 图（Phase 10A） | 0.8611 s | 0.1476 s | 4.988 GiB RSS |
| P01 Uniform | 2.769 GiB | 0.0202 s / 图 | 同 P00（token 形状相同） | 同 P00 | 4.003 GiB RSS |
| P02 Uniform | 2.769 GiB | 0.0199 s / 图 | 同 P00（token 形状相同） | 同 P00 | 4.004 GiB RSS |
| P03 Uniform | 2.769 GiB | 0.0198 s / 图 | 同 P00（token 形状相同） | 同 P00 | 4.001 GiB RSS |
| M03（P00） | 复用 | - | 0.8282 s | 0.144 s | 5.804 GiB RSS |
| S01（P00） | 复用 | - | 0.8925 s | 0.1524 s | 5.804 GiB RSS |
| S02（P00） | 复用 | - | 1.0686 s | 0.1747 s | 5.804 GiB RSS |
| CCLM（R14 Top-10） | 支持度缓存 | - | - | 支持度 0.0141 s + 候选对比 0.04801 s | - |

## 整轮运行

| 运行 | 配对 | 时间 | 每对（所有变体） | 内存 |
|---|---|---|---|---|
| match P00 S00,M01,M02,M03,M04,S01,S02 | 175310 | 111 s | 0.631 ms | {'rss_max_GiB': 4.988, 'mps_driver_GiB': 2.008} |
| supports P00 S00 | 3336 + 3336 | 4.81 s | - | {'rss_max_GiB': 4.985, 'mps_driver_GiB': 1.039} |
| supports P00 S01 | 3336 + 3336 | 4.49 s | - | {'rss_max_GiB': 4.985, 'mps_driver_GiB': 1.039} |
| supports P00 S02 | 3336 + 3336 | 4.49 s | - | {'rss_max_GiB': 4.985, 'mps_driver_GiB': 1.04} |
| match P01 S00 | 175310 | 23 s | 0.1324 ms | {'rss_max_GiB': 4.003, 'mps_driver_GiB': 1.008} |
| match P02 S00 | 175310 | 23 s | 0.1317 ms | {'rss_max_GiB': 4.004, 'mps_driver_GiB': 1.008} |
| match P03 S00 | 175310 | 25 s | 0.1438 ms | {'rss_max_GiB': 4.001, 'mps_driver_GiB': 1.008} |

## 磁盘

- P00_GiB：0.156 GiB
- P01_GiB：2.818 GiB
- P02_GiB：2.818 GiB
- P03_GiB：2.818 GiB

计时为单次运行的墙钟时间，未与其他重负载并行；完整 94 类打分从已缓存的参考图 token 开始，不含参考图编码。

