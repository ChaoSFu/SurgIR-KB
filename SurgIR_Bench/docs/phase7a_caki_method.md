# Phase 7A CAKI 方法说明

- 定义与参数的冻结版本见 `docs/phase7a_caki_protocol.md`（第 6–10 节）。本文说明实现方式、代码位置和计算量。
- 所有代码都在 `src/surgir_bench/phase7a_caki/` 下。

## 1. 模块

| 模块 | 内容 | 读 GT |
|---|---|---|
| `assets.py` | 读取冻结输入（dev 查询、参考图 × 角度、类型文本的 SigLIP2 特征），重算参考图级相似度 S_top / S_side，复现 R12b / R13 / R14 并与冻结排名逐条核对 | 否 |
| `reference_metadata.py` | ReferenceMetadata；dHash（4096 位，四个直角旋转取最小）近重复连通分量；覆盖统计与矩阵 | 否 |
| `scoring.py` | 冻结聚合规则下任意知识子集的类分数（I2I：每个视角取最佳参考图；I2T：文本嵌入均值），排序、RRF、名次向量 | 否 |
| `interventions.py` | Gallery / TextGallery（虚拟子集）；MFR、RG、REP、BAL、RND、SRC、TXT 的干预生成；所有随机抽样由稳定哈希决定 | 否 |
| `evidence.py` | Engine：对一个候选对的全部干预、全部查询一次性给出证据状态（向量化，子集分数缓存）；R、Q、R_eff 与族的聚合 | 否 |
| `signals.py` | 基线信号：最大相似度、分差、1 − 归一化熵、旋转一致性、成对 z 分数置信度 | 否 |
| `fusion.py` | PRF（成对证据、对称权重、反对称 E、S 聚合）、查询级加权 RRF、只在候选内重排、偏好环检测 | 否 |
| `variants.py` | 冻结的实验矩阵（CAKI-00…08、KI-01…06、CC-1/2、ν / K / 严格覆盖敏感性） | 否 |
| `pipeline.py` | 推理流水线：需要的候选对、证据计算与存储、逐查询信号、干预可用性、gate 检查 | 否 |
| `robustness.py` | 外层 KB 条件 O0–O5（掩码或追加精确副本，按条件与 seed 的稳定哈希抽样） | 否 |
| `evaluation.py` | 统一 L1 / L2 评分、AUROC / AUPRC、重复组 bootstrap、候选对正确性、冲突路由、go / no-go | **是**（唯一） |

**脚本**
- `scripts/phase7a_caki.py`（推理）：encode-rotations、evidence、fusion、robustness。
- `scripts/eval_phase7a_caki.py`（评价）：baseline、coverage、diagnostics、failures、fusion、robustness、table。
- `scripts/phase7a_caki_html.py`（本地 HTML）。

## 2. 计算方式

**干预是查询无关的掩码**
- 对一个候选对 (a, b)，每个干预就是两类各自保留的参考图（或文本）下标集合。
- 每个类型子集的分数只算一次：对 124 个查询同时计算，结果缓存。本次运行共缓存 1,799 个子集分数。
- 候选对的分差、状态都是 124 维向量运算，不需要为每个候选对重新运行编码器。

**需要证据的候选对**
- 每个查询需要以下候选对：
  - R14 前 20 名内的全部候选对（覆盖 K = 5 / 10 / 20）；
  - I2I、I2T 各自 top-1 与本模态前 10 名其余候选组成的对（top-1 诊断）；
  - I2I top-1 与 I2T top-1 组成的冲突对。
- 合计 2,007 个不同的候选对、23,976 条“查询 × 候选对”记录。

**每个候选对的干预数**
- MFR：3（每个厂商一次，不相关的记为 NO_OP）；
- RG：≤10；
- REP：2；
- BAL：≤5；
- RND：≤15（每个相关厂商 5 次）；
- SRC：3；
- TXT：≤6。
- 严格覆盖（至少 2 个组）的状态在同一遍里一起计算。

## 3. 成本（MacBook，CPU / MPS）

| 步骤 | 时间 | 说明 |
|---|---:|---|
| 旋转查询编码（encode-rotations，一次性） | 33 s | 124 个查询 × 2 个视角 × 3 个角度，含模型加载 |
| 证据阶段（evidence） | 14.7 s（证据计算 12.5 s，约 100 ms / 查询） | 含复现核对、dHash（首次后缓存）、全部候选对证据与信号；峰值常驻内存 638 MB |
| 每个变体的重排 | < 1 ms / 查询 | 只在前 K 名内操作 |

**复杂度**
- 证据计算 ≈ O(候选对数 × 每对干预数 × 查询数) 的向量运算。
- 子集分数缓存 ≈ O(类型数 × 每类子集数 × 查询数)。
- 随候选数 K 呈平方增长（K = 10 时 45 对，K = 20 时 190 对），随参考图数线性增长。
- 结构化干预只作用于 I2I；TXT 只增加 I2T 的一个族。
- `evidence.npz` 约 0.8 MB。

## 4. 确定性

- 所有随机抽样只由（族、类型、厂商或子集大小、重复序号、该类参考图 ID）的稳定哈希决定，与查询和 GT 无关。
- 把证据阶段重跑到另一个输出目录，`evidence.npz` 与 `signals.jsonl` 逐字节相同。

## 5. 与已有方法的区别（待验证的假设，不是已证明的结论）

- 与 WISER 的区别：
  - 不使用 VLM 验证器，也不使用 Yes / No logits 或任何生成式置信度；
  - 不生成、不编辑查询。
- 与 AMSRAG 的区别：
  - 不训练复杂度分类器，也没有类别级的检索器先验权重；
  - 不用目标任务标注校准。
- CAKI 拟议的区别：
  - 干预的对象是外部知识库，而不是查询；
  - 显式区分 MISSING 与 CONFLICT、NO_OP 与 SUPPORT；
  - 可靠性按候选对计算。
- 本阶段的诊断没有支持这些区别带来增益（见 `docs/phase7a_caki_results.md`）。
