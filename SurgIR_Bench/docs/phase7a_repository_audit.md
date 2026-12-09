# Phase 7A.0 仓库审计

审计在 CAKI 实现之前完成，结论都来自代码和冻结文件本身，不来自对代码结构的猜测。
协议见 `docs/phase7a_caki_protocol.md`。

## 1. Git 与运行环境

- **分支：** 开发分支 `research/phase7a-caki` 从 `bench/multigranular-retrieval` 的 ab091b0 创建。
- **共享工作目录：** 这个目录同时被其他会话使用：G3 知识库扩展，以及 HOSPI phase 3 的协议与代码。
  - 因此不切换共享目录的分支。
  - Phase 7A 的文件都是新文件，用 git 底层命令（临时索引 + `commit-tree`）提交到研究分支。
  - 共享目录里其他会话的修改不受影响。
- **运行中的任务：** 本阶段没有启动、也没有接触任何服务器任务。HOSPI 实验在服务器上，Phase 7A 不需要服务器。
- **历史实验 ID：** Phase 7A 不使用 `run_experiment.py`，不新建实验 ID。
  输出只写到新目录 `retrieval/phase7a_caki_dev_v2/` 与 `reports/phase7a_*`，两者都是 git-ignored。
- **Mac 环境就绪：**
  - SigLIP2 权重（`google/siglip2-base-patch16-384`，revision f775b65a…）在本机 Hugging Face 缓存中，只读本地文件。
  - dev_v2 图像在本地数据集目录中。
  - 因此 Phase 7A 全部在 Mac 上运行，不需要服务器。

## 2. 检索管线（逐项核实）

| # | 项目 | 实际实现 |
|---|---|---|
| 1 | R12b 图像检索 | `scripts/retrieval_stage3.py`，变体 R12b：SigLIP2 Base（patch16-384），俯视图对参考图的 0/90/180/270° 无损旋转取最大（`stage2.rotation_max`），侧视图只用 0°；每个视角取每类最佳参考图（`diag.type_max`），再对两个视角取平均 |
| 2 | R13 文本检索 | 同一脚本，task = text。每类的文本由 `retrieval/type_text.py`（type_text_v1）按固定模板从 KB 类型卡片和已验证别名生成，共 474 条，分名称 / 家族 / 属性三类；编码前转小写。每类嵌入 = 该类所有文本嵌入的均值再归一化；两个视角的余弦取平均 |
| 3 | R14 | 对 R12b 与 R13 两个排名做等权 RRF，k = 60（`configs/retrieval_stage3.yaml`）；某排名中缺失的类型名次记为 95 |
| 4 | 参考图 → L2 类型 | 每个视角取该类参考图的最大相似度（max 聚合） |
| 5 | 旋转增强 | 只旋转参考图（无损转置），只用于俯视图通道；同一参考图的四个方向取最大，不占多个候选位 |
| 6 | TopCam / SideView 融合 | I2I：两个视角的类分数取平均；I2T：两个视角的余弦取平均 |
| 7 | 排序与同分 | 分数降序，同分按类型 ID（`retrieval/diag.py` 的 `order`） |
| 8 | SigLIP2 图像特征缓存 | `retrieval/diag_dev_v2/_cache/stage3/`：查询俯视图 `siglip2_q_topCam_e78747ae…`、侧视图 `siglip2_q_sideView_6903e4f0…`（各 124 × 768）；参考图 `siglip2_refs_9b91aa0b…`（1,492 × 768 = 373 张 × 4 个角度） |
| 9 | SigLIP2 文本特征缓存 | 同一目录下的 `siglip2_texts_bde838c0…`（474 × 768，转小写，即 R13）；`…7b2bd010…` 是作废的 R13-v0 |
| 10 | 参考图级相似度缓存 | **不存在**。历史文件只保留类级排名（R12b 另附每类最佳参考图的出处）。Phase 7A 用已有嵌入重新计算参考图级相似度，不从类排名反推 |
| 11 | 参考图来源与元数据 | `knowledge/fineg_kb_v1/representatives.jsonl`：type_id、image_id、modality（photo / illustration）、source_type、product_ids（带厂商前缀）、kb_local_path（KB 图像文件夹）、sha256、聚类信息 |
| 12 | 文本知识字段与来源 | 文本来自类型卡片（规范名、家族、视觉可检属性）和名称词典（已验证别名）。属性由卡片汇总全部记录产品得到，**文本没有逐条来源**，而且每条文本都含规范名 |
| 13 | 统一 L1 / L2 分类体系 | `benchmark/phase1_taxonomy_v1.json`（bp1_taxonomy_v1，`6880812c…`）：94 个 KB 类型对应 93 个评价类型（敷料镊与有齿组织镊合并），类型 → L1 规则见 Benchmark Phase 1 协议第 3 节；只在评价端使用 |
| 14 | dev_v2 清单与重复图像对 | `benchmark/splits/dev_v2_seed42.json`（`f0d98ddb…`）：124 条记录、94 个唯一图像对；`duplicate_group` 只在 GT 行中（评价端） |

- **已有的评价接口：**
  - `bp1/unified.py`：`classifier_prediction`、`metrics`、`retrieval_metrics`、`compare`、`holm`；
  - `evaluation/paired.py`：重复组 / 类别 cluster bootstrap 与精确 McNemar；
  - `evaluation/dev_gt.py`：独立 dev GT 的读取与哈希核对。
- Phase 7A 的评价端全部复用这些接口。

## 3. 复现结果（推理端，不读 GT）

- **方法：** 从缓存嵌入重算 R12b、R13、R14，与冻结排名逐条比较；冻结排名文件的 SHA-256 先与配置核对。

| 排名 | 完整 94 类排名逐条相同 | 分数最大差 |
|---|---:|---:|
| R12b（`retrieval/diag_dev_v2/R12b`） | 124 / 124 | 5e-7（冻结文件只保留 6 位小数） |
| R13 | 124 / 124 | 5e-7 |
| R14 | 124 / 124 | 5e-7 |
| NG6 冻结候选 B0 | 124 / 124 | – |

- **重新编码核对：** 用冻结 SigLIP2 重新编码 0° 查询图，与缓存特征的最大差为 0。
- **统一口径的指标（评价端）：**

| 方法 | L1 Acc | L2 Acc | L2 F1 | R@1 | R@5 | R@10 | R@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CAKI-B0 I2I（R12b） | 69.4% | 21.8% | 0.131 | 21.8% | 54.8% | 74.2% | 90.3% | 0.376 |
| CAKI-B1 I2T（R13） | 74.2% | 27.4% | 0.216 | 27.4% | 66.9% | 73.4% | 82.3% | 0.446 |
| CAKI-B2 冻结 R14 | 79.8% | 34.7% | 0.241 | 34.7% | 69.4% | 86.3% | 96.0% | 0.511 |

- 这里的 R@K 按评价类型计算。KB 类型层面的 R@1 / R@5 与历史值相同（34.7% / 69.4%）。
- 由于两个 KB 类型合并为一个评价类型，历史 KB 类型层面的 R@10 / MRR 为 83.1% / 0.509。

## 4. 数据隔离

- 推理脚本 `scripts/phase7a_caki.py` 拒绝 test 划分，也不导入任何读取 GT 的模块；单元测试用语法树检查这一点。
- `retrieval/frozen_r14.py` 默认的只读缓存列表包含 `retrieval/confirm_test_v2/_cache`。
  Phase 7A 显式只传入 dev 的第三阶段缓存目录，没有读取任何 test_v2 文件。
- dev GT 和统一分类体系只由 `scripts/eval_phase7a_caki.py` 与 `scripts/phase7a_caki_html.py` 读取，两者都是评价端。

## 5. 审计中发现的、影响设计的事实

1. **厂商信息可用，文本来源不可用。**
   - 373 张参考图都能从 product_ids 前缀得到唯一厂商（Aesculap 119、KLS Martin 179、Sklar 75），且与 KB 文件夹一致。
   - KLS Martin 有网站图片与目录 PDF 两个来源文件夹。
   - 文本没有逐条来源，所以 I2T 的知识来源干预不可用。主方法因此是单侧（I2I）的；TXT 只是文本字段干预。
2. **近重复规则需要比基准规则更严。**
   - 基准审计的 dHash ≤200 位规则在白底线稿插图上误报明显。
   - 改为四个直角旋转中的最小距离 ≤100 位，结果为 3 条边、370 个独立组。
   - 其中 2 个组跨两个 KB 类型（同一线稿分在两个类型下），没有跨厂商的组。
3. **max 聚合。**
   - 类分数只由每个视角的最佳参考图决定；移除非最佳参考图不会改变分数。
   - 这一点在第 6 节冻结（不改聚合方式），它决定了干预稳定性实际测量的内容，见结果文档。
4. **平衡子集多为 NO_OP。**
   - 57 个类型恰好有 5 个独立组。
   - 两个都有 5 个组的类型比较时，平衡子集不改变知识，记为 NO_OP。
