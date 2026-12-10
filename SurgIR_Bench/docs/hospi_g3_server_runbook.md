# HOSPI G3 基准：A100 服务器运行手册

对应协议：`docs/hospi_g3_benchmark_protocol.md`（第 5、6、12 节）。所有方法沿用 Phase 3 的代码、权重、模板、prompt 和设置，只替换 G3 的输入、词表和知识扩展。不调参，不重训。

所有命令都在服务器的 `SurgIR_Bench/` 目录下运行；解释器为 `.venv/bin/python`。

## 1. 同步代码

服务器工作区先确认没有未提交的修改（`git status`），再拉取分支 `research/hospi-g3-benchmark`。有冲突时先手动处理，不要用 `reset --hard` 覆盖。

## 2. 从 Mac 复制本地输入（不进 Git）

| Mac 上的路径（`SurgIR_Bench/` 下） | 内容 | 用途 |
|---|---|---|
| `data/hospi/g3/`（不含 `aliases_*`） | 无标签问题集、样本列表、B11 候选、B10 检索结果、词表、`g3_inputs.json` | 全部方法 |
| `knowledge/fineg_kb_v1_g3/` | FineG KB v1 的 373 张加 57 张 G3 参考图、描述 | B10、B11、B16 |
| `knowledge/candidate_kb_v1_g3/` | 94 + 18 个类型的候选知识 | B11 |
| `knowledge/text_kb_g3/` | `text_kb-1.0+g3_llm_clean_v1`（release + BM25） | B09 |
| `knowledge/g3_llm_clean_v1/` | G3 参考图（冒烟集的图片来源） | 冒烟测试 |

`data/hospi/g3/g3_inputs.json` 记录了每个文件的哈希，运行脚本会逐一核对，不一致就拒绝运行。

## 3. 建别名链接（服务器）

用服务器上 HOSPI 数据集的位置（与 Phase 3 相同，或设环境变量 `SURGIR_HOSPI_ROOT`）：

```bash
.venv/bin/python scripts/hospi_g3_prepare.py aliases --dataset-root <服务器上的 Hospitools_Dataset_DSLR>
```

每张图都会按 sha256 核对。

## 4. 冒烟测试（8 张 G3 参考图，不是测试图）

开始前用 `nvidia-smi` 选一块空闲 GPU，用 `CUDA_VISIBLE_DEVICES` 指定，不要占用其他任务正在使用的卡。

```bash
.venv/bin/python scripts/run_hospi_g3_benchmark.py supervised --method B02 --smoke
```

```bash
.venv/bin/python scripts/run_hospi_g3_benchmark.py zeroshot --method B05 --smoke
```

```bash
.venv/bin/python scripts/run_hospi_g3_benchmark.py rar-g2d --method B16 --run-config configs/e4new_qwen35_9b_local.server.yaml --smoke
```

```bash
.venv/bin/python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --overlay configs/hospi_external/benchmark_g3/b07_g3.yaml --dataset-root data/hospi/g3/aliases_g3_smoke --benchmark-root data/hospi/g3/benchmark_g3_smoke --sample-list data/hospi/g3/hospi_g3_smoke.json
```

```bash
.venv/bin/python scripts/run_experiment.py --config configs/e2_text_rag_qwen35_9b_local.server.yaml --overlay configs/hospi_external/benchmark_g3/b09_g3.yaml --dataset-root data/hospi/g3/aliases_g3_smoke --benchmark-root data/hospi/g3/benchmark_g3_smoke --sample-list data/hospi/g3/hospi_g3_smoke.json
```

```bash
.venv/bin/python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --overlay configs/hospi_external/benchmark_g3/b10_g3.yaml --set fineg.retrieval_root=data/hospi/g3/fineg_hospi_g3_smoke --dataset-root data/hospi/g3/aliases_g3_smoke --benchmark-root data/hospi/g3/benchmark_g3_smoke --sample-list data/hospi/g3/hospi_g3_smoke.json
```

冒烟结果写在 `results/HOSPI_G3_*/smoke/` 或各方法的 smoke 运行目录下，不参与评分。

## 5. 正式运行（5,531 张）

建议用 `nohup … > logs/<名称>.log 2>&1 &` 在后台运行，一次一个 GPU 任务。

| 方法 | 命令 |
|---|---|
| B01–B04 | `.venv/bin/python scripts/run_hospi_g3_benchmark.py supervised --method B01`（B02、B03、B04 同理；各自读取 Phase 3 的 3 个种子的 final checkpoint，只做预测） |
| B05 / B06 | `.venv/bin/python scripts/run_hospi_g3_benchmark.py zeroshot --method B05`（B06 同理） |
| B07 | `.venv/bin/python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --overlay configs/hospi_external/benchmark_g3/b07_g3.yaml --sample-list data/hospi/g3/hospi_g3.json` |
| B09 | `.venv/bin/python scripts/run_experiment.py --config configs/e2_text_rag_qwen35_9b_local.server.yaml --overlay configs/hospi_external/benchmark_g3/b09_g3.yaml --sample-list data/hospi/g3/hospi_g3.json` |
| B10 | `.venv/bin/python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --overlay configs/hospi_external/benchmark_g3/b10_g3.yaml --sample-list data/hospi/g3/hospi_g3.json` |
| B11 | `.venv/bin/python scripts/run_experiment.py --config configs/e4new_qwen35_9b_local.server.yaml --overlay configs/hospi_external/benchmark_g3/b11_g3.yaml --sample-list data/hospi/g3/hospi_g3.json`（见第 6 节的前置条件） |
| B16 / B17 | `.venv/bin/python scripts/run_hospi_g3_benchmark.py rar-g2d --method B16 --run-config configs/e4new_qwen35_9b_local.server.yaml`（B17 同理） |

## 6. B11 的前置条件

B11 读取测试集候选时，`runner.py` 要求候选 manifest 记录的协议带有批准标记"状态：**已批准**"，且与已提交版本一致。G3 协议目前没有这一标记，所以 B11 在服务器上会被拒绝运行，其余方法不受影响。

是否批准由项目负责人决定。批准后的步骤：
1. 负责人在协议中追加带日期的修订记录（含批准标记，第 0–13 节不改），提交。
2. 在 Mac 上重新运行 `hospi_g3_prepare.py build`，让候选 manifest 记录新的协议哈希，然后重新同步 `data/hospi/g3/`。

## 7. B08（API，不在本轮自动运行）

`scripts/run_hospi_g3_benchmark.py b08-plan --b08-history <Phase 3 的 results/HOSPI3_B08>` 生成请求计划，不发出任何请求。

按 Phase 3 G1 单图实测（1,010 次请求，共 0.878 美元，平均输入 425、输出 51.5 tokens）推算，G3 共 5,531 次请求，约 235 万输入 tokens、28.5 万输出 tokens，约 4.8 美元。价格表沿用当时的 API 配置，需要负责人核对当前价格。

运行前需要负责人确认：预算，以及 HOSPI 许可是否允许把图片发送给 API 提供方。API Key 只从环境变量读取。

## 8. 取回结果

把服务器上的 `results/HOSPI_G3_*`（不含 `_vlm_input_cache*`、`_clip_features*`）复制回 Mac 的同名目录，再运行评分。
