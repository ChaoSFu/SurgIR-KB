# Phase 7A 运行手册（Mac；不需要服务器）

Phase 7A 只用已缓存的 SigLIP2 特征、本机 SigLIP2 权重和 dev_v2 图像。所有步骤都在 Mac 上运行，不调用任何 API，也不需要 GPU 服务器。

## 1. 前提

- 代码在分支 `research/phase7a-caki`。
- 共享工作目录由其他会话使用，**不要在共享目录里切换分支**。
- 若要在另一台机器上复现，用该分支单独检出一个工作目录，例如 `git worktree add`。
- 该工作目录需要以下数据（git-ignored，从现有数据目录复制或链接）：
  - `knowledge/fineg_kb_v1/`
  - `retrieval/diag_dev_v2/`（第三阶段缓存与冻结排名）
  - `retrieval/candidates_ng6_dev_v2/B0/`
  - `benchmark/`（清单、题目、dev 划分、dev GT、统一分类体系）
  - KB 根目录下的 `data/`（类型卡片、名称词典、KB v1 哈希）
- 解释器：
  - Mac 上在 `SurgIR_Bench/` 里运行 `../.venv/bin/python`；
  - 服务器上用 `SurgIR_Bench/.venv/bin/python`。
- 服务器上正在运行 HOSPI 实验，Phase 7A 不应在同一个检出目录里切换分支或改动文件。

## 2. 推理端（不读 GT）

```bash
../.venv/bin/python scripts/phase7a_caki.py encode-rotations      # Query Stability 基线：冻结 SigLIP2，只读本地权重
../.venv/bin/python scripts/phase7a_caki.py evidence              # 复现核对、KB 审计、全部候选对证据、信号
```

- 数据集根目录默认是 `FGVC12_CVPR2025_Datasets`，可用 `--dataset-root` 或环境变量 `SURGIR_DATASET_ROOT` 指定。
- KB 根目录默认是 `..`，可用 `--kb-root` 或 `SURGIR_KB_ROOT` 指定。

## 3. 评价端（读独立 dev GT），写出 go / no-go

```bash
../.venv/bin/python scripts/eval_phase7a_caki.py baseline coverage diagnostics failures
../.venv/bin/python scripts/phase7a_caki_html.py                  # 本地 HTML（含基准图像和厂商图片，不提交）
```

判定写在 `reports/phase7a_gate.json`。

## 4. 融合与鲁棒性（只在 GO 后运行）

```bash
../.venv/bin/python scripts/phase7a_caki.py fusion --gate reports/phase7a_gate.json
../.venv/bin/python scripts/phase7a_caki.py robustness --gate reports/phase7a_gate.json
../.venv/bin/python scripts/eval_phase7a_caki.py fusion robustness table
../.venv/bin/python scripts/phase7a_caki_html.py
```

- 本次判定为 **NO-GO**，脚本会拒绝运行第 4 节。
- 只有项目负责人明确决定时，才可以用 `--override-gate '<理由>'` 代替 `--gate`。
  - 理由会写入清单。
  - 结果在报告中标为“NO-GO 后按负责人决定运行”，属于描述性结果。

## 5. 测试

```bash
../.venv/bin/python -m pytest tests/test_phase7a_caki.py -q
cd .. && git checkout -- reports/validation_report.json
```
