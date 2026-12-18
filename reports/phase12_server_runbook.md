# Phase 12（V2K）服务器运行手册

在服务器上只运行 Qwen3.5-9B 生成描述。匹配、评价和案例页都在 Mac 上完成，因为 bge 文本编码器、知识索引和候选文件都只在 Mac 本地。

下面所有命令都对应本分支已提交的脚本和参数。按项目规则，这份手册里不写绝对路径，请先在自己的 shell 中设置以下变量。填好真实路径的版本在 Mac 本地 `SurgIR_Bench/reports/phase12_server_runbook_local.md`，该文件不进 git。

| 变量 | 含义 |
|---|---|
| `REPO` | 服务器上的仓库根目录 |
| `PY` | 服务器上 SurgIR_Bench 的 Python 解释器（`$REPO/SurgIR_Bench/.venv/bin/python`） |
| `SERVER_CFG` | 服务器配置，相对于 SurgIR_Bench，例如 `configs/e4new_qwen35_9b_local.server.yaml`（含 model.model_path 和 dataset.root） |
| `GPU` | 使用的 GPU 编号，由你指定 |
| `SERVER` | ssh 目标，形如 `user@host`，由你填写 |
| `MAC_BENCH` | Mac 上本工作区的 `SurgIR_Bench` 目录 |
| `MAC_PY` | Mac 上的 Python 解释器 |

## Step 1：同步代码

```bash
cd $REPO && git status --short && git fetch origin && git checkout research/phase12-v2k-semantic-retrieval && git pull --ff-only && git log -1 --oneline
```

最后一行显示的提交应当与本轮报告中的提交号一致。

## Step 2：准备环境与数据

**1. 检查版本与 GPU。** paired 比较要求 torch 和 transformers 的版本与之前的运行一致：

```bash
cd $REPO/SurgIR_Bench && $PY -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.device_count())" && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```

**2. 把推理清单从 Mac 传到服务器（在 Mac 上执行）。** 清单只含图像路径和 sha256，不含标签。服务器不需要知识索引和候选文件。

```bash
ssh $SERVER "mkdir -p $REPO/SurgIR_Bench/retrieval/phase12v2k" && scp $MAC_BENCH/retrieval/phase12v2k/inference_manifest.json $SERVER:$REPO/SurgIR_Bench/retrieval/phase12v2k/
```

**3. 预检（服务器，不需要 GPU）。** 检查清单不含答案、配置哈希与清单一致、全部 220 张图像存在且 sha256 一致、模型路径存在、CUDA 可用、磁盘空间足够：

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase12v2k_describe.py preflight --server-config $SERVER_CFG --tag main
```

## Step 3：Smoke Test

用 2 张图像分别做 top、crop、side 调用，再加 1 张空白对照，共 7 次。PASS 的条件是全部调用成功、最多 1 次解析失败。正式运行要求同一 tag 下有 PASS 的 smoke.json。

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase12v2k_describe.py smoke --server-config $SERVER_CFG --tag main
```

`results/phase12v2k/main/smoke.json` 中记录了每次调用的耗时、输出 token 数和结束原因，以及 GPU 显存峰值。请把这个文件发给我，用来修正下面的时间估计。

## Step 4：正式运行

每次调用都写入缓存，键为（图像、prompt、模型指纹、生成参数）。中断后重跑同一条命令即可续跑；失败的调用不会写入缓存，重跑时会自动重试。

**只跑 Stage A（28 道历史题，84 次调用）：**

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase12v2k_describe.py run --server-config $SERVER_CFG --tag main --stage A 2>&1 | tee -a logs/phase12v2k_A.log
```

**完整 dev_v2（Stage B，282 次调用）：**

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase12v2k_describe.py run --server-config $SERVER_CFG --tag main --stage B 2>&1 | tee -a logs/phase12v2k_B.log
```

**按输入模式单独运行：**
- V01 只需要 top 调用：`--calls top`
- V02 还需要 crop 调用：`--calls crop`
- V03 还需要 side 调用：`--calls side`

例如先只跑 V01：

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase12v2k_describe.py run --server-config $SERVER_CFG --tag main --stage B --calls top 2>&1 | tee -a logs/phase12v2k_B_top.log
```

**空白和打乱图像对照（40 次调用）：**

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase12v2k_describe.py run --server-config $SERVER_CFG --tag main --stage controls 2>&1 | tee -a logs/phase12v2k_controls.log
```

**全部一次跑完，后台运行（nohup）：**

```bash
cd $REPO/SurgIR_Bench && mkdir -p logs && CUDA_VISIBLE_DEVICES=$GPU nohup $PY scripts/run_phase12v2k_describe.py run --server-config $SERVER_CFG --tag main --stage all > logs/phase12v2k_all.log 2>&1 &
```

**查看实时日志：**

```bash
tail -f $REPO/SurgIR_Bench/logs/phase12v2k_all.log
```

**查看运行状态。** 每个 stage 都应显示 complete 为 true，并且 inference_errors 为 0：

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase12v2k_describe.py status --tag main
```

**续跑或重跑失败的调用：** 重新执行同一条 run 命令即可。

## Step 5：同步回 Mac 并评价（在 Mac 上执行）

**1. 同步结果：**

```bash
cd $MAC_BENCH && mkdir -p results/phase12v2k/main && rsync -av $SERVER:$REPO/SurgIR_Bench/results/phase12v2k/main/ results/phase12v2k/main/
```

**2. 第二阶段匹配与重排。** 用 bge 和 SigLIP2 两个编码器，覆盖 V01、V02、V03：

```bash
cd $MAC_BENCH && $MAC_PY scripts/phase12v2k_match.py --results results/phase12v2k/main
```

**3. 评价：**

```bash
cd $MAC_BENCH && $MAC_PY scripts/eval_phase12v2k.py --results results/phase12v2k/main --review11a2 reports/phase11a2_multiview_review_P03_F.json reports/phase11a2_multiview_review_P05_F.json
```

**4. 本地案例页：**

```bash
cd $MAC_BENCH && $MAC_PY scripts/phase12v2k_cases_html.py --results results/phase12v2k/main --encoder bge --mode V01
```

## 规模与资源

**规模：**
- 唯一图像：TopCam 110 张，SideView 110 张；
- 记录：Stage A 28 条，Stage B 124 条；
- Qwen 调用：top 110、crop 110、side 110、对照 40，共 370 次；
- V02 和 V03 复用 V01 的 top 调用；重跑时全部命中缓存。

**时间：** 没有实测，不作保证，以 smoke 实测为准。参照 11B 的属性观察调用（A100 上 6–14 秒一次），本轮 top 调用的输出更长，估计全部需要约 0.7–2 GPU 小时。

**GPU：** 本轮只有单图调用。11B 的 smoke 中，模型加载后显存约 18 GB，建议至少留出 24 GB 空闲显存。

**磁盘：**
- `results/phase12v2k/<tag>/`（descriptions.jsonl 和元数据）为几 MB；
- `retrieval/phase12v2k/cache/qwen/` 为几 MB。

## 输出位置

- **服务器：**
  - `results/phase12v2k/main/{preflight,smoke,run_meta,status}.json`
  - `results/phase12v2k/main/descriptions.jsonl`
  - `logs/phase12v2k_*.log`
- **Mac：**
  - 第二阶段排序：`results/phase12v2k/main/match/<encoder>/<mode>/<method>.jsonl`；
  - 公开汇总：`../reports/phase12v2k_results.{json,md}`；
  - 只在本地：`reports/phase12v2k_results_local.json`、`reports/phase12v2k_cases.html`。
