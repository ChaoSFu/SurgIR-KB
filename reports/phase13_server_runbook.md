# Phase 13（CCEM）服务器运行手册

在服务器上只运行 Qwen3.5-9B 的逐候选对比调用。证据打分、重排、评价和案例页都在 Mac 上完成。

下面所有命令都对应本分支已提交的脚本和参数。按项目规则，手册里不写绝对路径，请先在 shell 中设置以下变量。填好真实路径的版本在 Mac 本地 `SurgIR_Bench/reports/phase13_server_runbook_local.md`，不进 git。

| 变量 | 含义 |
|---|---|
| `REPO` | 服务器上的仓库根目录（其下的 `data/images/...` 是参考图的 KB 根目录） |
| `PY` | 服务器上 SurgIR_Bench 的 Python 解释器（`$REPO/SurgIR_Bench/.venv/bin/python`） |
| `SERVER_CFG` | 服务器配置，相对于 SurgIR_Bench，例如 `configs/e4new_qwen35_9b_local.server.yaml`（含 model.model_path 和 dataset.root） |
| `GPU` | 使用的 GPU 编号，由你指定 |
| `SERVER` | ssh 目标，形如 `user@host`，由你填写 |
| `MAC_BENCH` | Mac 上本工作区的 `SurgIR_Bench` 目录 |
| `MAC_KB` | Mac 上存放 `data/images/...` 的 KB 根目录（真实目录，不是符号链接） |
| `MAC_PY` | Mac 上的 Python 解释器 |

## Step 1：同步代码（服务器）

```bash
cd $REPO && git status --short && git fetch origin && git checkout research/phase13-candidate-contrastive-matching && git pull --ff-only && git log -1 --oneline
```

最后一行显示的提交应与本轮报告中的提交号一致。

## Step 2：清单与参考图

**1. 检查版本与 GPU（服务器）。** 版本应与 Phase 12 相同（torch 2.15.0、transformers 5.24.1）：

```bash
cd $REPO/SurgIR_Bench && $PY -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.device_count())" && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```

**2. 把清单从 Mac 传到服务器（Mac）。** 清单含查询图路径、每个候选选定的参考图、匿名知识卡和对照计划，不含标签：

```bash
ssh $SERVER "mkdir -p $REPO/SurgIR_Bench/retrieval/phase13" && scp $MAC_BENCH/retrieval/phase13/manifest.json $SERVER:$REPO/SurgIR_Bench/retrieval/phase13/
```

**3. 预检（服务器，不需要 GPU）。** 检查以下各项：
- 清单不含答案，配置哈希与清单一致；
- 查询图都存在；
- 需要的参考图都存在，且 sha256 一致；
- 模型路径存在，CUDA 可用，磁盘空间足够。

下面这条命令覆盖 Stage A 的 V01 和对照：

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py preflight --server-config $SERVER_CFG --tag main --stage A --views V01 --controls
```

**4. 只有预检报告参考图缺失时，才需要这一步。**
- **在 Mac 上生成清单。** Stage A 的 V01 和对照共需 38 张参考图：

  ```bash
  cd $MAC_BENCH && $MAC_PY scripts/run_phase13_compare.py preflight --tag main --stage A --views V01 --controls
  ```

- **把参考图传到服务器（Mac）。** 文件会放到服务器 `$REPO` 下相同的相对路径。这些是厂商图片，只在自己的机器之间传输，不进 git：

  ```bash
  rsync -av --files-from=$MAC_BENCH/results/phase13/main/references_needed.txt $MAC_KB/ $SERVER:$REPO/
  ```

- **之后在服务器上重新预检。**
- **Stage B（dev_v2）需要 113 张参考图。** 换用下面的命令生成清单，再用同一条 rsync 传输：

  ```bash
  cd $MAC_BENCH && $MAC_PY scripts/run_phase13_compare.py preflight --tag main --stage B --views V01
  ```

## Step 3：Smoke Test（服务器）

共 4 次调用，同一题、同一个候选：
- 单图：C01；
- 双图：C02 和 C03；
- 三图：C03 V02（TopCam + SideView + 参考图）。

每次调用记录：耗时、输入和输出 token 数、结束原因、模型实际处理的分辨率，以及该次调用的显存峰值。

**PASS 的条件：** 4 次都成功，都能解析，且都没有因 max_new_tokens 截断。正式运行要求同一 tag 下有 PASS 的 smoke.json；V02 运行还要求三图那一行成功。

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase13_compare.py smoke --server-config $SERVER_CFG --tag main
```

请把 `results/phase13/main/smoke.json` 发给我，用来修正下面的时间和显存估计。三图显存只以这次 smoke 实测为准。

## Step 4：Stage A 正式运行（服务器）

每次调用都写入缓存，键为（图像 ID、含知识卡的完整提示、模型指纹、解码参数），所以 C02 与 C03 不会互相复用。中断后重跑同一条命令即可续跑；失败的调用不写缓存，重跑时自动重试。

**Stage A，V01，三种模式一起（837 次调用）：**

```bash
cd $REPO/SurgIR_Bench && mkdir -p logs && CUDA_VISIBLE_DEVICES=$GPU nohup $PY scripts/run_phase13_compare.py run --server-config $SERVER_CFG --tag main --stage A --views V01 --modes C01,C02,C03 > logs/phase13_A_V01.log 2>&1 &
```

**按模式单独运行。** 调用数：C01 277（跳过没有知识的候选），C02 280，C03 280。

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase13_compare.py run --server-config $SERVER_CFG --tag main --stage A --views V01 --modes C02 2>&1 | tee -a logs/phase13_A_V01_C02.log
```

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase13_compare.py run --server-config $SERVER_CFG --tag main --stage A --views V01 --modes C03 2>&1 | tee -a logs/phase13_A_V01_C03.log
```

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_phase13_compare.py run --server-config $SERVER_CFG --tag main --stage A --views V01 --modes C01 2>&1 | tee -a logs/phase13_A_V01_C01.log
```

**对照（200 次调用）：** 固定 4 题 × 10 个候选 × 5 种对照：
- 查询图置灰：C02、C03 各一种；
- 查询图打乱：C03；
- 参考图替换：C03；
- 知识替换：C03。

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU nohup $PY scripts/run_phase13_compare.py run --server-config $SERVER_CFG --tag main --stage A --modes "" --controls > logs/phase13_A_controls.log 2>&1 &
```

**查看实时日志、GPU 和运行状态：**

```bash
tail -f $REPO/SurgIR_Bench/logs/phase13_A_V01.log
```

```bash
watch -n 30 nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
```

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py status --tag main
```

`status` 中每个 `A/V01/C0x` 都应显示 complete 为 true，parse_failures、truncated 和 inference_errors 都应为 0。

**续跑或重跑失败的调用：** 重新执行同一条 run 命令即可。

## Step 5：同步回 Mac 并评价（Mac）

**1. 同步结果：**

```bash
cd $MAC_BENCH && mkdir -p results/phase13/main && rsync -av $SERVER:$REPO/SurgIR_Bench/results/phase13/main/ results/phase13/main/
```

**2. 证据打分与重排（S01 / S02，R01 / R02，方法 M00–M07 和 A01–A03）：**

```bash
cd $MAC_BENCH && $MAC_PY scripts/phase13_score.py --results results/phase13/main --views V01
```

**3. 评价：**

```bash
cd $MAC_BENCH && $MAC_PY scripts/eval_phase13.py --results results/phase13/main --views V01 --review11a2 reports/phase11a2_multiview_review_P03_F.json reports/phase11a2_multiview_review_P05_F.json
```

**4. 本地案例页（含数据集图、参考图和 GT，不提交）：**

```bash
cd $MAC_BENCH && $MAC_PY scripts/phase13_cases_html.py --results results/phase13/main --view V01 --stage A
```

## Step 6：之后的运行（看过 Stage A 结果、由你决定后再跑）

**Stage A，V02（TopCam + SideView）：** 837 次调用，候选和参考图都与 V01 相同；需要 smoke 中三图那一行成功。

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU nohup $PY scripts/run_phase13_compare.py run --server-config $SERVER_CFG --tag main --stage A --views V02 --modes C01,C02,C03 > logs/phase13_A_V02.log 2>&1 &
```

**Stage B，完整 dev_v2，V01：** 共 2,772 个任务，其中 12 道 dev 题已在 Stage A 中跑过，新调用 2,414 次。先做 Step 2 中 Stage B 的预检和参考图同步。

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py preflight --server-config $SERVER_CFG --tag main --stage B --views V01
```

```bash
cd $REPO/SurgIR_Bench && CUDA_VISIBLE_DEVICES=$GPU nohup $PY scripts/run_phase13_compare.py run --server-config $SERVER_CFG --tag main --stage B --views V01 --modes C01,C02,C03 > logs/phase13_B_V01.log 2>&1 &
```

在 Mac 上评价时，加上 `--views V01,V02` 即可同时报告两种视觉设置。Stage B 只有全部 124 条记录都有调用时才会评价，否则报告为未完成。

**Stage C 和 test_v2 / HOSPI：** 本阶段不运行。runner 拒绝 Stage C，除非加 `--allow-stage-c`。

## 规模与资源

**规模：**
- Stage A：28 条记录、28 张 TopCam、每题 10 个候选；用到 38 张参考图。
- 69 个候选类型都有知识卡，其中 9 个没有可视知识，这 9 个跳过 C01。

**调用数和时间估计：**
- 估算方法：调用数 × 假定输出 token 数（C01 450，C02 / C03 550）× Phase 12 实测解码速度（0.039 秒 / token，单图，A100）。
- 多图的预填充开销没有实测，以 smoke 为准。

| 运行 | 调用数 | 估计小时 |
|---|---|---|
| Stage A V01（C01 / C02 / C03） | 277 / 280 / 280 = 837 | 1.4 / 1.7 / 1.7 = 4.7 |
| Stage A 对照 | 200 | 1.2 |
| Stage A V02 | 837 | 4.7（另加三图预填充） |
| Stage B V01（新调用） | 2,414 | 约 13.5 |

**GPU：** 11B 的 smoke 中，模型加载后显存约 18 GB；多图会更高。具体以本轮 smoke 的逐调用峰值为准，建议至少留出 24 GB 空闲显存。

**磁盘：**
- `results/phase13/<tag>/compare.jsonl`：每次调用约 5–10 KB，Stage A 共几 MB；
- `retrieval/phase13/cache/qwen/`：同量级。

## 输出位置

- **服务器：**
  - `results/phase13/main/{preflight,smoke,run_meta,status}.json`
  - `results/phase13/main/compare.jsonl`
  - `logs/phase13_*.log`
- **Mac：**
  - 打分与排序：`results/phase13/main/score/<view>/`
  - 公开汇总：`../reports/phase13_results.{json,md}`
  - 只在本地：`reports/phase13_results_local.json`、`reports/phase13_cases.html`
