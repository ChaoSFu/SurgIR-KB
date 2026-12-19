# Phase 13 修订 S1：SGLang 运行手册

本手册用 SGLang 服务运行同一个 Qwen3.5-9B，规则见 `SurgIR_Bench/docs/phase13_amendment_sglang.md`。

- **服务器上：** 一个 SGLang 服务进程，加上 Phase 13 的 runner 作为客户端。
- **Mac 上：** 打分、评价，以及与 HF 结果的一致性对比。

除 SGLang 之外的步骤（清单、参考图同步、Mac 端评价）与 `reports/phase13_server_runbook.md` 相同。

按项目规则，手册里不写绝对路径。请先在 shell 中设置下表的变量。填好真实路径的版本在 Mac 本地 `SurgIR_Bench/reports/phase13_sglang_runbook_local.md`，不进 git。

| 变量 | 含义 |
|---|---|
| `REPO` | 服务器上的仓库根目录 |
| `PY` | 服务器上 SurgIR_Bench 现有的 Python 解释器（`$REPO/SurgIR_Bench/.venv/bin/python`），只作客户端，不装 SGLang |
| `SGL_VENV` | SGLang 的虚拟环境目录：Step 2 新建，或用已有的环境（先按 Step 2b 检查）；不要放在仓库里 |
| `MODEL` | Qwen3.5-9B 的本地文件夹，即 HF 服务器配置里的 `model.model_path`（Step 3 用命令读出） |
| `PORT` | SGLang 服务端口，例如 30000；只监听 127.0.0.1 |
| `GPU` | SGLang 服务使用的 GPU 编号，由你指定 |
| `SGL_CFG` | `configs/sglang_qwen35_9b.server.yaml`（Step 3 生成，git 忽略） |
| `SERVER` | ssh 目标，形如 `user@host` |
| `MAC_BENCH` | Mac 上本工作区的 `SurgIR_Bench` 目录 |
| `MAC_PY` | Mac 上的 Python 解释器 |

## Step 0：先等 HF 运行结束

- HF 的 Stage A V01 加对照跑完之前，不要在服务器上 `git pull`。
- 不要在 HF 正在用的 GPU 上启动 SGLang。SGLang 启动时会预分配该 GPU 的大部分显存。
- 新代码不改变 HF 路径：`configs/phase13.yaml` 未改，模型指纹函数未改，抽查的 62 个任务的缓存键与原代码相同。即便如此，也不要在实验进行中更换代码。

用下面的命令确认 HF 已完成：

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py status --tag main
```

## Step 1：同步代码（服务器）

```bash
cd $REPO && git status --short && git fetch origin && git checkout research/phase13-candidate-contrastive-matching && git pull --ff-only && git log -1 --oneline
```

## Step 2：安装 SGLang（服务器，只做一次）

**1. 新建独立的虚拟环境，并安装 SGLang。** SGLang 会安装它自己需要的 torch 版本。所以一定要用新环境，不要装进 `$PY` 所在的环境：那个环境固定了 torch 2.15.0 和 transformers 5.24.1。

这一步会从网络下载软件包，不会下载模型权重：服务直接加载 `$MODEL`。安装命令按 SGLang 官方 README：

```bash
python3 -m venv $SGL_VENV && . $SGL_VENV/bin/activate && pip install --upgrade pip uv && uv pip install --prerelease=allow sglang && deactivate
```

**2. 记录版本，确认 CUDA 可用。** 运行 Qwen3.5 需要支持它的 SGLang 版本，实际版本会自动写进 smoke.json 和模型指纹。

```bash
$SGL_VENV/bin/python -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

## Step 2b：已有 SGLang 环境时，检查它是否可用（服务器）

已有 SGLang 环境时可以不重装。把 `SGL_VENV` 设成那个环境的目录，`$SGL_VENV/bin/python` 应能启动它的 Python；conda 环境也是这个结构。

检查脚本是 `SurgIR_Bench/scripts/phase13_sglang_envcheck.py`。
- 它只用 Python 标准库，不依赖仓库里的其他代码。所以 HF 还在运行时，可以只把这一个文件拷到服务器上先查，不必 `git pull`。`git pull` 之后，也可以直接用仓库里的同一个文件。
- 每次输出一段 JSON。`decision` 为 PASS，表示所有必需项都通过。

**1. 拷贝脚本（Mac）：**

```bash
scp $MAC_BENCH/scripts/phase13_sglang_envcheck.py $SERVER:phase13_sglang_envcheck.py
```

**2. 读出模型路径（服务器）。** 读的是 HF 服务器配置，与 Step 3 读出的相同：

```bash
MODEL=$($PY -c "import yaml; print(yaml.safe_load(open('$REPO/SurgIR_Bench/configs/e4new_qwen35_9b_local.server.yaml'))['model']['model_path'])") && echo $MODEL
```

**3. 环境检查（服务器）。** 不启动服务，也不加载模型。`CUDA_VISIBLE_DEVICES` 设成打算给 SGLang 用的那块 GPU，不碰 HF 正在用的 GPU。

```bash
CUDA_VISIBLE_DEVICES=$GPU $SGL_VENV/bin/python ~/phase13_sglang_envcheck.py env --model $MODEL --bench-python $PY > ~/sglang_envcheck_env.json; cat ~/sglang_envcheck_env.json
```

必需项：
- SGLang 环境与 `$PY` 不是同一个环境；`$PY` 的环境里没有装 sglang，并且有 requests 和 yaml。`$PY` 的环境固定了 HF 用的 torch 和 transformers 版本，sglang 装在里面会改掉它们。
- 装了 sglang，并且 sglang 实现了模型 `config.json` 里的架构（`Qwen3_5ForConditionalGeneration`）。
- 模型文件夹完整：Qwen3.5 多模态配置、权重、processor 配置和聊天模板。
- `launch_server` 支持本手册用到的参数，并且确定性模式支持 flashinfer 或 triton。A100 不能用 fa3，fa3 只支持 Hopper。
- 这个环境的 torch 能看到 GPU。看不到时，常见原因是驱动支持的 CUDA 版本低于这个 torch 编译用的 CUDA 版本，报告里会列出两者。
- 这个环境的 transformers 能读模型的 config 和 processor。SGLang 用它构建 tokenizer 和图像预处理。

报告还列出各 GPU 的显存占用，用来选一块 HF 没在用的 GPU。

**4. 在线检查（服务器，需要一块空闲 GPU）。** 先按 Step 4 启动服务，再运行下面的命令。Step 4 把日志写到 `logs/`，这个目录被 git 忽略，不影响之后的 `git pull`。

```bash
$PY ~/phase13_sglang_envcheck.py live --url http://127.0.0.1:$PORT --model $MODEL > ~/sglang_envcheck_live.json; cat ~/sglang_envcheck_live.json
```

- **必需项：**
  - 服务在线，加载的正是 `$MODEL`，radix cache 已关闭。
  - 服务接受与 runner 完全相同的请求（贪心参数、`top_k`、`chat_template_kwargs`、PNG 图像），并返回 token 计数。
  - thinking 已关闭。
  - 同一请求重复发送，回答相同。
  - 3 份副本与 3 个其他请求同时发送，副本与单独发送时的回答相同。
- **建议项**（不通过只给警告）：确定性模式已开启；dtype 为 bfloat16；注意力后端为 flashinfer 或 triton；没有设置 reasoning parser 或自定义聊天模板；服务报告了版本号。
- 脚本只发送它自己生成的一张渐变色图片，不发送数据集图片。
- 这一步只是预览。门槛 G1 仍以 Step 5 的 smoke 为准，smoke 用真实提示做批次一致性检查。

检查完停止服务：

```bash
kill $(cat $REPO/SurgIR_Bench/logs/sglang_server.pid)
```

请把两个 JSON 都发给我。`env` 不通过时不要用这个环境，按 Step 2 新建一个。

## Step 3：客户端配置（服务器）

从 HF 服务器配置里读出数据集路径和模型路径，生成 SGLang 的客户端配置：

```bash
cd $REPO/SurgIR_Bench && $PY -c "import yaml; s=yaml.safe_load(open('configs/e4new_qwen35_9b_local.server.yaml')); yaml.safe_dump({'dataset': {'root': s['dataset']['root']}, 'model': {'backend': 'sglang', 'name': 'Qwen3.5-9B', 'model_path': s['model']['model_path'], 'base_url': 'http://127.0.0.1:$PORT'}}, open('configs/sglang_qwen35_9b.server.yaml', 'w'), sort_keys=False)" && cat configs/sglang_qwen35_9b.server.yaml
```

```bash
cd $REPO/SurgIR_Bench && MODEL=$($PY -c "import yaml; print(yaml.safe_load(open('configs/sglang_qwen35_9b.server.yaml'))['model']['model_path'])") && SGL_CFG=configs/sglang_qwen35_9b.server.yaml && echo $MODEL
```

## Step 4：启动 SGLang 服务（服务器）

**1. 启动服务。** 参数含义：
- `--disable-radix-cache`：修订 S1 要求。否则结果会依赖请求顺序。
- `--enable-deterministic-inference`：让输出不受同批其他请求影响。
- `--attention-backend flashinfer`：A100 上 SGLang 文档给出的默认注意力后端，也是确定性模式支持的后端之一。
- `--dtype bfloat16`：与 HF 一致。

```bash
cd $REPO/SurgIR_Bench && mkdir -p logs && CUDA_VISIBLE_DEVICES=$GPU nohup $SGL_VENV/bin/python -m sglang.launch_server --model-path $MODEL --host 127.0.0.1 --port $PORT --dtype bfloat16 --attention-backend flashinfer --enable-deterministic-inference --disable-radix-cache > logs/sglang_server.log 2>&1 & echo $! > logs/sglang_server.pid
```

**2. 等服务就绪。** 第一次启动要加载权重、编译 CUDA graph，需要几分钟。服务进程退出时循环会停下并打印 server exited：

```bash
until curl -sf http://127.0.0.1:$PORT/health > /dev/null; do kill -0 $(cat $REPO/SurgIR_Bench/logs/sglang_server.pid) 2>/dev/null || { echo "server exited"; break; }; sleep 10; done; tail -n 20 $REPO/SurgIR_Bench/logs/sglang_server.log
```

**3. 启动失败时，** 先看 `logs/sglang_server.log` 的最后几十行。
- 如果是注意力后端的问题，把 `flashinfer` 换成 `triton` 重启。triton 也是确定性模式支持的后端。
- 如果确定性模式不支持该模型，请把错误信息发给我，不要去掉其他参数后直接正式运行。

## Step 5：预检与 smoke（服务器）

**1. 预检。** 客户端不需要 GPU。除了 HF 预检的各项，还检查：服务在线；服务加载的正是 `model_path`；radix cache 已关闭。

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py preflight --server-config $SGL_CFG --tag sgl --stage A --views V01 --controls
```

**2. smoke（门槛 G1）。**
- 先跑与 HF 相同的 4 次调用。
- 再做批次一致性检查：4 个请求各单独发一次，然后每个各发 3 份副本，与 12 个其他请求同时发送（默认 16 个并发）。
- PASS 的条件：4 次调用都成功、都能解析、都未截断，且 12 份副本都与单独发送时的回答逐字相同。

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py smoke --server-config $SGL_CFG --tag sgl
```

请把 `results/phase13/sgl/smoke.json` 发给我。批次检查那一行会给出 24 个并发请求的总耗时，可以据此估算正式运行的时间。

**3. smoke 不通过时，** 不要正式运行。换参数重启服务后，要换一个新的 tag 再做 smoke，例如 `sgl_triton`。旧 tag 的指纹会拒绝新服务。

## Step 6：Stage A V01 与对照（服务器，用于门槛 G2）

调用数与 HF 相同：837 次加 200 次对照。两段依次运行，默认 16 个并发：

```bash
cd $REPO/SurgIR_Bench && nohup sh -c "$PY scripts/run_phase13_compare.py run --server-config $SGL_CFG --tag sgl --stage A --views V01 --modes C01,C02,C03 && $PY scripts/run_phase13_compare.py run --server-config $SGL_CFG --tag sgl --stage A --modes '' --controls" > logs/phase13_sgl_A_V01_controls.log 2>&1 &
```

```bash
tail -f $REPO/SurgIR_Bench/logs/phase13_sgl_A_V01_controls.log
```

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py status --tag sgl
```

- **完成的标准：** `A/V01/C01`、`C02`、`C03` 都显示 complete，`A/controls` 的 done 为 200，parse_failures、truncated 和 inference_errors 都为 0。
- **中断或失败后：** 重跑同一条命令即可续跑。
- **服务挂掉时：** 连续 10 次推理错误后 runner 会自动停止，不会写出大量错误行。
- **调整并发：** 可以加 `--workers 32`。并发数不进指纹，批次一致性已由 smoke 检查。

**跑完后停止服务：**

```bash
kill $(cat $REPO/SurgIR_Bench/logs/sglang_server.pid)
```

## Step 7：Mac 端评价与一致性对比（门槛 G2）

**1. 同步结果：**

```bash
cd $MAC_BENCH && mkdir -p results/phase13/sgl && rsync -av $SERVER:$REPO/SurgIR_Bench/results/phase13/sgl/ results/phase13/sgl/
```

**2. 打分与评价。** 结果写到单独的文件，不覆盖 HF 的结果。HF（tag main）要先按 `reports/phase13_server_runbook.md` 的 Step 5 完成评价。

```bash
cd $MAC_BENCH && $MAC_PY scripts/phase13_score.py --results results/phase13/sgl --views V01
```

```bash
cd $MAC_BENCH && $MAC_PY scripts/eval_phase13.py --results results/phase13/sgl --views V01 --review11a2 reports/phase11a2_multiview_review_P03_F.json reports/phase11a2_multiview_review_P05_F.json --out-public ../reports/phase13_sgl_results.json --out-local reports/phase13_sgl_results_local.json
```

**3. 一致性对比。**
- 门槛：所有任务成功；输入 token 数 100% 相同；解析失败和截断不超过 HF 加 1%。
- 描述项：回答逐字相同率、逐属性一致率、各方法 top-1 一致率，以及两个后端的识别指标。
- 输出：公开文件只含汇总；逐任务的差异写在 `results/phase13/sgl/parity_local.json`。

```bash
cd $MAC_BENCH && $MAC_PY scripts/phase13_backend_parity.py --a results/phase13/main --b results/phase13/sgl --stage A --views V01 --controls --eval-a ../reports/phase13_results.json --eval-b ../reports/phase13_sgl_results.json
```

## Step 8：之后的运行（G1、G2 都通过，并由你决定后）

**规则：** 命令与 HF 手册 Step 6 相同，只是换成 `--server-config $SGL_CFG --tag sgl`，并去掉 `CUDA_VISIBLE_DEVICES`（GPU 由服务决定）。同一组对比只用一个后端的结果。

**Stage A V02：**

```bash
cd $REPO/SurgIR_Bench && nohup $PY scripts/run_phase13_compare.py run --server-config $SGL_CFG --tag sgl --stage A --views V02 --modes C01,C02,C03 > logs/phase13_sgl_A_V02.log 2>&1 &
```

**Stage B V01：** 先按 HF 手册 Step 2 同步 Stage B 需要的 113 张参考图，再预检、运行：

```bash
cd $REPO/SurgIR_Bench && $PY scripts/run_phase13_compare.py preflight --server-config $SGL_CFG --tag sgl --stage B --views V01
```

```bash
cd $REPO/SurgIR_Bench && nohup $PY scripts/run_phase13_compare.py run --server-config $SGL_CFG --tag sgl --stage B --views V01 --modes C01,C02,C03 > logs/phase13_sgl_B_V01.log 2>&1 &
```

**Stage C 和 test_v2 / HOSPI：** 本阶段不运行。
