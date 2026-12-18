# Phase 11A.2 / 11B 服务器运行手册（KAVE 机制试点）

本手册只使用本分支实际提交的脚本和参数：
- `scripts/run_phase11b.py`、`scripts/eval_phase11b.py`、`scripts/eval_phase11a2_visibility.py`、`scripts/phase11b_cases_html.py`；
- 协议见 `SurgIR_Bench/docs/phase11b_protocol.md`。

> **开始服务器推理之前**，必须先在 Mac 上完成 11A.2 新增视觉审查，并提交可见性结果（第 4.0 步）。
> 本轮不运行完整 test_v2，不运行 HOSPI，不训练。

## 0. 变量（每个新 shell 先设置一次）

提交到 Git 的手册不写机器上的绝对路径。填好真实路径的版本只在 Mac 本地：`SurgIR_Bench/reports/phase11_server_runbook_local.md`（不提交）。

| 变量 | 含义 | 说明 |
|---|---|---|
| `SERVER` | SSH 登录目标（Mac 上用） | **需要填写**，例如 `user@<IP>`；端口不是 22 时在 ssh / scp / rsync 中加 `-p` / `-P` / `-e "ssh -p 端口"` |
| `REPO` | 服务器上的仓库根目录（两边都用） | 新服务器部署时的克隆位置 |
| `GPU` | 使用的 GPU 编号（服务器上用） | **需要填写**：先用 `nvidia-smi` 看哪张卡空闲 |
| `MAC_WT` / `MAC_BENCH` | 本分支在 Mac 上的 worktree / 其中的 `SurgIR_Bench` | |
| `MAC_PY` | Mac 上项目的 Python | |
| 服务器配置 | `configs/e4new_qwen35_9b_local.server.yaml` | 已在新服务器建好；`model.model_path` 和 `dataset.root` 都从这里读取 |

**服务器：**

```bash
export REPO=<服务器仓库根目录> GPU=<GPU 编号>
```

**Mac：**

```bash
export SERVER=<user@IP> REPO=<服务器仓库根目录> MAC_WT=<本分支 worktree> MAC_BENCH=<本分支 worktree>/SurgIR_Bench MAC_PY=<项目 Python>
```

下面的服务器命令都在 `$REPO/SurgIR_Bench` 下执行，并已激活 `.venv`。

## Step 1：同步代码

分支 `research/phase11b-kave`。代码提交 `e821ab6`（协议、配置、代码、测试，先于任何推理）；分支最终提交以 `origin/research/phase11b-kave` 为准。

**服务器：**

```bash
cd $REPO
```
```bash
git status --short
```

只允许出现未跟踪的数据目录（git 已忽略的不会显示）。如果有被修改的已跟踪文件，先停下来处理，不要使用 `reset --hard`、`stash` 或 `checkout -- .`。

```bash
git fetch origin
```
```bash
git checkout research/phase11b-kave
```
```bash
git pull --ff-only
```
```bash
git rev-parse HEAD
```

**Mac（比较两边是否一致）：**

```bash
git -C $MAC_WT rev-parse origin/research/phase11b-kave
```

- 两边输出的 commit 应相同。
- `git checkout` 不会删除未跟踪文件：服务器上的 `configs/*.server.yaml`、数据目录和 `results/` 都保留。
- 如果 checkout 因本地修改被拒绝，说明有冲突，停下来处理，不要强制。

## Step 2：服务器环境与数据

```bash
cd $REPO/SurgIR_Bench && source .venv/bin/activate
```
```bash
python -c "import sys, torch, torchvision, transformers, accelerate, scipy; print(sys.executable); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU', torch.cuda.is_available()); print('torchvision', torchvision.__version__, 'transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'scipy', scipy.__version__)"
```

- 应为 `.venv` 中的 Python；torch 2.15.0、transformers 5.24.1、accelerate 1.16.0、torchvision 0.29.2+cu132。
- 这些版本与新服务器部署时对齐的版本相同。如果不一致，先停下。

```bash
python scripts/check_environment.py --config configs/e4new_qwen35_9b_local.server.yaml
```
```bash
grep -nE "model_path|root:" configs/e4new_qwen35_9b_local.server.yaml
```
```bash
nvidia-smi
```
```bash
df -h $REPO
```

**需要从 Mac 同步的只有一个文件：** 推理清单 `retrieval/phase11b/inference_manifest.json`。
- 它不含答案字段，只有各题的图像路径、sha256、裁剪框和 F-T02 顺序。
- KB v1.2 已随代码提交。图像已在服务器上；裁剪在服务器上按清单中的框从原图重新生成，并核对像素哈希。
- 不需要同步审查文件、答案键或页面。

**Mac：**

```bash
cd $MAC_BENCH
```
```bash
ssh "$SERVER" "mkdir -p $REPO/SurgIR_Bench/retrieval/phase11b"
```
```bash
scp retrieval/phase11b/inference_manifest.json "$SERVER:$REPO/SurgIR_Bench/retrieval/phase11b/"
```
```bash
shasum -a 256 retrieval/phase11b/inference_manifest.json
```

**服务器：** 结果应与 Mac 上的 sha256 相同。

```bash
sha256sum retrieval/phase11b/inference_manifest.json
```

注意：推理清单绑定 `configs/phase11b.yaml` 的 sha256。如果以后修改配置并重新生成清单，必须重新同步。

## Step 3：预检和 smoke test

**预检**（不加载模型）：

```bash
python scripts/run_phase11b.py preflight --server-config configs/e4new_qwen35_9b_local.server.yaml --tag main
```

- **正常：** 每一行都是 `[OK ]`，最后一行 `PASS`，结果在 `results/phase11b/main/preflight.json`。
- **检查项：**
  - 清单不含答案；
  - KB v1.2 哈希等于清单；
  - 配置 sha256、prompt / 解析器版本等于清单；
  - 28 题；
  - 每张 TopCam / SideView 存在且 sha256 一致，SideView 配对合法，原始像素裁剪可以复现；
  - 有 F-T02 顺序，磁盘至少 5 GB；
  - 模型目录存在（打印 `config_sha256`，应为 `d0883072e018…`），CUDA 可用。
- **常见失败：**

  | 失败项 | 处理 |
  |---|---|
  | `config sha256 = manifest` | 服务器代码与生成清单时的配置不同：确认 Step 1 的 commit，并重新同步清单 |
  | `images … reproduce` | `dataset.root` 指错，或图像文件不同：检查 Step 2 的 grep 输出 |
  | `CUDA available` | 环境或驱动问题：回到 Step 2 |

**smoke test**（加载 Qwen，2 道题，各 5 次真实调用）：
- 单图判别；
- TopCam + 裁剪 + 对比知识；
- TopCam + SideView；
- 三图（TopCam + 裁剪 + SideView）；
- 观察 JSON。

```bash
CUDA_VISIBLE_DEVICES=$GPU python scripts/run_phase11b.py smoke --server-config configs/e4new_qwen35_9b_local.server.yaml --tag main
```

- **正常：** 每行 `status=success`，最后显示 `smoke: PASS`，并给出新调用数、耗时和 GPU 峰值显存，结果在 `results/phase11b/main/smoke.json`。
- **通过规则：** 所有调用成功，最多 1 条响应无法解析。
- **FAIL 时：** 看 `smoke.json` 中每行的 `response_head`、`finish_reason`（`length` 表示输出被截断）和 `model_input_resolution`。不要修改 prompt 后继续，先把 smoke.json 发回 Mac 分析。
- **记录两项实测值：** 每次调用的 `latency_ms`（用于修正耗时估计）和 `gpu.peak_allocated_mb`（三图调用的显存峰值）。
- smoke 的调用会写入缓存，正式运行时直接复用。

## Step 4：运行 Phase 11B

### 4.0 前置条件（Mac，必须在服务器正式运行之前完成）

1. 在 Mac 上打开 `reports/phase11a2_multiview_review_P03.html` 和 `reports/phase11a2_multiview_review_P05.html`。
   - 两个文件在 Mac 工作目录下，不提交；
   - 文件较大（约 41 MB / 55 MB），用 Chrome 直接打开。
2. 每题依次完成 E02 → E03 → E04，填写审查者，导出两个 JSON（`phase11a2_multiview_review_P03.json`、`..._P05.json`）。
3. 计算可见性指标，冻结人工可见子集：

```bash
cd $MAC_BENCH
```
```bash
$MAC_PY scripts/eval_phase11a2_visibility.py --review <P03 导出 JSON> <P05 导出 JSON>
```

4. 提交 `reports/phase11a2_visibility.json` 和 `.md`，推送。导出的 JSON 保留在本地。

### 4.1 运行全部方法

使用 tmux，防止 SSH 断开中断运行：

```bash
tmux new -s p11b
```
```bash
cd $REPO/SurgIR_Bench && source .venv/bin/activate && mkdir -p logs
```
```bash
CUDA_VISIBLE_DEVICES=$GPU python scripts/run_phase11b.py run --server-config configs/e4new_qwen35_9b_local.server.yaml --tag main 2>&1 | tee -a logs/phase11b_main.log
```

- 顺序固定为 AO1 → AO4 → B01 → B07 → B08 → R08（`configs/phase11b.yaml` 的 `run_order`）：
  - B08 复用 AO1–AO3 的调用；
  - R08 需要 B08 的结果。
- 离开 tmux：`Ctrl-b d`；回到 tmux：

```bash
tmux attach -t p11b
```

不进入 tmux，只看日志：

```bash
tail -f $REPO/SurgIR_Bench/logs/phase11b_main.log
```

### 4.2 单独运行某个方法 / 知识对照 / replay

```bash
CUDA_VISIBLE_DEVICES=$GPU python scripts/run_phase11b.py run --server-config configs/e4new_qwen35_9b_local.server.yaml --tag main --methods B03
```
```bash
CUDA_VISIBLE_DEVICES=$GPU python scripts/run_phase11b.py run --server-config configs/e4new_qwen35_9b_local.server.yaml --tag main --methods B04,B05,B06,B07
```
```bash
CUDA_VISIBLE_DEVICES=$GPU python scripts/run_phase11b.py run --server-config configs/e4new_qwen35_9b_local.server.yaml --tag main --methods AO1,AO2,AO3,AO4
```
```bash
CUDA_VISIBLE_DEVICES=$GPU python scripts/run_phase11b.py run --server-config configs/e4new_qwen35_9b_local.server.yaml --tag main --methods B08,R08
```

- 知识对照是同一图像输入下的成对方法：B01 / B02 / B03、B04 / B05、B06 / B07。
- matched-input replay 是 R08，必须先有 `B08.jsonl`。
- 只跑几道题（调试用）：加 `--items V005,V079`。
  - 它会覆盖该方法的结果文件，只保留这几题。
  - 正式结果前要不带 `--items` 重跑一次（已有调用全部命中缓存）。

### 4.3 断点续跑、失败重跑、缓存

- **断点续跑和失败重跑：** 重新执行同一条 `run` 命令即可。
  - 已完成的调用都是缓存命中，不会重复调用模型；
  - 推理错误（如 OOM）不写入缓存，会被重新调用；
  - 无法解析的响应已缓存，**不会重新提问**（协议规定），只在统计里记为解析失败。
- **缓存目录：** `retrieval/phase11b/cache/`。键 = 送入的图像 id + prompt sha256 + 模型指纹 + 解码设置；不同方法的相同请求只调用一次。
- **完成情况检查：**

```bash
python scripts/run_phase11b.py status --tag main
```

  - 每个方法应为 `complete`：AO1–AO4 和 B08 各 28 行，B01–B07 和 R08 各 56 行，错误 0；
  - 最后一行 `13 / 13 methods complete`，退出码 0。
- **更换模型、依赖版本或配置：** 必须使用新的 `--tag`。`run` 发现指纹或配置与已有 `run_meta.json` 不同时会拒绝运行。
- **GPU 与批量：** 用 `CUDA_VISIBLE_DEVICES` 选卡。batch 固定为 1，不提供批量参数，因为批量会改变 greedy 输出；并行只能按方法分到不同 GPU 上。不建议这样做：两张卡的结果不能混用同一个 tag。

### 4.4 调用量、耗时、显存（估计，以 smoke 实测为准）

| 部分 | 新调用上限 |
|---|---|
| AO1–AO4 | 112 |
| B01–B07 | 392 |
| B08 | 0（复用 AO1–AO3） |
| R08 | ≤ 56 |
| **合计** | **≤ 570**（含 smoke） |

- **耗时：** 按旧 A100 单图 6.0–13.3 s / 次，多图和观察调用按比例增加，约 **1.3–3.0 GPU 小时**。新服务器的 GPU 不同，请用 smoke 的 `latency_ms` 重新换算。
- **显存：** 旧服务器单图调用峰值约 18 GB。三图调用没有实测，不作保证，以 smoke 的 `peak_allocated_mb` 为准；建议可用显存 ≥ 40 GB。
- **磁盘：** 缓存和结果约几十 MB。

## Step 5：评价与同步结果

**服务器：** 结果在 `results/phase11b/main/`，包括：
- `preflight.json`、`smoke.json`、`run_meta.json`（模型指纹、配置 / 清单 / KB 哈希、git、GPU）、`status.json`；
- 每个方法一个 `<方法>.jsonl`：原始响应、解析结果、每次调用的缓存键、耗时和输入；B08 另有每一步的证据、验证和最终决定。

**同步回 Mac**（只同步结果目录；缓存可选）：

```bash
cd $MAC_BENCH && mkdir -p results/phase11b/main
```
```bash
rsync -av "$SERVER:$REPO/SurgIR_Bench/results/phase11b/main/" results/phase11b/main/
```
```bash
$MAC_PY scripts/run_phase11b.py status --tag main
```

**Mac：评价**（唯一读取答案键的步骤）、结果表、UNKNOWN 分析、案例页面：

```bash
$MAC_PY scripts/eval_phase11b.py --results results/phase11b/main --review11a2 <P03 导出 JSON> <P05 导出 JSON>
```
```bash
$MAC_PY scripts/phase11b_cases_html.py --results results/phase11b/main
```

**评价输出：**
- `../reports/phase11b_results.json` 和 `.md`：
  - 每个方法的主指标（两种顺序都正确）、每种顺序准确率、顺序一致率、覆盖率、UNKNOWN 比例、回退后的准确率、Macro-F1；
  - B08 的证据决定率 / 回退率 / 裁剪与 SideView 调用率 / 每题调用与耗时；
  - AO 的属性覆盖率与人工一致率、UNKNOWN 原因分组；
  - 子集表、按文件夹的 bootstrap 区间，以及主要比较（精确 McNemar + Holm）；
  - `visibility_frozen_before_run` 必须为 `true`。
- `reports/phase11b_results_local.json`：逐题结果，含答案键，只在本地。
- `reports/phase11b_cases.html`：案例页面，含图像和 GT，只在本地。

**可以提交：**
- `reports/phase11b_results.{json,md}`、`reports/phase11a2_visibility.{json,md}`；
- 之后的实验注册条目。

**只保存在本地**（大多已被 git 忽略）：
- `SurgIR_Bench/results/`、`SurgIR_Bench/retrieval/phase11b/`（清单、裁剪、缓存）；
- `SurgIR_Bench/reports/`（审查页面、案例页面、逐题结果、审查导出）；
- 研究者的审查 JSON 文件。
