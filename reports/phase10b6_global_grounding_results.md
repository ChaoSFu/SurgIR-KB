# Phase 10B.6 Track A：语义整体定位（第一步：运行准备，尚无评价结果）

> **性质：** DIAGNOSTIC，dev_v2 TopCam-only。
>
> **状态：** 第一步完成：缓存审计、代码和测试、GT-free 的基线复现。还没有新的 Qwen 调用，也没有读取 Track A 的 GT，所以这里没有任何准确率数字。
>
> **提交顺序：** 协议和缓存审计 fc1f44c、代码 363893b，都早于任何新的 Qwen 调用和任何读取 GT 的评价。

## 1. 缓存审计（GT-free）

| 项目 | 结果 |
|---|---|
| 历史特征与本协议预处理是否一致（按框裁剪，直接缩放到 384） | 一致。原始查询、R03 查询（pooled 和 tokens）、原始参考图（4 个角度）、R03 参考图重新编码后，最大差为 0 到 1e-6 |
| R12b 参考特征与 P00 参考 pooled | 相同（最大差 1.2e-6） |
| 94 张 TopCam 查询图的尺寸 | 全部 1000×1000。A1 归一化不改变图像，缓存键就是文件 sha256 |
| 已有的 A1 定位缓存 | 30 张（10B.4 pilot 的全部查询图） |
| 需要在服务器上新推理 | 64 张 |
| 查询图清单 | `retrieval/phase10b6_dev_v2/grounding/query_manifest.json`，T00–T93，sha256 `0432952259c3f924…`；只有路径和 sha256，不含类别 |
| 参考图扩展门槛 G2（GT-free） | 30 张 pilot 参考图中，Qwen 器械框面积 < 90% 的比例为 0.333（≥ 0.20，满足）；面积比中位数 0.998 |
| 373 张参考图的 R03 ROI | 278 张回退为整幅图 |

## 2. GT-free 基线复现（`run_phase10b6_trackA.py baselines`）

| 检查 | 结果 |
|---|---|
| A00（原始 Q + 原始 R，pooled）= 冻结的 R12b I2I 排名 | 逐条相同 |
| F-T02 = RRF(A00, T02, k = 60) = 冻结的 B04 | 逐条相同 |
| A01（R03 Q + 原始 R，pooled）= 10B.2 B06 类型分数 | 相同（≤ 1e-6） |
| A05r（R03 Q + 原始 R，S00）= 10B.2 B07 类型分数 | 相同（≤ 1e-6） |

已写出的排名（本地 `retrieval/phase10b6_dev_v2/trackA/rankings/`）：A00、A01、A02、A05、A05r、F-T02、F-R03、T10-R03、K00、T02。

## 3. 第二步：服务器运行方式

**服务器上：** 在本分支的 checkout 中运行，使用已有的 Qwen3.5-9B 快照，不下载权重。先把本地的 `query_manifest.json` 同步到服务器 checkout 的同一路径。

```bash
python scripts/run_phase10b4_grounding.py smoke --server-config <server yaml> --out retrieval/phase10b6_dev_v2/grounding --cache <10B.4 共享调用缓存>
```

```bash
python scripts/run_phase10b4_grounding.py pilot --server-config <server yaml> --out retrieval/phase10b6_dev_v2/grounding --cache <10B.4 共享调用缓存> --manifest retrieval/phase10b6_dev_v2/grounding/query_manifest.json
```

- smoke 的 8 次调用全部命中缓存，在新的输出目录中重新生成 `smoke.json`，作为门槛。
- 30 张 pilot 查询图命中缓存，64 张是新调用。每次成功的调用都写入缓存，中断后重跑会接着做。

**Mac 上：** 把 `retrieval/phase10b6_dev_v2/grounding/pilot.json` 同步回来，然后依次运行：

```bash
python scripts/phase10b4_reparse.py --pilot retrieval/phase10b6_dev_v2/grounding/pilot.json --out retrieval/phase10b6_dev_v2/grounding/pilot_parsed_a2.json
```

```bash
python scripts/run_phase10b6_trackA.py qwen
```

```bash
python scripts/eval_phase10b6_trackA.py
```

- `run_phase10b6_trackA.py qwen`：生成 A03、A06、F-Qwen、F-Qwen-S00 和 T10-Qwen，并给出回退率和延迟。
- `eval_phase10b6_trackA.py`：第一次读取 Track A 的 GT，给出主要比较、Holm 校正和参考图门槛 G1。

## 4. 尚未回答的问题（第二步之后回答）

- 问题 1：Qwen 整体定位是否优于 R03？对应 P1（A03 − A01）和 P2（A06 − A05r）。
- 问题 2、3：只做查询图定位是否已经足够，参考图定位是否有额外价值？由门槛 G1 决定是否进入第三步。
- 问题 4：Qwen 定位对 F-T02 最终识别是否有正向贡献？对应 P4（F-Qwen − F-T02），并参考 P3。
