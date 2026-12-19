# Phase 13 修订 S1：用 SGLang 运行同一个 Qwen3.5-9B

登记于 2026-12-19。登记时还没有任何 SGLang 输出；HF 的 Stage A V01 正在服务器上运行，本修订不改变它。

配置：`configs/phase13_sglang.yaml`。代码：
- `src/surgir_bench/models/sglang_client.py`
- `scripts/run_phase13_compare.py`（backend sglang、`--workers`、smoke 中的批次一致性检查）
- `scripts/phase13_backend_parity.py`

运行手册：`../reports/phase13_sglang_runbook.md`。

## 1. 原因

- 冻结协议用 HF transformers 的 `generate()`，一次只处理一个请求。
- smoke 实测解码约 0.038 秒 / 输出 token，单次调用 21–36 秒，A100 80 GB 只用了约 19 GB。
- 按这个速度，Stage A V02 约 7–8 小时，Stage B V01 约 17 小时。
- SGLang 把同时到达的请求合并成批计算，可以提高吞吐量。

## 2. 不变的部分

`configs/phase13.yaml` 不改：它的 sha256 记录在清单和 HF 的 `run_meta.json` 中。下列内容全部沿用：

- **模型：** 同一个本地 checkpoint 文件夹，按 config.json 和权重索引的哈希核对。
- **清单：** 候选、每个候选的参考图、匿名知识卡、对照计划。
- **提示与解析：** 提示 `ccem_compare_v1`，解析器 `ccem_parse_v1`。
- **图像：** 原始像素，以无损 PNG 发送；与 HF 交给处理器的像素逐位相同。
- **解码：** 贪心，`max_new_tokens` 1024，thinking 关闭。
- **之后的所有步骤：** 关系采用规则、一致性、打分、重排、方法、评价和指标。

## 3. 改变的部分

| 项 | HF（冻结协议） | SGLang（S1） |
|---|---|---|
| 推理 | transformers `generate()` | 本机 SGLang 服务（OpenAI 兼容接口，只监听 127.0.0.1） |
| 采样参数 | `do_sample: false` | 每个请求显式发送 temperature 0、top_p 1、top_k 1 |
| 并发 | 1 | 默认 16 个请求同时在途（`--workers` 可改） |
| 服务端参数 | — | 必须关闭 radix cache；建议开启 `--enable-deterministic-inference`，dtype 用 bfloat16 |
| 缓存 | `retrieval/phase13/cache/qwen` | `retrieval/phase13/cache/sglang` |
| tag | `main` | `sgl` |
| 显存记录 | 每次调用的实测峰值 | nvidia-smi 读数（SGLang 预分配显存，不代表模型所需） |

采样参数必须显式发送：请求里缺少的采样参数，SGLang 会用模型 `generation_config.json` 里的默认值补上，结果会变成随机采样。

radix cache 必须关闭：否则一个请求能否复用前缀缓存取决于之前发过哪些请求。这会让结果依赖请求顺序。

## 4. 门槛（在看到任何 SGLang 结果之前登记）

**G1：smoke。**
- 与 HF 相同的 4 次调用都成功、都能解析、都没有被截断。
- 批次一致性：
  - 每个请求先单独发一次；
  - 再发 3 份副本，和 12 个其他 Stage A 请求同时发送；
  - 12 份副本都必须与单独发送时的回答逐字相同。

**G2：一致性对比。** 在 Stage A V01（含对照）上比较 `sgl` 与 `main`，由 `scripts/phase13_backend_parity.py` 计算：
- 所有任务在两个后端都成功；
- 输入 token 数 100% 相同。这说明提示文本、聊天模板和图像分辨率一致；
- SGLang 的解析失败数不超过 HF 的数目加调用数的 1%，截断数同样如此。

**只描述、不作门槛：**
- 回答逐字相同的比例；
- 逐属性的一致率：查询观察、参考观察、模型给出的关系、打分采用的关系；
- 采用关系的混淆表；
- 各方法 top-1 在两个后端之间的一致率（不用标签）；
- 两个后端各自的识别指标。

不要求回答逐字相同。换后端后，算子和数值精度不同，贪心输出也会变。仓库已有记录：仅更换 transformers 版本，就有 3/30 个 dev 样本的输出改变。

## 5. 判定与使用规则

- **G1 不通过：** 不用 SGLang 跑正式任务。可以换服务端参数后重新 smoke，例如换注意力后端。每次尝试都保留记录，换参数就换 tag。
- **G1 通过、G2 不通过：** SGLang 的 Stage A 结果只作为后端敏感性记录，后续仍用 HF。
- **G1、G2 都通过：** Stage A V02 和 Stage B 是否改用 SGLang，由用户决定。若改用：
  - 该阶段所有方法和对比的调用都来自 SGLang（tag `sgl`），不与 HF 的调用混合；
  - Stage A 的冻结结果仍以 HF（tag `main`）为准，SGLang 的 Stage A 结果作为后端敏感性分析一并报告；
  - Stage B 结果注明后端。SGLang 下的 Stage B 复用 SGLang 的 Stage A 调用，不复用 HF 缓存。
- **任何阶段：** 一组对比的两侧不能来自不同后端。不根据一致性对比的结果修改提示、知识或规则，也不用 SGLang 结果改写 HF 的结论。

## 6. 记录

- **`run_meta.json`：**
  - backend、workers；
  - 修订号和 `configs/phase13_sglang.yaml` 的哈希；
  - 服务端信息：版本和参数，密钥类字段已遮蔽。
- **模型指纹：**
  - checkpoint 哈希；
  - 显式采样参数和图像编码；
  - SGLang 版本，以及会影响贪心输出的服务端参数。

  指纹不同时，runner 拒绝在同一 tag 下续跑或 smoke。
- **注册表：** 每条结果注明后端。

## 7. 已知限制

- SGLang 不返回模型实际处理的图像分辨率，所以用输入 token 数相等来间接核对。
- 两个后端统计输出 token 的方式可能不同，输出 token 数只作描述。
- 确定性模式在 Qwen3.5（含线性注意力层）和 A100 上是否完全有效，以 smoke 的批次一致性检查为准。
