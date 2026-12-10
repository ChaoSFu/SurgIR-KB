# Phase 10A：SigLIP2 编码器审计（Stage 10A.0）

结果来自 `SurgIR_Bench/scripts/phase10a_audit.py` 的实际运行（transformers 5.24.1，torch 2.15.0，Apple MPS），不是根据文档推断的。

## 1. Checkpoint 与预处理

| 项目 | 实测 |
|---|---|
| 模型 | `google/siglip2-base-patch16-384`，revision `f775b65a79762255128c981547af89addcfe0f88`，transformers `SiglipModel` |
| 权重 | `model.safetensors`，sha256 `ed72c0ace85020ae610fc817c2538b9cae5a477b012a50859c60af5b3ad30857` |
| 处理器 | `SiglipImageProcessor`：直接缩放到 384 × 384（双线性），不保持长宽比，不填充，不裁剪；像素乘 1/255，均值和标准差均为 0.5 |
| 视觉塔 | ViT-B：12 层，12 个头，768 维；Patch 16 像素；原生 24 × 24 网格 |
| 位置编码 | 可学习的绝对位置编码（576 个），没有 class token |
| 全局池化 | `SiglipMultiheadAttentionPoolingHead`（MAP）：一个可学习的 probe 对全部 Patch token 做注意力，再接 LayerNorm 和 MLP 残差 |
| 投影层 | 视觉侧没有单独的投影层；`get_image_features` 返回 `pooler_output` |
| L2 归一化 | 在 `SigLIP2Encoder.encode_images` 中对 pooled 特征做 |
| 缓存 | R12b 参考缓存为 1492 × 768（373 张参考图 × 4 个旋转角，旋转角在内层）；查询缓存按 view 分开 |

**长宽比：** 参考图的长宽比差别很大，例如 52 × 358 的线图会被横向拉伸约 7 倍。全局与局部两条路径都使用相同的冻结预处理，因此这一点不构成两者的差异，但会影响 Patch 的几何形状。

## 2. 空间 token

| 检查 | 结果 |
|---|---|
| 接口 | `model.vision_model(pixel_values)` 同时返回 `last_hidden_state` 和 `pooler_output` |
| 形状 | 32 张图得到 [32, 576, 768]，与 24 × 24 网格一致 |
| 特殊 token | 0 个（token 数正好等于 24 × 24） |
| 填充 token | 0 个；处理器不填充，所有 token 都覆盖图像内容，有效 Patch mask 全为真 |
| token 顺序 | 只给 (5, 17) 号 Patch 的像素加扰动，patch embedding 中只有 token 137（5 × 24 + 17）改变，即行优先排列 |
| 像素对应 | 网格中 (i, j) 号 token 对应模型输入的 [16i, 16i+16) × [16j, 16j+16)，也就是原图中的矩形：行 [i·H/24, (i+1)·H/24)，列 [j·W/24, (j+1)·W/24) |
| 选用的层 | 最后一层（第 12 层）`last_hidden_state`，即 post_layernorm 之后的输出；每个 token 单独 L2 归一化；不搜索其他层 |
| 池化头 | 不作用到单个 token 上 |

## 3. 全局特征一致性

| 检查 | 结果 |
|---|---|
| 原有路径 `encode_images` 重新编码 8 张参考图 × 4 个旋转角 | 与冻结缓存的最大差 0.0（逐位一致） |
| 新 Patch 路径的 pooled，参考图 | 最大差 9.2e-7（批大小 8 与 16 的浮点差异） |
| 新 Patch 路径的 pooled，4 条 dev 记录的 8 张查询图 | 最大差 5.4e-7 |
| 用新路径的查询向量重算 4 条记录的 R12b | 排序不变 |
| 用新路径的 32 个参考向量替换冻结向量，重算 124 条记录 | R12b 和 R14 的排序都不变 |

原有的全局生成流程和全局缓存都没有修改（缓存只读）。

## 4. 高分辨率

| 项目 | 结果 |
|---|---|
| 位置编码插值 | 支持：`SiglipVisionEmbeddings.interpolate_pos_encoding`，对 24 × 24 网格做双三次插值 |
| 动态 Patch 网格 | 支持：Conv2d 的 patch embedding，步长 16 |
| attention mask | 不需要：方形缩放，没有填充，所有 token 都有效 |
| 高分辨率全局池化 | MAP 头可以作用于任意数量的 token |
| 恒等检查 | 384 下开启插值与不开启，`last_hidden_state` 完全相同（差值 0.0） |
| 768 前向 | [N, 2304, 768]，pooled 有限；与 384 全局特征的余弦为 0.94–0.98（8 张参考图） |
| 判定 | **FEASIBLE**，但该 checkpoint 只在 384 下训练过，768 属于对已有接口的分布外使用。不更换 checkpoint，不引入其他参数 |

## 5. 资源（smoke 估计）

| 项目 | 原生 384 | 768 |
|---|---|---|
| 每张图的 token | 576 | 2,304 |
| 编码时间（每张图，MPS） | 0.038 s | 0.111 s |
| 参考 token 缓存（1,492 张，fp32） | 2.46 GiB | 9.83 GiB |
| 匹配时间（每个查询–参考对，分块，MPS，随机特征） | 0.12 ms | 1.5 ms |

**存储策略**
- 原生参考 token 以 fp32 缓存，供复用和可视化。
- 768 的参考 token 不落盘，逐块编码后立即匹配；逐块保存匹配分数，以支持断点续跑。
- 两者都不降低计算精度：fp32 特征，fp32 相似度。
