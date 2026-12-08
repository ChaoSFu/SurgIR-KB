# Benchmark Phase 1 补充 2：RAR 与 G2D 方法审计（B16、B17）

本文件在任何 B16 / B17 模型调用（含冒烟测试）之前提交。它记录两篇论文与官方代码的逐项审计、SurgIR 上的适配方案，以及论文与代码不一致时采用哪一个实现、为什么。

- 本阶段**不声称完全复现**原论文：任务数据（UFG-SIC 手术器械）、查询方式（双视角）和基础 VLM（Qwen3.5-9B）都与原论文不同。B16 / B17 是“已发表方法在本任务上的适配实现”，只用于 system-level 对照。
- 主方法冻结为 SurgIR（SurgIR-KB + R14 + Top-5 compact candidate knowledge + Qwen3.5-9B，即 B11 / TV2A），不做任何修改。
- 冻结配置：`configs/benchmark_phase1/amendment_2_rar_g2d.yaml`、`rar.yaml`、`g2d.yaml`；提示：`prompts/bp1_rar_rank_icl_v1.yaml`、`prompts/bp1_g2d_verifier_v1.yaml`。协议见 `docs/benchmark_phase1_ufgsic_protocol.md` 第 15 节。

## 1. 上游来源

| 项目 | RAR | G2D |
|---|---|---|
| 论文 | RAR: Retrieving And Ranking Augmented MLLMs for Visual Recognition，IEEE TIP；arXiv 2403.13805**v2**（HTML 版） | G2D: Generative-to-Discriminative Collaborative Inference for Zero-Shot Image Classification，ACM MM 2026；arXiv 2608.26744**v1**（HTML 版）+ 仓库内 `paper/G2D_Supplementary.pdf` |
| 官方代码 | https://github.com/Liuziyu77/RAR | https://github.com/Harzva/G2D |
| 审计的 commit | `cea6dda1e6194ce7d2e779e1c8e867fbd2346ac4`（2025-12-09） | `74a6e9a4c6ffa2417723e02be5b942e61a4397bf`（2026-08-03） |
| 许可证 | Apache-2.0（README 另注：数据 CC BY-NC 4.0，仅限研究） | MIT（另有 `THIRD_PARTY_NOTICES.md`，未附带第三方权重与数据） |
| 读过的文件 | `Few_shot/build_memory.ipynb`、`Few_shot/retrieve_and_rerank.py`、`Fine-Grained_Visual_Recognition/build_memory.ipynb`、`retrieve_test.ipynb`、`finetune/build_finetuning_data.ipynb`、`finetune/classnames_rerank.json`、`CLIP-Cls/eval.py`、README | `qwen3vl/v5_adaptive_eval_qwen35.py`、`qwen3vl/v5_adaptive_eval.py`、`qwen3vl/dclip_topk_gen.py`、`qwen3vl/run_qwen35_9b_correct8_master.sh`、`run_qwen35_9b_8datasets_master.sh`、`experiments/four_dataset_ablation_gpu23/*.sh`、`qwen_configs/*.yaml`、`docs/protocol_transparency.md`、`docs/mechanism_positioning.md`、补充材料 B.1 / B.10、Algorithm 1 / 2 |
| 论文章节 | III-B Multimodal Retriever；III-C Inference with Retrieving and Ranking（含 Fine-tuning / In-Context Learning for Ranking）；IV-A Prompt Formats / Implementation Details；IV-C Few-shot；IV-E 消融 | 3.2 G2D Pipeline；3.3 三个机制；3.4 决策规则；3.5 默认配置；4.1 实现细节；4.2.1 评价；Algorithm 1、Algorithm 2 |

不复制第三方代码库：只把用到的少量函数移植到本仓库，并在函数旁标注来源（“official”）。上游代码克隆在本机临时目录，仅用于阅读，不进入 Git。

## 2. 实现前审计（8 项）

| 审计项 | RAR | G2D |
|---|---|---|
| 1. 当前可用代码与许可证 | 仓库可用，Apache-2.0。代码是研究用 notebook / 脚本，路径写死在作者集群上 | 仓库可用，MIT。研究型代码，入口脚本多，含大量消融分支 |
| 2. 是否覆盖主要模块 | 覆盖：记忆库构建（CLIP + faiss HNSW）、CLIP k-NN、排序提示、解析与回退。**缺**：In-Context Learning 版本的代码（官方脚本只调用微调过的 LLaVA）；排序微调训练代码 | 覆盖全部四个机制：CLIP 候选、置信度分流、熵自适应 K、概率注入 + exact / fuzzy / trie 投影；另有 G2D(2θ)、对比式提示、融合、裁剪等本阶段不用的分支 |
| 3. 原始模型与权重 | CLIP ViT-B/16（`clip.load("ViT-B/16")`）；MLLM 为 `llava-v1.5-7b-fgvc-lora`（作者在 FGVC-Aircraft 排序数据上微调；基础 `llava-v1.5-7b` 的调用被注释掉） | CLIP ViT-B/16（`clip.load`）；主结果 Qwen3-VL-8B-Instruct，BF16；另有 Qwen3.5-9B 等生成器的结果与脚本 |
| 4. 原始候选检索逻辑 | 测试图像与记忆库做内积检索（`index.search(e, 100)`），**按实例**取标签，取前 `top_k = 5` 个实例的类别，**不去重**（微调数据示例里同一类别出现两次） | 完整类别词表上的 CLIP softmax，取前 10 缓存；按熵选 K，取前 K 个类别 |
| 5. 原始提示格式 | 代码：`Please play the role of a classification expert, and sort the provided {top_k} categories from high to low according to the top {top_k} similarity with the input image. Here are the optional categories:{names}.`（`names` 是 Python 列表）。论文 IV-A 另给出 ICL 版本（加格式示例） | `build_v5_prompt`：fusion / contrastive 两种模式；`--candidate_only_prompt` 决定是否附完整类别表 |
| 6. 输出解析与失败处理 | `re.search(r"\[(.*?)\]")` 取第一个方括号，`re.findall(r"'[^']+'|[^,]+")` 切分，`strip("' ")`，`classnames.index` 查找；任一步异常 → 计格式错误，保留检索顺序 | `extract_reasoning_and_answer` → `exact_match` → `fuzzy_match`（≥ 0.85）→ `trie_fallback`（beam 5）→ 再 exact，否则无阈值 fuzzy |
| 7. 推理与评价协议 | top-1 = `pred[0]` 与标签比较（`CLIP-Cls/eval.py`）；细粒度实验走 FineR 的 cACC / sACC | 投影到合法类别后按精确匹配算准确率；严格 G2D(1θ) 不用任何标签 |
| 8. 与 SurgIR_Bench 的兼容性 | 检索与解析是纯 Python / numpy，可直接移植；LLaVA 换成本仓库的 Qwen3.5-9B 本地后端，单图换成双视角 | 本地 runner 不暴露 `prefix_allowed_tokens_fn` / beam：新增独立适配器 `models/constrained_qwen.py`（复用已加载的 client，不改 `LocalQwenClient`）。已在 transformers 5.24.1 上用随机初始化的小型 Qwen3.5（线性注意力 + 全注意力混合层）验证 `num_beams=5` + `prefix_allowed_tokens_fn` 可运行 |

## 3. B16 RAR (Adapted) 逐项对照

采用版本：**免微调的 In-Context Learning 排序版**（论文 III-C “In-Context Learning for Ranking”与 IV-A 的结构化 ICL 提示）。不复现排序微调，也不复现依赖 FineR 的细粒度开放词汇流程。

| Algorithm component | Original paper | Official code | SurgIR adaptation | Difference |
|---|---|---|---|---|
| 视觉编码器 | 冻结 CLIP ViT-B/16，d = 512 | `clip.load("ViT-B/16", device="cuda")`（OpenAI 包，CUDA 上为 fp16），图像特征 L2 归一化 | B05 的同一权重 `openai/clip-vit-base-patch16`（transformers，fp32），自带 `CLIPImageProcessor`：短边 224 双三次缩放、中心裁剪 224、CLIP 均值 / 方差；投影后的 pooled 向量，L2 归一化，512 维。快照 commit 与权重 sha256 每次运行记录 | 同一权重的 transformers 实现与 fp32 精度，数值上与 OpenAI 包有微小差别 |
| 外部记忆库 | 训练集每类随机 n 张图（n-shot）；存图像（和/或文本）嵌入 | `build_memory.ipynb`：每类前 n 张训练图，faiss `IndexHNSWFlat(512, 64, METRIC_INNER_PRODUCT)` + 文件名 / 标签列表 | R14 / R12b 使用的冻结 SurgIR-KB v1 视觉参考图：`knowledge/fineg_kb_v1` 的 373 张 FineG 代表图，覆盖全部 94 个类型（每类 1–5 张），每张按记录的 sha256 校验。条目保存参考图 ID、嵌入、类型 ID、规范名称、来源（source_type、modality、product_ids、sha256、rank_in_type） | 记忆库来自厂商目录图，不是目标域训练图；不含任何 UFG-SIC / HOSPI 图像、GT、R14 分数、层级先验或形态描述；R12b 对俯视通道使用的参考图旋转不加入（RAR 没有此步骤） |
| 检索 | 相似度排序取 Top-k；HNSW 近似最近邻（论文表 XII 也报告了暴力检索） | 内积（= 余弦），`index.search(e, 100)` | 对 373 个向量做**精确**内积检索（暴力搜索） | 记忆库很小，精确检索结果确定；HNSW 只为提速 |
| 查询 | 单张图像 | 单张图像 | **双视角适配**：每个参考图的分数 = 俯视余弦与侧视余弦的等权平均 | 本研究的输入适配，不是 RAR 的贡献 |
| 候选：实例级还是类别级 | “Top-k retrieved results”给出类别名；k = 5（4-shot 时 k = 4） | **实例级**：前 5 个实例的类别，**不去重**（同一类别可出现多次） | 参考图按分数排序，类型按首次出现保留，取前 **5 个不同类型**；不足 5 个时不补（本记忆库有 94 类，不会发生）。官方实例级前 5（含重复）同时记录为诊断项 | **适配修改**：为统一的 5 类型候选预算去重。报告官方实例级前 5 中出现重复类型的记录数 |
| 排序提示 | IV-A 的结构化 ICL 提示：`Please play the role of a classification expert, … Here are the optional categories:{categories}. Your answer should follow the following format, like:['category A', …, 'category E']. Only choose five categories, and no further information.` | 代码中的基础提示（无格式示例）；`{names}` 用 Python 列表字符串填入 | 论文 ICL 提示原文，只改两处任务用语：“a classification expert” → “a surgical instrument classification expert”（官方微调数据同样写 “a aircraft classification expert”）；“the input image” → “the input images (Image 1: top view; Image 2: side view of the same instrument)”。`{categories}` 按官方方式填 `str(list)`。格式示例 `['category A', …]` 是论文自带的非目标域示例 | 不使用 UFG-SIC 带标签示例图，不做提示搜索。提示文件 sha256 记录在运行元数据中 |
| 输入内容 | 查询图像 + 检索到的类别名 | 同左（LLaVA 单图） | TopCam、SideView 两张查询图（与 SurgIR 相同的匿名像素副本、原始分辨率），随后是提示。**不提供**：KB 形态描述、参考图、SurgIR 条件 A 提示、RRF 分数、G2D 概率 | 双图输入 |
| VLM 与解码 | LLaVA-1.5 / Qwen-VL / InternLM-XC2 等；论文主结果多为微调版 | `llava-v1.5-7b-fgvc-lora`，温度 0（贪心），`num_beams=1`，`max_new_tokens=512`，fp16 | 冻结 Qwen3.5-9B，BF16，关闭思考，贪心，`max_new_tokens=512`，batch 1，与 SurgIR（TV2A）完全相同的服务器配置 | 换成本研究的 VLM；不微调 |
| 解析 | 未描述 | 见第 2 节第 6 项 | 同官方：第一个 `[...]`；条目逐个 `strip("' ").strip()`；每个条目必须**逐字**等于 94 个规范名称之一。**一处适配**：条目正则由 `'[^']+'|[^,]+` 改为 `\s*'[^']+'|[^,]+` | 官方正则在标准列表格式（逗号后有空格）下会把带引号、内含逗号的名称从内部逗号处切开；94 个名称中有 3 个含逗号（如 “Eye (Lid) Speculum, other designs”），否则这些名称永远解析失败。对所有不含逗号的名称两种正则结果相同（单元测试 500 组随机列表验证） |
| 非法输出 | 论文提到微调可减少“超出列表”“错位” | 任一条目不在类别表 → 整条回答计格式错误，回退到检索顺序（`labels = pre_class`）。代码沉默或有缺陷之处：无方括号时会沿用上一个样本的列表（bug）；空列表会在 `pred[0]` 处报错 | 运行前固定：无方括号、空列表、条目不是规范名称 → 格式错误 → 采用检索第一名（官方回退）。重复、不完整、候选外（但属于词表）的回答**接受**（与官方一致）。推理错误（异常）不回退，记为无预测、计错误 | 官方 bug 不复现；格式错误样本不删除，全部计入总体 |
| 最终预测 | 排序第一 | `pred[0]` | 解析出的第一个条目对应的类型 ID；L1 由冻结映射得到 | 统一评价器 `unified_type_v1` |
| 评价 | Few-shot：top-1；细粒度：FineR 的 cACC / sACC | `CLIP-Cls/eval.py` | L1 / L2 准确率、Macro-F1、混淆矩阵、逐类结果；另报 CLIP-kNN R@1/3/5/10/20、MRR、直接 Top-1、纠错 / 破坏数、候选内准确率、非法排序比例、VLM 调用数 | 不复现 FineR 流程 |

## 4. B17 G2D (Adapted) 逐项对照

采用版本：**严格免标签的 G2D(1θ)**。不运行需要目标标签选阈值的 G2D(2θ)，不使用融合（`fusion_mode none`）、对比式提示、裁剪、guard、skip_easy 等分支。

| Algorithm component | Original paper | Official code | SurgIR adaptation | Difference |
|---|---|---|---|---|
| 判别式骨干 | OpenAI CLIP ViT-B/16，单一模板 “a photo of a {classname}.” | `dclip_topk_gen.build_vanilla_text_features`：同一模板，文本特征 L2 归一化 | B05 的同一 CLIP 权重；模板 “a photo of a {classname}.”，类别词表 = 冻结的 94 个规范 L2 名称（只用名称，无别名、家族、形态、参考图）。G2D 模板与 B05 模板（“a photo of a surgical instrument called {name}.”）不同，因此单独计算文本特征和 CLIP 直接分类结果 | 不用 SurgIR 外部知识库；类别名称作为“词表先验”单独记录 |
| CLIP 概率 | 完整类别集合 C 上的概率 p | `logits = 100.0 * img @ txt.T`，在全部类别上 softmax，缓存前 10 | 每个视角 `logit_scale.exp() × 余弦`（数值记录在运行元数据中；ViT-B/16 为 100）；**两个视角的 logits 等权平均**后，在完整 94 类上 softmax。不把余弦当概率，不在 Top-K 内重新归一化，不用 RRF 分数，不调温度 | 双视角融合是本研究的输入适配，不是 G2D 的贡献 |
| 置信度分流 | `max p ≥ θ_high = 0.70` → Route A（CLIP Top-1），否则 Route B | `top1_prob >= args.theta_high`（默认 0.70） | 相同，阈值固定 0.70；Route A 不调用 VLM | 无。即使 0.70 在器械领域不合适也不调整，另报 Route A 中 CLIP 高置信度错误 |
| 熵自适应 K | 式 (3)：H(p) 在**完整**类别分布上计算；K_min = 3、K_max = 10、τ_low = 0.5、τ_high = 2.0，中间线性插值 | `adaptive_k(probs)`：`probs` 是缓存中的**前 10 个**概率（截断、不重新归一化）；`h <= low → K_min`，`h >= high → K_max`，否则 `min(K_max, max(K_min, round(K_min + ratio × (K_max − K_min))))`（Python `round`，半数取偶）；`p ≤ 1e-10` 的项跳过 | **熵按论文**在完整 94 类分布上计算；**K 的边界、插值、整数化、截断与官方代码一致**（直接移植 `compute_clip_entropy` / `adaptive_k`）。每个样本同时记录官方代码口径（前 10 截断）的熵和 K | **论文与代码不一致，采用论文**：式 (3) 明确定义在完整分布上，前 10 截断是官方缓存格式的副作用；完整分布的熵不小于截断熵，所以 K 可能更大。报告两种 K 不同的记录数 |
| 候选与概率注入 | 候选名 + CLIP 概率，例：“satellite_dish (23.5%)” | `focused_with_prob = clip_preds[:K]`，提示中 `  {i}. {cls} ({prob*100:.1f}%)`，按 CLIP 顺序 | 相同：前 K 个类别、完整空间概率、一位小数百分比、CLIP 顺序 | 无 |
| Verifier 提示 | 3.2.3 与补充 B.10.3 / 表 A15：verifier 只收到 CLIP 候选，“Choose only from this shortlist. The shortlist is treated as the valid answer space.” | `build_v5_prompt` 有两条路：默认附**完整类别表**（“You MUST choose from the COMPLETE category list above.”）；`--candidate_only_prompt` 只给候选。公开的 Qwen3.5-9B 主运行脚本用的是 `--contrastive`（前两名对比 + 领域视觉提示 + 完整类别表） | 采用官方代码的 **candidate-only fusion 分支**（`mode="fusion", show_prob=True, full_class_list=False, response_style="label_only"`）原文。只改：领域提示 “({domain_hint})” 填 “surgical instrument type”（官方每个数据集一个提示，如 “bird species”）；“an image / the image” 改为 “an image pair / the images”，并加一句说明两个视角 | **论文与代码（及其发布脚本）不一致，采用论文描述 + 官方 candidate-only 代码路径**。理由：(1) 论文、补充材料和 Algorithm 2 都把 verifier 定义在候选集 S_K 上；(2) 对比式提示含人工编写的领域视觉判别提示，属于本阶段禁止加入的额外判别规则；(3) 完整类别表会让 verifier 回到 94 类全空间生成，不符合“输出一个候选类别” |
| VLM 与解码 | Qwen3-VL-8B，BF16，直接输出标签，不用思考 / CoT | 本地 HF：左填充批量生成，`do_sample=False`，`max_new_tokens=30`；图像 `max_pixels` 448²（细粒度数据集 672²） | 冻结 Qwen3.5-9B，BF16，关闭思考，贪心，`max_new_tokens=30`，batch 1；两张查询图与 SurgIR 相同（原始 1000×1000 分辨率） | 换 VLM；batch 1（避免批内邻居影响贪心输出）；图像分辨率沿用 SurgIR 冻结设置，使三种方法的 VLM 输入图像一致 |
| 投影 1：exact | 小写、去标点 / 编号前缀后精确匹配 | `exact_match`：小写、去末尾 “.”、去 “1. ” 编号、去引号 | 直接移植（只在候选名上匹配） | 无 |
| 投影 2：fuzzy | SequenceMatcher ≥ 0.85 | `fuzzy_match`：先“包含”规则（候选名在回答中或回答在候选名中，记 0.9），否则 SequenceMatcher；`>= 0.85` 接受 | 直接移植。**一处防护**：空回答不走“包含”规则 | 官方代码中空字符串“包含于”任何名称，空回答会被静默映射为第一个候选；论文的 SequenceMatcher 对空串给 0，会进入 trie。采用论文行为，并单列计数 |
| 投影 3：trie 重生成 | Algorithm 2：候选标签的前缀树，beam = 5；插入 `T(" " + c)` 与 EOS；到达完整标签强制 EOS；allowed 为空时用归一化别名表 exact / fuzzy 映射 | `trie_fallback`：同一请求重新生成，`num_beams=5`，`max_new_tokens=50`，`prefix_allowed_tokens_fn`；trie 由 `tokenizer.encode(c, add_special_tokens=False)` 构成（**无前导空格**）；完整标签 → 只允许 `<|im_end|>`；前缀不在树中 → 只允许 EOS；生成后再 exact，否则无阈值 fuzzy | 独立适配器 `models/constrained_qwen.py`，复用已加载的 `LocalQwenClient`（同一聊天模板、关闭思考、同一图像），按官方代码实现；EOS 为 `<|im_end|>`。候选标签由 Qwen3.5 分词器编码；任何候选编码为空时报推理错误，不静默生成空串 | **trie 编码采用官方代码（无前导空格）**：Qwen 的回答紧跟在 assistant 头的换行之后，没有前导空格；论文的 `" " + c` 对应 LLaVA 类分词器。Algorithm 2 的别名表 M 在实际约束下不会被用到（allowed 为空只发生在已完成标签处，此时强制 EOS） |
| 专业名称的特殊符号 | 论文举例连字符等 | 无专门处理 | 94 个名称含空格、连字符、斜杠、括号、逗号、“&”、“.”、“...”。本机用 Qwen BPE 分词器（Qwen3-VL-8B 缓存）检查：全部可逐字往返解码、没有一个标签是另一个标签的 token 前缀、最长 20 个 token（< 50）。服务器冒烟测试用 **Qwen3.5-9B 自己的分词器**重做这三项检查，并对每个冒烟样本强制运行一次 trie 解码 | 若出现 token 前缀冲突（较短标签会在完整时被强制 EOS，较长标签无法生成），冒烟测试会失败并报告，不静默处理 |
| 推理端 / 评价端分离 | 投影在评价前完成，评价用精确匹配 | 同左 | 全部映射在推理端完成，只用候选名，不读 GT；评价器只对类型 ID 计分，不再做任何纠正 | 无 |
| 不使用的部分 | G2D(2θ)、生成器单独路由 | 2θ 重路由脚本、融合、guard、裁剪、skip_easy、对比式提示、DCLIP 等判别器变体 | 全部不用 | — |

## 5. 论文与官方代码的差异：正式运行前的选择

| 差异 | 论文 | 官方代码 | 采用 | 理由 |
|---|---|---|---|---|
| RAR 的 VLM 是否微调 | 微调版与 ICL 版都有 | 只有调用微调 LoRA 的脚本 | ICL（免微调） | 本阶段不训练任何基础模型 |
| RAR 候选重复 | “top-k categories” | 实例级，保留重复 | 去重取 5 个不同类型（记录官方实例级前 5） | 统一 5 类型候选预算（适配修改，单独报告） |
| RAR 解析正则 | 未描述 | `'[^']+'|[^,]+` | `\s*'[^']+'|[^,]+` | 3 个含逗号的规范名称否则永远无法解析；其余名称结果相同 |
| RAR 无方括号 / 空列表 | 未描述 | 沿用上一个样本的列表 / 报错 | 格式错误 → 检索第一名 | 官方 bug 不复现，采用官方回退规则 |
| G2D 熵的计算范围 | 完整分布 | 前 10 截断概率 | 完整分布（同时记录代码口径的 K） | 论文式 (3) 的定义；本任务规格要求 |
| G2D verifier 答案空间 | 只在候选集 S_K 内 | 默认附完整类别表；Qwen3.5-9B 发布脚本用对比式提示 | candidate-only fusion 分支 | 论文定义；对比式提示含人工领域判别提示 |
| G2D trie 编码 | `T(" " + c)` | `encode(c)` | `encode(c)` | Qwen 回答没有前导空格；官方 Qwen 代码即如此 |
| G2D 空回答 | SequenceMatcher = 0 → trie | 包含规则 → 第一个候选 | 进入 trie | 官方行为是 Python 空串语义的副作用 |

## 6. 无法完全复现的部分

- **RAR**：排序微调（30k FGVC-Aircraft 排序数据）；FineR 细粒度开放词汇流程（cACC / sACC）；目标检测任务的裁剪 / 模糊预处理；LLaVA-1.5 等原论文 MLLM；n-shot 目标域记忆库（本研究按要求只用 KB 参考图）。
- **G2D**：原论文的 8 个通用基准与 Qwen3-VL-8B 主结果；G2D(2θ) 的标签校准（按要求不运行）；原论文每个数据集的图像分辨率与批量设置。
- 两者：基础 VLM、任务领域、双视角输入都不同，所以 B16 / B17 的数值**不能**与原论文报告的数值直接比较，也不能解释为对原论文的复现结论。

## 7. 公平性与比较层级

| Component | RAR (B16) | G2D (B17) | SurgIR (B11) |
|---|---|---|---|
| Query | Dual-view | Dual-view | Dual-view |
| Retriever | CLIP ViT-B/16 图像-图像 k-NN | CLIP ViT-B/16 零样本（类别名） | SigLIP2（R14 = R12b + R13 RRF） |
| Knowledge | KB 参考图（373 张，经类型给出名称） | 类别名称（词表先验） | KB 参考图与类型文本 |
| Candidate budget | 5 | 自适应 3–10 | 5 |
| VLM | Qwen3.5-9B | Qwen3.5-9B | Qwen3.5-9B |
| VLM task | Ranking | Verification（仅 Route B） | Open recognition |
| Fine-tuning | No | No | No |
| Output | 排序第一 | 约束到候选的标签 | 开放回答（统一评价器映射） |

- B16 / B17 用于 **system-level comparison**：各自保留原方法的核心决策机制（排序、分流 + 验证 + 约束解码），不强行统一提示、候选数或解码。
- 三者共享：同一测试清单（516 条 / 394 个唯一图像对）、同一 VLM 权重与精度、同一查询图像（原始分辨率、匿名像素副本）、同一冻结分类映射和统一评价器。
- 不声称三者除单一变量外完全一致：检索器、知识形式、候选数、VLM 任务和输出协议都不同。component-level 结论只能从诊断表（直接 Top-1、候选覆盖、纠错 / 破坏）中谨慎读取。

## 8. 实现与运行

| 文件 | 内容 |
|---|---|
| `src/surgir_bench/methods/rar.py` | 记忆库、双视角参考图分数、首次出现去重、官方实例级前 5、提示、官方解析与回退 |
| `src/surgir_bench/methods/g2d.py` | 双视角 logits / softmax、熵、自适应 K、分流、提示、`extract_reasoning_and_answer`、exact / fuzzy、`TokenTrie`、`prefix_allowed_tokens`、三阶段投影、trie 词表检查 |
| `src/surgir_bench/models/constrained_qwen.py` | G2D trie 约束 beam 解码适配器（不修改 `LocalQwenClient`） |
| `src/surgir_bench/bp1/clip_features.py` | B16 / B17 共用的 CLIP 特征缓存（查询双视角、373 张参考图、两套文本、logit_scale） |
| `scripts/run_bp1_rar_g2d.py` | 推理端：冒烟（dev_v2 前 3 个唯一图像对）与 test_v2 正式运行 |
| `src/surgir_bench/bp1/rar_g2d_eval.py`、`scripts/eval_benchmark_phase1.py` | 评价端：`retrieval_vlm` 类型、补充 2 的两项主要比较（单独 Holm）、三方法诊断表 |
| `tests/test_bp1_rar_g2d.py` | 规格第 11 节列出的全部检查（离线、随机权重 / 模拟 VLM） |

- **CLIP 缓存复用**：B05 运行时没有保存特征，因此在本阶段按 split 计算一次并缓存，B16 与 B17 读取同一份文件（键含权重 sha256、样本 ID、questions 哈希、参考图清单、模板）。用这些特征和 B05 模板重算的预测会与 B05 已有的 test 预测逐条比较，一致数记录在运行元数据中。
- **VLM 缓存**：新的输入哈希缓存 `results/_vlm_input_cache_bp1_rar_g2d`，与所有历史缓存隔离；逐字节重复的图像对只发送一次，重跑只调用失败的输入。
- **环境**：沿用服务器现有 `.venv`（transformers 5.24.1、torch 2.15.0），不安装任何上游依赖（faiss、llava、qwen-vl-utils 都不需要）。
- 运行命令见 README §10r。

## 9. 运行后的核对（2026-12-08，代码 5549908，不改变任何设置）

- **CLIP：**
  - 使用服务器本地快照 `openai/clip-vit-base-patch16@57c21647…`（`pytorch_model.bin`，sha256 `ec89c7b0…`），logit_scale = 100，与官方代码写死的 100.0 相同；
  - 用同一份特征和 B05 模板重算 B05 的 test 预测，516/516 一致。
- **Qwen3.5-9B 分词器下的 trie：**
  - 94 个名称都能编码，`decode(encode(名称))` 全部还原；
  - 没有任何名称是另一个名称的 token 前缀，最长 19 个 token（小于 `max_new_tokens = 50`）；
  - EOS 为 `<|im_end|>`（id 248046）；
  - 冒烟测试对每个样本强制运行一次 trie 解码，输出都在候选内。
- **第 5 节选择的实际影响**（描述性，不重跑）：
  - **G2D 熵口径：** 按完整分布，test_v2 全部 516 条的熵都大于 2.0（最小 3.30），K 都是 10。按官方代码的前 10 截断口径，K 为 6–8，GT 覆盖会从 20.7% 降到 12.8%。
  - **G2D 投影：** 516 条 verifier 回答都在 exact 一步完成，fuzzy、空回答防护和 trie 都没有被触发。
  - **RAR 解析：** 516 条都是完整排列，没有触发格式错误或回退。3 个含逗号的名称在 test_v2 中从未进入 RAR 的 5 个候选，所以逗号正则适配没有影响任何一条结果；用官方正则解析会得到完全相同的预测。
  - **RAR 去重：** 官方实例级前 5 中有 188 条记录（36.4%）出现重复类型。
- **G2D 分流：** 没有一条记录的最大概率达到 0.70（最高 0.257），所以本测试集无法检验固定阈值在器械领域是否可靠。

## 10. 补充 3（探索性、事后）：SigLIP2 替换 CLIP 的适配说明

B16S / B17S 只改判别式编码器，其余与 B16 / B17 完全相同（协议第 16 节）。两篇论文都没有 SigLIP2 的设置，以下各项都是本研究的适配：

| 组件 | B16 / B17（CLIP） | B16S / B17S（SigLIP2） | 说明 |
|---|---|---|---|
| 权重 | `openai/clip-vit-base-patch16`，快照 `57c21647…` | `google/siglip2-base-patch16-384`，固定版本 `f775b65a…`（与 R14、B06 相同） | 不新增任何模型 |
| 图像预处理 | 短边 224、中心裁剪 224 | 384×384 直接缩放，不裁剪（R14 / B06 的设置） | 各用模型自带处理器 |
| 文本 | 原样，按模型上限截断 | 小写，填充到 64 个 token（R14 / B06 的设置） | 94 个名称都没有被截断 |
| 嵌入 | 512 维，L2 归一化 | 768 维，L2 归一化 | — |
| RAR 检索 | 双视角余弦平均，实例级，去重取 5 类 | 相同 | 参考图不旋转（R12b 会旋转），所以 B16S ≠ B13 |
| G2D 概率 | softmax(100 × 余弦)，双视角 logits 平均 | softmax(112.85 × 余弦 − 16.77)，双视角 logits 平均；bias 抵消 | SigLIP2 以 sigmoid 损失训练，softmax 未经校准；阈值和 K 规则不调整 |
| 一致性核对 | 重算 B05 预测（test 516/516 一致） | 重算 B06 预测（本机与服务器冒烟 3/3，test 516/516 一致） | 同一权重、同一模板 |
| 快照溯源 | `snapshot_download` | 同左；本机缓存的快照缺 README 等非权重文件时，改为通过缓存中的 `config.json` 定位。服务器直接解析到 `f775b65a…`，权重 sha256 `ed72c0ac…` | 只影响溯源记录，不影响计算 |

本机用真实 SigLIP2 权重和随机初始化的小型 VLM 走通了 B16S / B17S 的完整脚本（只用 dev 冒烟样本，不读 GT）：记录到 logit_scale 112.85、logit_bias −16.77；373 张参考图覆盖 94 类，每条 5 个不同候选；B17S 的 3 个冒烟样本中有 1 个最高概率 0.86，走 Route A。
