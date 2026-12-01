# SurgIR-KB v2 第二阶段：LLM 抽取与知识扩充（报告与服务器指南）

本报告只包含统计数字和方法说明，不包含来源原文、产品编号或图片。原句、定位、图片和审核材料只保存在本地 `data/kb_v2/` 与 `reports/kb_v2/`，这两个目录都已被 git 忽略。

**结论**

- **LLM 抽取代码已完成，尚未在真实模型上运行。** 本机（Mac）没有模型和 API 配置。按规则不伪造结果，所以下表中凡是 LLM 版本的数字都标为"待服务器运行"。运行方法见第 7 节。
- **新来源的价值有限。**
  - 审核了 7 个候选来源。S07 CSTSetup 返回 HTTP 403，S14 Pressbooks 出现机器人校验，两者都没有绕过。
  - S08、S09 是兽医课程的入口页，按"不全站爬取"的规则只读了列出的那一页，内容很少。
  - S10 主要讲消毒供应流程；S11 约 740 词。
  - 用规则抽取后，rules_plus_new 相对 rules_v1 只多了 S11 的 7 个取值和 2 条来源原句观测说明，同家族可区分对数没有变化。
- **Commons 开放许可图片：** 共 53 张，覆盖 14 个类型，许可为 CC BY / CC BY-SA / CC0 / 公有领域。作者、许可链接和原图哈希都已记录。所有图片都处于 pending 状态，没有激活。
- **未改动的内容：** KB v1 的内容哈希保持 `7ffc2306…`（133 个文件），在每次运行的开始和结束都会核对。冻结的 rules_v1 版本没有被覆盖。没有读取 benchmark、GT、test_v2 或任何实验结果，也没有运行 A4/A5/A6。

## 1. 新来源审核（S07–S14）

| 来源 | 领域 | 访问 | 内容范围 | 可信度分级 | 本地处理 | 第三方 LLM |
|---|---|---|---|---|---|---|
| S07 CSTSetup | 人 | HTTP 403（未绕过） | 无 | 商业/聚合 | 不允许 | 不允许 |
| S08 USask WCVM VSAC 205 | 兽医 | 成功 | 实验课索引页约 480 词；子页面未抓取 | 专业教育 | 不明确 | 不明确 → 不发送 |
| S09 Veterinary Surgery Online | 兽医 | 成功 | 章节入口页约 300 词；分节页未抓取 | 专业教育 | 不明确 | 不明确 → 不发送 |
| S10 The Sterile Process | 人 | 成功 | 一课约 1,900 词，以消毒供应流程为主 | 商业/聚合 | 不明确 | 不明确 → 不发送（仅止血钳照片为 CC BY-SA 4.0） |
| S11 Open Surgery | 人 | 成功 | 器械操作一页，约 740 词 | 专业教育（作者署名 MD PhD） | 不明确 | 不明确 → 不发送 |
| S13 Wikimedia Commons | 混合 | 成功（仅 /wiki/ 页面，robots 禁止 /w/api.php） | 映射到分类体系的类别，每类最多 6 个文件 | 开放媒体库 | 允许 | 按单个文件许可 |
| S14 Pressbooks 开放教材 | 人 | 机器人校验（未绕过） | 无 | 开放教材 | 不允许 | 不允许 |

审核时逐页记录以下信号，结果保存在 `data/kb_v2/manifests/phase2_source_audit.jsonl`：
- 标题、正文词数、标题层级、图片数量和图片主机；
- 作者元数据、CC 许可链接、版权声明、条款链接；
- AI 生成声明、兽医术语、付费墙提示、是否有参考文献列表。

**处理规则：**
- 兽医来源的每条事实都带 `source_domain: veterinary`。
- 商业或聚合来源（S07、S10）的事实默认不计为可靠知识，需要其他来源佐证或人工审核。
- S14 如果确认是开放许可，可以把其官方导出的 PDF 作为本地教材登记（见第 5 节），不需要抓取网站。

## 2. LLM 抽取设计

**接口：** 复用 `text_kb/llm.py` 的 OpenAI 兼容客户端，提供 SQLite 响应缓存、用量账本和 mock 后端。API key 只从 `api_key_env` 指定的环境变量读取，代码中不写死任何地址、模型名或 key。配置模板为 `configs/kb_v2/llm_extraction.example.yaml`，包含：

- `extraction_backend`：self_hosted / third_party / mock；
- `base_url`、`model_name`、`api_key_env`；
- `cache_dir`、`source_permission_manifest`、`output_version`。

**权限闸门（`kb_v2/permissions.py`）：** 模型使用授权与内容许可严格分开。

1. **端点类型由 `base_url` 判定，不信任声明。**
   - 判为自托管的情况：回环地址、私有网段、单标签主机名、`.local`，或 `self_hosted_hosts` 中列出的主机。
   - 其余一律判为第三方。
   - 如果对公网主机声明 self_hosted，判为不一致并拒绝。
2. **自托管端点：** 等同本地处理。本地研究许可不是"不允许"的来源都可以发送；S06 AORN 永远不发送。
3. **第三方端点：** 满足以下任一条件才发送，否则一律拒绝：
   - 来源登记中写明允许第三方 LLM；
   - 按单个文件许可，且该文件为开放许可；
   - `source_permissions.local.yaml` 中为该来源记录了已确认的合法依据（basis、confirmed_by、confirmed_at 三项都要有）。

   目前 S01–S11 都没有确认依据，所以试运行 DashScope 时，所有来源都被拒绝。
4. **默认只试运行：** 不加 `--execute` 时，只列出每个来源的放行或拒绝理由、分块数和估算的 token 数，不调用端点。

**四个阶段：**

1. **事实抽取（`prompts/kb_v2_llm_facts_v1.txt`）**
   - 每个分块输出 JSON：器械 → 事实、对比、观测说明、别名。每条都必须带原文逐字引用。
   - 属性和取值必须在 `configs/kb_v2/llm_schema.yaml` 中定义。在原有属性基础上新增了以下属性：
     - 结构强度（pattern_weight）；
     - 手柄与工作端比例；
     - 工作端相对宽度；
     - 关节结构、锁扣/保持方式；
     - 工作端几何形状；
     - 中空结构。
   - 同时记录：范围（类型通用 / 变体特有）、是否相对描述、观测要求。
2. **形态档案：** 实体映射使用确定性的 TypeIndex，固定 94 类不变，LLM 不能新建类型。
3. **对比：** 来源中直接对比两种器械的句子记为 direct，只由属性差异推出的记为 derived，两者分开标记。
4. **证据核验：**
   - 引用必须能在原文中逐字找到，否则拒绝（`quote_not_found_verbatim`）。
   - 然后由同一端点做核验（`prompts/kb_v2_llm_verify_v1.txt`）：判为 not_supported 的拒绝；判为 unclear 或没有判定的进入待审核。

**版本化：**
- 结果写入 `data/kb_v2/llm/<output_version>/`，包括 facts、rejected、contrasts、guidance、aliases、extractions、verification、entities 和 run_manifest。
- 已完成的版本不会被覆盖，同名会直接报错。中断的运行没有 run_manifest，重跑时从缓存续跑。
- 发布版本写入 `data/kb_v2/releases/<name>/`，被替换的 manifest 保存在 `releases/_history/`。

**试运行规模（自托管，S01–S05 + S08–S11）：**
- 42 个分块，约 9.4 万字符，估算约 8.4 万输入 token；
- 分块分布：S01 4、S02 10、S03 8、S04 5、S05 3、S08 1、S09 1、S10 3、S11 7；
- 核验阶段另外每条事实调用一次。

## 3. 版本对比（固定 94 类）

由 `--stage compare-versions` 生成，输出到 `reports/kb_v2/kb_versions_comparison.{md,json}`。"可靠"只计 KB v1 支持的取值或来源直接支持的取值；"全部"还包括待审核的取值。

| 指标 | KB v1 | rules_v1（可靠 / 全部） | rules_plus_new（可靠 / 全部） | llm_old / llm_all |
|---|---|---|---|---|
| 有可用视觉属性的类型 | 64 | 66 / 68 | 66 / 68 | 待服务器运行 |
| 有宏观属性的类型 | 34 | 36 / 37 | 36 / 37 | 待服务器运行 |
| 有中等粒度属性的类型 | 62 | 63 / 64 | 63 / 64 | 待服务器运行 |
| 可区分的同家族类型对（/313） | 31 | 36 / 40 | 36 / 40 | 待服务器运行 |
| 只能靠细节/微观区分的对 | 17 | 18 / 22 | 18 / 22 | 待服务器运行 |
| 有相对形态差异的对 | 2 | 7 / 7 | 7 / 7 | 待服务器运行 |
| 直接对比 | 0 | 12 / 12 | 12 / 12 | 待服务器运行 |
| 直接对比（两侧均映射到类型） | 0 | 0 / 0 | 0 / 0 | 待服务器运行 |
| 有观测要求的属性 | — | 17 / 17 | 17 / 17 | 待服务器运行 |
| 来源原句的观测说明 | 0 | 2 / 2 | 4 / 4 | 待服务器运行 |
| 可审核的参考图（已关联类型） | 0 | 143 / 143 | 143 / 143 | 待服务器运行 |

- **各版本的含义：**
  - **rules_v1：** 第一阶段冻结的规则版本。
  - **rules_plus_new：** 同一套规则，再加上 S08–S11。
  - **llm_old：** 用 LLM 重新抽取 S01–S05。
  - **llm_all：** llm_old 加上 S08–S11 的 LLM 抽取。
- **rules_plus_new 各来源的新增取值：** S11 新增 7 个（直接支持 2 个）；S10 的 10 条事实都没有落到单个类型上；S08 和 S09 用规则抽取得到 0 条事实。
- **Commons：** 53 张开放许可图片不计入上表，单独统计（见第 4 节）。
- **人工抽查：** 还没有应用任何审核决定。

## 4. Wikimedia Commons 开放许可图片

**来源范围：**
- 只读 Category:Surgical_instruments 的子类别。子类别名称必须能映射到 KB 分类体系中的类型；另外经过 Forceps、Pinzettes、Surgical retractors、Scalpels、Surgical clamps 等家族类别再下探一层。
- 共 17 个类别，148 次请求。
- 每个文件读取其 /wiki/File: 页面上的许可、作者、描述、许可链接，以及预览图和原图地址。

**数量：**
- 保留开放许可图片 53 张，覆盖 14 个类型。
- 排除 13 个文件：
  - 9 张标注为 "No restrictions"，1 张为 GFDL，都不在白名单中，从严排除；
  - 3 个是发音音频（.ogg），不是图片。

**许可分布：**

| 许可 | 张数 |
|---|---|
| CC BY-SA 4.0 | 17 |
| CC0 | 14 |
| CC BY-SA 3.0 | 12 |
| 公有领域 | 5 |
| 其他 CC BY 或 CC BY-SA 版本 | 5 |

**类型身份的可信度（`identity_confidence`）：**

| 可信度 | 张数 | 说明 |
|---|---|---|
| exact_name | 9 | 类别名就是类型名 |
| taxonomy_rule | 34 | 由分类规则映射 |
| generic_category | 10 | Surgical forceps、Surgical scissors、Curettes 等宽泛类别，只能视为家族层级的猜测 |

**状态：** 所有图片都是 `review_status: pending`、`activated: false`。只下载了文件页上的预览图，不上传 GitHub。输出文件为 `data/kb_v2/commons/{images,excluded,categories}.jsonl`。

这些图片也出现在审核页中（类型 `commons_image`，附缩略图、许可和作者）。审核人确认类型和部位后，接受的决定只记入审核日志；把图片激活为参考图仍是单独的一步，本阶段没有执行。

## 5. 本地授权教材入口

`--stage register-local --path <PDF> --id T01 --title "<书名>"` 的处理流程：

1. 记录文件的 SHA-256。
2. 只有当 `source_permissions.local.yaml` 中 `local_extraction: allowed` 且 basis、confirmed_by、confirmed_at 三项齐全时，才解析 PDF；否则状态为 `registered_awaiting_permission`。
3. 是否允许发送第三方 LLM、是否允许复用图片，需要分别确认。

教材不会被下载，也不会被提交；解析结果保存在 `data/kb_v2/derived_local/<id>/`。登记后，`llm-extract` 会自动把已解析的教材加入来源列表。

## 6. 人工审核

**生成审核页：** `--stage review-queue --release <name>` 生成 `reports/kb_v2/kb_v2_review_queue_<name>.html`，按优先级排序：
1. 类型映射、冲突、别名排在最前。
2. 其次是直接对比；两侧都映射到类型的对比更靠前。
3. 然后是事实，以下几类会再加分：
   - 能区分同家族类型的属性；
   - 宏观或中等粒度的属性；
   - 产品特有的范围；
   - 待审核的事实（包括核验结果为 unclear 的）；
   - 兽医或商业来源。

**审核方式：** 在页面中逐条选择 accept / reject / correct，选择错误类型（事实错误、实体映射错误、范围错误、无依据推导、图片不符、其他），填写备注，然后导出 JSON。

**应用决定：** `--stage apply-reviews --file decisions.json` 会：
- 把决定追加到 `data/kb_v2/reviews/review_log.jsonl`，保留上一次的决定；
- 下次生成发布版本时，删除被拒绝的条目，并把被接受的条目标记为 human_verified；
- 在版本对比报告中给出抽查统计。

## 7. 在 GPU 服务器上运行 LLM 抽取

> KB v3 已把全部来源统一纳入，并按来源组运行（`scripts/build_kb_v3.py`）。新的服务器指南（包括本地教材和新增来源的同步文件清单）见 [KB_V3.md](KB_V3.md) 第 8 节。下面是第二阶段的原始步骤，保留作为历史记录。

推荐的分工：
- **服务器：** 只做 LLM 抽取。所需数据只有两份分块文件。
- **Mac：** 生成发布版本、版本对比和审核页。这些步骤需要 KB v1 数据和固定的 94 类列表，而它们都在 Mac 上。

下文中的 `<SERVER>`、`<REPO>`、`<MODEL_DIR>` 需要替换成实际值。

```bash
# 1) 服务器：同步代码（先 git status，确认没有未提交的修改）
cd <REPO> && git status && git pull --ff-only origin kb/text-knowledge-base && pip install -e .
```

```bash
# 2) Mac：把分块文件传到服务器（在仓库根目录执行；两份文件都很小，只用于本地处理，不提交 git）
rsync -avR data/kb_v2/derived/segments.jsonl data/kb_v2/derived_phase2/segments.jsonl <SERVER>:<REPO>/
```

```bash
# 3) 服务器：启动自托管的 OpenAI 兼容服务。建议在单独的 conda 环境中运行，避免影响 benchmark 环境
CUDA_VISIBLE_DEVICES=2 nohup vllm serve <MODEL_DIR> --served-model-name kb-extractor --host 127.0.0.1 --port 8000 --max-model-len 32768 > logs/vllm_kb.log 2>&1 &
curl -s http://127.0.0.1:8000/v1/models
```

```bash
# 4) 服务器：创建本机配置（git 已忽略 *.local.yaml）。需要修改：
#    model_name: kb-extractor
#    extra_body: {"chat_template_kwargs": {"enable_thinking": false}}
cp configs/kb_v2/llm_extraction.example.yaml configs/kb_v2/llm_extraction.local.yaml
export KB_V2_LLM_API_KEY=EMPTY
```

```bash
# 5) 试运行：不调用模型，只检查放行情况和分块规模（应显示 endpoint_class self_hosted、42 个分块）
python scripts/build_kb_v2.py --stage llm-extract --llm-config configs/kb_v2/llm_extraction.local.yaml
```

```bash
# 6) 小规模试跑：3 个分块
python scripts/build_kb_v2.py --stage llm-extract --llm-config configs/kb_v2/llm_extraction.local.yaml --sources S03 --limit 3 --execute --output-version llm_pilot
```

```bash
# 7) 全量运行（后台）：旧来源和新来源分成两个版本
nohup sh -c 'python scripts/build_kb_v2.py --stage llm-extract --llm-config configs/kb_v2/llm_extraction.local.yaml --sources S01,S02,S03,S04,S05 --execute --output-version llm_v1_old && python scripts/build_kb_v2.py --stage llm-extract --llm-config configs/kb_v2/llm_extraction.local.yaml --sources S08,S09,S10,S11 --execute --output-version llm_v1_new' > logs/kb_llm.log 2>&1 &
```

```bash
# 8) Mac：取回结果（不取缓存）
rsync -av --exclude cache/ <SERVER>:<REPO>/data/kb_v2/llm/ data/kb_v2/llm/
```

```bash
# 9) Mac：生成发布版本、版本对比和审核页
python scripts/build_kb_v2.py --stage release --name llm_old --from llm:llm_v1_old
python scripts/build_kb_v2.py --stage release --name llm_all --from llm:llm_v1_old,llm:llm_v1_new
python scripts/build_kb_v2.py --stage compare-versions
python scripts/build_kb_v2.py --stage review-queue --release llm_all
```

**补充说明：**
- **检查运行结果：** 每次运行后先看 `data/kb_v2/llm/<version>/run_manifest.json` 中的以下几项：
  - `extractions`：invalid_json 的数量；
  - `rejected`：各种拒绝原因的数量；
  - `verification`：核验判定的分布。
- **vLLM 不支持该模型时：** 可以换用 SGLang 或其他 OpenAI 兼容服务，`base_url` 保持回环或内网地址即可。如果服务不支持 json_object，把 `response_format` 改成 `none`。解析器会去掉代码块标记和 `</think>` 之前的思考内容。
- **使用第三方 API（如 DashScope）时：** 先在 `configs/kb_v2/source_permissions.local.yaml` 中为对应来源记录已确认的合法依据，再把 `extraction_backend` 设为 `third_party`。没有依据的来源会被拒绝。
- **中断与重跑：** 中断后重跑同一命令即可，会从缓存续跑。已完成的版本不会被覆盖；要重跑，需要换一个新的版本名。

## 8. 限制

- LLM 抽取的质量、拒绝率和覆盖增益都要等服务器运行后才能知道。本报告不给出任何估计。
- S08、S09 只读了入口页。如果要使用其教学内容，需要逐页列入登记表并重新审核，不能整站爬取。
- Commons 图片的类型身份来自上传者自己归的类别，需要专业人员确认后才能激活。
