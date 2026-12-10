# Phase 9A：G3 LLM 抽取 dry-run

由 `scripts/prepare_g3_llm_extraction.py prepare` 和 `dry-run` 生成；没有调用任何 API，也没有加载任何模型。

## 1. 准备（复用第一轮流程 `text_kb.pipeline.stage_prepare`）

**输入**
- 读取 G3 存储的一个只读视图 `data/kb_extension_g3_llm_v1/view/`。视图中是过滤后的副本，不是 KB v1 文件，图片清单为空。

**结果**

| 项目 | 数量 |
|---|---|
| 产品 | 114 |
| 来源字段 | 1,803 |
| 规则事实（由 G3 规格事实转换） | 850 |
| 被拒收的规则事实 | 0 |

## 2. Mock 运行（`text_kb.pipeline.stage_extract`，provider 为 mock）

**mock 的行为**
- 对每个产品，把 product_name 字段作为 `instrument_type` 引用返回。
- 目的是端到端检查以下环节：JSON 解析、schema 校验、字段归属核验、逐字支持文本核验、续跑记录。

**结果**

| 项目 | 结果 |
|---|---|
| 记录 | 114 条，全部 success |
| 通过来源核验的引用 | 114 条 |
| method | `llm:mock/mock:v2` |
| prompt | `7e5e32c7…`，与历史第一轮最终运行相同 |
| schema | `e7f23d98…`，与历史相同 |

mock 输出只用于测试，不会进入任何 release，也存放在单独的 `dry_run/` 目录中。

## 3. 测试

**`tests/test_g3_llm_prep.py`**
- 权限闸门：S01–S03 允许；J&J 不允许；其余为 PERMISSION_BLOCKED 或 UNAVAILABLE。
- 批次中不含身份待确认的产品，也不发送图片。
- 没有 `--owner-approved` 时，真实抽取被拒绝。

**`tests/test_kb_extension_g3.py`**
- 原有 G3 测试继续通过。

## 4. 尚未实现的部分（真实运行之后才需要）

- 把 LLM 事实聚合成 G3 类型级形态档案：复用 `kb_extension_g3.semantic` 的范围规则，并用属性映射表对应到 R13 属性。
- 规则与 LLM 的对比表。
- LLM 新增知识的审核页面。

这三项都依赖真实的抽取结果。没有结果之前不实现，以免依据 mock 数据调参。
