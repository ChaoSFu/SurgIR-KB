# Phase 9A：G3 来源权限审计（LLM 抽取用）

由 `scripts/prepare_g3_llm_extraction.py permissions` 生成，依据有三份：
- `configs/kb_extension_g3/source_registry.yaml`（G3 来源登记）；
- `configs/kb_v3/sources_v3.yaml` 中的 `llm_policy`（项目负责人 2026-12-01 的决定）；
- 各网站条款的核查记录。

| 来源 | 本地研究 | 自动抽取 | 第三方 LLM | 图片 | 再分发 | 说明 |
|---|---|---|---|---|---|---|
| G3-S01 Aesculap | 允许 | 允许 | **按负责人政策允许**（同 KB v3 M01） | 仅本地 | 不允许 | 条款要求商业使用需书面许可，未提及非商业使用、数据挖掘或 AI |
| G3-S02 KLS Martin | 允许 | 允许 | **按负责人政策允许**（同 M03） | 仅本地 | 不允许 | 版权所有；没有使用条款；无 robots.txt |
| G3-S03 Sklar | 允许 | 允许 | **按负责人政策允许**（同 M02） | 仅本地 | 不允许 | 只有销售条款 |
| G3-S04 / S05 DePuy Synthes | 待许可 | **不允许** | **不允许** | — | 不允许 | J&J 法律声明禁止用机器人或自动方式抓取、数据挖掘和复制 |
| G3-S06 TriMed | 待许可 | 待许可 | PERMISSION_BLOCKED | — | 不允许 | 只有销售条款，未取得任何内容 |
| G3-S07 Medtronic | 待许可 | 待许可 | PERMISSION_BLOCKED | — | 不允许 | 未找到使用条款 |
| G3-S08 Stryker | 待许可 | 待许可 | PERMISSION_BLOCKED | — | 不允许 | 未找到使用条款 |
| G3-T01 / T02 AO 手册（Springer） | 待许可 | 待许可 | PERMISSION_BLOCKED | — | 不允许 | 需付费，本地没有副本 |
| G3-T03 AO Surgery Reference | 待许可 | 待许可 | PERMISSION_BLOCKED | — | 不允许 | 未找到使用条款 |
| G3-T04 / T05 Elsevier 教材 | 无法获取 | — | UNAVAILABLE | — | — | 本地没有副本 |
| G3-L01 / L02 / L04 本地文档（KB v3 的 T01 / T02 / T04） | 允许 | 允许 | 不需要 | 仅本地 | 不允许 | 只有顺带提及，不抽取 |
| G3-L06（KB v3 的 T06，CC BY 4.0） | 允许 | 允许 | 不需要 | 逐图核对 | 署名后可再分发 | 同上 |

**批次**
- 共 114 个产品：S01 23、S02 21、S03 70。
- 排除 5 个身份待确认的产品。
- 只发送文本，不发送图片。

**不做的事**
- 不允许或未确认的来源不调用 API，不绕过网站限制，也不用模型自身的知识补齐事实。

**仍需负责人确认的两点**
1. KB v3 的 `llm_policy` 能否沿用到这批新的 G3 产品页。这些页面来自同样的三个网站，适用同样的条款。
2. 是否就此批准真实调用。
