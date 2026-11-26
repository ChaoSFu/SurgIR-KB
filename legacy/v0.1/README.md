# SurgIR-KB V0.1 — 手术器械外部视觉知识库

目标：仅使用 Aesculap、Sklar、KLS Martin 官方产品资料，构建与 UFG-SIC / HOSPI-Tools 测评图片隔离的训练无关知识库。

## 已交付
- 9 个官网核验过的 SKU（Aesculap 3、Sklar 4、KLS Martin 2），以事实字段而非长篇原文保存。
- 4 个实际网页预览核验过的图片 URL（2 个 Sklar、2 个 KLS Martin），未获得本地图片字节；不是可直接计算 embedding 的完整图片库。
- 两组 SKU 级判别性属性示例，观察条件是研究假设而非厂商原文，待专家审核。
- 官方目录入口、产品链接、一个 KLS Martin 官方普外科 PDF 链接；PDF 未下载。
- 有界目录发现、网页提取、单位归一化、知识卡片输出、可选图片下载工具。

## 本地运行 (macOS / Linux, Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
python -m unittest discover -s tests -v
python build_kb.py normalize --out work/cards.jsonl
```

默认不联网、不接触测评图片。仅在核查网站条款、robots.txt 和科研使用授权，确认允许自动访问后，运行以下命令。网络程序拒绝无法读取 robots.txt 或禁止访问的页面，不绕过登录、验证码或访问限制。遇到限制改用获授权的官方 PDF 或手动保存产品页面。请不要把 `--authorized` 视为取得授权。

```bash
# 先对少量已知产品页面验证解析器
python build_kb.py fetch --urls data/verified_product_urls.txt --limit 9 --out work --authorized
# 目录发现（有界；目录结构、分页、JS 渲染或 robots 限制会影响覆盖）
python build_kb.py discover --urls data/catalog_entries.txt --limit 40 --depth 2 --out work --authorized
# 人工确认 product_urls.txt 的专科范围、产品类别与许可后再抓取
python build_kb.py fetch --urls work/product_urls.txt --limit 30 --out work --authorized
python build_kb.py normalize --raw-dir work/products --out work/cards.jsonl
# 图片授权确认后才执行
python build_kb.py images --cards work/cards.jsonl --out work --authorized
```

`discover` 的入口只是候选目录，不保证能遍历全部相关产品；它可能包含非目标专科、套装和组件。检查产品链接后再导入。网络适配器未在真实网站端到端测试；本地环境无法直接访问网站。离线单测使用人工构造的 HTML fixture，而非官网 HTML 快照。产品解析规则需要按实际 HTML 修订，尤其 Sklar 的 JS 列表、Aesculap 图片 CDN、KLS Martin 图片链接。对于 PDF，仅提供了目录入口，尚未实现 PDF 表格/产品图片配对。下载器目前只支持可解码的栅格图像，并非所有官网 EPS/其他格式都可处理。

## 文件及审计
- `data/verified_products.jsonl`：原始事实记录及来源；`sample_cards.jsonl`：标准化示例卡片。
- `data/discriminative_pairs.jsonl`：两组有明确属性差异的产品；不等于完整的类别判别知识。
- `work/raw/`：网页快照及哈希；`work/products/`：解析结果；`work/*_errors.jsonl`：失败日志。
- `work/cards.jsonl`：按 manufacturer + SKU 去重后的产品卡；`work/cards_with_images.jsonl`：尝试下载后的状态、哈希、分辨率。

## 必须保留的质量边界
- SKU 级事实不自动推广到全类别；跨品牌标准类型仅是规则候选，需要审核。
- 目录标签中无单位的数字（如 95）不猜测；单位仅在源明确时转换。官方标称英寸与毫米可能有四舍五入差异，保留原值。
- 不将低分辨率全图裁剪后假称独立局部参考图；当前没有生成部件 bbox 或裁剪图。自动部件定位及质量审核需后续实现，建议先用冻结 VLM 做结构化标注并人工抽查。
- 官网图片 URL、下载成功、识别部件、判别证据可用是不同状态；缺失字段保留空值或待核验。
- 不以评测图片构建知识库或根据 test bad case 调整；类别映射和知识覆盖率审计另外进行。
- 官网内容及图像公开可见不代表可再发布。许可未确认前不得公开分发图片和整站快照。

## 下一阶段
完成三个网站的实际网页适配和授权确认，批量采集；补足同义词/类型/规格的规范词表，建立跨产品判别属性表；利用冻结 VLM 做部件标注和可观察性检查；最后单独对 UFG-SIC/HOSPI-Tools 做覆盖审计。当前 V0.1 是可运行的起步工具，而非完整生产级知识库。
