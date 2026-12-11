# SurgIR Experiment Registry

Every experimental result of SurgIR-KB — searchable, comparable under explicit conditions, reproducible in provenance, and traceable to its original evidence.

## 打开方式

- 交互页面：双击 `index.html`（file:// 离线可用，数据内嵌，无外部依赖）。
- 机器可读：`experiment_registry.json`（全部字段）、`experiment_registry.csv`（扁平，一行 = 一条评价记录）、`experiment_registry.schema.json`。

## 文件

| File | Content |
|---|---|
| topcam_only_results.md | TopCam-only 专项：表 A test_v2、表 B dev_v2、表 C HOSPI 匹配子集、表 D 监督视角条件、表 E 缺失基线 |
| all_experiment_results.md | 按阶段 / 数据集 / 视角分组的全部记录 |
| ufgsic_benchmark.md | UFG-SIC dev_v2 / test_v2 × TopCam / SideView / Dual-view |
| hospi_benchmark.md | HOSPI G1 / G1+G2 / G2 / G3（All / Covered / 子集）与敏感性分析 |
| method_evolution.md | 各阶段假设、模块、结果、决策、保留 / 淘汰 |
| negative_results.md | 负面结果与门槛停止的实验 |
| knowledge_base_comparison.md | 只在其他条件相同时比较 KB 版本 |
| comparable_leaderboards.md | 条件完全一致时的排行榜（按 KB 分组） |
| missing_experiments.md | 未执行 / 未同步 / 缺失资产 / 只在 dev 上评价的方法 |
| result_conflicts.md | 冲突与定义差异 |
| registry_audit.md | 扫描范围、完整性检查、交叉核验、人工审计清单 |
| method_registry.yaml | 规范方法、别名（phase:arm）、配置哈希 |
| source_manifest.json | 全部来源：路径、commit、sha256、状态；缺失资产；发现未导入文件 |
| registry_summary.json | 统计 |

## 当前统计

| Item | Value |
|---|---|
| evaluation records | 1315 |
| completed | 1306 |
| unique evaluations after dedup | 1153 |
| independent runs | 1121 |
| method configurations (config hashes) | 654 |
| canonical methods | 548 |
| phases | 33 |
| strict TopCam-only records | 234 |
| conflicts / definitional notes | 68 |

## 更新

```bash
cd SurgIR_Bench
python scripts/build_experiment_registry.py          # rescan all checkouts, rebuild JSON / CSV / YAML / Markdown
python scripts/render_experiment_dashboard.py        # rebuild index.html from experiment_registry.json
python scripts/validate_experiment_registry.py       # schema, dedup, TopCam rules, CSV = JSON, source hashes
```

新阶段请直接输出 `docs/experiment_result_schema.md` 规定的标准化 summary JSON（`schema: surgir-experiment-result/v1`）；构建脚本会自动发现并导入。旧阶段用 `src/surgir_bench/experiment_registry/adapters/` 中的解析器导入，不修改历史代码与结果。
