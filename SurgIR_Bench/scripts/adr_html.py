#!/usr/bin/env python3
"""Local HTML of ADR intermediate results (evaluation side: shows the GT to the reader; embeds images: keep it local).

  python scripts/adr_html.py --sample-list retrieval/adr_dev_v2/pilot_20pairs.json --dataset-root <UFG-SIC root>
  python scripts/adr_html.py ... --run-dir results/ADR/dev_v2/<backend_model>/<run_id>       # with VLM observations

Per sample: the two query images, the R14 Top-20 with the KB values of every attribute that some candidate knows
(colour = scope), and per variant A1-A3 the attribute statistics (discriminability, observability prior, selection
score, status), the anonymous references exactly as the model sees them, and - with a run - the model's observations, the
support / refute evidence per candidate and the ranks before and after.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.adr import plan as adr_plan  # noqa: E402
from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402

SCOPE_CLS = {"type_common": "sc", "type_typical": "st", "variant": "sv"}


def ev_items(x: dict) -> str:
    return ", ".join(f"{i['attribute']}:{i['reason']}" for i in x["items"] if i["score"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/adr_v1.yaml")
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--run-dir")
    ap.add_argument("--out", default="reports/adr_pipeline_dev_v2.html")
    a = ap.parse_args()
    from PIL import Image
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    cfg = load_yaml(resolve_path(a.config))
    ids = read_json(resolve_path(a.sample_list))["sample_ids"]
    cands = {r["sample_id"]: r for r in read_jsonl(resolve_path(cfg["candidates"]["out_dir"]) / f"candidates_r14_top{cfg['candidates']['top_k']}.jsonl")}
    index = {r["index_id"]: r for r in read_jsonl(resolve_path(cfg["index"]["out_dir"]) / "evidence_index.jsonl")}
    names = {d["type_id"]: d.get("canonical_name", d["type_id"]) for d in read_jsonl(resolve_path(a.fineg_kb) / "descriptions.jsonl")}
    nm = lambda t: html.escape(names.get(t, t))  # noqa: E731
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl")}
    gt_all, _ = load_ground_truth(resolve_path(a.benchmark_root))
    cmap = gt_class_to_kb_type([gt_all[s] for s in ids], resolve_path(a.kb_root))
    data = resolve_path(a.dataset_root)
    run = {}
    if a.run_dir:
        rd = resolve_path(a.run_dir)
        cfg = read_json(rd / "run_manifest.json")["adr_config"]["settings"]       # plans rebuilt with the run's settings
        for v in ("A1", "A2", "A3"):
            if (rd / f"rankings_{v}.jsonl").exists():
                run[v] = {r["sample_id"]: r for r in read_jsonl(rd / f"rankings_{v}.jsonl")}
        calls = {c["call_key"]: c for c in read_jsonl(rd / "calls.jsonl")} if (rd / "calls.jsonl").exists() else {}
        mock = read_json(rd / "run_manifest.json")["model"].get("backend") == "mock"
    else:
        calls, mock = {}, False

    def b64(path, side):
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((side, side))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def fig(src, cap):
        return f"<figure><img src='{src}'><figcaption>{cap}</figcaption></figure>"

    body = ["<h1>ADR 中间结果（dev_v2）</h1>",
            "<p class='lead'>每个样本：输入图像；R14 前 20 名候选及其知识库属性值（深绿=类型共有，浅绿=类型典型，蓝=规格变体；空白=知识库未知）；"
            "A1/A2/A3 的属性统计、选择理由和送给模型的匿名参考图" + ("；模型观测、每个候选的支持/反驳证据和重排前后排名" if run else "（尚未运行 VLM）")
            + "。GT 只用于阅读，推理过程不读取。含测评图片和厂商目录图片，仅限本地查看。</p>"]
    if mock:
        body.append("<p class='warn'>MOCK 后端：观测是配置的字符串，不是模型输出。</p>")
    for s in ids:
        row = cands[s]
        cl = [c["type_id"] for c in row["candidates"]]
        g = cmap[gt_all[s]["class_id"]]
        gr = cl.index(g) + 1 if g in cl else None
        plans = {v: adr_plan.make_plan(row, v, index, cfg) for v in adr_plan.STRATEGIES}
        shown_attrs = []
        for v in plans:
            for x in plans[v]["selected"]:
                if x["attribute"] not in shown_attrs:
                    shown_attrs.append(x["attribute"])
        extra = [x["attribute"] for x in sorted(plans["A2"]["attribute_stats"], key=lambda x: -x["known_candidate_count"])
                 if x["known_candidate_count"] > 0 and x["attribute"] not in shown_attrs]
        cols = shown_attrs + extra[:max(0, 7 - len(shown_attrs))]
        q = qs[s]
        ims = "".join(fig(b64(data / i["path"], 230), "俯视图" if i["view"] == "topCam" else "侧视图") for i in q["images"])
        head = (f"<div class='hd'><b>{html.escape(gt_all[s]['original_label'])}</b> <span class='meta'><code>{s}</code> · GT 类型 {nm(g)} · "
                f"R14 排名 {gr or '20 名外'}</span></div>")
        trs = ["<tr><th>#</th><th>候选类型</th>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr>"]
        for i, t in enumerate(cl, 1):
            cells = []
            for c in cols:
                e = index.get(f"{t}|{c}")
                if e and e["can_support"]:
                    cells.append(f"<td class='{SCOPE_CLS[e['attribute_scope']]}'>{html.escape(' / '.join(e['attribute_values']))}{' ⊘' if e['can_refute'] else ''}</td>")
                else:
                    cells.append("<td></td>")
            trs.append(f"<tr class='{'gt' if t == g else ''}'><td>{i}</td><td>{nm(t)}</td>{''.join(cells)}</tr>")
        blocks = []
        for v, p in plans.items():
            st = {x["attribute"]: x for x in p["attribute_stats"]}
            rows_ = []
            for x in sorted(p["attribute_stats"], key=lambda x: (x["selected_status"] != "selected", -x["observation_score"], -x["discriminability_score"]))[:8]:
                rows_.append(f"<tr class='{'sel' if x['selected_status'] == 'selected' else ''}'><td>{x['attribute']}</td><td>{x['known_candidate_count']}</td>"
                             f"<td>{x['discriminable_candidate_pairs']} / {x['candidate_pairs']}</td><td>{x['discriminability_score']:.3f}</td>"
                             f"<td>{x['observability_prior']:.1f} ({x['preferred_view']})</td><td>{x['observation_score']:.3f}</td><td>{html.escape(x['selected_status'])}</td></tr>")
            refs = []
            for x in p["selected"]:
                for e in x["evidence"]:
                    cap = f"参考 {x['slot']}{e['ref_label']}：{x['attribute']} = {html.escape(e['value'])}<br><span class='meta'>{e.get('tier', '仅文本')}；来自 {nm(e['image_type_id']) if e.get('image_type_id') else '-'}</span>"
                    refs.append(fig(b64(resolve_path("knowledge") / e["file"], 150), cap) if e.get("file") else f"<div class='txt'>{cap}</div>")
            ob = ""
            if v in run and s in run[v]:
                r = run[v][s]
                c = calls.get(r.get("call_key")) or {}
                lines = "".join(f"<li><b>{o['attribute']}</b>: {html.escape(str(o['observed_value']))} · {o['status']}"
                                f"{' · ' + html.escape(str((o.get('raw') or {}).get('source_view'))) if o.get('raw') else ''}"
                                f"{' · ' + html.escape(str((o.get('raw') or {}).get('reason'))) if o.get('raw') else ''}</li>" for o in r["observations"])
                new = r["ranking"]
                ng = new.index(g) + 1 if g in new else None
                ev = "".join(f"<tr class='{'gt' if x['type_id'] == g else ''}'><td>{x['r14_rank']} → {new.index(x['type_id']) + 1}</td><td>{nm(x['type_id'])}</td>"
                             f"<td>{x['rank_score']:.3f}</td><td>{x['evidence']:+.2f}</td><td>{x['final']:.3f}</td>"
                             f"<td>{ev_items(x)}</td></tr>"
                             for x in sorted(r["candidates"], key=lambda x: new.index(x["type_id"]))[:8])
                ob = (f"<div class='sl'>模型观测（解析 {r['parse_status']}{'，复用相同输入的调用' if r.get('reused_call') else ''}）</div><ul>{lines}</ul>"
                      f"<details><summary>原始回答</summary><pre>{html.escape(str(c.get('raw_response')))}</pre></details>"
                      f"<div class='sl'>重排后前 8 名（GT 排名 {gr} → {ng}）</div><table class='ev'><tr><th>排名</th><th>候选</th><th>排名分</th><th>证据</th><th>总分</th><th>支持 / 反驳</th></tr>{ev}</table>")
            blocks.append(f"<div class='var'><h3>{v} {adr_plan.STRATEGIES[v]}</h3><table class='st'><tr><th>属性</th><th>已知候选</th><th>可区分候选对</th>"
                          f"<th>判别性</th><th>可观察性先验</th><th>选择分</th><th>状态</th></tr>{''.join(rows_)}</table>"
                          f"<div class='figs'>{''.join(refs) or '<i>无参考</i>'}</div>{ob}</div>")
        body.append(f"<div class='case'>{head}<div class='figs'>{ims}</div><table class='mx'>{''.join(trs)}</table>{''.join(blocks)}</div>")
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>ADR intermediate results</title><style>" + CSS
                   + "</style></head><body>" + "\n".join(body) + "</body></html>", encoding="utf-8")
    print(out, round(out.stat().st_size / 1e6, 2), "MB")
    return 0


CSS = """
body{font:13px/1.45 -apple-system,'PingFang SC','Helvetica Neue',sans-serif;color:#1d1d1f;background:#f5f5f4;margin:0;padding:24px 30px}
h1{font-size:20px;margin:0 0 6px}h3{font-size:14px;margin:12px 0 4px}.lead{max-width:1200px}.warn{color:#a32424;font-weight:600}
.case{background:#fff;border-radius:10px;padding:12px 14px;margin:12px 0 20px;box-shadow:0 1px 2px rgba(0,0,0,.06)}
.meta{color:#666;font-size:12px}.figs{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0}figure{margin:0;width:236px}
figure img{display:block;max-width:230px;border:1px solid #e3e3e0;border-radius:5px}figcaption{font-size:11.5px;color:#444;margin-top:3px}
.var figure{width:156px}.var figure img{max-width:150px}.txt{width:150px;font-size:11.5px;border:1px dashed #ccc;border-radius:5px;padding:6px}
table{border-collapse:collapse;font-size:12px;margin:6px 0}td,th{border:1px solid #e3e3e0;padding:2px 6px;text-align:left}th{background:#fafaf9}
tr.gt td{font-weight:600;background:#fff7e0}tr.sel td{background:#eef4ff}td.sc{background:#cfe8d0}td.st{background:#eaf5ea}td.sv{background:#e3ecfb}
.var{border-top:1px solid #eee;margin-top:8px}.sl{font-size:12px;color:#666;margin:6px 0 2px}pre{white-space:pre-wrap;font-size:11px;background:#fafaf9;padding:6px}
"""

if __name__ == "__main__":
    sys.exit(main())
