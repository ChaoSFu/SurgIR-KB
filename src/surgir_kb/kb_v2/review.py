"""Local HTML review page of KB v2 (reports/kb_v2/kb_v2_review.html, git-ignored: it quotes source sentences and embeds
source images). Organised by instrument type: KB v1 knowledge, the educational additions with source link, locator and
sentence, conflicts, direct and derived contrasts, candidate images with licence status, and review status."""
from __future__ import annotations

import base64
import html
import io
from collections import defaultdict

from ..common.core import PROJECT_ROOT


def _thumb(path, side=220) -> str | None:
    try:
        from PIL import Image
        with Image.open(PROJECT_ROOT / path) as im:
            im = im.convert("RGB")
            im.thumbnail((side, side))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=78)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return None


def render(built: dict, derived: dict, sources: list[dict], names: dict, out_path) -> None:
    e = html.escape
    facts = {f["fact_id"]: f for f in derived["facts"]}
    src = {s["source_id"]: s for s in sources}
    recs = defaultdict(list)
    for r in built["records"]:
        recs[r["instrument_type_id"]].append(r)
    imgs = defaultdict(list)
    ents = {x["entity_id"]: x for x in derived["entities"]}
    for i in derived["images"]:
        if i.get("kept"):
            for eid in i.get("entity_ids") or []:
                for t in ents.get(eid, {}).get("type_ids", []):
                    imgs[t].append(i)
    cons = defaultdict(list)
    for c in built["contrasts"]:
        ts = c.get("instrument_type_ids") or (c.get("subject_type_ids", []) + c.get("compared_type_ids", []))
        if c["contrast_origin"] == "direct" or any(x["uses_education"] for x in c.get("distinguishing_attributes", [])):
            for t in ts:
                cons[t].append(c)
    body = ["<h1>SurgIR-KB v2 审核页面（本地）</h1><p class='lead'>按器械类型列出 KB v1 知识与六个教育来源新增的知识。所有新增内容均为待审核状态；"
            "原句和图片仅用于本地审核，不得上传或公开。</p><h2>来源</h2><table><tr><th>ID</th><th>来源</th><th>访问</th><th>本地研究</th><th>第三方 LLM</th>"
            "<th>再发布</th><th>抽取</th><th>事实数</th></tr>"]
    for s in sources:
        ls = s["licence_status"]
        body.append(f"<tr><td>{s['source_id']}</td><td><a href='{e(s['canonical_url'])}'>{e(s['source_name'])}</a></td><td>{e(str(s['access_status']))}</td>"
                    f"<td>{ls['local_research']}</td><td>{ls['third_party_llm']}</td><td>{ls['public_redistribution']}</td><td>{s['extraction_status']}</td><td>{s['n_facts']}</td></tr>")
    body.append("</table>")
    for t in sorted(t for t, rs in recs.items() if any(any(src_ != "KBv1" for src_ in r["sources"]) for r in rs)):
        rs = sorted(recs[t], key=lambda r: (r["visual_granularity"], r["attribute"]))
        rows = []
        for r in rs:
            v1 = [y for y in r["values"] if y["origin"] == "kb_v1"]
            v2 = [y for y in r["values"] if y["origin"] == "education"]
            v1s = ", ".join(f"{e(y['value'])} <span class='m'>({y['scope']}, {y.get('n_products')} 产品)</span>" for y in v1) or "—"
            v2s = []
            for y in v2:
                ev = "".join(f"<div class='ev'><b>{f['source_id']}</b> <span class='m'>{e(f['source_locator'])} · {f['evidence_status']}</span><br>{e(f['supporting_evidence'])}</div>"
                             for i in y["supporting_fact_ids"] for f in [facts.get(i)] if f)
                v2s.append(f"<div><b>{e(y['value'])}</b> <span class='m'>({y['polarity']}, {y['scope']}{', ' + ' '.join(y.get('qualifier') or []) if y.get('qualifier') else ''})</span>{ev}</div>")
            cf = f"<div class='bad'>冲突：{e(str(r['conflict']['pairs']))}</div>" if r["conflict"] else ""
            rows.append(f"<tr class='{'new' if v2 else ''}'><td>{r['attribute']}</td><td>{r['visual_granularity']}</td><td>{v1s}</td><td>{''.join(v2s) or '—'}{cf}</td></tr>")
        cl = "".join(f"<li>{c['contrast_origin']}: {e(str(c.get('instrument_type_ids') or c.get('compared_type_ids') or c.get('compared_labels')))} — "
                     f"{e(', '.join(x['attribute'] for x in c.get('distinguishing_attributes', [])) or c.get('supporting_evidence', '')[:200])}</li>" for c in cons.get(t, []))
        ims = "".join(f"<figure><img src='{u}'><figcaption>{e(i['source_id'])} · {e(i.get('caption') or '')[:80]}<br><span class='m'>{e(i.get('association_basis') or '')} · "
                      f"{e(i.get('licence_status') or '')} · {i.get('image_type')} · 未激活</span></figcaption></figure>"
                      for i in imgs.get(t, [])[:8] for u in [_thumb(i["local_path"])] if u)
        body.append(f"<div class='type'><h2>{e(names.get(t, t))} <span class='m'>{t}</span></h2><table><tr><th>属性</th><th>粒度</th><th>KB v1</th><th>KB v2 新增</th></tr>"
                    f"{''.join(rows)}</table>{'<h3>对比知识</h3><ul>' + cl + '</ul>' if cl else ''}{'<h3>候选参考图</h3><div class=figs>' + ims + '</div>' if ims else ''}</div>")
    un = sorted({(x["source_id"], x["label"]) for x in derived["entities"] if x["status"] == "unmapped"})
    body.append("<h2>未映射的实体（分类扩展建议，未加入 94 类）</h2><ul>" + "".join(f"<li>{s} · {e(l)}</li>" for s, l in un) + "</ul>")
    css = ("body{font:13px/1.45 -apple-system,'PingFang SC',sans-serif;margin:24px;color:#1d1d1f;background:#f6f6f5}table{border-collapse:collapse;margin:6px 0;background:#fff}"
           "td,th{border:1px solid #e1e1de;padding:3px 7px;vertical-align:top;text-align:left}tr.new td{background:#f3f8ff}.m{color:#777;font-size:11.5px}"
           ".ev{font-size:12px;border-left:3px solid #ccd;padding-left:6px;margin:3px 0}.bad{color:#a32424;font-weight:600}.type{background:#fff;padding:10px 14px;"
           "margin:14px 0;border-radius:8px}.figs{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0;width:230px}figure img{max-width:220px;border:1px solid #ddd}"
           "figcaption{font-size:11.5px}.lead{max-width:1100px}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>KB v2 review</title><style>{css}</style></head><body>{''.join(body)}</body></html>",
                        encoding="utf-8")
