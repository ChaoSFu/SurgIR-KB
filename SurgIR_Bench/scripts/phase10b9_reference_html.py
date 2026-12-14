#!/usr/bin/env python3
"""Phase 10B.9 Stage A: local reference quality review page (never committed: it shows manufacturer images).

  python scripts/phase10b9_reference_html.py      # after phase10b9_reference_audit.py
  -> reports/phase10b9_reference_quality_review.html + reports/phase10b9_assets/ref_qwen/*.png

Shows, per reference: Reference ID, KB type and its evaluation mapping, original resolution, the full original image (zoomable to
original pixels), source URL / product names / PDF page, the cached Qwen instrument-box crop (10B.6 step 3, no new call) and exact /
near duplicates as facts. Shows no retrieval error, GT match score, test accuracy, KB image-role heuristic or rule-based check item.
Annotations: browser local storage (auto-save), JSON export / import (reports/phase10b9_reference_annotation_schema.json).
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import read_json, resolve_path, utc_now  # noqa: E402

FIELDS = ["category_validity", "image_scope", "instrument_count", "articulation_state", "viewpoint", "image_type",
          "key_structure_visibility", "retrieval_usage"]


def page_manifest(refs: list[dict]) -> str:
    return hashlib.sha256("\n".join(f"{r['rid']}|{r['image_id']}|{r['type_id']}" for r in refs).encode()).hexdigest()


def order(refs: list[dict], priority: list[str]) -> list[dict]:
    pri = {t: i for i, t in enumerate(priority)}
    return sorted(refs, key=lambda r: (pri.get(r["type_id"], len(pri)), str(r.get("family") or "~"), r["type_id"], r["index"]))


def main() -> int:
    from PIL import Image
    c = K.cfg()
    A = read_json(resolve_path("reports/phase10b9_reference_audit.json"))
    refs = A["references"]
    schema = read_json(resolve_path("../reports/phase10b9_reference_annotation_schema.json"))
    boxes = read_json(K.checked(c["inputs"]["reference_boxes"]))
    out_dir = resolve_path("reports")
    asset = out_dir / "phase10b9_assets" / "ref_qwen"
    asset.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in order(refs, c["stage_a"]["priority_types"]):
        b = boxes["boxes"][r["rid"]]
        fb = boxes["fallback"].get(r["rid"])
        im = Image.open(K.ref_path(r)).convert("RGB")
        crop = im.crop(tuple(int(round(v)) for v in b))
        cp = asset / f"{r['rid']}.png"
        crop.save(cp)
        rows.append({"rid": r["rid"], "image_id": r["image_id"], "type_id": r["type_id"], "eval_type": r["eval_type"], "family": r["family"],
                     "size": r["size"], "src": os.path.relpath(K.ref_path(r), out_dir), "crop": os.path.relpath(cp, out_dir), "crop_box": b,
                     "crop_size": list(crop.size), "crop_fallback": fb, "source_type": r["source_type"], "source_url": r["source_url"],
                     "source_page": r["source_page"], "source_bbox": r["source_bbox_xyxy"],
                     "products": [{k: p.get(k) for k in ("manufacturer", "sku", "original_name", "matched_pattern", "matched_on", "mapping_confidence",
                                                         "mapping_status", "product_url")} for p in r["products"]],
                     "duplicates": [{**d, "other_type": next(x["type_id"] for x in refs if x["rid"] == d["other"])} for d in r["duplicates"]],
                     "priority": r["type_id"] in c["stage_a"]["priority_types"]})
    pm = page_manifest(sorted(refs, key=lambda r: r["index"]))
    data = json.dumps({"rows": rows, "fields": {f: schema["fields"][f]["values"] for f in FIELDS}, "meaning": {f: schema["fields"][f]["meaning"] for f in FIELDS},
                       "manifest": pm, "schema": schema["schema"]}, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.replace("__DATA__", data).replace("__GENERATED__", html.escape(utc_now()))
    p = out_dir / "phase10b9_reference_quality_review.html"
    p.write_text(page)
    print(p, len(rows), "references; page manifest", pm[:16])
    return 0


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 10B.9 参考图质量审查（本地）</title>
<style>
body{font:13px/1.45 -apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;z-index:5;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.card{background:#fff;margin:12px 14px;padding:10px 12px;border:1px solid #ddd;border-radius:6px;display:grid;grid-template-columns:340px 1fr 430px;gap:14px}
.card.done{border-left:6px solid #3a7}.card.pri{box-shadow:inset 0 0 0 1px #c96}
.imgs img{max-width:330px;max-height:240px;border:1px solid #ccc;background:repeating-conic-gradient(#eee 0 25%,#fff 0 50%) 50%/16px 16px;cursor:zoom-in;display:block;margin-bottom:6px}
.imgs .crop img{max-height:130px}
.meta td{padding:1px 6px 1px 0;vertical-align:top}.meta td:first-child{color:#666;white-space:nowrap}
.form .row{margin:3px 0}.form .row b{display:inline-block;width:170px;font-weight:600}
.form label{margin-right:8px;white-space:nowrap}textarea{width:100%;height:44px}
.small{color:#777;font-size:12px}.tag{display:inline-block;background:#eee;border-radius:3px;padding:0 5px;margin:1px}
#modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:20}#modal .bar{color:#fff;padding:6px 10px}
#modal .bar button{margin-right:6px}#modal .view{position:absolute;top:40px;left:0;right:0;bottom:0;overflow:auto;text-align:center}
#modal img{image-rendering:pixelated;background:#fff}
</style></head><body>
<header><b>Phase 10B.9 参考图质量审查</b><span id="prog"></span>
<label>筛选 <select id="flt"><option value="all">全部</option><option value="pri">优先核验类型</option><option value="todo">未完成</option></select></label>
<label>类型 <select id="typ"><option value="">（全部）</option></select></label>
<button id="exp">导出 JSON</button><label>导入 <input type="file" id="imp" accept=".json"></label>
<input id="who" placeholder="标注人（可选）" size="12">
<span class="small">进度自动保存在本浏览器。本页不显示任何检索结果、匹配分数或准确率。生成于 __GENERATED__</span></header>
<div id="list"></div>
<div id="modal"><div class="bar"><button data-z="fit">适应窗口</button><button data-z="1">1×（原始像素）</button><button data-z="2">2×</button><button data-z="4">4×</button><button id="close">关闭 (Esc)</button><span id="mcap"></span></div><div class="view"><img id="mimg"></div></div>
<script>
const D=__DATA__;const KEY="p10b9_ref_review_"+D.manifest.slice(0,16);
let LS=null;try{LS=window.localStorage;LS.getItem("x")}catch(e){LS=null}let S=JSON.parse((LS&&LS.getItem(KEY))||"{}");
const LBL={category_validity:"类别是否正确",image_scope:"图像范围",instrument_count:"器械数量",articulation_state:"张合状态",viewpoint:"视角",image_type:"图像类型",key_structure_visibility:"关键结构可见性",retrieval_usage:"检索用途建议"};
function esc(s){return String(s==null?"":s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function save(){if(LS){try{LS.setItem(KEY,JSON.stringify(S))}catch(e){}}else{document.getElementById("prog").title="本地存储不可用：请定期导出 JSON"}prog()}
function prog(){const n=D.rows.filter(r=>(S[r.rid]||{}).done).length;document.getElementById("prog").textContent=`已完成 ${n} / ${D.rows.length}`}
function card(r){const a=S[r.rid]||{};const d=document.createElement("div");d.className="card"+(a.done?" done":"")+(r.priority?" pri":"");d.id=r.rid;
 const prods=r.products.map(p=>`<div>${esc(p.manufacturer)} ${esc(p.sku)}：<b>${esc(p.original_name)}</b><br><span class="small">名称规则 ${esc(p.matched_pattern)}（${esc(p.matched_on)}，置信度 ${esc(p.mapping_confidence)}，${esc(p.mapping_status)}）${p.product_url?` · <a href="${esc(p.product_url)}" target="_blank" rel="noreferrer">产品页</a>`:""}</span></div>`).join("");
 const dups=r.duplicates.length?r.duplicates.map(x=>`<span class="tag">${({exact:"完全重复",near_identical:"近乎相同",possible_same_source:"可能同源（需核验）"})[x.tier]||x.tier}：<a href="#${x.other}">${x.other}</a>（${esc(x.other_type.replace("type:",""))}；像素相关 ${x.pixel_corr}，SigLIP2 cos ${x.siglip2_max_cosine}）</span>`).join(" "):"无";
 let f="";for(const k in D.fields){f+=`<div class="row" title="${esc(D.meaning[k])}"><b>${LBL[k]}</b>`+D.fields[k].map(v=>`<label><input type="radio" name="${r.rid}_${k}" value="${v}" ${a[k]===v?"checked":""}>${v}</label>`).join("")+"</div>"}
 d.innerHTML=`<div class="imgs"><img src="${esc(r.src)}" data-cap="${r.rid} 原图 ${r.size[0]}×${r.size[1]}" loading="lazy"><div class="crop small">Qwen 器械框裁剪 ${r.crop_size[0]}×${r.crop_size[1]}${r.crop_fallback?"（回退为整图："+esc(r.crop_fallback)+"）":""}<img src="${esc(r.crop)}" data-cap="${r.rid} Qwen 裁剪" loading="lazy"></div></div>
 <div class="meta"><table><tr><td>Reference ID</td><td><b>${r.rid}</b>　<span class="small">${esc(r.image_id)}</span></td></tr>
 <tr><td>原始类别</td><td><b>${esc(r.type_id)}</b></td></tr><tr><td>评价映射</td><td>${esc(r.eval_type)} · L1 ${esc(r.family)}</td></tr>
 <tr><td>原始分辨率</td><td>${r.size[0]} × ${r.size[1]}</td></tr><tr><td>来源</td><td>${esc(r.source_type)}${r.source_page!=null?` · PDF 第 ${r.source_page} 页`:""}${r.source_bbox?` · 页内框 [${r.source_bbox.map(v=>Math.round(v)).join(", ")}]`:""}<br>${r.source_url?`<a href="${esc(r.source_url)}" target="_blank" rel="noreferrer">${esc(r.source_url.slice(0,90))}</a>`:"—"}</td></tr>
 <tr><td>产品</td><td>${prods||"—"}</td></tr><tr><td>重复</td><td>${dups}</td></tr></table></div>
 <div class="form">${f}<div class="row"><b>备注</b><textarea name="${r.rid}_notes">${esc(a.notes||"")}</textarea></div>
 <div class="row"><label><input type="checkbox" name="${r.rid}_done" ${a.done?"checked":""}> 本图标注完成</label> <span class="small">${a.updated_at?"更新于 "+esc(a.updated_at):""}</span></div></div>`;
 d.addEventListener("change",e=>{const t=e.target;const k=t.name.slice(r.rid.length+1);const o=S[r.rid]||{image_id:r.image_id,type_id:r.type_id};
  if(k==="done")o.done=t.checked;else o[k]=t.value;o.updated_at=new Date().toISOString();S[r.rid]=o;d.className="card"+(o.done?" done":"")+(r.priority?" pri":"");save()});
 d.addEventListener("input",e=>{if(e.target.tagName==="TEXTAREA"){const o=S[r.rid]||{image_id:r.image_id,type_id:r.type_id};o.notes=e.target.value;o.updated_at=new Date().toISOString();S[r.rid]=o;save()}});
 return d}
function render(){const L=document.getElementById("list");L.innerHTML="";const fl=document.getElementById("flt").value,ty=document.getElementById("typ").value;
 for(const r of D.rows){if(fl==="pri"&&!r.priority)continue;if(fl==="todo"&&(S[r.rid]||{}).done)continue;if(ty&&r.type_id!==ty)continue;L.appendChild(card(r))}prog()}
const ts=[...new Set(D.rows.map(r=>r.type_id))];const sel=document.getElementById("typ");for(const t of ts){const o=document.createElement("option");o.value=t;o.textContent=t.replace("type:","");sel.appendChild(o)}
document.getElementById("flt").onchange=render;sel.onchange=render;
document.getElementById("exp").onclick=()=>{const refs={};for(const r of D.rows){if(S[r.rid])refs[r.rid]={image_id:r.image_id,type_id:r.type_id,...S[r.rid]}}
 const o={schema:D.schema,annotator:document.getElementById("who").value,page_manifest_sha256:D.manifest,exported_at:new Date().toISOString(),references:refs};
 const b=new Blob([JSON.stringify(o,null,1)],{type:"application/json"});const u=URL.createObjectURL(b);const x=document.createElement("a");x.href=u;x.download="phase10b9_reference_annotations.json";x.click()};
document.getElementById("imp").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);if(o.page_manifest_sha256!==D.manifest&&!confirm("导入文件的页面清单与本页不同，仍然导入？"))return;
 for(const k in o.references){S[k]={...(S[k]||{}),...o.references[k]}}save();render()})};
const M=document.getElementById("modal"),MI=document.getElementById("mimg");let Z="fit";
function zoom(z){Z=z;if(z==="fit"){MI.style.width="";MI.style.maxWidth="98%";MI.style.maxHeight="calc(100vh - 60px)"}else{MI.style.maxWidth="none";MI.style.maxHeight="none";MI.style.width=(MI.naturalWidth*z)+"px"}}
document.addEventListener("click",e=>{if(e.target.matches(".imgs img")){MI.src=e.target.src;document.getElementById("mcap").textContent=e.target.dataset.cap;M.style.display="block";MI.onload=()=>zoom(Z)}});
document.querySelectorAll("#modal [data-z]").forEach(b=>b.onclick=()=>zoom(b.dataset.z==="fit"?"fit":+b.dataset.z));
document.getElementById("close").onclick=()=>M.style.display="none";document.addEventListener("keydown",e=>{if(e.key==="Escape")M.style.display="none"});
render();
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
