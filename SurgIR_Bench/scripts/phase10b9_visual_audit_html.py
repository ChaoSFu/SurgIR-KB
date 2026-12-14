#!/usr/bin/env python3
"""Phase 10B.9 Stage D: original-resolution blind A/B discrimination page for the Phase 10B.8 confusion pairs (local, never committed).

  python scripts/phase10b9_visual_audit_html.py
  -> reports/phase10b9_visual_audit.html, reports/phase10b9_visual_audit_key.json (answer key, local only),
     reports/phase10b9_assets/visual/ (opaque symlinks to the original images)

Items per confusion pair and split: the GT-side images shown in the 10B.8 local pages (first <= 4 unique images, in record order,
whose F-T02 / A04 / C10 top-1 is the confuser) plus the same number of control images whose GT is the confuser type (seed 0).
Candidates A / B = all references of the two evaluation types with their names, order random (seed 0). The page holds no GT, no
model prediction and no class-revealing path; the key is written to a separate local file. The images were shown with GT in the
10B.8 retrospective pages, so the results are diagnostics, not an independent blind accuracy.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import read_json, resolve_path, utc_now  # noqa: E402

METHODS = ("C07", "C05", "C10")


def select(per_record: dict, ids: list[str], pair: dict, n_max: int, seed: int, split: str) -> list[tuple[str, str]]:
    """[(sample_id, side)] side = 'gt' (10B.8 page images) or 'control' (GT = confuser)."""
    gt, cf = pair["gt"], pair["confuser"]
    chosen, seen = [], set()
    for s in ids:
        v = per_record[s]
        if v["gt"] == gt and v["image"] not in seen and any(v["pred"][n] == cf for n in METHODS):
            seen.add(v["image"])
            chosen.append((s, "gt"))
            if len(chosen) >= n_max:
                break
    pool, pseen = [], set()
    for s in ids:
        v = per_record[s]
        if v["gt"] == cf and v["image"] not in pseen:
            pseen.add(v["image"])
            pool.append(s)
    rnd = random.Random(f"{seed}|{split}|{gt}|{cf}")
    ctrl = rnd.sample(pool, min(len(chosen), len(pool)))
    return chosen + [(s, "control") for s in ctrl]


def main() -> int:
    c = K.cfg()
    sd = c["stage_d"]
    RUN7 = __import__("run_phase10b7")
    refs = read_json(resolve_path("reports/phase10b9_reference_audit.json"))["references"]
    tax = K.taxonomy()
    ev = tax["eval_type"]
    out_dir = resolve_path("reports")
    A = out_dir / "phase10b9_assets" / "visual"
    names = {}
    kb_src = resolve_path("..") / "src"
    sys.path.insert(0, str(kb_src))
    from surgir_kb.normalization import names as N
    for ty in N.taxonomy()["types"]:
        names[f"type:{ty['id']}"] = ty["name"]
    raw = []
    for split in ("dev", "test"):
        R8 = read_json(K.checked(c["inputs"]["phase10b8"][split]))
        ctx = RUN7.Ctx(K.args_ns(), split)
        q = ctx.IN.query_index(ctx.bench / "questions.jsonl", ctx.ids)
        side = [q["images"][r] for r in q["side_rows"]]
        for p in R8["d05"]["focus_pairs"]:
            for s, kind in select(R8["per_record"], ctx.ids, p, sd["per_pair_per_split_max"], sd["seed"], split):
                i = ctx.ids.index(s)
                raw.append({"split": split, "sample_id": s, "kind": kind, "gt": R8["per_record"][s]["gt"], "pair": [p["gt"], p["confuser"]],
                            "top": ctx.top[i]["path"], "top_sha": ctx.top[i]["sha256"], "side": side[i]["path"]})
    rnd = random.Random(sd["seed"])
    rnd.shuffle(raw)
    items, key = [], {}
    data_root = resolve_path("FGVC12_CVPR2025_Datasets")
    for n, x in enumerate(raw, 1):
        iid = f"V{n:03d}"
        a_is_gt = rnd.random() < 0.5
        other = x["pair"][1] if x["gt"] == x["pair"][0] else x["pair"][0]
        cand = {"A": x["gt"] if a_is_gt else other, "B": other if a_is_gt else x["gt"]}
        top = K.opaque_link(data_root / x["top"], A / f"{iid}_q.png")
        sv = K.opaque_link(data_root / x["side"], A / f"{iid}_side.png")
        it = {"id": iid, "query": os.path.relpath(top, out_dir), "side": os.path.relpath(sv, out_dir), "cands": {}}
        for k, e in cand.items():
            kb = [t for t in sorted({r["type_id"] for r in refs}) if ev.get(t, t) == e]
            it["cands"][k] = {"names": [names.get(t, t) for t in kb],
                              "refs": [{"rid": r["rid"], "src": os.path.relpath(K.ref_path(r), out_dir), "size": r["size"]} for r in refs if r["type_id"] in kb]}
        items.append(it)
        key[iid] = {"answer": "A" if a_is_gt else "B", "gt_eval_type": x["gt"], "candidates": cand, "pair": x["pair"], "kind": x["kind"],
                    "split": x["split"], "sample_id": x["sample_id"], "top_sha256": x["top_sha"]}
    manifest = hashlib.sha256("\n".join(f"{i['id']}|{key[i['id']]['top_sha256']}|{','.join(sorted(key[i['id']]['candidates'].values()))}"
                                        for i in items).encode()).hexdigest()
    data = json.dumps({"items": items, "manifest": manifest}, ensure_ascii=False).replace("</", "<\\/")
    folders = {x["top"].split("/")[1] for x in raw}
    if any(x["sample_id"] in data for x in key.values()) or '"answer"' in data or any(f in data for f in folders):
        raise SystemExit("page data would reveal the key")
    page = TEMPLATE.replace("__DATA__", data).replace("__GENERATED__", html.escape(utc_now()))
    (out_dir / "phase10b9_visual_audit.html").write_text(page)
    K.write(out_dir / "phase10b9_visual_audit_key.json", {"schema": "phase10b9-visual-audit-key/v1", "created_at": utc_now(), "page_manifest_sha256": manifest,
                                                          "note": "local answer key; never shown in the page; retrospective images (not an independent blind test)",
                                                          "items": key})
    print(len(items), "items;", sum(1 for v in key.values() if v["kind"] == "gt"), "10B.8-page images,", sum(1 for v in key.values() if v["kind"] == "control"),
          "controls; unique query images", len({v["top_sha256"] for v in key.values()}))
    return 0


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 10B.9 原始分辨率判别审查（本地）</title><style>
body{font:13px/1.45 -apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f6f4}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;z-index:5;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.it{background:#fff;margin:12px 14px;padding:10px;border:1px solid #ddd;border-radius:6px}.it.done{border-left:6px solid #3a7}
.top{display:flex;gap:14px;align-items:flex-start}.q img{width:420px;height:420px;object-fit:contain;cursor:zoom-in;border:1px solid #bbb;background:#fff}
.cand{flex:1;min-width:0}.cand h4{margin:4px 0}.cand img{height:120px;max-width:260px;object-fit:contain;margin:2px;border:1px solid #ccc;background:#fff;cursor:zoom-in}
.form .row{margin:3px 0}.form b{display:inline-block;width:190px}.form label{margin-right:8px}textarea{width:100%;height:40px}
.small{color:#777;font-size:12px}#modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.88);z-index:20}#modal .bar{color:#fff;padding:6px 10px}
#modal .view{position:absolute;top:40px;left:0;right:0;bottom:0;overflow:auto;text-align:center}#modal img{image-rendering:pixelated;background:#fff}
</style></head><body><header><b>Phase 10B.9 原始分辨率判别审查</b><span id="prog"></span>
<label><input type="checkbox" id="todo"> 只看未完成</label><button id="exp">导出 JSON</button><label>导入 <input type="file" id="imp" accept=".json"></label>
<input id="who" placeholder="标注人（可选）" size="12"><span class="small">不显示 GT 和模型预测；A/B 顺序随机。这些图像曾在 10B.8 回顾性页面中带 GT 出现，结果只作判别性诊断，不是独立盲测准确率。生成于 __GENERATED__</span></header>
<div id="L"></div><div id="modal"><div class="bar"><button data-z="fit">适应窗口</button><button data-z="1">1×（原始像素）</button><button data-z="2">2×</button><button data-z="4">4×</button><button id="close">关闭 (Esc)</button> <span id="mcap"></span></div><div class="view"><img id="mimg"></div></div>
<script>const D=__DATA__;const KEY="p10b9_visual_"+D.manifest.slice(0,16);let LS=null;try{LS=window.localStorage;LS.getItem("x")}catch(e){LS=null}let S=JSON.parse((LS&&LS.getItem(KEY))||"{}");
const F={choice:["A","B","both_possible","neither","uncertain"],whole_form_distinguishable:["yes","no","uncertain"],local_structure_distinguishable:["yes","no","uncertain"],
needs_higher_resolution:["yes","no","uncertain"],needs_other_view:["yes","no","uncertain"],missing_correct_reference:["yes","no","uncertain"],needs_expert_knowledge:["yes","no","uncertain"]};
const LB={choice:"查询图属于",whole_form_distinguishable:"能否从整体形态区分",local_structure_distinguishable:"能否从局部结构区分",needs_higher_resolution:"是否需要更高分辨率",
needs_other_view:"是否需要另一视角",missing_correct_reference:"是否缺少正确参考图",needs_expert_knowledge:"是否需要专业判别知识"};
const VL={A:"A",B:"B",both_possible:"两者都可能",neither:"都不是",uncertain:"不确定",yes:"是",no:"否"};
const esc=s=>String(s==null?"":s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function save(){if(LS){try{LS.setItem(KEY,JSON.stringify(S))}catch(e){}}else{document.getElementById("prog").title="本地存储不可用：请定期导出 JSON"}prog()}function prog(){document.getElementById("prog").textContent=`已完成 ${D.items.filter(i=>(S[i.id]||{}).done).length} / ${D.items.length}`}
function cand(k,c){return `<div class="cand"><h4>候选 ${k}：${c.names.map(esc).join(" / ")}</h4>${c.refs.map(r=>`<img src="${esc(r.src)}" data-cap="候选 ${k} · ${r.rid} · ${r.size[0]}×${r.size[1]}" loading="lazy">`).join("")}</div>`}
function card(it){const a=S[it.id]||{};const d=document.createElement("div");d.className="it"+(a.done?" done":"");
let f="";for(const k in F)f+=`<div class="row"><b>${LB[k]}</b>${F[k].map(v=>`<label><input type="radio" name="${it.id}_${k}" value="${v}" ${a[k]===v?"checked":""}>${VL[v]}</label>`).join("")}</div>`;
d.innerHTML=`<b>${it.id}</b><div class="top"><div class="q"><img src="${esc(it.query)}" data-cap="${it.id} 查询图 TopCam（原始分辨率）" loading="lazy"><br>
<button class="sv">${a.sideview_opened?"侧视图（已打开过）":"显示侧视图"}</button><div class="svbox"></div></div><div style="flex:1">${cand("A",it.cands.A)}${cand("B",it.cands.B)}
<div class="form">${f}<div class="row"><b>备注</b><textarea name="${it.id}_notes">${esc(a.notes||"")}</textarea></div>
<label><input type="checkbox" name="${it.id}_done" ${a.done?"checked":""}> 本题完成</label></div></div></div>`;
d.querySelector(".sv").onclick=()=>{const o=S[it.id]||{};o.sideview_opened=true;S[it.id]=o;save();d.querySelector(".svbox").innerHTML=`<img src="${esc(it.side)}" data-cap="${it.id} 侧视图" style="width:420px;height:420px;object-fit:contain">`};
d.addEventListener("change",e=>{const t=e.target;if(!t.name)return;const k=t.name.slice(it.id.length+1);const o=S[it.id]||{};if(k==="done")o.done=t.checked;else o[k]=t.value;o.updated_at=new Date().toISOString();S[it.id]=o;d.className="it"+(o.done?" done":"");save()});
d.addEventListener("input",e=>{if(e.target.tagName==="TEXTAREA"){const o=S[it.id]||{};o.notes=e.target.value;S[it.id]=o;save()}});return d}
function render(){const L=document.getElementById("L");L.innerHTML="";const td=document.getElementById("todo").checked;for(const it of D.items){if(td&&(S[it.id]||{}).done)continue;L.appendChild(card(it))}prog()}
document.getElementById("todo").onchange=render;
document.getElementById("exp").onclick=()=>{const o={schema:"phase10b9-visual-audit/v1",annotator:document.getElementById("who").value,page_manifest_sha256:D.manifest,exported_at:new Date().toISOString(),items:S};
const b=new Blob([JSON.stringify(o,null,1)],{type:"application/json"});const x=document.createElement("a");x.href=URL.createObjectURL(b);x.download="phase10b9_visual_audit_annotations.json";x.click()};
document.getElementById("imp").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);if(o.page_manifest_sha256!==D.manifest&&!confirm("导入文件的页面清单与本页不同，仍然导入？"))return;for(const k in o.items)S[k]={...(S[k]||{}),...o.items[k]};save();render()})};
const M=document.getElementById("modal"),MI=document.getElementById("mimg");let Z="fit";
function zoom(z){Z=z;if(z==="fit"){MI.style.width="";MI.style.maxWidth="98%";MI.style.maxHeight="calc(100vh - 60px)"}else{MI.style.maxWidth="none";MI.style.maxHeight="none";MI.style.width=(MI.naturalWidth*z)+"px"}}
document.addEventListener("click",e=>{if(e.target.tagName==="IMG"&&e.target.dataset.cap){MI.src=e.target.src;document.getElementById("mcap").textContent=e.target.dataset.cap;M.style.display="block";MI.onload=()=>zoom(Z)}});
document.querySelectorAll("#modal [data-z]").forEach(b=>b.onclick=()=>zoom(b.dataset.z==="fit"?"fit":+b.dataset.z));
document.getElementById("close").onclick=()=>M.style.display="none";document.addEventListener("keydown",e=>{if(e.key==="Escape")M.style.display="none"});render();
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
