#!/usr/bin/env python3
"""Phase 10B.4 local review / annotation page (contains benchmark and manufacturer images: never committed).

  python scripts/phase10b4_review.py [--grounding retrieval/phase10b4_dev_v2/grounding_a1/pilot.json]
  -> reports/phase10b4_grounding_review.html

For each of the 60 pilot images (opaque ids Q01..Q30, R01..R30): draw the correct instrument / working-end / handle / joint /
fixture boxes, mark completeness and visibility, and export JSON (docs/phase10b4_annotation_schema.json, v2). Protocol
amendment 2: only the original image is shown while annotating. Method predictions (G00 R03 + PCA, G01 fgp_v2 + PCA, G02 / G03
Qwen under parser P2: boxes, crops, status) are stored encoded in the page and can be revealed only after an image is marked
done; revealing locks that image's annotation (an explicit unlock is recorded as gt_modified_after_reveal). The model's free
text and label strings are never shown. No class label, candidate ranking or recognition result is part of the page.
Needs retrieval/phase10b4_dev_v2/grounding_a1/pilot_parsed_a2.json (scripts/phase10b4_reparse.py).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import read_json, resolve_path, sha256_file  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402
from surgir_bench.kdver import parts as PT  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

RUN = __import__("run_phase10b3")
SCHEMA = "phase10b4-annotation/v2"
DISPLAY = 900


def b64(im: Image.Image, side: int, q: int = 88, upscale: bool = False) -> tuple[str, float]:
    """JPEG data URI and the display scale (display px / original px). upscale=True also enlarges small images to `side`
    (the annotation canvas: tiny reference images are unusable at native size); coordinates are divided by the scale."""
    im = im.convert("RGB")
    s = side / max(im.size) if upscale else min(1.0, side / max(im.size))
    if s != 1.0:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), s


def crop_we(im, g: dict):
    """The actual Phase 10B.3-style working-end crop of a historical method (rotated square), or None."""
    we = (g.get("role") or {}).get("working_end")
    if not we or not g.get("axial_regions"):
        return None
    r = g["axial_regions"][we]
    return PT.affine_crop(im, r["center"], g["axis"]["u"], r["side"], g["fill"])


def qwen_status(p2: dict, p0: dict | None = None) -> str:
    """Status line of a Qwen result under P2: parse status, label-failure count, per-region status / visibility and machine
    reason codes only. The model's free text and label strings are never shown (they may name the instrument)."""
    reg = p2.get("regions", {})
    parts = [f"{k}: {v['status']}" + (f"/{v['visibility']}" if v.get("visibility") else "")
             + (f" ({v['reason']})" if v["status"] != "OK" and v.get("reason") in GR.MACHINE_REASONS else "") for k, v in reg.items()]
    head = f"P2 {p2.get('status')}" + (f"; label failures {p2['label_failures']}" if p2.get("label_failures") else "")
    if p0 is not None:
        lost = [k for k, v in reg.items() if v.get("bbox") is not None and ((p0.get("regions") or {}).get(k) or {}).get("bbox") is None]
        if lost:
            head += "; frozen parser P0 gives no box for: " + ", ".join(lost)
    return head + "; " + "; ".join(parts)


def encode(obj) -> str:
    """Predictions are embedded base64-encoded so they are not readable in the page before they are revealed."""
    return base64.b64encode(json.dumps(obj, ensure_ascii=True).encode()).decode()


def render(items: list[dict], page_id: str, manifest_sha: str, qwen: dict) -> str:
    return TEMPLATE.replace("__DATA__", json.dumps(items)).replace("__SCHEMA__", SCHEMA).replace("__PAGE__", page_id) \
        .replace("__MANIFEST__", manifest_sha).replace("__QWEN__", json.dumps(qwen))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grounding", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot.json")
    ap.add_argument("--parsed-a2", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot_parsed_a2.json")
    ap.add_argument("--out", default="reports/phase10b4_grounding_review.html")
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_DATASET_ROOT", "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default="..")
    a = ap.parse_args()
    c = RUN.Ctx(a)
    d = resolve_path("retrieval/phase10b4_dev_v2/pilot")
    man, hist = read_json(d / "manifest.json"), read_json(d / "historical.json")["images"]
    gpath, apath = resolve_path(a.grounding), resolve_path(a.parsed_a2)
    gmeta = read_json(gpath) if gpath.exists() else {}
    if gmeta and not gmeta.get("mock") and not (gmeta.get("amendment") == "A1" and (gmeta.get("smoke_gate") or {}).get("pass")):
        raise SystemExit("Qwen results without a passing amendment-1 smoke gate are not shown (protocol section 9)")
    A2 = read_json(apath) if apath.exists() else {}
    if gmeta and A2.get("pilot_sha256") != sha256_file(gpath):
        raise SystemExit("pilot_parsed_a2.json missing or made from another pilot.json: run scripts/phase10b4_reparse.py")
    G = {r["id"]: r for r in A2.get("rows", [])}
    roots = {"dataset": c.data_root, "fineg": c.assets["fkb"].root}
    items = []
    for e in man["images"]:
        im = Image.open(roots[e["root"]] / e["rel_path"]).convert("RGB")
        src, s = b64(im, DISPLAY, upscale=True)
        meth = {}
        for g in ("G00", "G01"):
            h = hist[e["id"]][g]
            cr = crop_we(im, h)
            meth[g] = {"instrument": h["instrument"], "working_end": h["working_end"], "handle": h["handle"], "joint": h["joint"],
                       "status": f"axis {h['axis']['status']}" + (f" ({h['axis'].get('reason')})" if h["axis"].get("reason") else "")
                       + f"; role {h['role']['status']}" + (f"; {h['note']}" if h.get("note") else ""),
                       "crop": b64(cr, 160)[0] if cr is not None else None}
        q = G.get(e["id"])
        if q:
            reg = q["parsed_p2"].get("regions", {})
            st = qwen_status(q["parsed_p2"], q["parsed_p0"])
            box = lambda k: (reg.get(k) or {}).get("bbox")  # noqa: E731
            wb = box("working_end")
            meth["G02"] = {"instrument": box("instrument"), "status": st}
            meth["G03"] = {"instrument": box("instrument"), "working_end": wb, "handle": box("handle"), "joint": box("joint"),
                           "fixture": box("fixture"), "status": st,
                           "crop": b64(im.crop(tuple(int(round(v)) for v in wb)), 160)[0] if wb else None}
        else:
            meth["G02"] = meth["G03"] = {"status": "no Qwen result"}
        items.append({"id": e["id"], "kind": e["kind"], "size": e["size"], "scale": s, "src": src, "pred": encode(meth)})
    html = render(items, sha256_file(d / "manifest.json")[:16], sha256_file(d / "manifest.json"),
                  {"available": bool(G), "parser": "P2" if G else None, "mock": bool(gmeta.get("mock")), "prompt_sha256": gmeta.get("prompt_sha256")})
    out = resolve_path(a.out)
    out.write_text(html, encoding="utf-8")
    print(out, len(items), "images; Qwen results:", "mock" if gmeta.get("mock") else ("P2" if G else "no"))
    return 0


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Phase 10B.4 grounding annotation</title>
<style>
body{font-family:sans-serif;margin:12px}#bar{position:sticky;top:0;background:#fff;padding:6px;border-bottom:1px solid #ccc;z-index:5}
.item{border:1px solid #bbb;margin:10px 0;padding:8px}.row{display:flex;gap:12px}canvas{border:1px solid #888;cursor:crosshair}
.side{font-size:12px;min-width:360px;max-width:520px}.tool button{margin:2px}.tool button.on{outline:3px solid #222}.meth{font-size:11px;color:#333;margin-top:4px}
.warn{color:#a00;font-weight:bold}label{margin-right:8px}.badge{padding:1px 6px;border-radius:3px;font-size:11px;color:#fff}
.b0{background:#888}.b1{background:#2a7}.b2{background:#c70}.b3{background:#a22}.help{font-size:13px;line-height:1.45;max-width:1100px}
.locked canvas{cursor:not-allowed}.preds{border-top:1px dashed #999;margin-top:6px;padding-top:4px}
</style></head><body>
<div id="bar"><b>Phase 10B.4 grounding annotation</b> - schema __SCHEMA__ - annotator <input id="who" size="10" onchange="save()">
<button onclick="exportJSON()">Export JSON</button> import <input type="file" id="imp" accept=".json" onchange="importJSON(this)">
<span id="prog"></span><span id="qwen" class="warn"></span></div>
<details open class="help"><summary><b>标注说明（请先阅读）</b></summary>
<ol>
<li><b>目的：</b>为每张图画出真实的器械、工作端、手柄、关节和支架 / 托盘框，用来评价各定位方法。页面只显示不透明编号，不显示类别、候选或识别结果。</li>
<li><b>标注时只显示原始图像。</b>所有算法预测（框、裁剪、状态）在本图标注完成之前都不能查看。</li>
<li><b>画框：</b>先点右侧的部件按钮，再在图上按住拖拽。同一部件重画会替换原框，点 x 清除。框要贴住可见边缘。保存的坐标是<b>原始图像像素</b> [x1, y1, x2, y2]，原点在左上角；页面缩放显示不影响坐标。</li>
<li><b>部件定义：</b>
 <ul>
 <li><span style="color:#b90">instrument</span>：整件器械，从一端到另一端的最小外接框，不包括支架或托盘。</li>
 <li><span style="color:#d22">working_end</span>：抓持、切割、夹持或牵开的功能端（钳口、刀刃、尖端、弯头等）。</li>
 <li><span style="color:#29f">handle</span>：手握持的一端（指环、握柄、手柄）。</li>
 <li><span style="color:#2a2">joint</span>：连接两部分的铰链、关节锁、枢轴或螺钉。器械没有关节时，勾选 none。</li>
 <li><span style="color:#c0c">fixture</span>：支撑器械、但不属于器械的支架、夹子或托盘部分。图中没有时，勾选 none。</li>
 </ul></li>
<li><b>完整性：</b>complete 表示部件完整可见；partial 表示被遮挡或超出画面；not_visible 表示完全看不到，此时不画框。working_end / handle 也可勾选 none（器械没有该部件）。</li>
<li><b>key discriminative structure visible：</b>功能端的细节结构（齿形、刃形、尖端形状等）是否清楚可见。</li>
<li><b>完成：</b>本图全部处理完后，勾选 <b>annotation done</b>。缺项时页面会提示。</li>
<li><b>查看预测（可选）：</b>完成后，点 <b>show predictions</b> 查看各方法的预测框，并为每个方法勾选错误类型。<b>查看后，本图标注会被锁定。</b>
 <ul>
 <li>颜色：G00 R03+PCA 橙；G01 fgp_v2+PCA 青；G02 Qwen 器械 白；G03 Qwen 部件 紫。</li>
 <li>线型：长虚线 = 器械，粗实线 = 工作端，短虚线 = 手柄，细实线 = 关节，稀点线 = 支架。</li>
 <li>错误类型：correct 基本正确；on_fixture_or_tray 主要落在支架或托盘上；working_end_handle_swapped 工作端与手柄颠倒；partial_instrument 只覆盖器械一部分；background 落在背景上；other 其他。方法没有给出框时不用勾选。</li>
 </ul></li>
<li><b>修改已锁定的标注：</b>点 <b>unlock</b>。这会记录 gt_modified_after_reveal，本图不进入主评价，请尽量避免。</li>
<li><b>保存：</b>进度自动保存在本浏览器（localStorage，不要清除浏览器数据）。请定期 Export JSON 备份，需要时可用 import 恢复。全部完成后，Export JSON 发回即可。</li>
</ol></details>
<div id="list"></div>
<script>
const DATA=__DATA__, SCHEMA="__SCHEMA__", PAGE="__PAGE__", MANIFEST="__MANIFEST__", QWEN=__QWEN__;
const KEY="p10b4v2_"+PAGE, PARTS=["instrument","working_end","handle","joint","fixture"], METH=["G00","G01","G02","G03"];
const COL={instrument:"#ff0",working_end:"#f22",handle:"#29f",joint:"#2c2",fixture:"#f0f"};
const MCOL={G00:"#f80",G01:"#0cc",G02:"#fff",G03:"#c0f"}, ERR=["correct","on_fixture_or_tray","working_end_handle_swapped","partial_instrument","background","other"];
let A=JSON.parse(localStorage.getItem(KEY)||"null")||{schema:SCHEMA,annotator:"",pilot_manifest_sha256:MANIFEST,images:{}};
const tool={}, shown={}, PRED={};
if(!QWEN.available) document.getElementById("qwen").textContent=" (no Qwen results in this page)";
if(QWEN.mock) document.getElementById("qwen").textContent=" MOCK Qwen results - for testing the page only";
function blank(){return {boxes:{instrument:null,working_end:null,handle:null,joint:null,fixture:null},
 not_applicable:{working_end:false,handle:false,joint:false,fixture:false},completeness:{instrument:null,working_end:null,handle:null},
 key_structure_visible:null,method_errors:{G00:[],G01:[],G02:[],G03:[]},notes:"",done:false,predictions_revealed:false,gt_modified_after_reveal:false};}
function rec(id){if(!A.images[id])A.images[id]=blank();return A.images[id];}
function dd(id){return DATA.find(d=>d.id===id);}
function locked(id){const r=rec(id);return r.predictions_revealed&&!r.gt_modified_after_reveal;}
function preds(id){if(!rec(id).predictions_revealed)return null;if(!PRED[id])PRED[id]=JSON.parse(atob(dd(id).pred));return PRED[id];}
function save(){A.annotator=document.getElementById("who").value;localStorage.setItem(KEY,JSON.stringify(A));prog();}
function prog(){const v=DATA.map(d=>A.images[d.id]||{});document.getElementById("prog").textContent=
 ` done ${v.filter(r=>r.done).length}/${DATA.length}, predictions shown ${v.filter(r=>r.predictions_revealed).length}, modified after showing ${v.filter(r=>r.gt_modified_after_reveal).length}`;}
function badge(r){return r.gt_modified_after_reveal?'<span class="badge b3">modified after showing predictions</span>':r.predictions_revealed?'<span class="badge b2">predictions shown, locked</span>':r.done?'<span class="badge b1">done</span>':'<span class="badge b0">in progress</span>';}
function html(d){const r=rec(d.id),L=locked(d.id),dis=L?"disabled":"";
 let h=`<b>${d.id}</b> (${d.kind}, ${d.size[0]}x${d.size[1]}) ${badge(r)}<div class="row"><canvas id="c_${d.id}"></canvas><div class="side"><div class="tool">`;
 for(const p of PARTS)h+=`<button ${dis} id="t_${d.id}_${p}" style="border-left:6px solid ${COL[p]}" onclick="setTool('${d.id}','${p}')">${p}</button><button ${dis} title="clear" onclick="clr('${d.id}','${p}')">x</button>`;
 h+=`</div>none / not applicable: `+["working_end","handle","joint","fixture"].map(p=>`<label><input ${dis} type="checkbox" ${r.not_applicable[p]?"checked":""} onchange="setNA('${d.id}','${p}',this.checked)">${p}</label>`).join("");
 for(const p of ["instrument","working_end","handle"])h+=`<div>${p} completeness: `+["complete","partial","not_visible"].map(v=>`<label><input ${dis} type="radio" name="cp_${d.id}_${p}" ${r.completeness[p]===v?"checked":""} onchange="setC('${d.id}','${p}','${v}')">${v}</label>`).join("")+`</div>`;
 h+=`<div>key discriminative structure visible: `+[["yes",true],["no",false]].map(([t,v])=>`<label><input ${dis} type="radio" name="kv_${d.id}" ${r.key_structure_visible===v?"checked":""} onchange="setK('${d.id}',${v})">${t}</label>`).join("")+`</div>`;
 h+=`notes <input size="30" value="${(r.notes||"").replace(/"/g,"&quot;")}" onchange="rec('${d.id}').notes=this.value;save()"><br>`;
 h+=`<label><input ${dis} type="checkbox" ${r.done?"checked":""} onchange="setDone('${d.id}',this.checked)"><b>annotation done</b></label>`;
 if(!r.predictions_revealed)h+=` <button ${r.done?"":"disabled"} onclick="reveal('${d.id}')">show predictions (locks this annotation)</button>`;
 else{if(L)h+=` <button onclick="unlock('${d.id}')">unlock (recorded, excluded from the primary evaluation)</button>`;
  const P=preds(d.id);h+=`<div class="preds">`;
  for(const m of METH){const M=P[m]||{};h+=`<div class="meth"><label><input type="checkbox" ${shown[d.id][m]?"checked":""} onchange="shown['${d.id}']['${m}']=this.checked;draw(dd('${d.id}'))"><b style="color:${MCOL[m]};background:#555">${m}</b></label> ${M.status||""}`
   +(M.crop?`<br><img src="${M.crop}" title="${m} working-end crop">`:"")+`<br>errors: `+ERR.map(e=>`<label><input type="checkbox" ${r.method_errors[m].includes(e)?"checked":""} onchange="setE('${d.id}','${m}','${e}',this.checked)">${e}</label>`).join("")+`</div>`;}
  h+=`</div>`;}
 return h+`</div></div>`;}
function render(id){const d=dd(id);document.getElementById("it_"+id).innerHTML=html(d);document.getElementById("it_"+id).className="item"+(locked(id)?" locked":"");setup(d);if(!locked(id))setTool(id,tool[id]);}
function build(){const L=document.getElementById("list");document.getElementById("who").value=A.annotator||"";
 for(const d of DATA){rec(d.id);tool[d.id]="instrument";shown[d.id]={G00:true,G01:true,G02:true,G03:true};const div=document.createElement("div");div.id="it_"+d.id;L.appendChild(div);render(d.id);}prog();}
function setTool(id,p){tool[id]=p;for(const q of PARTS){const b=document.getElementById(`t_${id}_${q}`);if(b&&b.classList)b.classList.toggle("on",q===p);}}
function guard(id){if(locked(id)){alert(id+": 已查看预测，标注已锁定。如需修改请点 unlock。");return false;}return true;}
function clr(id,p){if(!guard(id))return;rec(id).boxes[p]=null;save();draw(dd(id));}
function setNA(id,p,v){if(!guard(id))return;rec(id).not_applicable[p]=v;if(v)rec(id).boxes[p]=null;save();draw(dd(id));}
function setC(id,p,v){if(!guard(id))return;rec(id).completeness[p]=v;save();}
function setK(id,v){if(!guard(id))return;rec(id).key_structure_visible=v;save();}
function setE(id,m,e,on){const r=rec(id);if(!r.predictions_revealed)return;const L=r.method_errors[m];const i=L.indexOf(e);if(on&&i<0)L.push(e);if(!on&&i>=0)L.splice(i,1);save();}
function missing(r){const m=[];if(!r.boxes.instrument&&r.completeness.instrument!=="not_visible")m.push("instrument box");
 for(const p of ["working_end","handle"])if(!r.boxes[p]&&!r.not_applicable[p]&&r.completeness[p]!=="not_visible")m.push(p+": box, none or not_visible");
 for(const p of ["joint","fixture"])if(!r.boxes[p]&&!r.not_applicable[p])m.push(p+": box or none");
 for(const p of ["instrument","working_end","handle"])if(!r.completeness[p]&&!r.not_applicable[p])m.push(p+" completeness");
 if(r.key_structure_visible===null)m.push("key structure visible");return m;}
function setDone(id,v){if(!guard(id)){render(id);return;}const r=rec(id);
 if(v){const m=missing(r);if(m.length&&!confirm(id+" 还缺：\n- "+m.join("\n- ")+"\n仍然标记为完成？")){render(id);return;}}
 r.done=v;save();render(id);}
function reveal(id){const r=rec(id);if(!r.done){alert("请先完成本图标注并勾选 annotation done。");return;}
 if(!confirm(id+"：显示预测后，本图标注将被锁定。继续？"))return;r.predictions_revealed=true;save();render(id);}
function unlock(id){if(!confirm(id+"：解锁后本图记为 gt_modified_after_reveal，不进入主评价。继续？"))return;rec(id).gt_modified_after_reveal=true;save();render(id);}
function setup(d){const cv=document.getElementById("c_"+d.id);const img=new Image();img.onload=()=>{cv.width=img.width;cv.height=img.height;d.img=img;draw(d);};img.src=d.src;
 let st=null;cv.onmousedown=e=>{if(locked(d.id))return;const b=cv.getBoundingClientRect();st=[e.clientX-b.left,e.clientY-b.top];};
 cv.onmousemove=e=>{if(!st)return;const b=cv.getBoundingClientRect();draw(d,[st[0],st[1],e.clientX-b.left,e.clientY-b.top]);};
 cv.onmouseup=e=>{if(!st)return;const b=cv.getBoundingClientRect();const x=[st[0],e.clientX-b.left].sort((a,b)=>a-b),y=[st[1],e.clientY-b.top].sort((a,b)=>a-b);st=null;
  if(locked(d.id)||x[1]-x[0]<3||y[1]-y[0]<3){draw(d);return;}const s=d.scale;const r=rec(d.id);
  const cl=(v,m)=>Math.round(Math.max(0,Math.min(m,v))*10)/10;r.boxes[tool[d.id]]=[cl(x[0]/s,d.size[0]),cl(y[0]/s,d.size[1]),cl(x[1]/s,d.size[0]),cl(y[1]/s,d.size[1])];
  r.not_applicable[tool[d.id]]=false;save();draw(d);};}
function rect(ctx,b,s,col,w,dash){if(!b)return;ctx.setLineDash(dash||[]);ctx.strokeStyle=col;ctx.lineWidth=w;ctx.strokeRect(b[0]*s,b[1]*s,(b[2]-b[0])*s,(b[3]-b[1])*s);ctx.setLineDash([]);}
function draw(d,live){const cv=document.getElementById("c_"+d.id);if(!d.img)return;const ctx=cv.getContext("2d");ctx.drawImage(d.img,0,0);const s=d.scale;
 const P=preds(d.id);if(P){for(const m of METH){if(!shown[d.id][m])continue;const M=P[m]||{};
  rect(ctx,M.instrument,s,MCOL[m],1,[6,4]);rect(ctx,M.working_end,s,MCOL[m],3);rect(ctx,M.handle,s,MCOL[m],2,[2,2]);rect(ctx,M.joint,s,MCOL[m],1);rect(ctx,M.fixture,s,MCOL[m],1,[1,5]);}}
 const r=rec(d.id);for(const p of PARTS)rect(ctx,r.boxes[p],s,COL[p],3);
 if(live){ctx.strokeStyle=COL[tool[d.id]];ctx.lineWidth=2;ctx.strokeRect(live[0],live[1],live[2]-live[0],live[3]-live[1]);}}
function exportJSON(){save();const ids=new Set(DATA.map(d=>d.id));const imgs={};for(const [k,v] of Object.entries(A.images))if(ids.has(k))imgs[k]=Object.assign(blank(),v);
 const out={schema:SCHEMA,annotator:A.annotator,pilot_manifest_sha256:MANIFEST,exported_at:new Date().toISOString(),images:imgs};
 const b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=`phase10b4_annotations_${(A.annotator||"anon").replace(/\W/g,"_")}.json`;a.click();}
function importJSON(inp){const f=inp.files[0];if(!f)return;f.text().then(t=>{const j=JSON.parse(t);
 if(j.schema!==SCHEMA){alert("wrong schema (expected "+SCHEMA+")");return;}if(j.pilot_manifest_sha256!==MANIFEST){alert("annotations of another pilot manifest");return;}
 A=j;save();location.reload();});}
build();
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
