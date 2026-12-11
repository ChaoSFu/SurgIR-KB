#!/usr/bin/env python3
"""Phase 10B.4 local review / annotation page (contains benchmark and manufacturer images: never committed).

  python scripts/phase10b4_review.py [--grounding retrieval/phase10b4_dev_v2/grounding_a1/pilot.json]
  -> reports/phase10b4_grounding_review.html

For each of the 60 pilot images (opaque ids Q01..Q30, R01..R30): draw the correct instrument / working-end / handle / joint /
fixture boxes, mark completeness and visibility, optionally label each method's error types, and export JSON
(docs/phase10b4_annotation_schema.json). Method overlays (G00 R03 + PCA, G01 fgp_v2 + PCA, G02 Qwen instrument, G03 Qwen
parts) and the actual crops are hidden by default. No class label, candidate ranking or recognition result is shown.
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
SCHEMA = "phase10b4-annotation/v1"
DISPLAY = 900


def b64(im: Image.Image, side: int, q: int = 88) -> tuple[str, float]:
    im = im.convert("RGB")
    s = min(1.0, side / max(im.size))
    if s < 1.0:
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


def qwen_status(q: dict) -> str:
    """Status line of a Qwen result for the page: parse status, per-region status / visibility and machine failure codes only.
    The model's free-text reasons are never shown (they may name the instrument)."""
    reg = q["parsed"].get("regions", {})
    parts = [f"{k}: {v['status']}" + (f"/{v['visibility']}" if v.get("visibility") else "")
             + (f" ({v['reason']})" if v["status"] == "COORDINATE_FAILURE" else "") for k, v in reg.items()]
    head = q["parsed"]["status"]
    if GR.response_shape(q.get("raw")) == "labelled_box_list":
        head += "; response is a list of labelled boxes, not the requested object: the frozen parser reads no region"
    return head + "; " + "; ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grounding", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot.json")
    ap.add_argument("--out", default="reports/phase10b4_grounding_review.html")
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_DATASET_ROOT", "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default="..")
    a = ap.parse_args()
    c = RUN.Ctx(a)
    d = resolve_path("retrieval/phase10b4_dev_v2/pilot")
    man, hist = read_json(d / "manifest.json"), read_json(d / "historical.json")["images"]
    gpath = resolve_path(a.grounding)
    G = {r["id"]: r for r in read_json(gpath)["rows"]} if gpath.exists() else {}
    gmeta = read_json(gpath) if gpath.exists() else {}
    if G and not gmeta.get("mock") and not (gmeta.get("amendment") == "A1" and (gmeta.get("smoke_gate") or {}).get("pass")):
        raise SystemExit("Qwen results without a passing amendment-1 smoke gate are not shown for annotation (protocol section 9)")
    roots = {"dataset": c.data_root, "fineg": c.assets["fkb"].root}
    items = []
    for e in man["images"]:
        im = Image.open(roots[e["root"]] / e["rel_path"]).convert("RGB")
        src, s = b64(im, DISPLAY)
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
            reg = q["parsed"].get("regions", {})
            st = qwen_status(q)
            box = lambda k: (reg.get(k) or {}).get("bbox")  # noqa: E731
            wb = box("working_end")
            meth["G02"] = {"instrument": box("instrument"), "status": st}
            meth["G03"] = {"instrument": box("instrument"), "working_end": wb, "handle": box("handle"), "joint": box("joint"),
                           "fixture": box("fixture"), "status": st,
                           "crop": b64(im.crop(tuple(int(round(v)) for v in wb)), 160)[0] if wb else None}
        else:
            meth["G02"] = meth["G03"] = {"status": "no Qwen result yet"}
        items.append({"id": e["id"], "kind": e["kind"], "size": e["size"], "scale": s, "src": src, "methods": meth})
    page_id = sha256_file(d / "manifest.json")[:16]
    html = TEMPLATE.replace("__DATA__", json.dumps(items)).replace("__SCHEMA__", SCHEMA).replace("__PAGE__", page_id) \
        .replace("__MANIFEST__", sha256_file(d / "manifest.json")).replace("__QWEN__", json.dumps(
            {"available": bool(G), "mock": bool(gmeta.get("mock")), "prompt_sha256": gmeta.get("prompt_sha256")}))
    out = resolve_path(a.out)
    out.write_text(html, encoding="utf-8")
    print(out, len(items), "images; Qwen results:", "mock" if gmeta.get("mock") else ("yes" if G else "no"))
    return 0


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Phase 10B.4 grounding review</title>
<style>
body{font-family:sans-serif;margin:12px}#bar{position:sticky;top:0;background:#fff;padding:6px;border-bottom:1px solid #ccc;z-index:5}
.item{border:1px solid #bbb;margin:10px 0;padding:8px}.row{display:flex;gap:12px}canvas{border:1px solid #888;cursor:crosshair}
.side{font-size:12px;min-width:330px}.tool button{margin:2px}.tool button.on{outline:3px solid #222}.meth{font-size:11px;color:#333}
.warn{color:#a00;font-weight:bold}label{margin-right:8px}
</style></head><body>
<div id="bar"><b>Phase 10B.4 grounding review</b> - schema __SCHEMA__ - annotator <input id="who" size="10">
<button onclick="exportJSON()">Export JSON</button> import <input type="file" id="imp" accept=".json" onchange="importJSON(this)">
<label><input type="checkbox" id="ov" onchange="redrawAll()"> show method overlays + crops (G00 R03+PCA, G01 fgp_v2+PCA, G02 Qwen instrument, G03 Qwen parts)</label>
<span id="prog"></span><span id="qwen" class="warn"></span>
<div style="font-size:12px">Draw boxes in the image: choose a part, then drag. Coordinates are saved in original-image pixels. Only opaque
image ids are shown (no class, candidate or recognition result). Progress is kept in this browser (localStorage); export JSON when done.</div></div>
<div id="list"></div>
<script>
const DATA=__DATA__, SCHEMA="__SCHEMA__", PAGE="__PAGE__", MANIFEST="__MANIFEST__", QWEN=__QWEN__;
const PARTS=["instrument","working_end","handle","joint","fixture"], COL={instrument:"#ff0",working_end:"#f22",handle:"#29f",joint:"#2c2",fixture:"#f0f"};
const MCOL={G00:"#f80",G01:"#0cc",G02:"#fff",G03:"#c0f"}, ERR=["correct","on_fixture_or_tray","working_end_handle_swapped","partial_instrument","background","other"];
let A=JSON.parse(localStorage.getItem("p10b4_"+PAGE)||"null")||{schema:SCHEMA,annotator:"",pilot_manifest_sha256:MANIFEST,images:{}};
let tool={};
if(!QWEN.available) document.getElementById("qwen").textContent=" (no Qwen results in this page yet)";
if(QWEN.mock) document.getElementById("qwen").textContent=" MOCK Qwen results - for testing the page only";
function blank(){return {boxes:{instrument:null,working_end:null,handle:null,joint:null,fixture:null},not_applicable:{working_end:false,handle:false,joint:false,fixture:false},
 completeness:{instrument:null,working_end:null,handle:null},key_structure_visible:null,method_errors:{G00:[],G01:[],G02:[],G03:[]},notes:"",done:false};}
function rec(id){if(!A.images[id])A.images[id]=blank();return A.images[id];}
function save(){A.annotator=document.getElementById("who").value;localStorage.setItem("p10b4_"+PAGE,JSON.stringify(A));prog();}
function prog(){const n=DATA.filter(d=>(A.images[d.id]||{}).done).length;document.getElementById("prog").textContent=` done ${n}/${DATA.length}`;}
function build(){const L=document.getElementById("list");document.getElementById("who").value=A.annotator||"";
 for(const d of DATA){const r=rec(d.id);tool[d.id]="instrument";const div=document.createElement("div");div.className="item";
  let h=`<b>${d.id}</b> (${d.kind}, ${d.size[0]}x${d.size[1]})<div class="row"><canvas id="c_${d.id}"></canvas><div class="side"><div class="tool">`;
  for(const p of PARTS)h+=`<button id="t_${d.id}_${p}" style="border-left:6px solid ${COL[p]}" onclick="setTool('${d.id}','${p}')">${p}</button><button onclick="clr('${d.id}','${p}')">x</button>`;
  h+=`</div>not applicable: `+["working_end","handle","joint","fixture"].map(p=>`<label><input type="checkbox" id="na_${d.id}_${p}" ${r.not_applicable[p]?"checked":""} onchange="setNA('${d.id}','${p}',this.checked)">${p}</label>`).join("");
  for(const p of ["instrument","working_end","handle"])h+=`<div>${p} completeness: `+["complete","partial","not_visible"].map(v=>`<label><input type="radio" name="cp_${d.id}_${p}" ${r.completeness[p]===v?"checked":""} onchange="setC('${d.id}','${p}','${v}')">${v}</label>`).join("")+`</div>`;
  h+=`<div>key discriminative structure visible: `+[["yes",true],["no",false]].map(([t,v])=>`<label><input type="radio" name="kv_${d.id}" ${r.key_structure_visible===v?"checked":""} onchange="setK('${d.id}',${v})">${t}</label>`).join("")+`</div>`;
  h+=`<div class="ovl" style="display:none">`;
  for(const m of ["G00","G01","G02","G03"]){const M=d.methods[m]||{};h+=`<div class="meth"><b style="color:${MCOL[m]};background:#555">${m}</b> ${M.status||""}`+(M.crop?`<br><img src="${M.crop}" title="${m} working-end crop">`:"")+`<br>errors: `+ERR.map(e=>`<label><input type="checkbox" ${r.method_errors[m].includes(e)?"checked":""} onchange="setE('${d.id}','${m}','${e}',this.checked)">${e}</label>`).join("")+`</div>`;}
  h+=`</div>notes <input size="30" value="${(r.notes||"").replace(/"/g,"&quot;")}" onchange="rec('${d.id}').notes=this.value;save()"><br><label><input type="checkbox" ${r.done?"checked":""} onchange="rec('${d.id}').done=this.checked;save()"><b>done</b></label></div></div>`;
  div.innerHTML=h;L.appendChild(div);setup(d);}
 setTool0();prog();}
function setTool0(){for(const d of DATA)setTool(d.id,"instrument");}
function setTool(id,p){tool[id]=p;for(const q of PARTS)document.getElementById(`t_${id}_${q}`).classList.toggle("on",q===p);}
function clr(id,p){rec(id).boxes[p]=null;save();draw(DATA.find(d=>d.id===id));}
function setNA(id,p,v){rec(id).not_applicable[p]=v;if(v)rec(id).boxes[p]=null;save();draw(DATA.find(d=>d.id===id));}
function setC(id,p,v){rec(id).completeness[p]=v;save();}
function setK(id,v){rec(id).key_structure_visible=v;save();}
function setE(id,m,e,on){const L=rec(id).method_errors[m];const i=L.indexOf(e);if(on&&i<0)L.push(e);if(!on&&i>=0)L.splice(i,1);save();}
function setup(d){const cv=document.getElementById("c_"+d.id);const img=new Image();img.onload=()=>{cv.width=img.width;cv.height=img.height;d.img=img;draw(d);};img.src=d.src;
 let st=null;cv.onmousedown=e=>{const b=cv.getBoundingClientRect();st=[e.clientX-b.left,e.clientY-b.top];};
 cv.onmousemove=e=>{if(!st)return;const b=cv.getBoundingClientRect();draw(d,[st[0],st[1],e.clientX-b.left,e.clientY-b.top]);};
 cv.onmouseup=e=>{if(!st)return;const b=cv.getBoundingClientRect();const x=[st[0],e.clientX-b.left].sort((a,b)=>a-b),y=[st[1],e.clientY-b.top].sort((a,b)=>a-b);st=null;
  if(x[1]-x[0]<3||y[1]-y[0]<3){draw(d);return;}const s=d.scale;const r=rec(d.id);
  const cl=(v,m)=>Math.round(Math.max(0,Math.min(m,v))*10)/10;r.boxes[tool[d.id]]=[cl(x[0]/s,d.size[0]),cl(y[0]/s,d.size[1]),cl(x[1]/s,d.size[0]),cl(y[1]/s,d.size[1])];
  r.not_applicable[tool[d.id]]=false;save();draw(d);};}
function rect(ctx,b,s,col,w,dash){if(!b)return;ctx.setLineDash(dash||[]);ctx.strokeStyle=col;ctx.lineWidth=w;ctx.strokeRect(b[0]*s,b[1]*s,(b[2]-b[0])*s,(b[3]-b[1])*s);ctx.setLineDash([]);}
function draw(d,live){const cv=document.getElementById("c_"+d.id);if(!d.img)return;const ctx=cv.getContext("2d");ctx.drawImage(d.img,0,0);const s=d.scale;
 if(document.getElementById("ov").checked){for(const m of ["G00","G01","G02","G03"]){const M=d.methods[m]||{};
  rect(ctx,M.instrument,s,MCOL[m],1,[6,4]);rect(ctx,M.working_end,s,MCOL[m],3);rect(ctx,M.handle,s,MCOL[m],2,[2,2]);rect(ctx,M.joint,s,MCOL[m],1);rect(ctx,M.fixture,s,MCOL[m],1,[1,5]);}}
 const r=rec(d.id);for(const p of PARTS)rect(ctx,r.boxes[p],s,COL[p],3);
 if(live){ctx.strokeStyle=COL[tool[d.id]];ctx.lineWidth=2;ctx.strokeRect(live[0],live[1],live[2]-live[0],live[3]-live[1]);}}
function redrawAll(){const on=document.getElementById("ov").checked;for(const e of document.querySelectorAll(".ovl"))e.style.display=on?"block":"none";for(const d of DATA)draw(d);}
function exportJSON(){save();const out=Object.assign({},A,{exported_at:new Date().toISOString()});const b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=`phase10b4_annotations_${(A.annotator||"anon").replace(/\W/g,"_")}.json`;a.click();}
function importJSON(inp){const f=inp.files[0];if(!f)return;f.text().then(t=>{const j=JSON.parse(t);if(j.schema!==SCHEMA){alert("wrong schema");return;}A=j;save();location.reload();});}
build();
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
