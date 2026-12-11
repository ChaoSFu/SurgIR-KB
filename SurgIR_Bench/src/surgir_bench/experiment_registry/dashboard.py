"""Offline interactive dashboard (index.html): one self-contained file, data embedded, no network, no CDN."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .phases import PHASES
from .reports_md import table_e

KEEP = None  # all fields are embedded


def payload(reg: dict, summ: dict, manifest: dict, conflicts: list, audit: dict) -> dict[str, Any]:
    recs = reg["records"]
    phases = [dict(code=k, **{x: v.get(x) for x in ("order", "label", "branch", "results_commit", "date", "protocol", "report",
                                                   "hypothesis", "modules", "outcome", "decision", "kept", "dropped")})
              for k, v in sorted(PHASES.items(), key=lambda kv: kv[1].get("order", 99)) if any(r["phase"] == k for r in recs) or v.get("kind") == "knowledge_base"]
    te = [x[0] for x in table_e(recs)]
    src = [dict(location=e["location"], checkout=e["checkout"], status=e["status"], tracked=e["tracked"],
                last_commit=(e["last_commit"] or "")[:9] or None, sha256=(e["sha256"] or "")[:16] or None, used_by=e["used_by"],
                notes=e["notes"]) for e in manifest["sources"]]
    return dict(records=recs, summary=summ, phases=phases, table_e=te, sources=src, missing=manifest["missing_assets"],
                conflicts=[dict(id=c["id"], kind=c["kind"], subject=c.get("canonical"), dataset=c.get("dataset"), view=c.get("view"),
                                differences="; ".join(c.get("differences") or []), resolution=c.get("resolution")) for c in conflicts],
                checkouts=reg.get("checkouts"), audit=audit)


def render(data: dict[str, Any]) -> str:
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str).replace("</", "<\\/")
    return HTML.replace("__DATA__", blob)


def write(out_dir: Path, conflicts: list | None = None, audit: dict | None = None) -> Path:
    reg = json.loads((out_dir / "experiment_registry.json").read_text())
    summ = json.loads((out_dir / "registry_summary.json").read_text())
    manifest = json.loads((out_dir / "source_manifest.json").read_text())
    if conflicts is None:
        conflicts = summ.pop("conflicts", [])
    if audit is None:
        audit = {"cross_checks": summ.pop("cross_checks", [])}
    summ.pop("conflicts", None)
    summ.pop("cross_checks", None)
    html = render(payload(reg, summ, manifest, conflicts, audit))
    path = out_dir / "index.html"
    path.write_text(html)
    return path


HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SurgIR Experiment Registry</title>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e2e2e0;--accent:#2f5d8a;--accent2:#e9f0f7;--warn:#9a4b00;--warnbg:#fff4e5;--ok:#2e6b3a;--bad:#a12a2a}
@media (prefers-color-scheme: dark){:root{--bg:#161618;--panel:#1f1f22;--ink:#ececee;--muted:#a0a0a8;--line:#33333a;--accent:#7fb0e0;--accent2:#24303c;--warn:#f0b060;--warnbg:#3a2a12;--ok:#7fcf8f;--bad:#f08a8a}}
*{box-sizing:border-box}
body{margin:0;font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 20px 0;background:var(--panel);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
h1{font-size:17px;margin:0 0 2px}
.sub{color:var(--muted);font-size:12px;margin-bottom:8px}
nav{display:flex;gap:2px;flex-wrap:wrap}
nav button{border:0;background:none;padding:8px 11px;cursor:pointer;color:var(--muted);border-bottom:2px solid transparent;font:inherit}
nav button.on{color:var(--ink);border-bottom-color:var(--accent);font-weight:600}
main{padding:14px 20px 40px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:12px}
.filters{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px}
.filters label{display:flex;flex-direction:column;font-size:11px;color:var(--muted);gap:2px}
select,input[type=text]{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:5px;background:var(--panel);color:var(--ink);min-width:0}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px}
.btn{font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--ink);padding:4px 9px;border-radius:5px;cursor:pointer}
.btn:hover{border-color:var(--accent)}
.btn.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{font-size:12px;padding:3px 9px;border-radius:12px;border:1px solid var(--line);background:var(--panel);cursor:pointer}
.chip.on{background:var(--accent2);border-color:var(--accent)}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--panel);cursor:pointer;white-space:nowrap;font-weight:600}
th.num,td.num{text-align:right;font-variant-numeric:tabular-nums}
tr.rec:hover{background:var(--accent2)}
tr.detail td{background:var(--bg)}
.muted{color:var(--muted)}
.tag{display:inline-block;font-size:10.5px;padding:0 5px;border-radius:3px;border:1px solid var(--line);margin-right:3px;white-space:nowrap}
.tag.oracle{border-color:var(--warn);color:var(--warn)}
.tag.neg{border-color:var(--bad);color:var(--bad)}
.tag.dup{color:var(--muted)}
.kv{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:2px 18px;font-size:12px}
.kv div{display:flex;gap:6px;border-bottom:1px dotted var(--line);padding:2px 0}
.kv b{min-width:150px;color:var(--muted);font-weight:500}
.warn{background:var(--warnbg);color:var(--warn);padding:8px 10px;border-radius:6px;margin:8px 0;font-weight:600}
.stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px}
.stat .v{font-size:20px;font-weight:650}
.stat .k{color:var(--muted);font-size:11.5px}
.scroll{overflow:auto;max-height:70vh}
.hidden{display:none}
.phase{border-left:3px solid var(--accent);padding:6px 10px;margin:8px 0;background:var(--panel);border-radius:4px}
.phase h3{margin:0 0 4px;font-size:13.5px}
.small{font-size:11.5px}
textarea{width:100%;height:120px;font:11px ui-monospace,Menlo,monospace}
#count{font-weight:600}
</style>
</head>
<body>
<header>
<h1>SurgIR Experiment Registry</h1>
<div class="sub">Every experimental result: searchable, comparable under explicit conditions, traceable to its original evidence. Offline page; data embedded. <span id="buildinfo"></span></div>
<nav id="tabs"></nav>
</header>
<main>
<section id="v-overview"></section>
<section id="v-table" class="hidden">
 <div class="panel">
  <div class="chips" id="presets"></div>
  <div class="filters" id="filters" style="margin-top:10px"></div>
  <div class="row">
   <input type="text" id="search" placeholder="搜索方法名 / 实验 ID / 记录 ID" style="flex:1;min-width:240px">
   <label class="small"><input type="checkbox" id="hideDup" checked> 隐藏重复来源（只看 primary）</label>
   <label class="small"><input type="checkbox" id="showOracle"> 包含 Oracle</label>
   <label class="small">排序 <select id="sortKey"></select></label>
   <button class="btn" id="sortDir">降序</button>
   <button class="btn" id="reset">清空筛选</button>
  </div>
  <div class="row">
   <span id="count"></span><span class="muted" id="condnote"></span>
   <span style="flex:1"></span>
   <button class="btn" id="expCsv">导出 CSV</button><button class="btn" id="expMd">导出 Markdown</button>
   <button class="btn" id="expJson">导出 JSON</button><button class="btn" id="copyMd">复制 Markdown 表</button>
   <button class="btn primary" id="cmpBtn">比较所选 (0)</button><button class="btn" id="clrSel">清空所选</button>
  </div>
 </div>
 <div class="panel hidden" id="cmpPanel"></div>
 <div class="panel" id="extraTop"></div>
 <div class="panel scroll"><table id="tbl"></table></div>
</section>
<section id="v-evolution" class="hidden"></section>
<section id="v-missing" class="hidden"></section>
<section id="v-audit" class="hidden"></section>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const R = D.records;
R.forEach((r,i)=>{r._i=i; r._train = (r.training_regime||"?") + (r.supervised_view_regime && r.supervised_view_regime!=="NOT_SUPERVISED" ? " · "+r.supervised_view_regime : "");});
const $ = id => document.getElementById(id);
const esc = s => s==null ? "" : String(s).replace(/[&<>"]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const pct = v => v==null ? "–" : (100*v).toFixed(1);
const f3 = v => v==null ? "–" : Number(v).toFixed(3);
const FILTERS = [
 ["dataset","Dataset"],["dataset_group","Split / dataset group"],["split","Split kind"],["subset_name","Subset"],["input_view","Input view"],
 ["is_strict_single_view","Strict single-view"],["_train","Training condition"],["candidate_space","Candidate space"],["kb_version","KB version"],
 ["image_encoder","Encoder"],["uses_vlm","Uses VLM"],["method_family","Method family"],["phase","Phase"],["status","Experiment status"],
 ["verification_status","Verification"],["experiment_role","Role"],["evaluation_protocol","Evaluation protocol"],["metric_type_basis","Type basis"]];
const SORTS = [["l2_accuracy","L2"],["l1_accuracy","L1"],["l2_macro_f1","Macro-F1"],["mrr","MRR"],["recall_at_5","R@5"],["recall_at_10","R@10"],
 ["recall_at_20","R@20"],["corruption_rate","Corruption rate"],["online_inference_ms_per_record","Latency (ms)"],["api_cost_usd","API cost"],["run_date","Date"],["phase_order","Phase order"]];
const COLS = [["canonical_method_name","Method"],["phase","Phase"],["dataset","Dataset"],["dataset_group","Split"],["input_view","View"],["kb_version","KB"],
 ["candidate_space","Candidates"],["n_records","N",1],["l1_accuracy","L1",2],["l2_accuracy","L2",2],["l2_macro_f1","Macro-F1",2],["mrr","MRR",3],["status","Status"]];
const PRESETS = {
 "All TopCam-only": {input_view:"TOPCAM_ONLY", is_strict_single_view:"true"},
 "UFG-SIC test_v2 TopCam-only": {dataset:"UFG-SIC", dataset_group:"test_v2", input_view:"TOPCAM_ONLY", is_strict_single_view:"true", subset_name:"all"},
 "dev_v2 TopCam-only": {dataset:"UFG-SIC", dataset_group:"dev_v2", input_view:"TOPCAM_ONLY", is_strict_single_view:"true"},
 "Training-free + KB v1 + 94 candidates": {training_free:"true", kb_version:"KB v1", candidate_space:"KB94"},
 "HOSPI G1": {dataset:"HOSPI-Tools", dataset_group:"G1"},
 "G3-All": {dataset:"HOSPI-Tools", dataset_group:"G3", subset_name:"G3-All"},
 "G3-Covered": {dataset:"HOSPI-Tools", dataset_group:"G3", subset_name:"G3-Covered"},
 "All ablations": {experiment_role:"ABLATION"},
 "All negative results": {experiment_role:"NEGATIVE_RESULT"},
 "Missing TopCam baselines": {_special:"tableE"},
 "Dual-view": {input_view:"DUAL_VIEW"}, "UFG-SIC": {dataset:"UFG-SIC"}, "HOSPI": {dataset:"HOSPI-Tools"}, "All": {}
};
const TABS = [["overview","Overview"],["all","All Experiments","All"],["topcam","TopCam-only","UFG-SIC test_v2 TopCam-only"],["dual","Dual-view","Dual-view"],
 ["ufg","UFG-SIC","UFG-SIC"],["hospi","HOSPI","HOSPI"],["evolution","Method Evolution"],["abl","Ablations","All ablations"],
 ["neg","Negative Results","All negative results"],["missing","Missing Experiments"],["audit","Source Audit"]];
let state = {f:{}, q:"", sort:"l2_accuracy", dir:-1, sel:new Set(), open:new Set(), tab:"topcam"};

function distinct(field){const m=new Map();R.forEach(r=>{let v=r[field]; v=(v===null||v===undefined)?"(none)":String(v); m.set(v,(m.get(v)||0)+1)});return [...m.entries()].sort((a,b)=>a[0].localeCompare(b[0]));}
function buildFilters(){
 const el=$("filters"); el.innerHTML="";
 FILTERS.forEach(([f,lab])=>{const l=document.createElement("label"); l.textContent=lab; const s=document.createElement("select"); s.dataset.f=f;
  s.innerHTML='<option value="">(all)</option>'+distinct(f).map(([v,n])=>`<option value="${esc(v)}">${esc(v)} (${n})</option>`).join("");
  s.onchange=()=>{if(s.value)state.f[f]=s.value; else delete state.f[f]; renderTable();}; l.appendChild(s); el.appendChild(l);});
 $("sortKey").innerHTML=SORTS.map(([k,l])=>`<option value="${k}">${l}</option>`).join("");
}
function syncFilterUI(){document.querySelectorAll("#filters select").forEach(s=>{s.value=state.f[s.dataset.f]||"";}); $("sortKey").value=state.sort; $("sortDir").textContent=state.dir<0?"降序":"升序"; $("search").value=state.q;}
function match(r){
 for(const [f,v] of Object.entries(state.f)){ if(f.startsWith("_special"))continue; let x=r[f]; x=(x===null||x===undefined)?"(none)":String(x); if(x!==v) return false;}
 if(!$("showOracle").checked && r.is_oracle) return false;
 if($("hideDup").checked && r.is_primary_in_duplicate_group===false) return false;
 if(state.q){const q=state.q.toLowerCase(); if(![r.canonical_method_name,r.experiment_id,r.record_id,r.original_method_id,r.method_description].some(s=>s&&s.toLowerCase().includes(q))) return false;}
 return true;
}
function sorted(rows){const k=state.sort,d=state.dir; return rows.slice().sort((a,b)=>{const x=a[k],y=b[k]; const xn=(x===null||x===undefined), yn=(y===null||y===undefined);
 if(xn&&yn) return a.record_id<b.record_id?-1:1; if(xn) return 1; if(yn) return -1; if(x<y) return -d; if(x>y) return d; return a.record_id<b.record_id?-1:1;});}
function current(){return sorted(R.filter(match));}
function cell(r,c){const v=r[c[0]]; if(c[2]===2) return pct(v); if(c[2]===3) return f3(v); return v==null?"–":esc(v);}
function tags(r){let t=""; if(r.is_oracle)t+='<span class="tag oracle">ORACLE</span>'; if(r.experiment_role==="NEGATIVE_RESULT")t+='<span class="tag neg">negative</span>';
 else if(r.experiment_role)t+=`<span class="tag">${esc(r.experiment_role)}</span>`; if(r.is_primary_in_duplicate_group===false)t+='<span class="tag dup">dup</span>';
 if(r.input_view==="TOPCAM_ONLY")t+='<span class="tag">TopCam</span>'; return t;}
function detail(r){
 const groups={identity:[],dataset:[],view:[],training:[],kb:[],candidates:[],components:[],metrics:[],efficiency:[],provenance:[]};
 const skip=new Set(["sources","extra_metrics","seed_metrics","_i","_train"]);
 const order=Object.keys(r).filter(k=>!skip.has(k)&&r[k]!==null&&r[k]!==undefined&&r[k]!=="");
 const kv=order.map(k=>`<div><b>${esc(k)}</b><span>${esc(typeof r[k]==="object"?JSON.stringify(r[k]):r[k])}</span></div>`).join("");
 const srcs=(r.sources||[]).map(s=>`<li><code>${esc(s.source_file)}</code>${s.key?" # "+esc(s.key):""} <span class="muted">sha ${esc((s.sha256||"").slice(0,12))} ${s.commit?"commit "+esc(s.commit.slice(0,9)):"(untracked artifact)"}${s.reported_as&&s.reported_as!==r.record_id?" · as "+esc(s.reported_as):""}</span></li>`).join("");
 const rel=R.filter(x=>x.canonical_method_name===r.canonical_method_name && x!==r).slice(0,40).map(x=>`<li>${esc(x.record_id)} — L2 ${pct(x.l2_accuracy)}</li>`).join("");
 return `<div class="kv">${kv}</div>
 ${r.extra_metrics?`<p class="small"><b>extra metrics</b> <code>${esc(JSON.stringify(r.extra_metrics))}</code></p>`:""}
 ${r.seed_metrics?`<p class="small"><b>seed metrics</b> <code>${esc(JSON.stringify(r.seed_metrics))}</code></p>`:""}
 <p class="small"><b>Sources</b></p><ul class="small">${srcs||"<li>–</li>"}</ul>
 <p class="small"><b>Related records (same canonical method)</b></p><ul class="small">${rel||"<li>–</li>"}</ul>`;
}
function renderTable(){
 syncFilterUI();
 const rows=current();
 $("count").textContent=`${rows.length} 条记录`;
 const cks=new Set(rows.map(r=>r.condition_key));
 $("condnote").textContent= cks.size>1 ? ` · 当前结果跨 ${cks.size} 个实验条件（排序仅作描述）` : (rows.length? " · 单一可比条件":"");
 const head="<tr><th></th>"+COLS.map(c=>`<th class="${c[2]?"num":""}" data-k="${c[0]}">${c[1]}${state.sort===c[0]?(state.dir<0?" ▼":" ▲"):""}</th>`).join("")+"<th>Tags</th></tr>";
 const body=rows.slice(0,1500).map(r=>{const sel=state.sel.has(r._i)?"checked":""; const tr=`<tr class="rec" data-i="${r._i}"><td><input type="checkbox" data-s="${r._i}" ${sel}></td>`+
  COLS.map(c=>`<td class="${c[2]?"num":""}">${cell(r,c)}</td>`).join("")+`<td>${tags(r)}</td></tr>`;
  return state.open.has(r._i)? tr+`<tr class="detail"><td colspan="${COLS.length+2}">${detail(r)}</td></tr>`:tr;}).join("");
 $("tbl").innerHTML=head+body+(rows.length>1500?`<tr><td colspan="${COLS.length+2}" class="muted">仅显示前 1500 条；请缩小筛选。</td></tr>`:"");
 document.querySelectorAll("#tbl th[data-k]").forEach(th=>th.onclick=()=>{const k=th.dataset.k; if(state.sort===k)state.dir=-state.dir; else {state.sort=k; state.dir=-1;} renderTable();});
 document.querySelectorAll("#tbl tr.rec").forEach(tr=>tr.onclick=e=>{if(e.target.tagName==="INPUT")return; const i=+tr.dataset.i; state.open.has(i)?state.open.delete(i):state.open.add(i); renderTable();});
 document.querySelectorAll("#tbl input[data-s]").forEach(cb=>cb.onchange=()=>{const i=+cb.dataset.s; cb.checked?state.sel.add(i):state.sel.delete(i); $("cmpBtn").textContent=`比较所选 (${state.sel.size})`;});
 renderExtra();
}
function renderExtra(){
 const el=$("extraTop");
 if(state.f._special==="tableE"||state.tab==="topcam"){
  el.classList.remove("hidden");
  el.innerHTML=`<b>表 E：单视角基线覆盖与缺口</b>（本轮只登记，不执行补充实验）<div class="scroll" style="max-height:340px"><table><tr><th>Method</th><th>Existing TopCam Result (full test_v2)</th><th>Dataset Scope</th><th>Reusable Artifacts</th><th>Missing Metrics</th><th>Required Action</th></tr>${D.table_e.map(r=>"<tr>"+r.map(c=>`<td>${esc(c)}</td>`).join("")+"</tr>").join("")}</table></div>`;
 } else { el.classList.add("hidden"); el.innerHTML=""; }
}
function applyPreset(name){const p=PRESETS[name]||{}; state.f={}; Object.entries(p).forEach(([k,v])=>state.f[k]=v); document.querySelectorAll(".chip").forEach(c=>c.classList.toggle("on",c.textContent===name)); renderTable();}
function compare(){
 const rows=[...state.sel].map(i=>R[i]); const p=$("cmpPanel");
 if(!rows.length){p.classList.add("hidden");return;}
 p.classList.remove("hidden");
 const same=new Set(rows.map(r=>r.condition_key)).size===1;
 const fields=["canonical_method_name","original_method_id","phase","dataset","dataset_group","subset_name","n_records","input_view","is_strict_single_view","_train","kb_version","candidate_space","candidate_top_k","candidate_generator","image_encoder","text_encoder","vlm_model","global_i2i","global_i2t","text_representation","query_roi_method","reference_roi_method","local_patch_matching","fusion_method","reranking_method","evaluation_protocol","metric_type_basis","metric_level","l1_accuracy","l2_accuracy","l2_macro_f1","mrr","recall_at_1","recall_at_5","recall_at_10","recall_at_20","unique_pair_l2_accuracy","corrected","corrupted","net_correction","corruption_rate","online_inference_ms_per_record","api_cost_usd","llm_api_calls","verification_status","source_file"];
 const fmt=(f,v)=>v==null?"–":(/accuracy|macro_f1|recall_at|corruption_rate/.test(f)?pct(v):(f==="mrr"?f3(v):esc(v)));
 p.innerHTML=`<b>比较 ${rows.length} 条记录</b> <button class="btn" onclick="document.getElementById('cmpPanel').classList.add('hidden')">关闭</button>
 ${same?'<div class="muted">所有记录属于同一可比条件（condition_key 相同）。</div>':'<div class="warn">Different experimental conditions — descriptive comparison only.</div>'}
 <div class="scroll" style="max-height:420px"><table><tr><th>Field</th>${rows.map(r=>`<th>${esc(r.phase+":"+r.original_method_id)}</th>`).join("")}</tr>
 ${fields.map(f=>{const vals=rows.map(r=>fmt(f,r[f])); const diff=new Set(vals).size>1; return `<tr><td>${diff?"<b>"+f+"</b>":f}</td>${vals.map(v=>`<td>${v}</td>`).join("")}</tr>`;}).join("")}</table></div>`;
}
function exportRows(kind){
 const rows=current(); let txt, mime, ext;
 if(kind==="json"){txt=JSON.stringify(rows.map(r=>{const o={...r}; delete o._i; delete o._train; return o;}),null,1); mime="application/json"; ext="json";}
 else if(kind==="csv"){const fs=Object.keys(R[0]).filter(k=>!k.startsWith("_")); txt=[fs.join(",")].concat(rows.map(r=>fs.map(f=>{let v=r[f]; if(v==null)return ""; if(typeof v==="object")v=JSON.stringify(v); v=String(v); return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;}).join(","))).join("\n"); mime="text/csv"; ext="csv";}
 else {txt=mdTable(rows); mime="text/markdown"; ext="md";}
 const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([txt],{type:mime})); a.download="surgir_registry_selection."+ext; a.click();
}
function mdTable(rows){const h="| "+COLS.map(c=>c[1]).join(" | ")+" | Source |\n|"+COLS.map(()=>"---").join("|")+"|---|\n";
 return h+rows.map(r=>"| "+COLS.map(c=>String(cell(r,c)).replace(/\|/g,"\\|").replace(/&amp;/g,"&").replace(/&lt;/g,"<").replace(/&gt;/g,">")).join(" | ")+" | "+(r.source_file||"–")+(r.source_line_or_json_key?"#"+r.source_line_or_json_key:"")+" |").join("\n");}
function copyMd(){const t=mdTable(current()); if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(t).then(()=>alert("已复制 Markdown 表"),()=>fallbackCopy(t));} else fallbackCopy(t);}
function fallbackCopy(t){const ta=document.createElement("textarea"); ta.value=t; document.body.appendChild(ta); ta.select(); try{document.execCommand("copy"); alert("已复制 Markdown 表");}catch(e){alert("复制失败，请手动复制");} ta.remove();}
function overview(){
 const s=D.summary; const st=(k,v)=>`<div class="stat"><div class="v">${esc(v)}</div><div class="k">${esc(k)}</div></div>`;
 const cnt=(f)=>{const m={}; R.forEach(r=>{const v=r[f]||"?"; m[v]=(m[v]||0)+1}); return Object.entries(m).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`<span class="tag">${esc(k)} ${v}</span>`).join(" ");};
 $("v-overview").innerHTML=`<div class="stats">${st("evaluation records",s.n_evaluation_records)}${st("completed",s.n_completed_records)}${st("unique evaluations (dedup)",s.n_unique_evaluations_after_dedup)}${st("independent runs",s.n_independent_runs)}${st("method configurations",s.n_method_configurations)}${st("phases",s.n_phases)}${st("strict TopCam-only records",s.n_strict_topcam_records)}${st("test_v2 TopCam methods",s.n_test_v2_topcam_methods)}${st("conflicts / notes",s.n_conflicts)}${st("missing assets",s.n_missing_assets)}${st("sources",s.n_sources)}${st("source hash changes",s.n_source_hash_mismatches)}</div>
 <div class="panel" style="margin-top:12px"><b>快捷入口</b><div class="chips" style="margin-top:6px">${Object.keys(PRESETS).map(p=>`<span class="chip" onclick="goPreset('${p}')">${p}</span>`).join("")}</div></div>
 <div class="panel"><b>按阶段</b><div>${cnt("phase")}</div><b>按视角</b><div>${cnt("input_view")}</div><b>按数据集组</b><div>${cnt("dataset_group")}</div><b>按状态</b><div>${cnt("status")}</div><b>按核验状态</b><div>${cnt("verification_status")}</div><b>按角色</b><div>${cnt("experiment_role")}</div></div>
 <div class="panel small">规则：一条记录 = 一个方法配置 × 一个数据集 / 子集 × 一种输入视角 × 一个评价口径。缺失指标显示为 “–”（不是 0）。Oracle 默认不进入排序。只有 condition_key 相同的记录才是可比条件；否则比较面板会提示 “Different experimental conditions — descriptive comparison only.”。TOPCAM_ONLY 只用于全流程都不用 SideView 的严格单视角结果；候选来自双视角而局部只用 TopCam 的结果记为 MIXED_VIEW。</div>`;
}
function evolution(){
 $("v-evolution").innerHTML=D.phases.map(p=>{const n=R.filter(r=>r.phase===p.code).length;
  return `<div class="phase"><h3>${esc(p.code)} — ${esc(p.label)} <span class="muted small">${esc(p.date||"")} · ${n} records · <code>${esc(p.branch||"")}</code> @ <code>${esc(p.results_commit||"")}</code></span></h3>
  <div class="small"><b>假设</b> ${esc(p.hypothesis)}<br><b>新增模块</b> ${esc(p.modules)}<br><b>结果</b> ${esc(p.outcome)}<br><b>决策</b> ${esc(p.decision)} · <b>保留</b> ${esc(p.kept||"–")} · <b>淘汰</b> ${esc(p.dropped||"–")}<br><span class="muted">protocol ${esc(p.protocol||"–")} · report ${esc(p.report||"–")}</span>
  ${n?` <span class="chip" onclick="state.f={phase:'${p.code}'};switchTab('all',true)">查看本阶段记录</span>`:""}</div></div>`;}).join("");
}
function missing(){
 const rows=R.filter(r=>r.status!=="COMPLETED");
 $("v-missing").innerHTML=`<div class="panel"><b>未执行 / 未同步 / 门槛停止（${rows.length}）</b><div class="scroll"><table><tr><th>Experiment</th><th>Phase</th><th>Status</th><th>Why</th></tr>${rows.map(r=>`<tr><td>${esc(r.canonical_method_name)} [${esc(r.original_method_id)}]</td><td>${esc(r.phase)}</td><td>${esc(r.status)}</td><td>${esc(r.notes)}</td></tr>`).join("")}</table></div></div>
 <div class="panel"><b>缺失的单视角基线（表 E）</b><div class="scroll"><table><tr><th>Method</th><th>Existing TopCam Result</th><th>Scope</th><th>Reusable Artifacts</th><th>Missing Metrics</th><th>Required Action</th></tr>${D.table_e.map(r=>"<tr>"+r.map(c=>`<td>${esc(c)}</td>`).join("")+"</tr>").join("")}</table></div></div>
 <div class="panel"><b>本机缺失资产（${D.missing.length}）</b><table><tr><th>Phase</th><th>Location</th><th>What</th></tr>${D.missing.map(m=>`<tr><td>${esc(m.phase)}</td><td><code>${esc(m.location)}</code></td><td>${esc(m.what)}</td></tr>`).join("")}</table></div>`;
}
function audit(){
 const sc={}; D.sources.forEach(s=>sc[s.status]=(sc[s.status]||0)+1);
 const a=D.audit||{};
 $("v-audit").innerHTML=`<div class="panel"><b>Checkouts</b><table><tr><th>Checkout</th><th>Branch</th><th>HEAD</th></tr>${(D.checkouts||[]).map(c=>`<tr><td>${esc(c.checkout)}</td><td>${esc(c.branch)}</td><td><code>${esc((c.head||"").slice(0,9))}</code></td></tr>`).join("")}</table></div>
 <div class="panel"><b>来源状态</b> ${Object.entries(sc).map(([k,v])=>`<span class="tag">${esc(k)} ${v}</span>`).join(" ")}
  <p class="small">预测重算：${esc(JSON.stringify(D.summary.prediction_recompute))} · 交叉核验：${esc(JSON.stringify(D.summary.cross_check))} · 构建后来源哈希变化：${esc(D.summary.n_source_hash_mismatches)}</p></div>
 <div class="panel"><b>冲突与定义差异（${D.conflicts.length}）</b><div class="scroll" style="max-height:360px"><table><tr><th>ID</th><th>Kind</th><th>Subject</th><th>Dataset</th><th>Differences</th><th>Resolution</th></tr>${D.conflicts.map(c=>`<tr><td>${esc(c.id)}</td><td>${esc(c.kind)}</td><td>${esc(c.subject)}</td><td>${esc(c.dataset)}</td><td>${esc(c.differences)}</td><td>${esc(c.resolution)}</td></tr>`).join("")}</table></div></div>
 <div class="panel"><b>来源清单（${D.sources.length}）</b><input type="text" id="srcq" placeholder="筛选路径" style="width:100%;margin:6px 0"><div class="scroll" style="max-height:420px"><table id="srct"></table></div></div>
 ${a.cross_checks?`<div class="panel"><b>随机 20 条来源交叉核验</b><table><tr><th>Record</th><th>Checks</th></tr>${a.cross_checks.map(c=>`<tr><td>${esc(c.record_id)}</td><td>${c.checks.map(x=>(x.ok?"OK ":"NO ")+esc(x.kind)).join("<br>")}</td></tr>`).join("")}</table></div>`:""}`;
 const draw=()=>{const q=($("srcq").value||"").toLowerCase(); $("srct").innerHTML="<tr><th>Location</th><th>Status</th><th>Tracked</th><th>Commit</th><th>sha256</th><th>Used by</th></tr>"+D.sources.filter(s=>!q||s.location.toLowerCase().includes(q)).map(s=>`<tr><td><code>${esc(s.location)}</code></td><td>${esc(s.status)}</td><td>${s.tracked===null?"–":s.tracked}</td><td>${esc(s.last_commit||"–")}</td><td><code>${esc(s.sha256||"–")}</code></td><td>${esc((s.used_by||[]).join(", "))}</td></tr>`).join("");};
 $("srcq").oninput=draw; draw();
}
function switchTab(t, keep){
 state.tab=t; document.querySelectorAll("#tabs button").forEach(b=>b.classList.toggle("on",b.dataset.t===t));
 ["v-overview","v-table","v-evolution","v-missing","v-audit"].forEach(id=>$(id).classList.add("hidden"));
 const tab=TABS.find(x=>x[0]===t);
 if(t==="overview"){$("v-overview").classList.remove("hidden"); overview();}
 else if(t==="evolution"){$("v-evolution").classList.remove("hidden"); evolution();}
 else if(t==="missing"){$("v-missing").classList.remove("hidden"); missing();}
 else if(t==="audit"){$("v-audit").classList.remove("hidden"); audit();}
 else {$("v-table").classList.remove("hidden"); if(!keep && tab[2]) applyPreset(tab[2]); else renderTable();}
}
function goPreset(p){switchTab("all",true); applyPreset(p);}
function init(){
 $("buildinfo").textContent=`${D.summary.n_evaluation_records} records · ${D.summary.n_phases} phases · registry ${D.summary.registry_version}`;
 $("tabs").innerHTML=TABS.map(t=>`<button data-t="${t[0]}">${t[1]}</button>`).join("");
 document.querySelectorAll("#tabs button").forEach(b=>b.onclick=()=>switchTab(b.dataset.t));
 $("presets").innerHTML=Object.keys(PRESETS).map(p=>`<span class="chip">${p}</span>`).join("");
 document.querySelectorAll(".chip").forEach(c=>c.onclick=()=>applyPreset(c.textContent));
 buildFilters();
 $("search").oninput=e=>{state.q=e.target.value; renderTable();};
 $("hideDup").onchange=renderTable; $("showOracle").onchange=renderTable;
 $("sortKey").onchange=e=>{state.sort=e.target.value; renderTable();};
 $("sortDir").onclick=()=>{state.dir=-state.dir; renderTable();};
 $("reset").onclick=()=>{state.f={}; state.q=""; renderTable();};
 $("expCsv").onclick=()=>exportRows("csv"); $("expMd").onclick=()=>exportRows("md"); $("expJson").onclick=()=>exportRows("json"); $("copyMd").onclick=copyMd;
 $("cmpBtn").onclick=compare; $("clrSel").onclick=()=>{state.sel.clear(); $("cmpBtn").textContent="比较所选 (0)"; $("cmpPanel").classList.add("hidden"); renderTable();};
 switchTab("topcam");
}
init();
</script>
</body>
</html>
"""
