#!/usr/bin/env python3
"""Phase 11A.1: local knowledge review page bound to KB v1.1 (never committed: it shows third-party source text).

  python scripts/phase11a1_knowledge_html.py   # after phase11a1_build_kb.py and phase11a1_whitelist.py init
  -> reports/phase11a1_knowledge_review.html

Shows the knowledge_version_hash, each attribute's hash, 11A.1 revisions, deferral, proposed role, visibility scale, consistency
rules, applicable states, rule strength, excluded evidence and the whitelist approval. Filters: all / pilot pairs / revised /
approved / pending. Export schema phase11a1-knowledge-review/v1 (annotation_source human, knowledge_version_hash, per attribute
attribute_sha256); scripts/phase11a1_whitelist.py apply reads it. The 11A page and its stored reviews are untouched.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a1_common as C1  # noqa: E402
import phase11a_common as C  # noqa: E402
from surgir_bench.common import utc_now  # noqa: E402


def main() -> int:
    c1 = C1.cfg1()
    cards = C.read_jsonl(C.resolve_path(c1["outputs"]["kb_full"]))
    version = C.read_json(C.resolve_path(c1["outputs"]["version"]))
    wl, wl_sha = C1.load_whitelist(c1, version)
    if any(x["knowledge_version_hash"] != version["knowledge_version_hash"] for x in cards):
        raise SystemExit("local full KB and version file differ: rebuild")
    reg = C.read_json(C.resolve_path("reports/phase11a_evidence_pool.json"))["registry"]
    data = json.dumps({"cards": cards, "kvh": version["knowledge_version_hash"], "label": version["label"], "whitelist": wl, "whitelist_sha256": wl_sha,
                       "excluded": version["excluded_evidence"], "pilot": c1["pilot"]["pairs"],
                       "registry": {k: {"title": v.get("title"), "type": v.get("source_type")} for k, v in reg.items()}},
                      ensure_ascii=False).replace("</", "<\\/")
    out = C.resolve_path(c1["pages"]["knowledge"])
    out.write_text(TEMPLATE.replace("__DATA__", data).replace("__GENERATED__", html.escape(utc_now())))
    print(out, len(cards), "pairs", round(out.stat().st_size / 1e6, 2), "MB", "kvh", version["knowledge_version_hash"][:12])
    return 0


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 11A.1 对比判别知识审查（KB v1.1，本地）</title><style>
body{font:13px/1.5 -apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;z-index:5;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
.pair{background:#fff;margin:12px 14px;padding:10px 14px;border:1px solid #ddd;border-radius:6px}.pair h2{margin:4px 0;font-size:16px}
.tag{display:inline-block;border-radius:3px;padding:0 6px;margin-right:4px;font-size:12px;background:#eee}.st-NEEDS_HUMAN_REVIEW{background:#fde9b0}
.st-NO_VALID_KNOWLEDGE{background:#f3c6c6}.st-VARIANT_DEPENDENT{background:#d7e3f7}.st-CONFLICTING_EVIDENCE{background:#f7d7f0}.st-NON_VISUAL{background:#ddd}.st-VERIFIED{background:#bfe8c8}
.wl-approved{background:#bfe8c8}.wl-pending{background:#fde9b0}.wl-rejected{background:#f3c6c6}.wl-needs_revision{background:#f7d7f0}.deferred{background:#ccc}
.attr{border-top:1px dashed #ccc;margin-top:8px;padding-top:6px}.ev{font-size:12px;margin:2px 0 2px 12px;color:#333}.ev .q{color:#000}.small{color:#777;font-size:12px}
.rej{color:#a40}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:2px 6px;vertical-align:top}.rev{background:#f9f9ff;border:1px solid #ccd;padding:6px;margin-top:6px}
.rev label{margin-right:10px}.rev input[type=text],.rev textarea{width:98%}.box{background:#fffbe9;border:1px solid #e6d9a6;padding:6px 10px;margin:8px 14px}
ul{margin:2px 0 2px 18px;padding:0}
</style></head><body><header><b>Phase 11A.1 对比判别知识审查</b><span id="ver"></span><span id="prog"></span>
<label>筛选 <select id="flt"><option value="all">全部属性</option><option value="pilot">试点器械对（P03 / P05）</option><option value="revised">11A.1 修订过的属性</option><option value="approved">白名单已批准</option><option value="pending">白名单待审</option></select></label>
<input id="who" placeholder="审查者姓名（必填）" size="16"><button id="exp">导出审查 JSON</button><label>导入 <input type="file" id="imp" accept=".json"></label>
<span class="small">自动内容只读；人工审查单独保存。确认 + 核验方式 + 审查者 → 白名单批准（scripts/phase11a1_whitelist.py apply）。原文仅本地使用，不得外传。生成于 __GENERATED__</span></header>
<div class="box" id="top"></div><div id="L"></div>
<script>const D=__DATA__;const KEY="p11a1_kreview_"+D.kvh.slice(0,16);let LS=null;try{LS=window.localStorage;LS.getItem("x")}catch(e){LS=null}
let R=JSON.parse((LS&&LS.getItem(KEY))||"{}");const esc=s=>String(s==null?"":s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const AH={};for(const c of D.cards)for(const a of c.discriminative_attributes)AH[a.attribute_id]=a.attribute_sha256;
function save(){if(LS){try{LS.setItem(KEY,JSON.stringify(R))}catch(e){}}prog()}
function prog(){let n=0,t=0;for(const c of D.cards)for(const a of c.discriminative_attributes){if(a.deferred)continue;t++;if((R[a.attribute_id]||{}).decision)n++}document.getElementById("prog").textContent=`已审查属性 ${n} / ${t}`}
document.getElementById("ver").innerHTML=`${esc(D.label)} · knowledge_version_hash <code>${esc(D.kvh.slice(0,16))}</code> · 白名单 <code>${esc(D.whitelist_sha256.slice(0,12))}</code>`;
document.getElementById("top").innerHTML=`<b>11A.1 排除的证据（抽取错误，不能被引用）</b><ul>${Object.entries(D.excluded).map(([k,v])=>`<li><code>${esc(k)}</code>：${esc(v)}</li>`).join("")}</ul>
<span class="small">修订的触发来源是 AI 辅助审查（不是专业人工金标准）；每条修订都回到原文重新核对。VERIFIED 不由脚本给出。</span>`;
function evs(list,lab,rejected){if(!list.length)return `<div class="ev"><i>${lab}：无</i></div>`;return list.map(e=>`<div class="ev">[${esc(lab)}] <b>${esc(e.source_id)}</b> ${esc((D.registry[e.source_id]||{}).title||"")} · ${esc(e.kind)} · ${esc(e.level)} · ${e.quote_verified?"原文已核验":"<b>原文未核验</b>"}${(rejected||[]).includes(e.ev_id)?' · <span class="rej">自动规则不计入（原文未提到器械名称且未映射）</span>':""} · ${esc(e.locator||"")} · <code>${esc(e.ev_id)}</code>${e.url?` · <a href="${esc(e.url)}" target="_blank" rel="noreferrer">链接</a>`:""}<br><span class="q">“${esc(e.quote||"")}”</span>${e.fact_ids?` <span class="small">${esc(e.fact_ids.slice(0,3).join(", "))}${e.n_products_documented!=null?` · ${e.n_products_documented}/${e.n_products_type} 个产品`:""}</span>`:""}</div>`).join("")}
function rules(a){const vis=a.visibility||{};const st=a.applicable_states?Object.entries(a.applicable_states).map(([k,v])=>`${k} ∈ {${v.join(", ")}}`).join("；"):"无";
return `<table><tr><td>取值</td><td>${(a.allowed_observed_values||[]).map(v=>`<code>${esc(v)}</code> ${esc((a.value_labels||{})[v]||"")}${(a.value_to_candidate||{})[v]?` → 候选 ${esc(a.value_to_candidate[v].toUpperCase())}${(a.rule_strength||{})[v]?`（${esc(a.rule_strength[v])}）`:""}`:""}`).join("<br>")}</td></tr>
<tr><td>可见性 <code>${esc(vis.field)}</code></td><td>${(vis.values||[]).map(v=>`<code>${esc(v)}</code> ${esc((vis.labels||{})[v]||"")}`).join("<br>")}</td></tr>
<tr><td>适用状态</td><td>${esc(st)}</td></tr><tr><td>一致性规则</td><td>${(a.consistency_rules||[]).map(r=>esc(r.message||JSON.stringify(r))).join("<br>")||"无"}</td></tr>
${a.rule_notes?`<tr><td>规则说明</td><td>${Object.entries(a.rule_notes).map(([k,v])=>`<code>${esc(k)}</code>：${esc(v)}`).join("<br>")}</td></tr>`:""}
${a.mapping_notes?`<tr><td>映射说明</td><td>${Object.entries(a.mapping_notes).map(([k,v])=>`<code>${esc(k)}</code>：${esc(v)}`).join("<br>")}</td></tr>`:""}
${a.partial_detail?`<tr><td>部分可见位置（诊断）</td><td>${(a.partial_detail.values||[]).map(v=>`<code>${esc(v)}</code> ${esc((a.partial_detail.labels||{})[v]||"")}`).join("<br>")}</td></tr>`:""}</table>`}
function rev(id,a){const r=R[id]||{};const f=(k,v)=>`<label>${k}<input type="text" data-f="${k}" value="${esc((r.revised||{})[k]??v??"")}"></label>`;
return `<div class="rev" data-id="${id}"><b>人工审查</b> ${["confirm","modify","reject","uncertain"].map(x=>`<label><input type="radio" name="d_${id}" value="${x}" ${r.decision===x?"checked":""}>${({confirm:"确认",modify:"修改",reject:"拒绝",uncertain:"不确定"})[x]}</label>`).join("")}
<label>核验方式 <select data-f="_method"><option value="">（选择）</option>${["重读原文","专业知识判断","查阅新资料","其他"].map(m=>`<option ${r.method===m?"selected":""}>${m}</option>`).join("")}</select></label>
<details ${r.decision==="modify"?"open":""}><summary>修订字段（只在"修改"时填写）</summary>${f("candidate_a_expected_value",a.candidate_a_expected_value)}${f("candidate_b_expected_value",a.candidate_b_expected_value)}${f("verification_question",a.verification_question)}${f("allowed_observed_values",(a.allowed_observed_values||[]).join(" | "))}${f("visual_region",a.visual_region)}${f("consistency_rules","")}${f("new_source","")}</details>
<label>备注<textarea data-f="_note" rows="2">${esc(r.note||"")}</textarea></label><span class="small">${r.reviewed_at?"审查于 "+esc(r.reviewed_at)+" · "+esc(r.reviewer||""):""}</span></div>`}
function show(c,a){const f=document.getElementById("flt").value,w=D.whitelist[a.attribute_id];if(f==="pilot")return D.pilot.includes(c.pair_id);if(f==="revised")return (a.revision||[]).length>0;
if(f==="approved")return !!w&&w.approval==="approved";if(f==="pending")return !!w&&w.approval==="pending";return true}
function card(c){const atts=c.discriminative_attributes.filter(a=>show(c,a));const f=document.getElementById("flt").value;if(f!=="all"&&!atts.length)return null;const d=document.createElement("div");d.className="pair";
const defs=["a","b"].map(k=>`<td><b>${esc(k==="a"?c.candidate_a:c.candidate_b)}</b><br>${esc((c.candidate_definitions[k].kb_name||[]).join(" / "))}<br>${esc(c.candidate_definitions[k].text||"")}${evs(c.candidate_definitions[k].supporting_evidence,"定义")}</td>`).join("");
const sh=c.shared_attributes.map(s=>`<div><b>${esc(s.attribute_name)}</b> = ${esc(s.value)} ${esc(s.note||"")}${evs(s.supporting_evidence.a,"A")}${evs(s.supporting_evidence.b,"B")}</div>`).join("")||"<i>无</i>";
const sv=Object.entries(c.state_variables||{}).map(([k,v])=>`<div><b>状态变量 <code>${esc(k)}</code></b>：${esc(v.question)} ${(v.values||[]).map(x=>`<code>${esc(x)}</code> ${esc((v.labels||{})[x]||"")}`).join("；")} <span class="small">${esc(v.note||"")}</span></div>`).join("");
const at=atts.map(a=>{const w=D.whitelist[a.attribute_id];return `<div class="attr"><span class="tag st-${a.review_status}">${a.review_status}</span>${a.deferred?'<span class="tag deferred">暂缓（不进入白名单）</span>':""}${w?`<span class="tag wl-${w.approval}">白名单：${esc(w.approval)}</span>`:'<span class="tag">不在白名单</span>'}<span class="tag">角色：${esc(a.proposed_role)}</span>
<b>${esc(a.label||a.attribute_name)}</b> <span class="small">${esc(a.attribute_id)} · <code>${esc((a.attribute_sha256||"").slice(0,12))}</code> · 自动理由：${esc(a.auto_status_reasons.join("；"))}</span>
${a.deferred?`<div class="rej">暂缓原因：${esc(a.deferral_reason)}</div>`:""}${(a.revision||[]).length?`<div><b>11A.1 修订</b><ul>${a.revision.map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div>`:""}
<table><tr><th></th><th>候选 A：${esc(c.candidate_a)}</th><th>候选 B：${esc(c.candidate_b)}</th></tr><tr><td>预期取值</td><td>${esc(a.candidate_a_expected_value)}</td><td>${esc(a.candidate_b_expected_value)}</td></tr>
<tr><td>独立来源</td><td>${esc(a.checks.a.independent_sources.join(", "))}</td><td>${esc(a.checks.b.independent_sources.join(", "))}</td></tr></table>
${evs(a.supporting_evidence.a,"A 证据",a.checks.a.rejected)}${evs(a.supporting_evidence.b,"B 证据",a.checks.b.rejected)}${evs(a.supporting_evidence.contrastive,"对比证据",a.checks.contrastive.rejected)}
<div class="small">视觉区域：${esc(a.visual_region)} · 所需视角：${esc(a.required_viewpoint)} · 可观察条件：${esc((a.observability_conditions||[]).join("；"))} · 无法判断：${esc((a.unknown_conditions||[]).join("；"))}</div>
<div class="small">变体例外：${esc((a.variant_exceptions||[]).join("；")||"无")} · 证据缺口：${esc(a.evidence_gap)} ${a.type_level_validity?" · 类型级有效性："+esc(a.type_level_validity):""}${a.notes?" · 备注："+esc(a.notes):""}</div>
<div>验证问题：<b>${esc(a.verification_question)}</b></div>${rules(a)}${a.deferred?"":rev(a.attribute_id,a)}</div>`}).join("")||"<i>没有拟定的判别属性</i>";
const other=["non_visual_attributes","variant_dependent_attributes","unknown_or_conflicting_attributes"].map(k=>(c[k]||[]).length?`<div><b>${({non_visual_attributes:"非视觉属性",variant_dependent_attributes:"依赖变体的属性",unknown_or_conflicting_attributes:"未知或冲突"})[k]}</b>：${c[k].map(x=>`<div>${esc(x.attribute)}：${esc(x.note||"")}${evs(x.supporting_evidence,"证据")}</div>`).join("")}</div>`:"").join("");
d.innerHTML=`<h2>${c.pair_id} <span class="tag st-${c.pair_status}">${c.pair_status}</span>${c.priority?'<span class="tag">优先</span>':""}${c.revised_in_11a1?'<span class="tag">11A.1 修订</span>':""}${D.pilot.includes(c.pair_id)?'<span class="tag">11B 试点</span>':""}${c.flag?`<span class="tag">${esc(c.flag)}</span>`:""}</h2>
<table><tr>${defs}</tr></table><div class="small">评价映射：${esc(JSON.stringify(c.evaluation_type_mapping))} ${c.taxonomy_notes.length?" · taxonomy："+esc(c.taxonomy_notes.join("；")):""}</div>
<h4>共同属性</h4>${sh}${sv?`<h4>状态变量</h4>${sv}`:""}<h4>拟定判别属性</h4>${at}${other}<h4>资料缺口</h4>${esc((c.source_gaps||[]).join("；")||"无")}${rev(c.pair_id,{})}`;
d.addEventListener("change",onEdit);d.addEventListener("input",onEdit);return d}
function onEdit(e){const box=e.target.closest(".rev");if(!box)return;const id=box.dataset.id;const r=R[id]||{revised:{}};r.revised=r.revised||{};
if(e.target.type==="radio")r.decision=e.target.value;else if(e.target.dataset.f==="_method")r.method=e.target.value;else if(e.target.dataset.f==="_note")r.note=e.target.value;else if(e.target.dataset.f)r.revised[e.target.dataset.f]=e.target.value;
r.reviewer=document.getElementById("who").value;r.reviewed_at=new Date().toISOString();r.attribute_sha256=AH[id]||null;R[id]=r;save()}
function render(){const L=document.getElementById("L");L.innerHTML="";for(const c of D.cards){const d=card(c);if(d)L.appendChild(d)}prog()}
document.getElementById("flt").onchange=render;render();
document.getElementById("exp").onclick=()=>{const who=document.getElementById("who").value;if(!who){alert("请先填写审查者姓名");return}
const bad=Object.entries(R).filter(([k,r])=>r.decision==="confirm"&&!r.method).map(([k])=>k);if(bad.length&&!confirm("以下确认项没有核验方式，白名单不会批准它们："+bad.join(", ")+"。继续？"))return;
const o={schema:"phase11a1-knowledge-review/v1",annotation_source:"human",knowledge_version_hash:D.kvh,whitelist_sha256:D.whitelist_sha256,reviewer:who,exported_at:new Date().toISOString(),reviews:R};
const b=new Blob([JSON.stringify(o,null,1)],{type:"application/json"});const x=document.createElement("a");x.href=URL.createObjectURL(b);x.download="phase11a1_knowledge_review.json";x.click()};
document.getElementById("imp").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);if(o.schema!=="phase11a1-knowledge-review/v1"||o.annotation_source!=="human"){alert("只能导入本页面导出的人工审查文件（phase11a1-knowledge-review/v1）");return}
if(o.knowledge_version_hash!==D.kvh){alert("导入文件对应另一个知识版本，不能导入");return}Object.assign(R,o.reviews||{});save();render()})};
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
