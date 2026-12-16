#!/usr/bin/env python3
"""Phase 11A Stage D: local knowledge review page (never committed: it shows third-party source text).

  python scripts/phase11a_knowledge_html.py     # after phase11a_build_kb.py -> reports/phase11a_knowledge_review.html

Per pair: candidates, definitions, shared and proposed discriminative attributes with both expected values, the verified source
quotes with source id / page / link and evidence level, variants, observation conditions and the proposed verification question.
Per attribute the reviewer can confirm, modify, reject or mark uncertain, with the verification method. The automatic content
is read only; human revisions are stored separately (browser storage, JSON export / import; schema phase11a-knowledge-review/v1).
"""
from __future__ import annotations

import hashlib
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a_common as C  # noqa: E402
from surgir_bench.common import utc_now  # noqa: E402


def main() -> int:
    src = C.resolve_path("reports/phase11a_contrastive_kb_full.jsonl")
    cards = C.read_jsonl(src)
    reg = C.read_json(C.resolve_path("reports/phase11a_evidence_pool.json"))["registry"]
    kb_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    data = json.dumps({"cards": cards, "kb_sha256": kb_sha, "registry": {k: {"title": v.get("title"), "type": v.get("source_type")} for k, v in reg.items()}},
                      ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.replace("__DATA__", data).replace("__GENERATED__", html.escape(utc_now()))
    out = C.resolve_path("reports/phase11a_knowledge_review.html")
    out.write_text(page)
    print(out, len(cards), "pairs", round(out.stat().st_size / 1e6, 2), "MB")
    return 0


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 11A 对比判别知识审查（本地）</title><style>
body{font:13px/1.5 -apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;z-index:5;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
.pair{background:#fff;margin:12px 14px;padding:10px 14px;border:1px solid #ddd;border-radius:6px}.pair h2{margin:4px 0;font-size:16px}
.tag{display:inline-block;border-radius:3px;padding:0 6px;margin-right:4px;font-size:12px;background:#eee}.st-NEEDS_HUMAN_REVIEW{background:#fde9b0}
.st-NO_VALID_KNOWLEDGE{background:#f3c6c6}.st-VARIANT_DEPENDENT{background:#d7e3f7}.st-CONFLICTING_EVIDENCE{background:#f7d7f0}.st-NON_VISUAL{background:#ddd}.st-VERIFIED{background:#bfe8c8}
.attr{border-top:1px dashed #ccc;margin-top:8px;padding-top:6px}.ev{font-size:12px;margin:2px 0 2px 12px;color:#333}.ev .q{color:#000}.small{color:#777;font-size:12px}
table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:2px 6px;vertical-align:top}.rev{background:#f9f9ff;border:1px solid #ccd;padding:6px;margin-top:6px}
.rev label{margin-right:10px}.rev input[type=text],.rev textarea{width:98%}
</style></head><body><header><b>Phase 11A 对比判别知识审查</b><span id="prog"></span><input id="who" placeholder="审查者姓名（必填）" size="16">
<button id="exp">导出审查 JSON</button><label>导入 <input type="file" id="imp" accept=".json"></label>
<span class="small">自动内容只读；人工修订单独保存。VERIFIED 只能由人工给出（确认 + 核验方式 + 审查者）。原文仅本地使用，不得外传。生成于 __GENERATED__</span></header><div id="L"></div>
<script>const D=__DATA__;const KEY="p11a_kreview_"+D.kb_sha256.slice(0,16);let LS=null;try{LS=window.localStorage;LS.getItem("x")}catch(e){LS=null}
let R=JSON.parse((LS&&LS.getItem(KEY))||"{}");const esc=s=>String(s==null?"":s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function save(){if(LS){try{LS.setItem(KEY,JSON.stringify(R))}catch(e){}}prog()}
function prog(){let n=0,t=0;for(const c of D.cards)for(const a of c.discriminative_attributes){t++;if((R[a.attribute_id]||{}).decision)n++}document.getElementById("prog").textContent=`已审查属性 ${n} / ${t}`}
function evs(list,lab){if(!list.length)return `<div class="ev"><i>${lab}：无</i></div>`;return list.map(e=>`<div class="ev">[${esc(lab)}] <b>${esc(e.source_id)}</b> ${esc((D.registry[e.source_id]||{}).title||"")} · ${esc(e.kind)} · ${esc(e.level)} · ${e.quote_verified?"原文已核验":"<b>原文未核验</b>"} · ${esc(e.locator||"")}${e.url?` · <a href="${esc(e.url)}" target="_blank" rel="noreferrer">链接</a>`:""}<br><span class="q">“${esc(e.quote||"")}”</span>${e.fact_ids?` <span class="small">${esc(e.fact_ids.slice(0,3).join(", "))}${e.n_products_documented!=null?` · ${e.n_products_documented}/${e.n_products_type} 个产品`:""}</span>`:""}</div>`).join("")}
function rev(id,a){const r=R[id]||{};const f=(k,v)=>`<label>${k}<input type="text" data-f="${k}" value="${esc((r.revised||{})[k]??v??"")}"></label>`;
return `<div class="rev" data-id="${id}"><b>人工审查</b> ${["confirm","modify","reject","uncertain"].map(x=>`<label><input type="radio" name="d_${id}" value="${x}" ${r.decision===x?"checked":""}>${({confirm:"确认",modify:"修改",reject:"拒绝",uncertain:"不确定"})[x]}</label>`).join("")}
<label>核验方式 <select data-f="_method"><option value="">（选择）</option>${["重读原文","专业知识判断","查阅新资料","其他"].map(m=>`<option ${r.method===m?"selected":""}>${m}</option>`).join("")}</select></label>
<details ${r.decision==="modify"?"open":""}><summary>修订字段（只在"修改"时填写）</summary>${f("candidate_a_expected_value",a.candidate_a_expected_value)}${f("candidate_b_expected_value",a.candidate_b_expected_value)}${f("verification_question",a.verification_question)}${f("allowed_observed_values",(a.allowed_observed_values||[]).join(" | "))}${f("visual_region",a.visual_region)}${f("new_source",(""))}</details>
<label>备注<textarea data-f="_note" rows="2">${esc(r.note||"")}</textarea></label><span class="small">${r.reviewed_at?"审查于 "+esc(r.reviewed_at)+" · "+esc(r.reviewer||""):""}</span></div>`}
function card(c){const d=document.createElement("div");d.className="pair";
const defs=["a","b"].map(k=>`<td><b>${esc(k==="a"?c.candidate_a:c.candidate_b)}</b><br>${esc((c.candidate_definitions[k].kb_name||[]).join(" / "))}<br>${esc(c.candidate_definitions[k].text||"")}${evs(c.candidate_definitions[k].supporting_evidence,"定义")}</td>`).join("");
const sh=c.shared_attributes.map(s=>`<div><b>${esc(s.attribute_name)}</b> = ${esc(s.value)} ${esc(s.note||"")}${evs(s.supporting_evidence.a,"A")}${evs(s.supporting_evidence.b,"B")}</div>`).join("")||"<i>无</i>";
const at=c.discriminative_attributes.map(a=>`<div class="attr"><span class="tag st-${a.review_status}">${a.review_status}</span><b>${esc(a.label||a.attribute_name)}</b> <span class="small">${esc(a.attribute_id)} · 自动理由：${esc(a.auto_status_reasons.join("；"))}</span>
<table><tr><th></th><th>候选 A：${esc(c.candidate_a)}</th><th>候选 B：${esc(c.candidate_b)}</th></tr><tr><td>预期取值</td><td>${esc(a.candidate_a_expected_value)}</td><td>${esc(a.candidate_b_expected_value)}</td></tr>
<tr><td>独立来源</td><td>${esc(a.checks.a.independent_sources.join(", "))}</td><td>${esc(a.checks.b.independent_sources.join(", "))}</td></tr></table>
${evs(a.supporting_evidence.a,"A 证据")}${evs(a.supporting_evidence.b,"B 证据")}${evs(a.supporting_evidence.contrastive,"对比证据")}
<div class="small">视觉区域：${esc(a.visual_region)} · 所需视角：${esc(a.required_viewpoint)} · 可观察条件：${esc((a.observability_conditions||[]).join("；"))} · 无法判断：${esc((a.unknown_conditions||[]).join("；"))}</div>
<div class="small">变体例外：${esc((a.variant_exceptions||[]).join("；")||"无")} · 证据缺口：${esc(a.evidence_gap)} ${a.notes?" · 备注："+esc(a.notes):""}</div>
<div>拟定验证问题：<b>${esc(a.verification_question)}</b> 可选取值：${esc((a.allowed_observed_values||[]).join(" / "))}</div>${rev(a.attribute_id,a)}</div>`).join("")||"<i>没有拟定的判别属性</i>";
const other=["non_visual_attributes","variant_dependent_attributes","unknown_or_conflicting_attributes"].map(k=>(c[k]||[]).length?`<div><b>${({non_visual_attributes:"非视觉属性",variant_dependent_attributes:"依赖变体的属性",unknown_or_conflicting_attributes:"未知或冲突"})[k]}</b>：${c[k].map(x=>`<div>${esc(x.attribute)}：${esc(x.note||"")}${evs(x.supporting_evidence,"证据")}</div>`).join("")}</div>`:"").join("");
d.innerHTML=`<h2>${c.pair_id} <span class="tag st-${c.pair_status}">${c.pair_status}</span>${c.priority?'<span class="tag">优先</span>':""}${c.flag?`<span class="tag">${esc(c.flag)}</span>`:""}</h2>
<table><tr>${defs}</tr></table><div class="small">评价映射：${esc(JSON.stringify(c.evaluation_type_mapping))} ${c.taxonomy_notes.length?" · taxonomy："+esc(c.taxonomy_notes.join("；")):""}</div>
<h4>共同属性</h4>${sh}<h4>拟定判别属性</h4>${at}${other}<h4>资料缺口</h4>${esc((c.source_gaps||[]).join("；")||"无")}${rev(c.pair_id,{})}`;
d.addEventListener("change",onEdit);d.addEventListener("input",onEdit);return d}
function onEdit(e){const box=e.target.closest(".rev");if(!box)return;const id=box.dataset.id;const r=R[id]||{revised:{}};r.revised=r.revised||{};
if(e.target.type==="radio")r.decision=e.target.value;else if(e.target.dataset.f==="_method")r.method=e.target.value;else if(e.target.dataset.f==="_note")r.note=e.target.value;else if(e.target.dataset.f)r.revised[e.target.dataset.f]=e.target.value;
r.reviewer=document.getElementById("who").value;r.reviewed_at=new Date().toISOString();R[id]=r;save()}
const L=document.getElementById("L");for(const c of D.cards)L.appendChild(card(c));prog();
document.getElementById("exp").onclick=()=>{const who=document.getElementById("who").value;if(!who){alert("请先填写审查者姓名");return}
const bad=Object.entries(R).filter(([k,r])=>r.decision==="confirm"&&!r.method).map(([k])=>k);if(bad.length&&!confirm("以下确认项没有核验方式，导出后不能计为 VERIFIED："+bad.join(", ")+"。继续？"))return;
const o={schema:"phase11a-knowledge-review/v1",kb_sha256:D.kb_sha256,reviewer:who,exported_at:new Date().toISOString(),reviews:R};
const b=new Blob([JSON.stringify(o,null,1)],{type:"application/json"});const x=document.createElement("a");x.href=URL.createObjectURL(b);x.download="phase11a_knowledge_review.json";x.click()};
document.getElementById("imp").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);if(o.kb_sha256!==D.kb_sha256&&!confirm("导入文件对应的知识库版本不同，仍然导入？"))return;Object.assign(R,o.reviews||{});save();location.reload()})};
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
