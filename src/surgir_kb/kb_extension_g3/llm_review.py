"""Owner review of the qwen4-max G3 morphology knowledge (Phase 9A, after the approved run).

One review item per (G3 type, morphology attribute) documented by the LLM, with every supporting fact (product, field,
verbatim supporting text, source link), the rule values for the same pair, the sibling types it separates from, and
heuristic quality flags. The flags only point the reviewer at likely problems; they decide nothing.

The page embeds manufacturer text and images, so it is local only (data/, git-ignored): never committed or uploaded.
Decisions are exported from the page as JSON and imported with `import_decisions`, which refuses unknown or stale items.
Nothing here writes to kb_v1_extended_g3 or to any retrieval index.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, utc_now
from .llm_compare import _morph, _norm, contrasts, llm_facts, type_profiles

PAGE_ID = "g3_llm_review_v1"
DECISIONS = ("accept_type_typical", "accept_variant", "accept_product_level", "edit", "reject", "unsure")
DECISION_LABELS = {"accept_type_typical": "接受：类型典型", "accept_variant": "接受：变体级", "accept_product_level": "只作产品级",
                   "edit": "修改取值", "reject": "拒绝", "unsure": "不确定"}
FLAG_LABELS = {"title_like": "取值带尺寸或照抄产品标题", "long_phrase": "取值是长句，可能需要拆分或简化", "spec_code": "规格编号，不是形态", "type_name_echo": "取值只是复述类型名称",
               "annotated": "取值带解释性措辞", "identity_uncertain": "支持产品的类型待确认（图片审核为 uncertain / no）",
               "rule_disagree": "与规则在同一产品上的取值不同", "single_product": "只有 1 个产品支持"}
SECTIONS = (("llm_only_disc", "LLM 独有，且是判别属性"), ("llm_only", "LLM 独有"), ("both_disc", "规则也有，且是判别属性"), ("both", "规则也有"))
_STOP = {"a", "an", "the", "of", "and", "with", "for", "to", "tip", "end"}
_MEASURE = re.compile(r"\d+(\.\d+)?\s*(mm|cm|\"|in\b|inch)")
_SPEC = re.compile(r"\bfigure \d|\bfig\.? \d|\bfor \d|\bsize \d|\bno\.? ?\d")
_ANNOT = re.compile(r"\(.*\b(as written|designator|i\.e\.|e\.g\.|probably|likely)")


def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in _STOP}


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def doubtful_products(refs: list[dict]) -> set[str]:
    """Products with any reference image reviewed as another / uncertain type, or with an unconfirmed identity review."""
    bad = set()
    for r in refs:
        if r.get("type_match") in ("uncertain", "no") or (r.get("identity_review") and not r.get("identity_confirmed")):
            bad |= set(r.get("product_ids") or [r.get("product_id")])
    return bad - {None}


def flags_for(type_def: dict, facts: list[dict], products: dict, doubtful: set[str], rule_vals: dict) -> list[str]:
    name_tok = _tokens(type_def.get("canonical_name", "")) | _tokens(type_def.get("id", "").split(":")[-1])
    out = []
    vals = {_norm(f["value"]) for f in facts}
    if any(_MEASURE.search(v) or (len(v.split()) >= 4 and v in _norm((products.get(f["product_id"]) or {}).get("original_name", "")))
           for f in facts for v in [_norm(f["value"])]):
        out.append("title_like")
    if any(len(v.split()) >= 6 for v in vals):
        out.append("long_phrase")
    if facts[0]["attribute"] == "figure_size" or any(_SPEC.search(v) for v in vals):
        out.append("spec_code")
    if any(_tokens(v) and _tokens(v) <= name_tok for v in vals):
        out.append("type_name_echo")
    if any(_ANNOT.search(v) for v in vals):
        out.append("annotated")
    if any(f["product_id"] in doubtful for f in facts):
        out.append("identity_uncertain")
    if any(rule_vals.get((f["product_id"], f["attribute"])) and _norm(f["value"]) not in rule_vals[(f["product_id"], f["attribute"])] for f in facts):
        out.append("rule_disagree")
    if len({f["product_id"] for f in facts}) == 1:
        out.append("single_product")
    return out


def build_items(records: list[dict], rule_facts: list[dict], ptype: dict, fam: dict, defs: dict, products: dict, refs: list[dict]) -> list[dict]:
    llm = llm_facts(records)
    tp_l, tp_r = type_profiles(llm, ptype), type_profiles(rule_facts, ptype)
    partners = defaultdict(list)
    for c in contrasts(tp_l, fam):
        partners[(c["type_a"], c["attribute"])].append({"other": c["type_b"], "mine": c["values_a"], "theirs": c["values_b"]})
        partners[(c["type_b"], c["attribute"])].append({"other": c["type_a"], "mine": c["values_b"], "theirs": c["values_a"]})
    rule_vals = defaultdict(set)
    for f in rule_facts:
        if _morph(f):
            rule_vals[(f["product_id"], f["attribute"])].add(_norm(f["value"]))
    doubtful = doubtful_products(refs)
    ev = defaultdict(list)
    for f in llm:
        t = ptype.get(f["product_id"])
        if t and _morph(f):
            ev[(t, f["attribute"])].append(f)
    items = []
    for (t, a), fs in sorted(ev.items()):
        vals = tp_l[t][a]
        n_prod = len({f["product_id"] for f in fs})
        llm_only = a not in tp_r.get(t, {})
        disc = bool(partners.get((t, a)))
        section = ("llm_only" if llm_only else "both") + ("_disc" if disc else "")
        d = defs.get(t, {"id": t, "canonical_name": t})
        evidence = [{"fact_id": f["fact_id"], "product_id": f["product_id"],
                     "product_name": (products.get(f["product_id"]) or {}).get("original_name"),
                     "value": f["value"], "part": f.get("part"), "field_label": f.get("field_label"),
                     "supporting_text": f.get("supporting_text"), "source_url": f.get("source_url"),
                     "rule_values": sorted(rule_vals.get((f["product_id"], a), ())),
                     "identity_uncertain": f["product_id"] in doubtful} for f in sorted(fs, key=lambda f: (f["product_id"], f["fact_id"]))]
        items.append({"item_id": f"{t}::{a}", "content_sha": _sha(sorted(f["fact_id"] for f in fs)), "type_id": t,
                      "type_name": d.get("canonical_name", t), "kb_family": fam.get(t), "attribute": a,
                      "values": [{"value": v, "n_facts": n} for v, n in vals.most_common()], "n_products": n_prod,
                      "proposed_scope": ("type_typical_observed" if len(vals) == 1 and n_prod >= 2 else "variant_level" if len(vals) > 1 else "product_level"),
                      "section": section, "llm_only": llm_only, "discriminative": disc,
                      "rule_values_same_type": sorted(tp_r.get(t, {}).get(a, {})),
                      "separates_from": [{"type_id": p["other"], "type_name": defs.get(p["other"], {}).get("canonical_name", p["other"]),
                                          "values_this": p["mine"], "values_other": p["theirs"]} for p in partners.get((t, a), [])],
                      "flags": flags_for(d, fs, products, doubtful, rule_vals), "evidence": evidence})
    order = {s: i for i, (s, _) in enumerate(SECTIONS)}
    items.sort(key=lambda x: (order[x["section"]], x["type_name"], x["attribute"]))
    return items


def context_facts(records: list[dict], ptype: dict) -> dict:
    """Read-only context per type: clinical-function facts and manufacturer type statements (not for R13 text, per Phase 8)."""
    out = defaultdict(list)
    for f in llm_facts(records):
        t = ptype.get(f["product_id"])
        if t and (f.get("category") == "clinical_function" or f.get("scope") == "type_statement"):
            out[t].append({"product_id": f["product_id"], "attribute": f["attribute"], "value": f["value"], "supporting_text": f.get("supporting_text")})
    return out


# ------------------------------------------------------------------------------------------------------------- page
_CSS = """body{font:14px system-ui,-apple-system,sans-serif;margin:0;color:#1d1d1f;background:#f6f6f4}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid #ddd;padding:10px 20px}
header h1{font-size:18px;margin:0 0 6px}header .bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
main{max-width:1300px;margin:0 auto;padding:12px 20px 80px}h2{margin:28px 0 8px;font-size:16px}
.item{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:10px 0}
.item.decided{border-left:6px solid #2a7}.item.decided.reject{border-left-color:#c33}.item.decided.unsure{border-left-color:#d90}
.item h3{margin:0 0 6px;font-size:15px}.muted{color:#666;font-size:12px}.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;margin:0 4px 0 0;background:#eef}
.tag.disc{background:#e6f4ea}.tag.only{background:#fdf2e0}.flag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;margin:2px 4px 2px 0;background:#fde8e8;color:#922}
.flag.info{background:#eee;color:#555}.vals b{font-size:14px}table{border-collapse:collapse;width:100%;margin:6px 0}
td,th{border-top:1px solid #eee;padding:4px 6px;font-size:12px;vertical-align:top;text-align:left}th{color:#666;font-weight:600}
.quote{font-style:italic;color:#333}.imgs{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}.imgs img{width:130px;height:96px;object-fit:contain;background:#fff;border:1px solid #ddd}
.dec{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin-top:8px;padding-top:8px;border-top:1px dashed #ddd}
.dec input[type=text]{width:230px}.hidden{display:none}button{cursor:pointer}details{margin:6px 0}"""

_JS = r"""
const PAGE=JSON.parse(document.getElementById('meta').textContent);
const KEY='g3llmreview:'+PAGE.build_id;
let S=JSON.parse(localStorage.getItem(KEY)||'{"reviewer":"","decisions":{}}');
function save(){localStorage.setItem(KEY,JSON.stringify(S));refresh();}
function cardState(el){const id=el.dataset.id;const d=S.decisions[id]||{};
  el.querySelectorAll('input[type=radio]').forEach(r=>r.checked=(r.value===d.decision));
  el.querySelector('.v').value=d.value||'';el.querySelector('.m').value=d.r13_attribute||'';el.querySelector('.n').value=d.note||'';
  el.classList.toggle('decided',!!d.decision);el.classList.toggle('reject',d.decision==='reject');el.classList.toggle('unsure',d.decision==='unsure');}
function collect(el){const id=el.dataset.id;const r=el.querySelector('input[type=radio]:checked');
  const d={content_sha:el.dataset.sha,decision:r?r.value:'',value:el.querySelector('.v').value.trim(),r13_attribute:el.querySelector('.m').value.trim(),note:el.querySelector('.n').value.trim()};
  if(!d.decision&&!d.value&&!d.note&&!d.r13_attribute){delete S.decisions[id];}else{S.decisions[id]=d;}save();cardState(el);}
function refresh(){const all=document.querySelectorAll('.item');let n=0;all.forEach(e=>{if((S.decisions[e.dataset.id]||{}).decision)n++;});
  document.getElementById('prog').textContent=n+' / '+all.length+' 已决定';applyFilter();}
function applyFilter(){const sec=document.getElementById('fsec').value,fl=document.getElementById('fflag').checked,un=document.getElementById('fund').checked;
  document.querySelectorAll('.item').forEach(e=>{let ok=(sec==='all'||e.dataset.section===sec||(sec==='llm_only_all'&&e.dataset.section.startsWith('llm_only'))||(sec==='disc_all'&&e.dataset.section.endsWith('_disc')));
    if(fl&&e.dataset.flags==='0')ok=false;if(un&&(S.decisions[e.dataset.id]||{}).decision)ok=false;e.classList.toggle('hidden',!ok);});}
function exportJSON(){S.reviewer=document.getElementById('rev').value.trim();save();
  if(!S.reviewer){alert('请先填写审核人');return;}
  const out={page:PAGE.page,build_id:PAGE.build_id,reviewer:S.reviewer,exported_at:new Date().toISOString(),decisions:S.decisions};
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));
  a.download='g3_llm_review_decisions.json';a.click();}
function importJSON(f){const r=new FileReader();r.onload=()=>{const o=JSON.parse(r.result);if(o.page!==PAGE.page){alert('不是本页面导出的文件');return;}
  S.decisions=Object.assign(S.decisions,o.decisions||{});S.reviewer=o.reviewer||S.reviewer;document.getElementById('rev').value=S.reviewer;save();
  document.querySelectorAll('.item').forEach(cardState);};r.readAsText(f);}
document.querySelectorAll('.item').forEach(el=>{cardState(el);el.querySelectorAll('input').forEach(i=>i.addEventListener('change',()=>collect(el)));});
document.getElementById('rev').value=S.reviewer||'';document.getElementById('rev').addEventListener('change',e=>{S.reviewer=e.target.value.trim();save();});
['fsec','fflag','fund'].forEach(i=>document.getElementById(i).addEventListener('change',applyFilter));
refresh();
"""


def _rel(p: str, base: Path) -> str:
    return os.path.relpath(PROJECT_ROOT / p if not str(p).startswith("/") else p, base)


def render_html(items: list[dict], context: dict, defs: dict, refs: list[dict], out: Path, summary: dict | None = None) -> str:
    esc = html.escape
    imgs = defaultdict(list)
    for r in sorted(refs, key=lambda r: (not r.get("eligible_main_pool"), r["image_id"])):
        for pid in r.get("product_ids") or [r.get("product_id")]:
            if r.get("local_path"):
                imgs[pid].append(r)
    build_id = _sha([(i["item_id"], i["content_sha"]) for i in items])
    nflag = Counter(f for i in items for f in i["flags"])
    nsec = Counter(i["section"] for i in items)
    meta = json.dumps({"page": PAGE_ID, "build_id": build_id}).replace("</", "<\\/")
    H = ["<!doctype html><html lang=zh><meta charset=utf-8><title>G3 LLM 知识审核（本地）</title>", f"<style>{_CSS}</style>",
         f"<script type='application/json' id=meta>{meta}</script>",
         "<header><h1>G3 qwen4-max 形态知识审核（本地页面，不上传、不提交）</h1><div class=bar>",
         "审核人 <input id=rev type=text placeholder='姓名'>",
         "<select id=fsec><option value=llm_only_all selected>LLM 独有（全部）</option><option value=disc_all>判别属性（全部）</option>"
         + "".join(f"<option value={s}>{esc(lbl)}（{nsec.get(s, 0)}）</option>" for s, lbl in SECTIONS) + "<option value=all>全部条目</option></select>",
         "<label><input id=fflag type=checkbox> 只看有提示的</label><label><input id=fund type=checkbox> 只看未决定的</label>",
         "<b id=prog></b><button onclick='exportJSON()'>导出决定（JSON）</button>",
         "<label>导入 <input type=file accept='.json' onchange='importJSON(this.files[0])'></label></div></header><main>"]
    H.append(f"<p class=muted>生成于 {esc(utc_now())} · build {build_id} · 共 {len(items)} 个（类型，形态属性）条目：" +
             "，".join(f"{esc(lbl)} {nsec.get(s, 0)}" for s, lbl in SECTIONS) +
             "。只用于知识质量审核，不显示任何识别结果。决定自动保存在本浏览器；完成后点“导出决定”，再用 "
             "<code>prepare_g3_llm_extraction.py review-import --decisions &lt;文件&gt;</code> 导入。</p>")
    H.append("<p class=muted>提示（启发式，只是提醒，不代表结论）：" + "；".join(f"{esc(FLAG_LABELS[k])} {nflag.get(k, 0)}" for k in FLAG_LABELS) + "</p>")
    H.append("<p class=muted>决定的含义：<b>类型典型</b> = 该类型的器械普遍具有；<b>变体级</b> = 只是部分型号具有；<b>只作产品级</b> = 只描述这个产品；"
             "<b>修改取值</b> = 填写更正后的取值；“R13 属性”填写要映射到的 KB v1 属性名（可留空，之后统一定）。</p>")
    cur = None
    for it in items:
        if it["section"] != cur:
            cur = it["section"]
            H.append(f"<h2>{esc(dict(SECTIONS)[cur])}</h2>")
        tags = [f"<span class='tag only'>LLM 独有</span>" if it["llm_only"] else "<span class=tag>规则也有</span>"]
        if it["discriminative"]:
            tags.append("<span class='tag disc'>判别属性</span>")
        tags.append(f"<span class=tag>建议：{esc(it['proposed_scope'])}</span>")
        fl = "".join(f"<span class='flag{' info' if f == 'single_product' else ''}'>{esc(FLAG_LABELS[f])}</span>" for f in it["flags"])
        nwarn = sum(f != "single_product" for f in it["flags"])
        H.append(f"<div class=item data-id='{esc(it['item_id'])}' data-sha='{it['content_sha']}' data-section='{it['section']}' data-flags='{nwarn}'>")
        H.append(f"<h3>{esc(it['type_name'])} · <code>{esc(it['attribute'])}</code></h3>"
                 f"<div class=muted>{esc(it['type_id'])} · KB 家族 {esc(it['kb_family'] or '-')} · {it['n_products']} 个产品</div><div>{''.join(tags)}{fl}</div>")
        H.append("<p class=vals>LLM 取值：" + "；".join(f"<b>{esc(v['value'])}</b> ×{v['n_facts']}" for v in it["values"]) +
                 (f"<br>规则在本类型上的取值：{esc('；'.join(it['rule_values_same_type']))}" if it["rule_values_same_type"] else "") + "</p>")
        if it["separates_from"]:
            H.append("<p>用于区分：" + "<br>".join(f"与 <b>{esc(p['type_name'])}</b>：本类 {esc(' / '.join(p['values_this']))}，对方 {esc(' / '.join(p['values_other']))}"
                                                 for p in it["separates_from"]) + "</p>")
        H.append("<table><tr><th>产品</th><th>取值</th><th>字段</th><th>原文支持</th><th>规则取值</th></tr>")
        for e in it["evidence"]:
            pname = esc(e["product_name"] or e["product_id"]) + (" <span class=flag>类型待确认</span>" if e["identity_uncertain"] else "")
            link = f"<a href='{esc(e['source_url'])}' target=_blank rel=noopener>{esc(e['product_id'])}</a>" if e.get("source_url") else esc(e["product_id"])
            H.append(f"<tr><td>{pname}<br><span class=muted>{link}</span></td><td>{esc(str(e['value']))}"
                     f"{'<br><span class=muted>部位 ' + esc(e['part']) + '</span>' if e.get('part') else ''}</td><td>{esc(e['field_label'] or '-')}</td>"
                     f"<td class=quote>{esc(e['supporting_text'] or '')}</td><td>{esc(' / '.join(e['rule_values']) or '-')}</td></tr>")
        H.append("</table>")
        pics = [r for pid in dict.fromkeys(e["product_id"] for e in it["evidence"]) for r in imgs.get(pid, [])[:2]][:6]
        if pics:
            H.append("<div class=imgs>" + "".join(f"<img loading=lazy title='{esc(r.get('product_name') or '')}' src='{esc(_rel(r['local_path'], out.parent))}'>" for r in pics) + "</div>")
        H.append("<div class=dec>" + "".join(f"<label><input type=radio name='d:{esc(it['item_id'])}' value={k}> {esc(DECISION_LABELS[k])}</label>" for k in DECISIONS) +
                 "<label>更正取值 <input class=v type=text></label><label>R13 属性 <input class=m type=text></label>"
                 "<label>备注 <input class=n type=text></label></div></div>")
    H.append("<h2>附：功能与类型陈述（只读，按 Phase 8 结论不进入 R13 文本）</h2>")
    for t in sorted(context, key=lambda t: defs.get(t, {}).get("canonical_name", t)):
        rows = context[t]
        H.append(f"<details><summary>{esc(defs.get(t, {}).get('canonical_name', t))}（{len(rows)} 条）</summary><table>"
                 "<tr><th>产品</th><th>属性</th><th>取值</th><th>原文支持</th></tr>" +
                 "".join(f"<tr><td>{esc(r['product_id'])}</td><td>{esc(r['attribute'])}</td><td>{esc(str(r['value']))}</td>"
                         f"<td class=quote>{esc(r['supporting_text'] or '')}</td></tr>" for r in rows) + "</table></details>")
    H.append(f"</main><script>{_JS}</script></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(H), encoding="utf-8")
    return build_id


REVIEW_TYPES = {"ai_assisted_pre_review": {"human_verified": False, "expert_verified": False},
                "human_review": {"human_verified": True, "expert_verified": False},
                "expert_review": {"human_verified": True, "expert_verified": True}}
_AI_REVIEWER = re.compile(r"\b(ai|chatgpt|gpt|llm|claude|gemini|qwen)\b|ai文本|人工智能", re.I)


def import_decisions(exported: dict, items: list[dict], review_type: str) -> dict:
    """Validate an exported decisions file against the current items. Unknown items, stale content, bad decisions and
    edits without a value are refused (reported, not written). review_type is recorded on every decision; a reviewer that
    names an AI system can only be imported as ai_assisted_pre_review. No decision is owner approval."""
    if exported.get("page") != PAGE_ID:
        raise ValueError("not a decisions file of this review page")
    if not (exported.get("reviewer") or "").strip():
        raise ValueError("the decisions file names no reviewer")
    if review_type not in REVIEW_TYPES:
        raise ValueError(f"review type must be one of {sorted(REVIEW_TYPES)}")
    if review_type != "ai_assisted_pre_review" and _AI_REVIEWER.search(exported["reviewer"]):
        raise ValueError("the reviewer names an AI system: import it as ai_assisted_pre_review")
    if exported.get("build_id") and exported["build_id"] != _sha([(i["item_id"], i["content_sha"]) for i in items]):
        raise ValueError("the decisions were made on another page build")
    cur = {i["item_id"]: i for i in items}
    ok, refused = [], []
    for iid, d in sorted((exported.get("decisions") or {}).items()):
        why = None
        if iid not in cur:
            why = "unknown item"
        elif d.get("content_sha") != cur[iid]["content_sha"]:
            why = "stale: the item's evidence changed since the page was built"
        elif d.get("decision") not in DECISIONS:
            why = "no or unknown decision"
        elif d["decision"] == "edit" and not (d.get("value") or "").strip():
            why = "edit without a corrected value"
        if why:
            refused.append({"item_id": iid, "reason": why})
            continue
        it = cur[iid]
        ok.append({"item_id": iid, "content_sha": it["content_sha"], "type_id": it["type_id"], "attribute": it["attribute"],
                   "llm_values": [v["value"] for v in it["values"]], "decision": d["decision"],
                   "value": (d.get("value") or "").strip() or None, "r13_attribute": (d.get("r13_attribute") or "").strip() or None,
                   "note": (d.get("note") or "").strip() or None, "reviewer": exported["reviewer"].strip(),
                   "review_type": review_type, **REVIEW_TYPES[review_type], "owner_approved": False,
                   "exported_at": exported.get("exported_at"), "build_id": exported.get("build_id")})
    return {"accepted": ok, "refused": refused, "n_items": len(items), "n_undecided": len(items) - len(ok)}
