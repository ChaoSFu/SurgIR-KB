#!/usr/bin/env python3
"""Phase 11A.1: staged visual review pages bound to an approved knowledge version (local, never committed).

  python scripts/phase11a1_visual_html.py              # -> reports/phase11a1_visual_review_P03_P05.html (28 items, relative links)
  python scripts/phase11a1_visual_html.py --portable   # -> reports/phase11a1_review_portable_<pair>.html (images embedded)

Same item ids, A / B order and images as Phase 10B.9 / 11A (manifest and key untouched; only the candidate pair is read). The page
embeds knowledge_version_hash and the whitelist sha256 and refuses to build if the whitelist is bound to another KB version.
Stages, globally gated: A names only; B name-blind observation (jaw_state, per whitelisted attribute: visibility, value, UNKNOWN
reason, region; consistency rules enforced; optional Oracle ROI); C approved knowledge only (closed while nothing is approved);
D + references (optional); E + side view (optional, local page only). GT, model predictions, similarities and the AI-assisted
draft are never in the page.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a1_common as C1  # noqa: E402
import phase11a_common as C  # noqa: E402
import phase11a_visual_html as VH  # noqa: E402
from surgir_bench.common import utc_now  # noqa: E402

OBSERVE = ("pending", "approved")


def payload(card: dict, A: str, wl: dict) -> tuple[list, list, list]:
    """Stage B observation items, stage C knowledge (approved only, mapping in the item's own A / B) and state variables."""
    flip = card["candidate_a"] != A
    swap = {"a": "B", "b": "A"} if flip else {"a": "A", "b": "B"}
    obs, know = [], []
    for a in card["discriminative_attributes"]:
        e = wl.get(a["attribute_id"])
        if a["deferred"] or e is None or e["approval"] not in OBSERVE or e["attribute_sha256"] != a["attribute_sha256"]:
            continue
        obs.append({"id": a["attribute_id"], "sha": a["attribute_sha256"], "label": a.get("label") or a["attribute_name"], "question": a["verification_question"],
                    "values": a.get("allowed_observed_values") or [], "value_labels": a.get("value_labels") or {}, "visibility": a["visibility"],
                    "partial": a.get("partial_detail"), "rules": a.get("consistency_rules") or [], "states": a.get("applicable_states") or {},
                    "region": a.get("visual_region")})
        if e["approval"] == "approved":
            va, vb = a["candidate_a_expected_value"], a["candidate_b_expected_value"]
            srcs = sorted({f"{x['source_id']} {x.get('locator') or ''}".strip() for s in a["supporting_evidence"].values() for x in s})
            know.append({"id": a["attribute_id"], "sha": a["attribute_sha256"], "label": a.get("label") or a["attribute_name"], "A": vb if flip else va, "B": va if flip else vb,
                         "map": {v: swap[k] for v, k in (a.get("value_to_candidate") or {}).items()}, "value_labels": a.get("value_labels") or {},
                         "strength": a.get("rule_strength") or {}, "rule_notes": a.get("rule_notes") or {}, "mapping_notes": a.get("mapping_notes") or {},
                         "states": a.get("applicable_states") or {}, "variants": a.get("variant_exceptions", []), "gap": a.get("evidence_gap"),
                         "role": a["proposed_role"], "reviewer": (e.get("review") or {}).get("reviewer"), "sources": srcs[:8]})
    states = [{"id": k, **v} for k, v in (card.get("state_variables") or {}).items()]
    return obs, know, states


def build(c1: dict, portable_pair: str | None) -> tuple[dict, list[str]]:
    c = C.load_yaml(C.resolve_path(c1["base_config"]))
    version = C.read_json(C.resolve_path(c1["outputs"]["version"]))
    wl, wl_sha = C1.load_whitelist(c1, version)
    K = C.read_json(C.resolve_path(c["items"]["key"]["path"]))["items"]
    cards = C.read_jsonl(C.resolve_path(c1["outputs"]["kb_full"]))
    if any(x["knowledge_version_hash"] != version["knowledge_version_hash"] for x in cards):
        raise SystemExit("local full KB and version file differ: rebuild")
    by_pair = {frozenset((x["candidate_a"], x["candidate_b"])): x for x in cards}
    refs = C.read_json(C.resolve_path("reports/phase10b9_reference_audit.json"))["references"]
    rp = {x["id"]: x["parsed_p2"]["regions"] for x in C.read_json(C.resolve_path(c["portable"]["reference_closeups"]["source"]))["rows"]}
    out_dir = C.resolve_path("reports")
    assets = C.resolve_path(c["items"]["assets_dir"])
    cl_dir = out_dir / "phase11a_assets" / "closeups"
    pairs = [portable_pair] if portable_pair else c1["pilot"]["pairs"]
    items, store = [], {}

    def keep(key: str, uri_fn):
        if key not in store:
            store[key] = uri_fn()
        return key

    for iid in sorted(K):
        k = K[iid]
        card = by_pair.get(frozenset(k["candidates"].values()))
        if card is None or card["pair_id"] not in pairs:
            continue
        A, B = k["candidates"]["A"], k["candidates"]["B"]
        obs, know, states = payload(card, A, wl)
        it = {"id": iid, "pair": card["pair_id"], "obs": obs, "know": know, "states": states, "cands": {}}
        qp, sp = assets / f"{iid}_q.png", assets / f"{iid}_side.png"
        if portable_pair:
            it["query"] = keep(f"q:{iid}", lambda: VH.data_uri(qp.read_bytes(), ".png"))
        else:
            it["query"], it["side"] = os.path.relpath(qp, out_dir), os.path.relpath(sp, out_dir)
        for slot, e in (("A", A), ("B", B)):
            names = card["candidate_definitions"]["a" if e == card["candidate_a"] else "b"]["kb_name"]
            rr = []
            for r in refs:
                if r["eval_type"] != e:
                    continue
                p = C.resolve_path("knowledge/fineg_kb_v1") / r["file"]
                cu = VH.closeup(r, rp, c["portable"]["reference_closeups"]["margin"])
                if portable_pair:
                    src = keep(f"r:{r['rid']}", lambda: VH.data_uri(p.read_bytes(), p.suffix))
                    close = keep(f"c:{r['rid']}", lambda: VH.data_uri(cu, ".png")) if cu else None
                    rr.append({"rid": r["rid"], "size": r["size"], "src": src, "close": close})
                else:
                    cpath = None
                    if cu:
                        cl_dir.mkdir(parents=True, exist_ok=True)
                        cpath = cl_dir / f"{r['rid']}.png"
                        if not cpath.exists():
                            cpath.write_bytes(cu)
                    rr.append({"rid": r["rid"], "size": r["size"], "src": os.path.relpath(p, out_dir), "close": os.path.relpath(cpath, out_dir) if cpath else None})
            it["cands"][slot] = {"names": [n for n in names if n], "refs": rr}
        items.append(it)
    kvh = version["knowledge_version_hash"]
    man = hashlib.sha256(("kvh:" + kvh + "\n" + "\n".join(
        f"{i['id']}|{K[i['id']]['top_sha256']}|{K[i['id']]['candidates']['A']}|{K[i['id']]['candidates']['B']}|"
        + ",".join(f"{o['id']}:{o['sha'][:12]}" for o in i["obs"]) + "|" + ",".join(f"{x['id']}:{x['sha'][:12]}" for x in i["know"])
        + "|" + ",".join(s["id"] for s in i["states"]) for i in items)).encode()).hexdigest()
    approved = sorted({x["id"] for i in items for x in i["know"]})
    stages = ["A", "B", "C", "D"] + ([] if portable_pair else ["E"])
    data = {"items": items, "assets": store, "manifest": man, "stages": stages, "mode": f"portable:{portable_pair}" if portable_pair else "local:" + "+".join(pairs),
            "kvh": kvh, "kv_label": version["label"], "whitelist_sha256": wl_sha, "approved": approved,
            "unknown_reasons": C1.revision(c1)["unknown_reasons"]}
    return data, [K[i["id"]]["sample_id"] for i in items]


def write(c1: dict, portable_pair: str | None) -> Path:
    data, sample_ids = build(c1, portable_pair)
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    leaks = [s for s in ('"answer"', "gt_eval_type", "_tray_images", "ai_assisted", "ai_notes", "CLAMP ") if s in blob] + [s for s in sample_ids if s in blob]
    if leaks:
        raise SystemExit(f"page data would reveal the key, a class folder or the AI draft: {leaks[:5]}")
    name = c1["pages"]["portable"].format(pair=portable_pair) if portable_pair else c1["pages"]["local"]
    out = C.resolve_path(name)
    out.write_text(TEMPLATE.replace("__DATA__", blob).replace("__GENERATED__", html.escape(utc_now())))
    print(out, len(data["items"]), "items", len(data["approved"]), "approved attributes", round(out.stat().st_size / 1e6, 1), "MB")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--portable", action="store_true")
    a = ap.parse_args()
    c1 = C1.cfg1()
    if a.portable:
        for pid in c1["pilot"]["pairs"]:
            write(c1, pid)
    else:
        write(c1, None)
    return 0


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 11A.1 分阶段视觉判别审查（知识版本绑定）</title><style>
body{font:13px/1.5 -apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;z-index:5;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.it{background:#fff;margin:12px 14px;padding:10px;border:1px solid #ddd;border-radius:6px;display:flex;gap:14px}.it.done{border-left:6px solid #3a7}.it.bad{border-left:6px solid #c44}
.q{position:relative;width:440px;height:440px;flex:none;outline:1px solid #bbb}.q img{width:440px;height:440px;object-fit:contain;border:0;background:#fff;cursor:zoom-in;display:block}
.q.drawing img{cursor:crosshair}.roi{position:absolute;box-sizing:border-box;border:2px solid #e0136b;background:rgba(224,19,107,.08);pointer-events:none}
.side img{width:300px;height:300px;object-fit:contain;cursor:zoom-in}
.main{flex:1;min-width:0}.cand{margin:4px 0}.refs img{height:110px;max-width:240px;object-fit:contain;margin:2px;border:1px solid #ccc;background:#fff;cursor:zoom-in}
table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:2px 6px;vertical-align:top}.small{color:#777;font-size:12px}.warn{color:#a40}.err{color:#c22;font-size:12px}
.row{margin:3px 0}.row label{margin-right:8px}.ob{border-top:1px dashed #ccc;padding-top:4px;margin-top:4px}textarea,input[type=text]{width:95%}
.banner{background:#fff3d6;border:1px solid #e3c47a;margin:12px 14px;padding:10px}code{font-size:12px}
#modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.88);z-index:20}#modal .bar{color:#fff;padding:6px 10px}
#modal .view{position:absolute;top:40px;left:0;right:0;bottom:0;overflow:auto;text-align:center}#modal img{image-rendering:pixelated;background:#fff}
</style></head><body><header><b>Phase 11A.1 分阶段视觉判别审查</b><span id="mode"></span><span id="stage"></span><span id="prog"></span>
<input id="who" placeholder="标注者（必填）" size="12"><button id="lock">锁定当前阶段</button><button id="skip">跳过此可选阶段</button>
<button id="exp">导出 JSON</button><label>导入 <input type="file" id="imp" accept=".json"></label>
<span class="small" id="ver"></span>
<span class="small">按阶段顺序：A 只有名称 → B 不看名称的属性观察（含 jaw_state、可见性、UNKNOWN 原因，可选 Oracle ROI）→ C 已批准知识 → D 参考图（可选）→ E 侧视图（可选，仅本地版）。锁定后不能修改。不显示 GT、模型预测、相似度和 AI 辅助草稿。题目曾在 10B.8 / 10B.9 暴露，属于机制诊断，不是独立确认实验。生成于 __GENERATED__</span></header>
<div id="L"></div><div id="modal"><div class="bar"><button data-z="fit">适应窗口</button><button data-z="1">1×（原始像素）</button><button data-z="2">2×</button><button data-z="4">4×</button><button id="close">关闭 (Esc)</button> <span id="mcap"></span></div><div class="view"><img id="mimg"></div></div>
<script>const D=__DATA__;const KEY="p11a1_visual_"+D.manifest.slice(0,16)+"_"+D.mode;let LS=null;try{LS=window.localStorage;LS.getItem("x")}catch(e){LS=null}
let S=JSON.parse((LS&&LS.getItem(KEY))||"null")||{locks:{},skipped:{},items:{},log:[],annotator:""};
const esc=s=>String(s==null?"":s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const CH=["A","B","UNKNOWN","NEITHER"],CHL={A:"A",B:"B",UNKNOWN:"无法判断",NEITHER:"都不是"},REG=["tip","jaw","shank","joint","handle","whole","other"],UR=D.unknown_reasons;
let DRAW=null;
function save(){S.annotator=document.getElementById("who").value||S.annotator;if(LS){try{LS.setItem(KEY,JSON.stringify(S))}catch(e){}}hdr()}
function cOpen(){return D.approved.length>0}
function cur(){for(const s of D.stages){if(!S.locks[s]&&!S.skipped[s])return s}return null}
function st(it,s){S.items[it.id]=S.items[it.id]||{};S.items[it.id][s]=S.items[it.id][s]||{};return S.items[it.id][s]}
function reasonOk(r){return r&&r.unknown_reason&&(r.unknown_reason!=="other"||(r.reason_text||"").trim())}
function viol(o,x,stt){const out=[];const v=x.value,s=x.visibility;if(!v)out.push("缺少观察值");if(!s)out.push("缺少可见性");
if(v==="unknown"&&!reasonOk(x))out.push("unknown 需要 UNKNOWN 原因（原因为'其他'时须写明）");
for(const k of Object.keys(o.states||{}))if(!stt[k])out.push(`需要先填写状态 ${k}`);
for(const r of o.rules||[]){let f=false;if(r.when_value_in)f=r.when_value_in.includes(v);else if(r.when_visibility_in)f=r.when_visibility_in.includes(s);
else if(r.when_state_not_in)f=Object.entries(r.when_state_not_in).some(([k,a])=>stt[k]&&!a.includes(stt[k]));if(!f||!v||!s)continue;let bad=false;
if(r.require_visibility_in&&!r.require_visibility_in.includes(s))bad=true;if(r.require_value_in&&!r.require_value_in.includes(v))bad=true;
if(r.forbid_value_in&&r.forbid_value_in.includes(v))bad=true;if(r.require_reason&&v==="unknown"&&x.unknown_reason!==r.require_reason)bad=true;if(bad)out.push(r.message||JSON.stringify(r))}return out}
function stateViol(it,r){const out=[];for(const sv of it.states){const x=(r.states||{})[sv.id]||{};if(!x.value)out.push(`缺少状态 ${sv.id}`);else if(x.value==="unknown"&&!reasonOk(x))out.push(`${sv.id} 为 unknown 时需要原因`)}return out}
function stVals(r){const o={};for(const [k,x] of Object.entries(r.states||{}))o[k]=x.value;return o}
function itemViol(it){const r=(S.items[it.id]||{}).B||{};const out=stateViol(it,r);const sv=stVals(r);for(const o of it.obs)out.push(...viol(o,(r.obs||{})[o.id]||{},sv).map(m=>`${o.label}：${m}`));return out}
function complete(it,s){const r=(S.items[it.id]||{})[s]||{};if(s==="B")return itemViol(it).length===0;if(!r.choice)return false;return r.choice!=="UNKNOWN"||reasonOk(r)}
function hdr(){const s=cur();document.getElementById("mode").textContent=D.mode;document.getElementById("stage").innerHTML=s?`当前阶段：<b>${s}</b>`:"<b>全部阶段已完成</b>";
document.getElementById("prog").textContent=s&&!(s==="C"&&!cOpen())?`本阶段完成 ${D.items.filter(i=>complete(i,s)).length} / ${D.items.length}`:"";
document.getElementById("skip").style.display=(s==="D"||s==="E")?"":"none";document.getElementById("lock").disabled=!s||(s==="C"&&!cOpen());
document.getElementById("ver").innerHTML=`${esc(D.kv_label)} · knowledge <code>${esc(D.kvh.slice(0,12))}</code> · 白名单 <code>${esc(D.whitelist_sha256.slice(0,12))}</code> · 已批准属性 ${D.approved.length}`}
function U(s){return (D.assets&&D.assets[s])||s}
function img(src,cap,cls){return `<img src="${esc(U(src))}" data-cap="${esc(cap)}" class="${cls||""}" loading="lazy">`}
function cands(it){return ["A","B"].map(k=>`<div class="cand"><b>候选 ${k}：</b>${esc(it.cands[k].names.join(" / "))}</div>`).join("")}
function reasonSel(name,x){return `<select data-f="unknown_reason" data-n="${name}"><option value="">（UNKNOWN 原因）</option>${Object.entries(UR).map(([k,v])=>`<option value="${k}" ${x.unknown_reason===k?"selected":""}>${esc(v)}</option>`).join("")}</select> <input type="text" data-f="reason_text" data-n="${name}" placeholder="说明（原因为'其他'时必填）" value="${esc(x.reason_text||"")}" style="width:40%">`}
function know(it){if(!it.know.length)return `<div class="warn">该器械对没有已批准的判别属性；本阶段对这一题只显示名称。</div>`;
return `<table><tr><th>属性（已批准）</th><th>候选 A 预期</th><th>候选 B 预期</th><th>取值 → 候选</th><th>说明</th><th>来源</th></tr>${it.know.map(k=>`<tr><td>${esc(k.label)}<br><span class="small">${esc(k.role)} · 批准：${esc(k.reviewer||"")}</span></td><td>${esc(k.A)}</td><td>${esc(k.B)}</td>
<td>${Object.entries(k.map).map(([v,c])=>`${esc(k.value_labels[v]||v)} → ${c}${k.strength[v]==="supportive_not_exclusive"?"（只作支持，不排除另一候选）":""}`).join("<br>")}${Object.keys(k.states).length?`<br><span class="small">适用状态：${esc(Object.entries(k.states).map(([s,a])=>s+" ∈ {"+a.join(", ")+"}").join("；"))}</span>`:""}</td>
<td class="small">${[...Object.values(k.rule_notes),...Object.values(k.mapping_notes)].map(esc).join("<br>")}${k.variants&&k.variants.length?"<br>变体："+esc(k.variants.join("；")):""}${k.gap&&k.gap!=="none"?"<br>缺口："+esc(k.gap):""}</td><td class="small">${esc(k.sources.join("; "))}</td></tr>`).join("")}</table>`}
function refs(it){return ["A","B"].map(k=>`<div class="refs"><b>候选 ${k} 参考图：</b>${it.cands[k].refs.map(r=>img(r.src,`候选 ${k} · ${r.rid} · ${r.size[0]}×${r.size[1]}`)+(r.close?img(r.close,`候选 ${k} · ${r.rid} 工作端特写（原始像素）`):"")).join("")}</div>`).join("")}
function choice(it,s){const r=st(it,s);return `<div class="row"><b>判断：</b>${CH.map(v=>`<label><input type="radio" name="${it.id}_${s}" value="${v}" ${r.choice===v?"checked":""}>${CHL[v]}</label>`).join("")}</div>
<div class="row" ${r.choice==="UNKNOWN"?"":'style="display:none"'} data-show="unk">${reasonSel("choice",r)}</div><div class="row">备注 <input type="text" data-k="note" value="${esc(r.note||"")}"></div>`}
function states(it,r){r.states=r.states||{};return it.states.map(sv=>{const x=r.states[sv.id]||{};return `<div class="ob" data-s="${esc(sv.id)}"><b>状态 ${esc(sv.label)}</b>：${esc(sv.question)}<div class="row">${sv.values.map(v=>`<label><input type="radio" name="${it.id}_st_${sv.id}" value="${esc(v)}" ${x.value===v?"checked":""}>${esc((sv.labels||{})[v]||v)}</label>`).join("")}</div>
${x.value==="unknown"?`<div class="row">${reasonSel("state",x)}</div>`:""}</div>`}).join("")}
function obs(it){const r=st(it,"B");r.obs=r.obs||{};const roi=r.roi;let h=`<div class="row"><button data-roi="draw">${DRAW===it.id?"取消画框":"画 Oracle ROI（可选）"}</button> <button data-roi="clear">清除 ROI</button> <span class="small">${roi?`ROI（原图像素）[${roi.bbox.join(", ")}]`:"未画 ROI"} · 只用于 11B 诊断，不是自动方法的输入</span></div>`+states(it,r);
h+=it.obs.length?it.obs.map(o=>{const x=r.obs[o.id]||{};const vis=o.visibility;return `<div class="ob" data-o="${esc(o.id)}" data-sha="${esc(o.sha)}"><b>${esc(o.label)}</b>：${esc(o.question)}
<div class="row">可见性 ${vis.values.map(v=>`<label><input type="radio" name="${it.id}_${o.id}_s" value="${esc(v)}" ${x.visibility===v?"checked":""}>${esc((vis.labels||{})[v]||v)}</label>`).join("")}</div>
<div class="row">观察值 ${o.values.map(v=>`<label><input type="radio" name="${it.id}_${o.id}_v" value="${esc(v)}" ${x.value===v?"checked":""}>${esc(o.value_labels[v]||v)}</label>`).join("")}</div>
${x.value==="unknown"?`<div class="row">${reasonSel("obs",x)}</div>`:""}
${o.partial&&x.visibility==="partial_visible"?`<div class="row">部分可见位置（诊断）${o.partial.values.map(v=>`<label><input type="radio" name="${it.id}_${o.id}_p" value="${esc(v)}" ${x.partial_location===v?"checked":""}>${esc((o.partial.labels||{})[v]||v)}</label>`).join("")}</div>`:""}
<div class="row">证据区域 <select data-f="region"><option value="">（可选）</option>${REG.map(v=>`<option ${x.region===v?"selected":""}>${v}</option>`).join("")}</select></div>
<div class="err">${viol(o,x,stVals(r)).filter(m=>!m.startsWith("缺少")).map(esc).join("<br>")}</div></div>`}).join(""):`<div class="warn">该器械对没有白名单中的待观察属性。</div>`;return h}
function roiBox(it,el){const r=((S.items[it.id]||{}).B||{}).roi;const q=el.querySelector(".q"),im=q.querySelector("img");let bx=q.querySelector(".roi");if(!r){if(bx)bx.remove();return}
const f=()=>{const nw=im.naturalWidth||r.image_size[0],nh=im.naturalHeight||r.image_size[1],sc=Math.min(440/nw,440/nh),ox=(440-nw*sc)/2,oy=(440-nh*sc)/2;if(!bx){bx=document.createElement("div");bx.className="roi";q.appendChild(bx)}
bx.style.left=(ox+r.bbox[0]*sc)+"px";bx.style.top=(oy+r.bbox[1]*sc)+"px";bx.style.width=((r.bbox[2]-r.bbox[0])*sc)+"px";bx.style.height=((r.bbox[3]-r.bbox[1])*sc)+"px"};if(im.complete)f();else im.addEventListener("load",f)}
function card(it,s){const d=document.createElement("div");d.className="it"+(complete(it,s)?" done":"");
let body=`<b>${it.id}</b>`;if(s==="A")body+=cands(it)+choice(it,s);else if(s==="B")body+=obs(it);
else if(s==="C")body+=cands(it)+know(it)+choice(it,s);else if(s==="D"||s==="E")body+=cands(it)+know(it)+refs(it)+choice(it,s);
d.innerHTML=`<div><div class="q${DRAW===it.id?" drawing":""}">${img(it.query,it.id+" 查询图 TopCam（原始分辨率）")}</div>${s==="E"&&it.side?`<div class="side">${img(it.side,it.id+" 侧视图")}</div>`:""}</div><div class="main">${body}</div>`;
if(s==="B"){roiBox(it,d);const q=d.querySelector(".q");let p0=null;const pt=e=>{const im=q.querySelector("img"),b=im.getBoundingClientRect(),nw=im.naturalWidth,nh=im.naturalHeight,sc=Math.min(b.width/nw,b.height/nh),ox=(b.width-nw*sc)/2,oy=(b.height-nh*sc)/2;
return [Math.max(0,Math.min(nw,Math.round((e.clientX-b.left-ox)/sc))),Math.max(0,Math.min(nh,Math.round((e.clientY-b.top-oy)/sc))),nw,nh]};
q.addEventListener("mousedown",e=>{if(DRAW!==it.id)return;e.preventDefault();p0=pt(e)});
q.addEventListener("mouseup",e=>{if(DRAW!==it.id||!p0)return;const p1=pt(e);const b=[Math.min(p0[0],p1[0]),Math.min(p0[1],p1[1]),Math.max(p0[0],p1[0]),Math.max(p0[1],p1[1])];p0=null;
if(b[2]-b[0]<4||b[3]-b[1]<4)return;st(it,"B").roi={bbox:b,image_size:[p1[2],p1[3]],label:"oracle_roi_working_end",drawn_at:new Date().toISOString()};DRAW=null;save();rerender(it,d,s)})}
d.addEventListener("click",e=>{const b=e.target.closest("button[data-roi]");if(!b)return;if(b.dataset.roi==="draw")DRAW=DRAW===it.id?null:it.id;else{delete st(it,"B").roi;save()}rerender(it,d,s)});
d.addEventListener("change",e=>{const t=e.target,r=st(it,s);if(t.name===`${it.id}_${s}`)r.choice=t.value;else if(t.dataset.k==="note")r.note=t.value;
else if(t.dataset.n==="choice"&&t.dataset.f)r[t.dataset.f]=t.value;
else{const sb=t.closest("[data-s]"),ob=t.closest("[data-o]");
if(sb){r.states=r.states||{};const x=r.states[sb.dataset.s]=r.states[sb.dataset.s]||{};if(t.type==="radio"){x.value=t.value;if(t.value!=="unknown"){delete x.unknown_reason;delete x.reason_text}}else if(t.dataset.f)x[t.dataset.f]=t.value}
else if(ob){r.obs=r.obs||{};const x=r.obs[ob.dataset.o]=r.obs[ob.dataset.o]||{};x.attribute_sha256=ob.dataset.sha;if(t.name.endsWith("_v")){x.value=t.value;if(t.value!=="unknown"){delete x.unknown_reason;delete x.reason_text}}
else if(t.name.endsWith("_s")){x.visibility=t.value;if(t.value!=="partial_visible")delete x.partial_location}else if(t.name.endsWith("_p"))x.partial_location=t.value;else if(t.dataset.f)x[t.dataset.f]=t.value}}
r.updated_at=new Date().toISOString();save();if(t.type==="radio"||t.tagName==="SELECT")rerender(it,d,s)});return d}
function rerender(it,d,s){const n=card(it,s);d.replaceWith(n)}
function render(){const L=document.getElementById("L");L.innerHTML="";const s=cur();hdr();if(!s){L.innerHTML="<p class='banner'>全部阶段已完成并锁定，请导出 JSON。</p>";return}
if(s==="C"&&!cOpen()){L.innerHTML=`<div class="banner"><b>阶段 C 尚未开放。</b>知识白名单中没有已批准的属性（knowledge <code>${esc(D.kvh.slice(0,12))}</code>）。请先在知识审查页完成审查并导出，运行 <code>scripts/phase11a1_whitelist.py apply</code>，再重新生成本页面；已完成的 A / B 阶段只要题目清单不变就会保留（导出 JSON 后可导入新页面）。</div>`;return}
for(const it of D.items)L.appendChild(card(it,s))}
document.getElementById("who").value=S.annotator||"";
document.getElementById("lock").onclick=()=>{const s=cur();if(!s)return;if(s==="C"&&!cOpen())return;if(!document.getElementById("who").value){alert("请先填写标注者");return}
const miss=D.items.filter(i=>!complete(i,s)).map(i=>i.id);if(miss.length){alert(`阶段 ${s} 还有 ${miss.length} 题未完成或不一致：${miss.slice(0,12).join(", ")}`);return}
if(!confirm(`锁定阶段 ${s}？锁定后不能修改。`))return;S.locks[s]=new Date().toISOString();S.log.push({stage:s,locked_at:S.locks[s],annotator:document.getElementById("who").value,knowledge_version_hash:D.kvh,approved:D.approved});save();render()};
document.getElementById("skip").onclick=()=>{const s=cur();if(s!=="D"&&s!=="E")return;if(!confirm(`跳过可选阶段 ${s}？`))return;S.skipped[s]=new Date().toISOString();S.log.push({stage:s,skipped_at:S.skipped[s]});save();render()};
document.getElementById("exp").onclick=()=>{const cons={};for(const it of D.items){const v=itemViol(it);if(v.length)cons[it.id]=v}
const o={schema:"phase11a1-visual-review/v1",annotation_source:"human",mode:D.mode,page_manifest_sha256:D.manifest,knowledge_version_hash:D.kvh,whitelist_sha256:D.whitelist_sha256,approved_attributes:D.approved,
annotator:document.getElementById("who").value,exported_at:new Date().toISOString(),locks:S.locks,skipped:S.skipped,log:S.log,items:S.items,stage_b_inconsistent:cons};
const b=new Blob([JSON.stringify(o,null,1)],{type:"application/json"});const x=document.createElement("a");x.href=URL.createObjectURL(b);x.download=`phase11a1_visual_review_${D.mode.replace(/[:+]/g,"_")}.json`;x.click()};
document.getElementById("imp").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);
if(o.schema!=="phase11a1-visual-review/v1"||o.annotation_source!=="human"){alert("只能导入本页面导出的人工标注（phase11a1-visual-review/v1，annotation_source = human）；AI 辅助草稿不能导入");return}
if(o.knowledge_version_hash!==D.kvh){alert("导入文件对应另一个知识版本，不能导入");return}
if(o.page_manifest_sha256!==D.manifest){const cur={};for(const it of D.items)for(const ob of it.obs)cur[ob.id]=ob.sha;const stale=new Set();for(const v of Object.values(o.items||{}))for(const [a,x] of Object.entries((v.B||{}).obs||{}))if(cur[a]&&x.attribute_sha256!==cur[a])stale.add(a);
if(stale.size){alert("以下属性在导出后已修改，阶段 B 需要重新观察，不能导入："+[...stale].join(", "));return}if(!(Object.keys(o.locks||{}).every(s=>s==="A"||s==="B")&&confirm("题目清单不同（例如白名单批准后重新生成了页面）。只导入已锁定的 A / B 阶段？")))return;
S={locks:{},skipped:{},items:{},log:(o.log||[]).concat([{imported_from_manifest:o.page_manifest_sha256,at:new Date().toISOString()}]),annotator:o.annotator||""};
for(const s of ["A","B"])if((o.locks||{})[s])S.locks[s]=o.locks[s];for(const [k,v] of Object.entries(o.items||{}))S.items[k]={A:v.A,B:v.B};save();render();return}
S={locks:o.locks||{},skipped:o.skipped||{},items:o.items||{},log:o.log||[],annotator:o.annotator||""};save();render()})};
const M=document.getElementById("modal"),MI=document.getElementById("mimg");let Z="fit";
function zoom(z){Z=z;if(z==="fit"){MI.style.width="";MI.style.maxWidth="98%";MI.style.maxHeight="calc(100vh - 60px)"}else{MI.style.maxWidth="none";MI.style.maxHeight="none";MI.style.width=(MI.naturalWidth*z)+"px"}}
document.addEventListener("click",e=>{if(e.target.tagName==="IMG"&&e.target.dataset.cap&&!e.target.closest(".q.drawing")){MI.src=e.target.src;document.getElementById("mcap").textContent=e.target.dataset.cap;M.style.display="block";MI.onload=()=>zoom(Z)}});
document.querySelectorAll("#modal [data-z]").forEach(b=>b.onclick=()=>zoom(b.dataset.z==="fit"?"fit":+b.dataset.z));
document.getElementById("close").onclick=()=>M.style.display="none";document.addEventListener("keydown",e=>{if(e.key==="Escape")M.style.display="none"});render();
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
