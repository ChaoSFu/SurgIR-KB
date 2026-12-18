#!/usr/bin/env python3
"""Phase 11A.2 multi-view human review pages (local only, never committed): one self-contained HTML page per pilot pair.

  python scripts/phase11a2_review_html.py            # -> reports/phase11a2_multiview_review_{P03,P05}.html

Per item: TopCam original, TopCam working-end crop (native pixels of the original), SideView original, TopCam + SideView
together; click any image to view it at its original resolution. Conditions E02 (crop), E03 (SideView) and E04 (joint) are
recorded separately; E04 opens only after E02 and E03 of the item are saved. E01 (TopCam) is the existing 11A.1 review and
is not re-annotated. No GT, model prediction, candidate name, answer key, sample id or folder name is on the page.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(BENCH / "scripts"))

from surgir_bench.common import read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.kave import knowledge as K  # noqa: E402
import phase11a2_prepare as PP  # noqa: E402

FORBIDDEN = ['"answer"', "gt_eval_type", "sample_id", "_tray_images_fgvc12", "CLAMP ", "FORCEP", "Kelly", "Crile", "Babcock", "Allis",
             "ai_assisted", "visual_note"]


def b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def attr_payload(card: dict) -> list[dict]:
    out = []
    for a in K.attributes(card):
        if a.get("role_v12") not in K.PILOT_ROLES:
            continue
        out.append({"id": a["attribute_id"], "sha": a["attribute_sha256"], "label": a["label"], "question": a["verification_question"],
                    "region": a["visual_region"], "values": a["allowed_observed_values"], "value_labels": a.get("value_labels") or {},
                    "vis": a.get("visibility") or {}, "partial": a.get("partial_detail"), "rules": a.get("consistency_rules") or [],
                    "states": a.get("applicable_states"), "role": a["role_v12"]})
    return out


def e01_records(review: dict, pair: str) -> dict:
    out = {}
    for v in review["visual"]:
        if v["pair"] == pair:
            B = v["review"]["B"]
            out[v["id"]] = {"states": {k: x["value"] for k, x in B["states"].items()},
                            "obs": {an: {k: o.get(k) for k in ("value", "visibility", "unknown_reason")} for an, o in B["obs"].items()}}
    return out


def build(c: dict, pair: str, out: Path) -> dict:
    cards, ver = PP.load_v12(c)
    card = cards[pair]
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    ov = PP.overlay(c)
    review = read_json(resolve_path(ov["review"]["file"]))
    root = resolve_path("FGVC12_CVPR2025_Datasets")
    crops = resolve_path(c["outputs"]["crops_dir"])
    attrs = attr_payload(card)
    items, ident = [], []
    for it in man["items"]:
        if it["pair"] != pair:
            continue
        items.append({"id": it["id"], "top": b64(root / it["top"]["path"]), "side": b64(root / it["side"]["path"]),
                      "crop": b64(crops / f"{it['id']}_crop.png") if it["crop"].get("box") else None,
                      "crop_native": it["crop"].get("native_size"), "touches_border": bool(it["crop"].get("touches_border"))})
        ident.append([it["id"], it["top"]["sha256"], it["side"]["sha256"], it["crop"].get("native_pixel_sha256")])
    manifest = {"pair": pair, "knowledge_version_hash": ver["knowledge_version_hash"], "attributes": {a["id"]: a["sha"] for a in attrs},
                "items": ident}
    msha = hashlib.sha256(K.canonical(manifest).encode()).hexdigest()
    data = {"pair": pair, "kvh": ver["knowledge_version_hash"], "manifest_sha256": msha, "attrs": attrs,
            "states": card["state_variables"]["jaw_state"], "reasons": card["unknown_reasons"], "items": items,
            "e01": e01_records(review, pair), "e01_source": {"file_sha256": PP.sha256_file(resolve_path(ov["review"]["file"])),
                                                             "provenance": review.get("annotation_source")}}
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace("__PAIR__", pair)
    stripped = html
    for it in items:                                                     # images are base64; check only the text around them
        for k in ("top", "side", "crop"):
            if it[k]:
                stripped = stripped.replace(it[k], "")
    leaks = [f for f in FORBIDDEN if f in stripped]
    for it in man["items"]:
        if it["sample_id"] in stripped or it["top"]["path"].split("/")[1] in stripped:
            leaks.append(f"sample/folder of {it['id']}")
    if leaks:
        raise SystemExit(f"leak check failed for {pair}: {leaks}")
    out.write_text(html, encoding="utf-8")
    return {"pair": pair, "items": len(items), "path": str(out), "mb": round(out.stat().st_size / 1e6, 1), "manifest_sha256": msha}


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 11A.2 多视角审查 __PAIR__</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;z-index:5;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header .s{font-size:12px;color:#666} button{cursor:pointer} .card{background:#fff;margin:14px 16px;border:1px solid #ddd;border-radius:6px;padding:12px}
.imgs{display:flex;gap:10px;flex-wrap:wrap} .imgs figure{margin:0} .imgs img{height:260px;border:1px solid #ccc;cursor:zoom-in;background:#eee}
.imgs img.crop{image-rendering:auto} figcaption{font-size:12px;color:#555}
.tabs{margin-top:10px;display:flex;gap:6px} .tabs button{padding:4px 10px;border:1px solid #bbb;background:#f4f4f4;border-radius:4px}
.tabs button.on{background:#2d5d8a;color:#fff;border-color:#2d5d8a} .tabs button.done::after{content:" ✓"} .tabs button:disabled{opacity:.45;cursor:not-allowed}
.pane{border:1px solid #e3e3e3;border-radius:4px;padding:8px;margin-top:6px} .attr{border-top:1px dashed #ddd;padding:6px 0}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:3px 0;font-size:13px} select,input{font-size:13px}
.q{font-size:12px;color:#555} .err{color:#b00020;font-size:12px;white-space:pre-wrap} .ok{color:#1a7f37;font-size:12px}
#zoom{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:10;overflow:auto;cursor:zoom-out} #zoom img{display:block;margin:20px auto;max-width:none}
.e01{font-size:12px;color:#444;background:#fafafa;border:1px solid #eee;padding:6px;margin-top:6px;display:none;white-space:pre-wrap}
</style></head><body>
<header><b>Phase 11A.2 多视角视觉证据审查 · __PAIR__</b>
<span class="s" id="meta"></span>
<label class="s">审查者 <input id="reviewer" size="6"></label>
<button id="exp">导出 JSON</button><label class="s"><input type="file" id="imp" accept=".json"> 导入</label>
<span class="s" id="prog"></span></header>
<div class="card s">按每道题依次完成 <b>E02 工作端裁剪</b>、<b>E03 SideView 原图</b>，两者都保存后再做 <b>E04 TopCam + SideView 联合观察</b>。
E01（TopCam 原图）沿用 11A.1 的 AI 辅助人工审查，不重复标注，可折叠查看。点击任意图像以原始分辨率查看。
只记录看得到的内容：看不到不等于没有；只看到部分横纹不能判为"仅远端"；钳口状态不适用时选 unknown。页面不显示候选名称、GT、模型预测或答案键。</div>
<div id="list"></div><div id="zoom"><img id="zimg"></div>
<script>
const D=__DATA__; const KEY="phase11a2_review_"+D.manifest_sha256; const COND={E02:["crop"],E03:["side"],E04:["top","side"]};
const CN={E02:"E02 工作端裁剪",E03:"E03 SideView",E04:"E04 TopCam+SideView"};
let S=JSON.parse(localStorage.getItem(KEY)||"{}"); S.items=S.items||{};
document.getElementById("meta").textContent=`知识版本 ${D.kvh.slice(0,12)} · 页面 ${D.manifest_sha256.slice(0,12)} · ${D.items.length} 题`;
document.getElementById("reviewer").value=S.reviewer||""; document.getElementById("reviewer").oninput=e=>{S.reviewer=e.target.value;save()};
function save(){localStorage.setItem(KEY,JSON.stringify(S));prog()}
function rec(id,c){S.items[id]=S.items[id]||{};S.items[id][c]=S.items[id][c]||{states:{jaw_state:{}},obs:{},done:false};return S.items[id][c]}
function opt(vals,labels,cur){return `<option value=""></option>`+vals.map(v=>`<option value="${v}" ${v===cur?"selected":""}>${v} · ${(labels||{})[v]||""}</option>`).join("")}
function viol(a,o,st){const out=[];const vf=(a.vis||{}).field||"visibility";const v=o.value,vis=o.visibility;
 if(!v)out.push("缺少观察值"); if(!vis)out.push("缺少 "+vf);
 if(v==="unknown"){const r=o.unknown_reason; if(!r)out.push("unknown 需要 UNKNOWN 原因"); else if(!(r in D.reasons))out.push("未知原因 "+r); else if(r==="other"&&!(o.reason_text||"").trim())out.push("原因 other 需要文字说明")}
 for(const k in (a.states||{})) if(!st[k])out.push("缺少状态 "+k);
 for(const r of a.rules){let f=false; if(r.when_value_in)f=r.when_value_in.includes(v); else if(r.when_visibility_in)f=r.when_visibility_in.includes(vis);
  else if(r.when_state_not_in)f=Object.entries(r.when_state_not_in).some(([k,al])=>st[k]&&!al.includes(st[k]));
  if(!f||!v||!vis)continue; let bad=false;
  if(r.require_visibility_in&&!r.require_visibility_in.includes(vis))bad=true; if(r.require_value_in&&!r.require_value_in.includes(v))bad=true;
  if(r.forbid_value_in&&r.forbid_value_in.includes(v))bad=true; if(r.require_reason&&v==="unknown"&&o.unknown_reason!==r.require_reason)bad=true;
  if(bad)out.push(r.message||JSON.stringify(r))}
 return out}
function check(id,c){const R=rec(id,c);const js=R.states.jaw_state||{};const errs=[];
 if(!js.value)errs.push("缺少钳口开合状态"); if(js.value==="unknown"&&!js.unknown_reason)errs.push("开合状态 unknown 需要原因");
 const st={jaw_state:js.value};
 for(const a of D.attrs){const o=R.obs[a.id]||{};for(const m of viol(a,o,st))errs.push(a.label+"："+m)} return errs}
function pane(id,c){const R=rec(id,c);const dis=R.done?"disabled":"";const js=R.states.jaw_state||{};
 let h=`<div class="row"><b>钳口开合状态</b><select ${dis} data-k="state" data-id="${id}" data-c="${c}">${opt(D.states.values,D.states.labels,js.value)}</select>
 <select ${dis} data-k="state_reason" data-id="${id}" data-c="${c}">${opt(Object.keys(D.reasons),D.reasons,js.unknown_reason)}</select><span class="q">（unknown 时选原因）</span></div>`;
 for(const a of D.attrs){const o=R.obs[a.id]||{};
  h+=`<div class="attr"><div class="row"><b>${a.label}</b><span class="q">${a.role==="exploratory_observation"?"（探索性观察）":""} 看：${a.region}；${a.question}</span></div>
  <div class="row">${a.vis.field||"visibility"} <select ${dis} data-k="visibility" data-a="${a.id}" data-id="${id}" data-c="${c}">${opt(a.vis.values||[],a.vis.labels,o.visibility)}</select>
  观察值 <select ${dis} data-k="value" data-a="${a.id}" data-id="${id}" data-c="${c}">${opt(a.values,a.value_labels,o.value)}</select>
  UNKNOWN 原因 <select ${dis} data-k="unknown_reason" data-a="${a.id}" data-id="${id}" data-c="${c}">${opt(Object.keys(D.reasons),D.reasons,o.unknown_reason)}</select>
  ${a.partial?`${a.partial.field} <select ${dis} data-k="partial_location" data-a="${a.id}" data-id="${id}" data-c="${c}">${opt(a.partial.values,a.partial.labels,o.partial_location)}</select>`:""}
  说明 <input ${dis} size="28" data-k="reason_text" data-a="${a.id}" data-id="${id}" data-c="${c}" value="${(o.reason_text||"").replace(/"/g,"&quot;")}"></div></div>`}
 const errs=R.done?[]:check(id,c);
 h+=`<div class="row">${R.done?`<span class="ok">已保存 ${R.saved_at||""}</span> <button data-k="edit" data-id="${id}" data-c="${c}">修改</button>`:
  `<button data-k="lock" data-id="${id}" data-c="${c}">保存此条件</button>`}<span class="err">${errs.join("\n")}</span></div>`;
 return h}
function e01txt(id){const r=D.e01[id];if(!r)return "无记录";return "状态 "+JSON.stringify(r.states)+"\n"+Object.entries(r.obs).map(([k,o])=>`${k}: ${o.value} / ${o.visibility} / ${o.unknown_reason||""}`).join("\n")}
function render(){const L=document.getElementById("list");L.innerHTML="";
 for(const it of D.items){const st=S.items[it.id]||{};const cur=(S.cur||{})[it.id]||"E02";
  const can4=(st.E02||{}).done&&(st.E03||{}).done; const c=(cur==="E04"&&!can4)?"E02":cur;
  const d=document.createElement("div");d.className="card";
  d.innerHTML=`<b>${it.id}</b> <span class="s">${it.touches_border?"（工作端框贴近图像边缘，可能截断）":""}</span>
  <div class="imgs"><figure><img src="${it.top}"><figcaption>TopCam 原图 1000×1000</figcaption></figure>
  ${it.crop?`<figure><img class="crop" src="${it.crop}"><figcaption>工作端裁剪（原始像素 ${it.crop_native.join("×")}）</figcaption></figure>`:"<figure>无裁剪</figure>"}
  <figure><img src="${it.side}"><figcaption>SideView 原图 1000×1000</figcaption></figure></div>
  <div class="tabs">${["E02","E03","E04"].map(x=>`<button class="${x===c?"on":""} ${((st[x]||{}).done)?"done":""}" data-k="tab" data-id="${it.id}" data-c="${x}" ${x==="E04"&&!can4?"disabled title='先保存 E02 和 E03'":""}>${CN[x]}</button>`).join("")}
  <button data-k="e01" data-id="${it.id}">E01 记录（11A.1）</button></div><div class="e01" id="e01_${it.id}">${e01txt(it.id)}</div>
  <div class="pane"><div class="q">本条件查看：${COND[c].map(v=>({top:"TopCam 原图",crop:"工作端裁剪",side:"SideView 原图"})[v]).join(" + ")}</div>${pane(it.id,c)}</div>`;
  L.appendChild(d)}
 prog()}
function prog(){let n=0,t=0;for(const it of D.items)for(const c of ["E02","E03","E04"]){t++;if(((S.items[it.id]||{})[c]||{}).done)n++}
 document.getElementById("prog").textContent=`已保存 ${n} / ${t}`}
document.addEventListener("change",e=>{const t=e.target;const k=t.dataset.k;if(!k)return;const R=rec(t.dataset.id,t.dataset.c);
 if(k==="state")R.states.jaw_state.value=t.value||null; else if(k==="state_reason")R.states.jaw_state.unknown_reason=t.value||null;
 else{const o=R.obs[t.dataset.a]=R.obs[t.dataset.a]||{};o[k]=t.value||null;o.attribute_sha256=D.attrs.find(a=>a.id===t.dataset.a).sha}
 save();render()});
document.addEventListener("click",e=>{const t=e.target;if(t.tagName==="IMG"&&t.id!=="zimg"){document.getElementById("zimg").src=t.src;document.getElementById("zoom").style.display="block";return}
 if(t.id==="zoom"||t.id==="zimg"){document.getElementById("zoom").style.display="none";return}
 const k=t.dataset.k;if(!k)return;const id=t.dataset.id,c=t.dataset.c;
 if(k==="tab"){S.cur=S.cur||{};S.cur[id]=c;save();render()}
 else if(k==="e01"){const x=document.getElementById("e01_"+id);x.style.display=x.style.display==="block"?"none":"block"}
 else if(k==="lock"){const errs=check(id,c);if(errs.length){alert("不能保存：\n"+errs.join("\n"));return}
  if(c==="E04"&&!(((S.items[id]||{}).E02||{}).done&&((S.items[id]||{}).E03||{}).done)){alert("先保存 E02 和 E03");return}
  const R=rec(id,c);R.done=true;R.saved_at=new Date().toISOString();save();render()}
 else if(k==="edit"){const R=rec(id,c);R.done=false;save();render()}});
document.getElementById("exp").onclick=()=>{if(!(S.reviewer||"").trim()){alert("请先填写审查者");return}
 const out={schema:"phase11a2-multiview-review/v1",annotation_source:"human",reviewer:S.reviewer,exported_at:new Date().toISOString(),
  pair:D.pair,knowledge_version_hash:D.kvh,page_manifest_sha256:D.manifest_sha256,attributes:Object.fromEntries(D.attrs.map(a=>[a.id,a.sha])),
  e01_source:D.e01_source,items:{}};
 for(const it of D.items){out.items[it.id]={};for(const c of ["E02","E03","E04"]){const R=(S.items[it.id]||{})[c];if(R)out.items[it.id][c]=R}}
 const b=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(b);
 a.download=`phase11a2_multiview_review_${D.pair}.json`;a.click()};
document.getElementById("imp").onchange=async e=>{const f=e.target.files[0];if(!f)return;const j=JSON.parse(await f.text());
 if(j.schema!=="phase11a2-multiview-review/v1"||j.annotation_source!=="human"){alert("不是本页面导出的人工审查文件");return}
 if(j.knowledge_version_hash!==D.kvh||j.pair!==D.pair){alert("知识版本或器械对不一致，拒绝导入");return}
 for(const a of D.attrs)if((j.attributes||{})[a.id]!==a.sha){alert("属性哈希不一致，拒绝导入："+a.id);return}
 S.items=j.items||{};S.reviewer=j.reviewer||S.reviewer;save();render();alert("已导入")};
render();
</script></body></html>"""


def main() -> int:
    c = PP.cfg()
    for pair in c["items"]["pairs"]:
        out = resolve_path(c["outputs"]["review_pages"].format(pair=pair))
        r = build(c, pair, out)
        print(f"{pair}: {r['items']} items, {r['mb']} MB -> {out} (page manifest {r['manifest_sha256'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
