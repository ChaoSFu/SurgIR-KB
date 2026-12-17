#!/usr/bin/env python3
"""Phase 11A Stages E / F: staged human visual discrimination review of the frozen Phase 10B.9 A/B items (local, never committed).

  python scripts/phase11a_visual_html.py                 # -> reports/phase11a_visual_discrimination_review.html (relative links)
  python scripts/phase11a_visual_html.py --portable      # -> reports/phase11a_priority_pair_review_portable_<pair>.html (images embedded)

Same item ids, A/B order and images as Phase 10B.9 (manifest and key untouched; only the candidate pair of each item is read).
Stages, globally gated (a stage opens only after the previous one is complete and locked for every item of the page):
A names only; B attribute observation (no value-to-class mapping, no names); C contrastive knowledge; D + references (optional);
E + side view (optional, local page only). GT, model predictions and similarities are never in the page.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11a_common as C  # noqa: E402
from surgir_bench.common import utc_now  # noqa: E402

OK = ("NEEDS_HUMAN_REVIEW", "VERIFIED")
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}


def data_uri(b: bytes, suffix: str) -> str:
    return f"data:{MIME.get(suffix.lower(), 'application/octet-stream')};base64," + base64.b64encode(b).decode()


def items_and_cards(c: dict):
    K = C.read_json(C.resolve_path(c["items"]["key"]["path"]))["items"]
    cards = C.read_jsonl(C.resolve_path("reports/phase11a_contrastive_kb_full.jsonl"))
    by_pair = {frozenset((x["candidate_a"], x["candidate_b"])): x for x in cards}
    return K, cards, by_pair


def attr_payload(card: dict, A: str) -> tuple[list, list]:
    """Stage B observation items (no mapping) and stage C knowledge (mapping expressed in the item's own A / B)."""
    flip = card["candidate_a"] != A
    obs, know = [], []
    for a in card["discriminative_attributes"]:
        if a["review_status"] == "NON_VISUAL" or not a.get("verification_question"):
            continue
        obs.append({"id": a["attribute_id"], "label": a.get("label") or a["attribute_name"], "question": a["verification_question"],
                    "values": a.get("allowed_observed_values") or [], "region": a.get("visual_region")})
        if a["review_status"] in OK:
            va, vb = a["candidate_a_expected_value"], a["candidate_b_expected_value"]
            srcs = sorted({f"{e['source_id']} {e.get('locator') or ''}".strip() for s in a["supporting_evidence"].values() for e in s})
            know.append({"id": a["attribute_id"], "label": a.get("label") or a["attribute_name"], "A": vb if flip else va, "B": va if flip else vb,
                         "status": a["review_status"], "sources": srcs[:8], "variants": a.get("variant_exceptions", []), "gap": a.get("evidence_gap")})
    return obs, know


def closeup(r: dict, rp: dict, margin: float):
    from PIL import Image
    reg = (rp.get(r["rid"]) or {}).get("working_end") or {}
    b = reg.get("bbox") if reg.get("status") == "OK" and reg.get("visibility") != "not_visible" else None
    if not b:
        return None
    im = Image.open(C.resolve_path("knowledge/fineg_kb_v1") / r["file"]).convert("RGB")
    w, h = b[2] - b[0], b[3] - b[1]
    box = (max(0, int(b[0] - margin * w)), max(0, int(b[1] - margin * h)), min(im.width, int(b[2] + margin * w)), min(im.height, int(b[3] + margin * h)))
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        return None
    buf = io.BytesIO()
    im.crop(box).save(buf, "PNG")
    return buf.getvalue()


def build(c: dict, portable_pair: str | None) -> tuple[dict, list[str]]:
    K, cards, by_pair = items_and_cards(c)
    refs = C.read_json(C.resolve_path("reports/phase10b9_reference_audit.json"))["references"]
    rp = {x["id"]: x["parsed_p2"]["regions"] for x in C.read_json(C.resolve_path(c["portable"]["reference_closeups"]["source"]))["rows"]}
    out_dir = C.resolve_path("reports")
    assets = C.resolve_path(c["items"]["assets_dir"])
    cl_dir = out_dir / "phase11a_assets" / "closeups"
    items, store = [], {}

    def keep(key: str, uri_fn):
        if key not in store:
            store[key] = uri_fn()
        return key

    for iid in sorted(K):
        k = K[iid]
        card = by_pair.get(frozenset(k["candidates"].values()))
        if card is None or (portable_pair and card["pair_id"] != portable_pair):
            continue
        A, B = k["candidates"]["A"], k["candidates"]["B"]
        obs, know = attr_payload(card, A)
        it = {"id": iid, "pair": card["pair_id"], "obs": obs, "know": know, "cands": {}}
        qp, sp = assets / f"{iid}_q.png", assets / f"{iid}_side.png"
        if portable_pair:
            it["query"] = keep(f"q:{iid}", lambda: data_uri(qp.read_bytes(), ".png"))
        else:
            it["query"], it["side"] = os.path.relpath(qp, out_dir), os.path.relpath(sp, out_dir)
        for slot, e in (("A", A), ("B", B)):
            names = card["candidate_definitions"]["a" if e == card["candidate_a"] else "b"]["kb_name"]
            rr = []
            for r in refs:
                if r["eval_type"] != e:
                    continue
                p = C.resolve_path("knowledge/fineg_kb_v1") / r["file"]
                cu = closeup(r, rp, c["portable"]["reference_closeups"]["margin"])
                if portable_pair:
                    src = keep(f"r:{r['rid']}", lambda: data_uri(p.read_bytes(), p.suffix))
                    close = keep(f"c:{r['rid']}", lambda: data_uri(cu, ".png")) if cu else None
                    rr.append({"rid": r["rid"], "size": r["size"], "src": src, "close": close})
                else:
                    cpath = None
                    if cu:
                        cl_dir.mkdir(parents=True, exist_ok=True)
                        cpath = cl_dir / f"{r['rid']}.png"
                        cpath.write_bytes(cu)
                    rr.append({"rid": r["rid"], "size": r["size"], "src": os.path.relpath(p, out_dir), "close": os.path.relpath(cpath, out_dir) if cpath else None})
            it["cands"][slot] = {"names": [n for n in names if n], "refs": rr}
        items.append(it)
    man = hashlib.sha256("\n".join(f"{i['id']}|{K[i['id']]['top_sha256']}|{K[i['id']]['candidates']['A']}|{K[i['id']]['candidates']['B']}|"
                                   + ",".join(o["id"] for o in i["obs"]) for i in items).encode()).hexdigest()
    stages = ["A", "B", "C", "D"] + ([] if portable_pair else ["E"])
    return {"items": items, "assets": store, "manifest": man, "stages": stages, "mode": f"portable:{portable_pair}" if portable_pair else "local"}, [K[i["id"]]["sample_id"] for i in items]


def write(c: dict, portable_pair: str | None) -> Path:
    data, sample_ids = build(c, portable_pair)
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    if any(s in blob for s in sample_ids) or '"answer"' in blob or "gt_eval_type" in blob or "_tray_images" in blob:
        raise SystemExit("page data would reveal the key or a class folder")
    name = f"phase11a_priority_pair_review_portable_{portable_pair}.html" if portable_pair else "phase11a_visual_discrimination_review.html"
    out = C.resolve_path("reports") / name
    out.write_text(TEMPLATE.replace("__DATA__", blob).replace("__GENERATED__", html.escape(utc_now())))
    print(out, len(data["items"]), "items", round(out.stat().st_size / 1e6, 1), "MB")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--portable", action="store_true")
    a = ap.parse_args()
    c = C.cfg()
    if a.portable:
        for pid in c["portable"]["pairs"]:
            write(c, pid)
    else:
        write(c, None)
    return 0


TEMPLATE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Phase 11A 分阶段视觉判别审查</title><style>
body{font:13px/1.5 -apple-system,"PingFang SC",sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;z-index:5;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.it{background:#fff;margin:12px 14px;padding:10px;border:1px solid #ddd;border-radius:6px;display:flex;gap:14px}.it.done{border-left:6px solid #3a7}
.q img{width:440px;height:440px;object-fit:contain;border:1px solid #bbb;background:#fff;cursor:zoom-in}.side img{width:300px;height:300px;object-fit:contain;cursor:zoom-in}
.main{flex:1;min-width:0}.cand{margin:4px 0}.refs img{height:110px;max-width:240px;object-fit:contain;margin:2px;border:1px solid #ccc;background:#fff;cursor:zoom-in}
table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:2px 6px;vertical-align:top}.small{color:#777;font-size:12px}.warn{color:#a40}
.row{margin:3px 0}.row label{margin-right:8px}.ob{border-top:1px dashed #ccc;padding-top:4px;margin-top:4px}textarea,input[type=text]{width:95%}
#modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.88);z-index:20}#modal .bar{color:#fff;padding:6px 10px}
#modal .view{position:absolute;top:40px;left:0;right:0;bottom:0;overflow:auto;text-align:center}#modal img{image-rendering:pixelated;background:#fff}
</style></head><body><header><b>Phase 11A 分阶段视觉判别审查</b><span id="mode"></span><span id="stage"></span><span id="prog"></span>
<input id="who" placeholder="标注者（必填）" size="12"><button id="lock">锁定当前阶段</button><button id="skip">跳过此可选阶段</button>
<button id="exp">导出 JSON</button><label>导入 <input type="file" id="imp" accept=".json"></label>
<span class="small">按阶段顺序进行：A 无知识 → B 属性观察 → C 知识辅助 → D 参考图（可选）→ E 侧视图（可选，仅本地版）。锁定后不能修改。不显示 GT、模型预测和相似度。题目曾在 10B.8 / 10B.9 暴露，属于机制诊断，不是独立确认实验。生成于 __GENERATED__</span></header>
<div id="L"></div><div id="modal"><div class="bar"><button data-z="fit">适应窗口</button><button data-z="1">1×（原始像素）</button><button data-z="2">2×</button><button data-z="4">4×</button><button id="close">关闭 (Esc)</button> <span id="mcap"></span></div><div class="view"><img id="mimg"></div></div>
<script>const D=__DATA__;const KEY="p11a_visual_"+D.manifest.slice(0,16)+"_"+D.mode;let LS=null;try{LS=window.localStorage;LS.getItem("x")}catch(e){LS=null}
let S=JSON.parse((LS&&LS.getItem(KEY))||"null")||{locks:{},skipped:{},items:{},log:[],annotator:""};
const esc=s=>String(s==null?"":s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const CH=["A","B","UNKNOWN","NEITHER"],CHL={A:"A",B:"B",UNKNOWN:"无法判断",NEITHER:"都不是"},VIS=["clear","partial","not_visible"],VISL={clear:"清楚",partial:"部分可见",not_visible:"看不到"};
const REG=["tip","jaw","shank","joint","handle","whole","other"];
function save(){S.annotator=document.getElementById("who").value||S.annotator;if(LS){try{LS.setItem(KEY,JSON.stringify(S))}catch(e){}}hdr()}
function cur(){for(const s of D.stages){if(!S.locks[s]&&!S.skipped[s])return s}return null}
function st(it,s){S.items[it.id]=S.items[it.id]||{};S.items[it.id][s]=S.items[it.id][s]||{};return S.items[it.id][s]}
function complete(it,s){const r=(S.items[it.id]||{})[s]||{};if(s==="B")return it.obs.every(o=>(r.obs||{})[o.id]&&r.obs[o.id].value&&r.obs[o.id].visibility);return !!r.choice}
function hdr(){const s=cur();document.getElementById("mode").textContent=D.mode;document.getElementById("stage").innerHTML=s?`当前阶段：<b>${s}</b>`:"<b>全部阶段已完成</b>";
document.getElementById("prog").textContent=s?`本阶段完成 ${D.items.filter(i=>complete(i,s)).length} / ${D.items.length}`:"";
document.getElementById("skip").style.display=(s==="D"||s==="E")?"":"none";document.getElementById("lock").disabled=!s}
function U(s){return (D.assets&&D.assets[s])||s}
function img(src,cap,cls){return `<img src="${esc(U(src))}" data-cap="${esc(cap)}" class="${cls||""}" loading="lazy">`}
function cands(it){return ["A","B"].map(k=>`<div class="cand"><b>候选 ${k}：</b>${esc(it.cands[k].names.join(" / "))}</div>`).join("")}
function know(it){if(!it.know.length)return `<div class="warn">该器械对没有通过自动检查的判别知识（NO_VALID_KNOWLEDGE）。</div>`;
return `<table><tr><th>属性</th><th>候选 A 预期</th><th>候选 B 预期</th><th>来源</th><th>状态</th></tr>${it.know.map(k=>`<tr><td>${esc(k.label)}</td><td>${esc(k.A)}</td><td>${esc(k.B)}</td><td class="small">${esc(k.sources.join("; "))}${k.variants&&k.variants.length?"<br>变体："+esc(k.variants.join("；")):""}${k.gap&&k.gap!=="none"?"<br>缺口："+esc(k.gap):""}</td><td>${k.status==="VERIFIED"?"已人工核验":'<span class="warn">未经人工核验</span>'}</td></tr>`).join("")}</table>`}
function refs(it){return ["A","B"].map(k=>`<div class="refs"><b>候选 ${k} 参考图：</b>${it.cands[k].refs.map(r=>img(r.src,`候选 ${k} · ${r.rid} · ${r.size[0]}×${r.size[1]}`)+(r.close?img(r.close,`候选 ${k} · ${r.rid} 工作端特写（原始像素）`):"")).join("")}</div>`).join("")}
function choice(it,s){const r=st(it,s);return `<div class="row"><b>判断：</b>${CH.map(v=>`<label><input type="radio" name="${it.id}_${s}" value="${v}" ${r.choice===v?"checked":""}>${CHL[v]}</label>`).join("")}</div><div class="row">备注 <input type="text" data-k="note" value="${esc(r.note||"")}"></div>`}
function obs(it){const r=st(it,"B");r.obs=r.obs||{};return it.obs.length?it.obs.map(o=>{const x=r.obs[o.id]||{};return `<div class="ob" data-o="${esc(o.id)}"><b>${esc(o.label)}</b>：${esc(o.question)}<div class="row">观察值 ${o.values.map(v=>`<label><input type="radio" name="${it.id}_${o.id}_v" value="${esc(v)}" ${x.value===v?"checked":""}>${esc(v)}</label>`).join("")}</div>
<div class="row">可见性 ${VIS.map(v=>`<label><input type="radio" name="${it.id}_${o.id}_s" value="${v}" ${x.visibility===v?"checked":""}>${VISL[v]}</label>`).join("")} · 证据区域 <select data-f="region"><option value="">（选择）</option>${REG.map(v=>`<option ${x.region===v?"selected":""}>${v}</option>`).join("")}</select></div>
<div class="row">不确定原因 <input type="text" data-f="reason" value="${esc(x.reason||"")}"></div></div>`}).join(""):`<div class="warn">该器械对没有可观察的拟定属性，本阶段无需标注（自动视为完成）。</div>`}
function card(it,s){const d=document.createElement("div");d.className="it"+(complete(it,s)?" done":"");
let body=`<b>${it.id}</b>`;if(s==="A")body+=cands(it)+choice(it,s);else if(s==="B")body+=obs(it);
else if(s==="C")body+=cands(it)+know(it)+choice(it,s);else if(s==="D")body+=cands(it)+know(it)+refs(it)+choice(it,s);else if(s==="E")body+=cands(it)+know(it)+refs(it)+choice(it,s);
d.innerHTML=`<div class="q">${img(it.query,it.id+" 查询图 TopCam（原始分辨率）")}${s==="E"&&it.side?`<div class="side">${img(it.side,it.id+" 侧视图")}</div>`:""}</div><div class="main">${body}</div>`;
d.addEventListener("change",e=>{const t=e.target,r=st(it,s);if(t.name===`${it.id}_${s}`)r.choice=t.value;else if(t.dataset.k==="note")r.note=t.value;
else{const ob=t.closest(".ob");if(ob){r.obs=r.obs||{};const x=r.obs[ob.dataset.o]=r.obs[ob.dataset.o]||{};if(t.name.endsWith("_v"))x.value=t.value;else if(t.name.endsWith("_s"))x.visibility=t.value;else if(t.dataset.f)x[t.dataset.f]=t.value}}
r.updated_at=new Date().toISOString();save();d.className="it"+(complete(it,s)?" done":"")});return d}
function render(){const L=document.getElementById("L");L.innerHTML="";const s=cur();hdr();if(!s){L.innerHTML="<p>全部阶段已完成并锁定，请导出 JSON。</p>";return}for(const it of D.items)L.appendChild(card(it,s))}
document.getElementById("who").value=S.annotator||"";
document.getElementById("lock").onclick=()=>{const s=cur();if(!s)return;if(!document.getElementById("who").value){alert("请先填写标注者");return}
const miss=D.items.filter(i=>!complete(i,s)).map(i=>i.id);if(miss.length){alert(`阶段 ${s} 还有 ${miss.length} 题未完成：${miss.slice(0,12).join(", ")}`);return}
if(!confirm(`锁定阶段 ${s}？锁定后不能修改。`))return;S.locks[s]=new Date().toISOString();S.log.push({stage:s,locked_at:S.locks[s],annotator:document.getElementById("who").value});save();render()};
document.getElementById("skip").onclick=()=>{const s=cur();if(s!=="D"&&s!=="E")return;if(!confirm(`跳过可选阶段 ${s}？`))return;S.skipped[s]=new Date().toISOString();S.log.push({stage:s,skipped_at:S.skipped[s]});save();render()};
document.getElementById("exp").onclick=()=>{const o={schema:"phase11a-visual-review/v1",mode:D.mode,page_manifest_sha256:D.manifest,annotator:document.getElementById("who").value,exported_at:new Date().toISOString(),locks:S.locks,skipped:S.skipped,log:S.log,items:S.items};
const b=new Blob([JSON.stringify(o,null,1)],{type:"application/json"});const x=document.createElement("a");x.href=URL.createObjectURL(b);x.download=`phase11a_visual_review_${D.mode.replace(":","_")}.json`;x.click()};
document.getElementById("imp").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);if(o.page_manifest_sha256!==D.manifest){alert("导入文件与本页面的题目清单不同，不能导入");return}
S={locks:o.locks||{},skipped:o.skipped||{},items:o.items||{},log:o.log||[],annotator:o.annotator||""};save();render()})};
const M=document.getElementById("modal"),MI=document.getElementById("mimg");let Z="fit";
function zoom(z){Z=z;if(z==="fit"){MI.style.width="";MI.style.maxWidth="98%";MI.style.maxHeight="calc(100vh - 60px)"}else{MI.style.maxWidth="none";MI.style.maxHeight="none";MI.style.width=(MI.naturalWidth*z)+"px"}}
document.addEventListener("click",e=>{if(e.target.tagName==="IMG"&&e.target.dataset.cap){MI.src=e.target.src;document.getElementById("mcap").textContent=e.target.dataset.cap;M.style.display="block";MI.onload=()=>zoom(Z)}});
document.querySelectorAll("#modal [data-z]").forEach(b=>b.onclick=()=>zoom(b.dataset.z==="fit"?"fit":+b.dataset.z));
document.getElementById("close").onclick=()=>M.style.display="none";document.addEventListener("keydown",e=>{if(e.key==="Escape")M.style.display="none"});render();
</script></body></html>"""


if __name__ == "__main__":
    sys.exit(main())
