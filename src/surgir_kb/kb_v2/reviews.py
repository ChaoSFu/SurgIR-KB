"""Human review of KB v2: a prioritised queue (local HTML with a decision export), an append-only decision log with
history, the effect of decisions on later releases, and the spot-check summary used in the version comparison.

Priority (higher first) = risk + discriminative value:
  type mapping 100 | conflict 95 | alias 80 | direct contrast 60 (+20 when both instruments are mapped) |
  type-level fact 40 (+40 when its attribute separates the type from a same-family type, +10 macro/meso, +15 product
  scope, +15 pending_review, +10 veterinary or commercial source) | derived contrast using educational facts 55 |
  image association 30 (+30 when the image's type takes part in a separating attribute) | observation statement 35.
Only a person's exported decision changes review_status (to human_verified / rejected); nothing is set automatically.
"""
from __future__ import annotations

import html
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, read_jsonl, utc_now

LOG = PROJECT_ROOT / "data" / "kb_v2" / "reviews" / "review_log.jsonl"
COMMONS = PROJECT_ROOT / "data" / "kb_v2" / "commons" / "images.jsonl"
ERRORS = ("fact_error", "entity_mapping_error", "scope_error", "unsupported_derivation", "image_mismatch", "other")


def _latest() -> dict[str, dict]:
    out = {}
    for r in read_jsonl(LOG) if LOG.exists() else []:
        out[r["item_id"]] = r
    return out


def priority(rel_dir: Path) -> list[dict]:
    q = read_jsonl(rel_dir / "review_queue.jsonl")
    facts = {f["fact_id"]: f for f in read_jsonl(rel_dir / "educational_facts.jsonl")}
    con = read_jsonl(rel_dir / "contrastive_cards.jsonl")
    sep_attr = defaultdict(set)                     # type -> attributes that separate it from a same-family type
    for c in con:
        if c["contrast_origin"] == "derived":
            for x in c["distinguishing_attributes"]:
                for t in c["instrument_type_ids"]:
                    sep_attr[t].add(x["attribute"])
    cons = {c["contrast_id"]: c for c in con}
    imgs = {i["image_id"]: i for i in read_jsonl(rel_dir / "image_manifest.jsonl")} if (rel_dir / "image_manifest.jsonl").exists() else {}
    ents = {e["entity_id"]: e for e in read_jsonl(rel_dir / "entities.jsonl")}
    out = []
    for it in q:
        t, sc, ctx = it["item_type"], 0, {}
        if t == "type_mapping":
            sc = 100
        elif t == "conflict":
            sc = 95
        elif t == "alias":
            sc = 80
        elif t == "direct_contrast":
            c = cons.get(it["item_id"], {})
            sc = 60 + (20 if c.get("subject_type_ids") and c.get("compared_type_ids") else 0)
            ctx = {"quote": c.get("supporting_evidence"), "locator": c.get("source_locator"), "source": c.get("source_id")}
        elif t == "type_attribute_fact":
            f = facts.get(it["item_id"], {})
            ty = (f.get("instrument_type_ids") or [None])[0]
            sc = 40 + (40 if f.get("attribute") in sep_attr.get(ty, set()) else 0) + (10 if f.get("visual_granularity") in ("macro", "meso") else 0) \
                + (15 if f.get("attribute_scope") == "product_specific" else 0) + (15 if f.get("evidence_status") == "pending_review" else 0) \
                + (10 if f.get("source_domain") == "veterinary" or f.get("source_trust") == "commercial_or_aggregator" else 0)
            ctx = {"quote": f.get("supporting_evidence"), "locator": f.get("source_locator"), "source": f.get("source_id"),
                   "method": f.get("extraction_method"), "verifier": f.get("verifier_verdict")}
        elif t == "derived_contrast":
            sc = 55
        elif t == "image_association":
            im = imgs.get(it["item_id"], {})
            tys = {x for e in im.get("entity_ids") or [] for x in (ents.get(e, {}).get("type_ids") or [])}
            sc = 30 + (30 if any(sep_attr.get(x) for x in tys) else 0)
            ctx = {"caption": im.get("caption"), "licence": im.get("licence_status"), "source": im.get("source_id")}
        elif t == "observation_guidance":
            sc = 35
        out.append(dict(it, priority_score=sc, context=ctx))
    done = _latest()
    for x in out:
        x["latest_decision"] = done.get(x["item_id"], {}).get("decision")
    return sorted(out, key=lambda x: (x["latest_decision"] is not None, -x["priority_score"], x["item_type"], x["item_id"]))


def commons_items(path: Path | None = None) -> list[dict]:
    """Open-licence Commons images (all pending, none activated): the reviewer confirms the instrument type and the part.
    An accepted image is only marked reviewed in the log; activating it as a reference image stays a separate step."""
    path = path or COMMONS
    done = _latest()
    out = []
    for im in read_jsonl(path) if path.exists() else []:
        if not im.get("image_id"):
            continue
        sc = 30 + {"exact_name": 20, "taxonomy_rule": 10}.get(im.get("identity_confidence"), 0)
        out.append({"item_type": "commons_image", "item_id": im["image_id"], "priority_score": sc,
                    "detail": f"S13 {im.get('category')} -> {im.get('instrument_type')} ({im.get('identity_confidence')}); part: {im.get('part')}",
                    "context": {"licence": im.get("licence"), "author": im.get("author"), "file": im.get("source_url")},
                    "image_path": im.get("local_path"), "latest_decision": done.get(im["image_id"], {}).get("decision")})
    return out


def render_queue(rel_dir: Path, name: str, tax: dict, out: Path, max_items: int = 600) -> int:
    items = sorted(priority(rel_dir) + commons_items(),
                   key=lambda x: (x["latest_decision"] is not None, -x["priority_score"], x["item_type"], x["item_id"]))
    return render_items(items, name, out, max_items)


def render_items(items: list[dict], name: str, out: Path, max_items: int = 600, intro: str = "") -> int:
    """The review page for any list of items (item_id, item_type, priority_score, detail, context, image_path,
    latest_decision); decisions are exported as JSON for apply()."""
    e = html.escape
    rows = []
    for k, it in enumerate(items[:max_items]):
        c = it.get("context") or {}
        ev = "".join(f"<div class='m'>{e(str(a))}: {e(str(v))}</div>" for a, v in c.items() if v)
        if it.get("image_path"):                         # local file, relative to the report (both stay on this machine)
            src = Path(os.path.relpath(PROJECT_ROOT / it["image_path"], out.parent)).as_posix()
            ev += f"<div><img src='{e(src)}' style='max-width:260px;max-height:200px'></div>"
        rows.append(f"<tr data-id='{e(it['item_id'])}' data-type='{it['item_type']}'><td>{k + 1}</td><td>{it['priority_score']}</td><td>{it['item_type']}</td>"
                    f"<td>{e(it['detail'])}{ev}{'<div class=done>previous decision: ' + e(it['latest_decision']) + '</div>' if it['latest_decision'] else ''}</td>"
                    "<td><select class='d'><option value=''>-</option><option>accept</option><option>reject</option><option>correct</option></select>"
                    "<select class='c'><option value=''>error type</option>" + "".join(f"<option>{x}</option>" for x in ERRORS) + "</select>"
                    "<input class='n' placeholder='correction / note'></td></tr>")
    js = """function exportDecisions(){const rv=document.getElementById('rv').value.trim();if(!rv){alert('reviewer name required');return;}
const ds=[];document.querySelectorAll('tr[data-id]').forEach(tr=>{const d=tr.querySelector('.d').value;if(!d)return;
ds.push({item_id:tr.dataset.id,item_type:tr.dataset.type,decision:d,error_type:tr.querySelector('.c').value||null,note:tr.querySelector('.n').value||null});});
const blob=new Blob([JSON.stringify({release:'%s',reviewer:rv,decided_at:new Date().toISOString(),decisions:ds},null,1)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='kb_v2_review_decisions_%s.json';a.click();}""" % (name, name)
    counts = Counter(i["item_type"] for i in items)
    page = (f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>KB v2 review queue - {e(name)}</title><style>"
            "body{font:13px/1.45 -apple-system,'PingFang SC',sans-serif;margin:22px}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:3px 6px;vertical-align:top}"
            ".m{color:#666;font-size:11.5px}.done{color:#1e6b2a;font-size:11.5px}input.n{width:220px}</style></head><body>"
            f"<h1>KB 审核队列（{e(name)}）</h1>{intro}<p>按风险与判别价值排序；未审项在前。共 {len(items)} 项（显示前 {min(len(items), max_items)} 项）："
            f"{e(json.dumps(dict(counts), ensure_ascii=False))}。审核结果导出为 JSON 后运行 <code>python scripts/build_kb_v2.py --stage apply-reviews --file FILE</code>"
            "（追加到审核日志，保留历史）。本页包含来源原句，仅限本地使用。</p>"
            "审核人：<input id='rv'> <button onclick='exportDecisions()'>导出审核结果</button>"
            "<table><tr><th>#</th><th>优先级</th><th>类型</th><th>内容与证据</th><th>决定</th></tr>" + "".join(rows) + f"</table><script>{js}</script></body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return len(items)


def apply(path: Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if not str(d.get("reviewer") or "").strip():
        raise SystemExit("the decisions file has no reviewer")
    prev = _latest()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    n = Counter()
    with open(LOG, "a", encoding="utf-8") as fh:
        for x in d.get("decisions") or []:
            if x.get("decision") not in ("accept", "reject", "correct") or not x.get("item_id"):
                n["skipped_invalid"] += 1
                continue
            if x.get("error_type") and x["error_type"] not in ERRORS:
                x["error_type"] = "other"
            rec = {"item_id": x["item_id"], "item_type": x.get("item_type"), "decision": x["decision"], "error_type": x.get("error_type"),
                   "note": x.get("note"), "reviewer": d["reviewer"], "decided_at": d.get("decided_at") or utc_now(), "release": d.get("release"),
                   "applied_at": utc_now(), "previous": prev.get(x["item_id"], {}).get("decision")}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n[x["decision"]] += 1
    return dict(n)


def apply_to_bundle(bundle: dict) -> dict:
    """Latest human decisions: rejected facts / contrasts are dropped (they stay in the log), accepted ones are marked
    human_verified with reviewer and date. Nothing else changes review_status."""
    latest = _latest()
    if not latest:
        return bundle
    out = dict(bundle)
    for k in ("facts", "contrasts"):
        keep = []
        for x in bundle.get(k, []):
            i = x.get("fact_id") or x.get("contrast_id")
            dec = latest.get(i)
            if dec and dec["decision"] == "reject":
                continue
            if dec and dec["decision"] in ("accept", "correct"):
                x = dict(x, review_status="human_verified", reviewed_by=dec["reviewer"], reviewed_at=dec["decided_at"], review_note=dec.get("note"))
            keep.append(x)
        out[k] = keep
    return out


def summary() -> dict:
    latest = _latest()
    if not latest:
        return {"status": "no review decisions applied yet", "reviewed_items": 0}
    by = Counter((r.get("item_type"), r["decision"]) for r in latest.values())
    errs = Counter(r.get("error_type") for r in latest.values() if r["decision"] in ("reject", "correct") and r.get("error_type"))
    return {"reviewed_items": len(latest), "by_type_and_decision": {f"{a}:{b}": n for (a, b), n in sorted(by.items())}, "error_types": dict(errs),
            "reviewers": sorted({r["reviewer"] for r in latest.values()})}


def versions_markdown(res: dict) -> str:
    keys = [("types_with_visual_attributes", "有可用视觉属性的类型"), ("types_with_macro", "有宏观属性的类型"), ("types_with_meso", "有中等粒度属性的类型"),
            ("same_family_separable", "可区分的同家族类型对（/313）"), ("same_family_only_fine_or_micro", "只能靠细节/微观区分的对"),
            ("same_family_relative_morphology", "有相对形态差异的对"), ("direct_contrasts", "直接对比"), ("direct_contrasts_both_types_mapped", "直接对比（两侧均映射）"),
            ("attributes_with_observation_requirements", "有观测要求的属性"), ("source_supported_observation_statements", "来源原句的观测说明"),
            ("reviewable_reference_images", "可审核的参考图（已关联类型）")]
    vers = [k for k in res if k not in ("kb_v1", "human_spot_check", "commons_open_images")]
    L = ["# KB 版本对比（固定 94 类，不读取任何测评数据）", "", "“可靠”只计 KB v1 或 directly_supported 事实支持的取值；“全部”还包括待审核事实。", "",
         "| 指标 | KB v1 | " + " | ".join(f"{v}（可靠 / 全部）" for v in vers) + " |", "|---|---|" + "---|" * len(vers)]
    for k, lab in keys:
        cell = lambda x: "—" if x is None else x  # noqa: E731  (None: the metric does not apply to that version)
        L.append(f"| {lab} | {cell(res['kb_v1'].get(k))} | " + " | ".join(f"{cell(res[v]['reliable_values'].get(k))} / {cell(res[v]['all_values'].get(k))}" for v in vers) + " |")
    L += ["", f"* Wikimedia Commons 开放许可图片（待审核、未激活）：{res.get('commons_open_images', 0)}", "", "## 各来源的独立贡献（相对 KB v1 新增的取值）", ""]
    for v in vers:
        L.append(f"* {v}：" + "；".join(f"{s} 新增 {c.get('new_vs_v1', 0)}（直接支持 {c.get('directly_supported_values', 0)}）" for s, c in res[v]["source_contribution"].items()))
    L += ["", "## 人工抽查", "", "```", json.dumps(res.get("human_spot_check"), ensure_ascii=False, indent=1), "```"]
    return "\n".join(L) + "\n"
