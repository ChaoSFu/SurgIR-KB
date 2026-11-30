#!/usr/bin/env python3
"""Local HTML of stage-2 intermediate results (evaluation side: reads ground truth to pick and label samples).

  python scripts/retrieval_stage2_html.py --out reports/retrieval_stage2_pipeline_dev_v2.html

For R5, R6, R7, R8, R9a, R9b and R10 (when present): one sample that improved, one that got worse and one that still
fails against R2, each with the query images, what the encoder actually received (ROI box drawn), the reference behind
every top-5 type score (rotated as encoded, and all four orientations with their scores for rotation variants), the
GT position and the rank change; for candidate pools the source of every slot. Every number comes from the stored
rankings / pools and the cached vectors. The page embeds benchmark and manufacturer catalogue images: keep it local
(reports/ is git-ignored) and do not publish it.
"""
from __future__ import annotations

import argparse
import base64
import glob
import html
import io
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.retrieval_diag_eval import gt_rank  # noqa: E402
from surgir_bench.retrieval import stage2  # noqa: E402

EXPS = ["R5", "R6", "R7", "R8", "R9a", "R9b", "R10"]
HUB = {"type:kelly_hemostatic_forceps", "type:crile_hemostatic_forceps"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]), required=False)
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--query-vectors", default="retrieval/fineg_kb_v1__mean/query_vectors.npz")
    ap.add_argument("--out", default="reports/retrieval_stage2_pipeline_dev_v2.html")
    a = ap.parse_args()
    from PIL import Image, ImageDraw
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type
    from surgir_bench.retrieval.foreground import query_mask
    kb = resolve_path(a.kb_root)
    sys.path.insert(0, str(kb / "src"))
    from surgir_kb.vision.embed import pad_to_square

    root = resolve_path(a.diag_dir)
    data = resolve_path(a.dataset_root) if a.dataset_root else None
    bench = resolve_path(a.benchmark_root)
    qs = {q["sample_id"]: q for q in read_jsonl(bench / "questions.jsonl")}
    rows = {v: {r["sample_id"]: r for r in read_jsonl(root / v / "rankings.jsonl")} for v in ["R2", "R2-prov"] + EXPS if (root / v / "rankings.jsonl").exists()}
    pools = {v: {r["sample_id"]: r for r in read_jsonl(root / v / "pools.jsonl")} for v in EXPS if (root / v / "pools.jsonl").exists()}
    cfgs = {v: read_json(root / v / "config.json") for v in set(rows) | set(pools)}
    ids = sorted(rows["R2"])
    gt_all, _ = load_ground_truth(bench)
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt.values()), kb)
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    fkb_root = resolve_path(a.fineg_kb)
    descs = {d["type_id"]: d for d in read_jsonl(fkb_root / "descriptions.jsonl")}
    nm = lambda t: html.escape((descs.get(t) or {}).get("canonical_name", t))  # noqa: E731
    reps = read_jsonl(fkb_root / "representatives.jsonl")
    img_src = {r["image_id"]: (fkb_root / r["file"], None, r.get("modality")) for r in reps}
    for r in read_jsonl(kb / "data/processed/vision/global_rows.jsonl"):
        img_src.setdefault(r["image_id"], (kb / r["local_path"], r.get("bbox_xyxy"), r.get("modality")))
    rk = {v: {s: gt_rank(rr[s]["ranking"], gtt[s]) for s in ids} for v, rr in rows.items()}
    base = rk["R2"]

    # rotation scores per angle (from the cached rotation features and the cached query vectors)
    rot = {}
    for f in glob.glob(str(root / "_cache/rot_fineg_*.npz")):
        V = np.load(f)["V"]
        index = read_jsonl(Path(f.replace(".npz", "_index.jsonl")))
        z = np.load(resolve_path(a.query_vectors))
        qpos = {str(s): i for i, s in enumerate(z["sample_ids"])}
        rot = {"V": V, "index": index, "qtop": z["topCam"], "qpos": qpos, "by_ref": {}}
        for k, r in enumerate(index):
            rot["by_ref"].setdefault(r["original_image_id"], {})[r["rotation_angle"]] = k
    roi_info = {}
    for f in glob.glob(str(root / "_cache/roi_*.json")):
        roi_info = read_json(Path(f))["boxes"]

    def b64(im, side):
        im = im.convert("RGB").copy()
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    cache = {}

    def ref_image(image_id, angle=0):
        k = (image_id, angle)
        if k not in cache:
            path, box, _ = img_src[image_id]
            with Image.open(path) as im:
                im.load()
                im = im.copy()
            if box:
                im = im.crop(tuple(int(round(x)) for x in box))
            cache[k] = b64(pad_to_square(stage2.rotate(im, angle)).resize((448, 448)), 120)
        return cache[k]

    def query(s, view):
        meta = next(i for i in qs[s]["images"] if i["view"] == view)
        with Image.open(data / meta["path"]) as im:
            im.load()
            return im.convert("RGB")

    def fig(src, cap, cls=""):
        return f"<figure class='{cls}'><img src='{src}'><figcaption>{cap}</figcaption></figure>"

    def card(v, s, t, label, source=None):
        src_rows = rows[v] if v in rows and rows[v][s].get("provenance") else rows["R2-prov"]
        pv = src_rows[s]["provenance"][t]
        figs = []
        if "top_angle" in pv:
            figs.append(fig(ref_image(pv["top_ref"], pv["top_angle"]), f"俯视匹配 · 旋转 {pv['top_angle']}° · {pv['top_score']:.3f}"
                            f"<br>不旋转时最佳 {pv['top_score_0deg']:.3f}"))
        else:
            figs.append(fig(ref_image(pv["top_ref"]), f"俯视匹配（{'实拍' if img_src[pv['top_ref']][2] == 'photo' else '插图'}）· {pv['top_score']:.3f}"))
        figs.append(fig(ref_image(pv["side_ref"]), f"侧视匹配 · {pv['side_score']:.3f}"))
        tag = " <span class='tag ok'>GT</span>" if t == gtt[s] else ""
        hub = " <span class='tag hub'>Kelly/Crile</span>" if t in HUB else ""
        src = f" <span class='tag src'>{source}</span>" if source else ""
        cls = "card gt" if tag else ("card hub" if hub else "card")
        return f"<div class='{cls}'><div class='ch'><b>{label}</b> {nm(t)}{tag}{hub}{src}</div><div class='figs'>{''.join(figs)}</div></div>"

    def rot_strip(s, image_id, title):
        if not rot or s not in rot["qpos"] or image_id not in rot["by_ref"]:
            return ""
        q = rot["qtop"][rot["qpos"][s]]
        cells = []
        for ang, k in sorted(rot["by_ref"][image_id].items()):
            cells.append(fig(ref_image(image_id, ang), f"{ang}° · {float(rot['V'][k] @ q):.3f}"))
        return f"<div class='sl'>{title}：同一张参考图四个方向与俯视图的余弦</div><div class='figs'>{''.join(cells)}</div>"

    def case(v, s, kind):
        spec = cfgs[v]["spec"]
        roi_on = spec.get("top_input") == "roi"
        ins = [fig(b64(query(s, "topCam"), 170), "输入 · 俯视图"), fig(b64(query(s, "sideView"), 170), "输入 · 侧视图")]
        top = query(s, "topCam")
        enc = []
        if roi_on and s in roi_info:
            info = roi_info[s]
            drawn = top.copy()
            if info.get("box"):
                ImageDraw.Draw(drawn).rectangle(info["box"], outline=(255, 40, 40), width=10)
            crop, _ = stage2.safe_roi(top, query_mask(top, "topCam"), holder=stage2.holder_mask(top), **{k: cfgs[v]["settings"]["roi"][k] for k in ("margin", "min_area", "max_area")})
            enc.append(fig(b64(drawn, 170), f"ROI 框 {info.get('box')}（{info['status']}）"))
            enc.append(fig(b64(pad_to_square(crop).resize((448, 448)), 170), "编码器输入 · 俯视 ROI → 补方 448", "enc"))
        else:
            enc.append(fig(b64(pad_to_square(top).resize((448, 448)), 170), "编码器输入 · 俯视原图 → 448", "enc"))
        enc.append(fig(b64(pad_to_square(query(s, "sideView")).resize((448, 448)), 170), "编码器输入 · 侧视原图 → 448", "enc"))
        g = gtt[s]
        if v in pools:
            p = pools[v][s]
            cards = [card("R2-prov", s, x["type_id"], f"候选 {k}", {"visual": "视觉", "visual_fill": "视觉补足", "e1_type": "E1 类型",
                                                                  "e1_family": "E1 家族"}[x["source"]]) for k, x in enumerate(p["pool"], 1)]
            hit = any(x["type_id"] == g for x in p["pool"])
            e1 = p["e1"]
            meta = (f"E1 回答 L1 “{html.escape(str(e1['L1']))}”，L2 “{html.escape(str(e1['L2']))}” → 知识库类型 {nm(e1['type']) if e1['type'] else '无法映射'}"
                    f"（{e1['type_how']}），家族 {html.escape(str(e1['family']))}（{e1['family_how']}）· GT {'在' if hit else '不在'}候选池中；R2 第 {base[s]} 名")
            if not hit:
                cards.append(card("R2-prov", s, g, f"正确类型 · R2 第 {base[s]} 名"))
        else:
            r = rows[v][s]
            cards = [card(v, s, t, f"第 {k} 名") for k, t in enumerate(r["ranking"][:5], 1)]
            if rk[v][s] > 5:
                cards.append(card(v, s, g, f"正确类型 · 第 {rk[v][s]} 名"))
            meta = f"本变体第 {rk[v][s]} 名，R2 第 {base[s]} 名（{base[s] - rk[v][s]:+d}）"
            if spec.get("rotation"):
                pv = r["provenance"]
                cards.append(rot_strip(s, pv[g]["top_ref"], "正确类型的最佳参考图"))
                if r["ranking"][0] != g:
                    cards.append(rot_strip(s, pv[r["ranking"][0]]["top_ref"], "第 1 名的最佳参考图"))
        badge = {"up": ("ok", "改善"), "down": ("bad", "退化"), "fail": ("fail", "仍失败")}[kind]
        return (f"<div class='case'><div class='hd'><span class='badge {badge[0]}'>{badge[1]}</span><b>{html.escape(gt[s]['original_label'])}</b>"
                f" <span class='meta'><code>{s}</code> · GT {html.escape(gt[s]['L2'])}（{nm(g)}）· {meta}</span></div>"
                f"<div class='pipe'><div class='stage'><div class='sl'>① 输入</div><div class='figs'>{''.join(ins)}</div></div>"
                f"<div class='stage'><div class='sl'>② 编码器实际看到的图</div><div class='figs'>{''.join(enc)}</div></div></div>"
                f"<div class='sl'>③ 候选及其匹配的参考图（参考图均为编码器看到的样子）</div><div class='cards'>{''.join(cards)}</div></div>")

    def pick(v):
        if v in pools:
            inp = {s: gtt[s] in [x["type_id"] for x in pools[v][s]["pool"]] for s in ids}
            b5 = {s: bool(base[s] and base[s] <= 5) for s in ids}
            up = sorted((s for s in ids if inp[s] and not b5[s]), key=lambda s: (-base[s], s))
            down = sorted((s for s in ids if b5[s] and not inp[s]), key=lambda s: (base[s], s))
            fail = sorted((s for s in ids if not inp[s] and not b5[s]), key=lambda s: (base[s], s))
        else:
            r = rk[v]
            up = sorted((s for s in ids if r[s] < base[s]), key=lambda s: (-(base[s] - r[s]), s))
            down = sorted((s for s in ids if r[s] > base[s]), key=lambda s: (-(r[s] - base[s]), s))
            fail = sorted((s for s in ids if r[s] > 20 and base[s] > 20), key=lambda s: (-r[s], s))
        return [(k, x[0]) for k, x in (("up", up), ("down", down), ("fail", fail)) if x]

    css = CSS
    body = ["<h1>第二阶段检索：中间结果（dev_v2）</h1>",
            "<p class='lead'>每个实验展示相对 R2 改善最大、退化最大、以及两者都仍失败（排名在 20 名以外）的样本。所有分数都来自保存的排名和缓存向量；"
            "参考图都是编码器实际看到的样子（补方到 448，旋转实验按最佳方向旋转）。绿框是正确类型，橙框是 Kelly/Crile。图中含测评图片和厂商目录图片，仅限本地查看。</p>"]
    for v in EXPS:
        if v not in rows and v not in pools:
            continue
        body.append(f"<h2>{v}</h2><div class='vd'>{html.escape(str(cfgs[v]['spec']))}</div>")
        for kind, s in pick(v):
            body.append(case(v, s, kind))
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>Stage 2 intermediate results</title><style>" + css
                   + "</style></head><body>" + "\n".join(body) + "</body></html>", encoding="utf-8")
    print(out, round(out.stat().st_size / 1e6, 2), "MB")
    return 0


CSS = """
body{font:13.5px/1.5 -apple-system,'PingFang SC','Helvetica Neue',sans-serif;color:#1d1d1f;background:#f5f5f4;margin:0;padding:26px 34px}
h1{font-size:21px;margin:0 0 6px}h2{font-size:17px;margin:30px 0 4px}.vd{color:#666;font-size:12px;margin-bottom:8px}.lead{max-width:1180px}
.case{background:#fff;border-radius:10px;padding:12px 14px;margin:10px 0 16px;box-shadow:0 1px 2px rgba(0,0,0,.06)}
.hd{margin-bottom:8px}.meta{color:#555;font-size:12.5px}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:9px;margin-right:8px}
.badge.ok{background:#e5f4e4;color:#1e6b2a}.badge.bad{background:#fbebeb;color:#a32424}.badge.fail{background:#eee;color:#444}
.pipe{display:flex;gap:18px;margin-bottom:10px;flex-wrap:wrap}.sl{font-size:12px;color:#6b6b6b;margin:4px 0}.figs{display:flex;gap:8px;flex-wrap:wrap}
figure{margin:0;width:172px}figure img{display:block;border:1px solid #e3e3e0;border-radius:5px;max-width:170px}
.enc img{border:2px solid #7a8cff}figcaption{font-size:11.5px;color:#555;margin-top:3px}
.cards{display:flex;gap:10px;flex-wrap:wrap}.card{border:1px solid #e3e3e0;border-radius:8px;padding:7px;width:268px}
.card.gt{border:2px solid #2e8b3e}.card.hub{border:2px solid #e39a2d}.card figure{width:126px}.card figure img{max-width:120px}
.ch{font-size:12.5px;margin-bottom:4px}.tag{font-size:11px;font-weight:600;padding:0 6px;border-radius:8px;margin-left:3px}
.tag.ok{background:#e5f4e4;color:#1e6b2a}.tag.hub{background:#f9eeda;color:#8a5a12}.tag.src{background:#e7f1fb;color:#1d4f86}
"""

if __name__ == "__main__":
    sys.exit(main())
