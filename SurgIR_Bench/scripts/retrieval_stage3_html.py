#!/usr/bin/env python3
"""Local HTML of stage-3 intermediate results (evaluation side: reads ground truth to pick and label samples).

  python scripts/retrieval_stage3_html.py --dataset-root <UFG-SIC root> --out reports/retrieval_stage3_pipeline_dev_v2.html

For R11a/b, R12a/b, R13 and R14 (those that ran): one sample that improved, one that got worse and one that still fails
against R2, with the query images as the variant's encoder receives them (SigLIP2: plain resize to its input size;
DINOv3: padded square), the reference behind every top-5 score (rotated as encoded) or, for image-to-text, the KB texts
of each candidate type, the GT position and the rank change. Two audit sections follow: every reference image of the
"Volkmann Rake Retractor" type, and a seeded sample of part close-ups with their labels. The page embeds benchmark and
manufacturer images: keep it local (reports/ is git-ignored).
"""
from __future__ import annotations

import argparse
import base64
import glob
import html
import io
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.evaluation.ground_truth import load_ground_truth  # noqa: E402
from surgir_bench.evaluation.retrieval_diag_eval import gt_rank  # noqa: E402
from surgir_bench.retrieval import stage2  # noqa: E402
from surgir_bench.retrieval.encoders import pad_to_square  # noqa: E402

EXPS = ["R11a", "R11b", "R12a", "R12b", "R13", "R14"]
HUB = {"type:kelly_hemostatic_forceps", "type:crile_hemostatic_forceps"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag-dir", default="retrieval/diag_dev_v2")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"]))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--e4-kb", default="knowledge/e4_kb_v1")
    ap.add_argument("--part-sample", type=int, default=24)
    ap.add_argument("--out", default="reports/retrieval_stage3_pipeline_dev_v2.html")
    a = ap.parse_args()
    from PIL import Image
    from surgir_bench.evaluation.retrieval_diagnostics import gt_class_to_kb_type

    root, data, kb = resolve_path(a.diag_dir), resolve_path(a.dataset_root), resolve_path(a.kb_root)
    bench = resolve_path(a.benchmark_root)
    qs = {q["sample_id"]: q for q in read_jsonl(bench / "questions.jsonl")}
    run = [v for v in EXPS if (root / v / "rankings.jsonl").exists()]
    rows = {v: {r["sample_id"]: r for r in read_jsonl(root / v / "rankings.jsonl")} for v in ["R2", "R2-prov"] + run}
    cfgs = {v: read_json(root / v / "config.json") for v in run}
    if "R14" in cfgs:
        vis = cfgs["R14"]["spec"]["visual"]
        rows[vis] = {r["sample_id"]: r for r in read_jsonl(root / vis / "rankings.jsonl")}
    ids = sorted(rows["R2"])
    gt_all, _ = load_ground_truth(bench)
    gt = {s: gt_all[s] for s in ids}
    cmap = gt_class_to_kb_type(list(gt.values()), kb)
    gtt = {s: cmap[gt[s]["class_id"]] for s in ids}
    fdir = resolve_path(a.fineg_kb)
    descs = {d["type_id"]: d for d in read_jsonl(fdir / "descriptions.jsonl")}
    nm = lambda t: html.escape((descs.get(t) or {}).get("canonical_name", t))  # noqa: E731
    reps = read_jsonl(fdir / "representatives.jsonl")
    img_path = {r["image_id"]: fdir / r["file"] for r in reps}
    rk = {v: {s: gt_rank(rr[s]["ranking"], gtt[s]) for s in ids} for v, rr in rows.items()}
    base = rk["R2"]
    texts = read_json(root / "R13" / "type_texts.json")["texts"] if (root / "R13" / "type_texts.json").exists() else {}

    def b64(im, side):
        im = im.convert("RGB").copy()
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def as_encoded(im, enc):
        if enc == "siglip2":
            return im.convert("RGB").resize((384, 384), Image.BILINEAR)
        return pad_to_square(im).resize((448, 448), Image.BICUBIC)

    def open_img(p):
        with Image.open(p) as im:
            im.load()
            return im.copy()

    def query(s, view):
        meta = next(i for i in qs[s]["images"] if i["view"] == view)
        return open_img(data / meta["path"]).convert("RGB")

    cache = {}

    def ref(image_id, angle, enc):
        k = (image_id, angle, enc)
        if k not in cache:
            cache[k] = b64(as_encoded(stage2.rotate(open_img(img_path[image_id]), angle), enc), 120)
        return cache[k]

    def fig(src, cap, cls=""):
        return f"<figure class='{cls}'><img src='{src}'><figcaption>{cap}</figcaption></figure>"

    # per-angle SigLIP2 scores for rotation strips
    rot = None
    rq = sorted(glob.glob(str(root / "_cache/stage3/siglip2_refs_*.npz")))
    qq = sorted(glob.glob(str(root / "_cache/stage3/siglip2_q_topCam_*.npz")))
    if rq and qq:
        R = np.load(rq[0])["V"]
        n_ang = R.shape[0] // len(reps)
        rot = {"R": R.reshape(len(reps), n_ang, -1), "Q": np.load(qq[0])["V"], "pos": {r["image_id"]: i for i, r in enumerate(reps)}}
    dev_ids = read_json(bench / "splits/dev_v2_seed42.json")["sample_ids"]
    qpos = {s: i for i, s in enumerate(dev_ids)}

    def card(v, s, t, label):
        tag = " <span class='tag ok'>GT</span>" if t == gtt[s] else ""
        hub = " <span class='tag hub'>Kelly/Crile</span>" if t in HUB else ""
        cls = "card gt" if tag else ("card hub" if hub else "card")
        body = ""
        if v == "R13":
            ch = rows["R13"][s]["channels"]
            tt = texts.get(t, [])
            body = (f"<div class='cl'>俯视→文本 第 {ch['top_text'].index(t) + 1} 名 · 侧视→文本 第 {ch['side_text'].index(t) + 1} 名 · 共 {len(tt)} 条文本</div>"
                    + "".join(f"<div class='tx'>{html.escape(x['text'])}</div>" for x in tt[:4]))
        elif v == "R14":
            vis_v = cfgs["R14"]["spec"]["visual"]
            body = f"<div class='cl'>{vis_v} 第 {rows[vis_v][s]['ranking'].index(t) + 1} 名 · R13 第 {rows['R13'][s]['ranking'].index(t) + 1} 名</div>"
        else:
            enc = cfgs[v]["encoder"]["encoder"]
            p = rows[v][s]["provenance"][t]
            ang = p.get("top_angle", 0)
            body = "<div class='figs'>" + fig(ref(p["top_ref"], ang, enc), f"俯视匹配{f' · 旋转 {ang}°' if 'top_angle' in p else ''} · {p['top_score']:.3f}") \
                + fig(ref(p["side_ref"], 0, enc), f"侧视匹配 · {p['side_score']:.3f}") + "</div>"
        return f"<div class='{cls}'><div class='ch'><b>{label}</b> {nm(t)}{tag}{hub}</div>{body}</div>"

    def strip(s, image_id):
        if rot is None or image_id not in rot["pos"]:
            return ""
        q = rot["Q"][qpos[s]]
        cells = [fig(ref(image_id, ang, "siglip2"), f"{ang}° · {float(rot['R'][rot['pos'][image_id], k] @ q):.3f}") for k, ang in enumerate((0, 90, 180, 270)[:rot["R"].shape[1]])]
        return f"<div class='sl'>正确类型的最佳参考图在四个方向上与俯视图的 SigLIP2 余弦</div><div class='figs'>{''.join(cells)}</div>"

    def case(v, s, kind):
        enc = (cfgs[v].get("encoder") or {}).get("encoder") or "siglip2"
        ins = [fig(b64(query(s, "topCam"), 170), "输入 · 俯视图"), fig(b64(query(s, "sideView"), 170), "输入 · 侧视图")]
        if v == "R14":
            encd = ["<div class='note'>R14 只融合两个已有排名，不重新编码图像</div>"]
        else:
            encd = [fig(b64(as_encoded(query(s, vv), enc), 170), f"编码器输入 · {'俯视' if vv == 'topCam' else '侧视'} · "
                        + ("直接缩放到 384×384（SigLIP2 官方处理）" if enc == "siglip2" else "补方后缩放到 448"), "enc") for vv in ("topCam", "sideView")]
        r = rows[v][s]
        g = gtt[s]
        cards = [card(v, s, t, f"第 {k} 名") for k, t in enumerate(r["ranking"][:5], 1)]
        if rk[v][s] > 5:
            cards.append(card(v, s, g, f"正确类型 · 第 {rk[v][s]} 名"))
        if v == "R12b":
            cards.append(strip(s, r["provenance"][g]["top_ref"]))
        badge = {"up": ("ok", "改善"), "down": ("bad", "退化"), "fail": ("fail", "仍失败")}[kind]
        return (f"<div class='case'><div class='hd'><span class='badge {badge[0]}'>{badge[1]}</span><b>{html.escape(gt[s]['original_label'])}</b>"
                f" <span class='meta'><code>{s}</code> · GT {html.escape(gt[s]['L2'])}（{nm(g)}）· 本变体第 {rk[v][s]} 名，R2 第 {base[s]} 名（{base[s] - rk[v][s]:+d}）</span></div>"
                f"<div class='pipe'><div><div class='sl'>① 输入</div><div class='figs'>{''.join(ins)}</div></div>"
                f"<div><div class='sl'>② 编码器实际看到的图</div><div class='figs'>{''.join(encd)}</div></div></div>"
                f"<div class='sl'>③ 前 5 名候选</div><div class='cards'>{''.join(cards)}</div></div>")

    def pick(v):
        r = rk[v]
        up = sorted((s for s in ids if r[s] < base[s]), key=lambda s: (-(base[s] - r[s]), s))
        down = sorted((s for s in ids if r[s] > base[s]), key=lambda s: (-(r[s] - base[s]), s))
        fail = sorted((s for s in ids if r[s] > 20 and base[s] > 20), key=lambda s: (-r[s], s))
        out, seen = [], set()                       # one sample per duplicate group (identical image pairs in two trays)
        for k, x in (("up", up), ("down", down), ("fail", fail)):
            s_ = next((s for s in x if (gt[s].get("duplicate_group") or s) not in seen), None)
            if s_:
                seen.add(gt[s_].get("duplicate_group") or s_)
                out.append((k, s_))
        return out

    body = ["<h1>第三阶段检索：中间结果（dev_v2）</h1>",
            "<p class='lead'>每个实验展示相对 R2 改善最大、退化最大和两者都仍失败（排在 20 名以外）的样本。图片都是该编码器实际看到的样子："
            "SigLIP2 直接缩放到 384×384，DINOv3 补方到 448。绿框是正确类型，橙框是 Kelly/Crile。含测评图片和厂商目录图片，仅限本地查看。</p>"]
    blocked = [v for v in EXPS if (root / v / "config.json").exists() and read_json(root / v / "config.json").get("status") == "blocked"]
    if blocked:
        body.append("<p class='note'>未运行（缺少本地权重）：" + "、".join(blocked) + "</p>")
    for v in run:
        body.append(f"<h2>{v}</h2><div class='vd'>{html.escape(str(cfgs[v]['spec']))}</div>")
        if v == "R13":
            body.append("<p class='note'>文本按模板原样展示；送入 SigLIP2 前统一转小写（模型按小写文本训练）。"
                        "未转小写的首次运行（R13-v0）在知识库自身参考图上就接近随机，已作废并保留记录。</p>")
        body += [case(v, s, kind) for kind, s in pick(v)]

    # audit: Volkmann references (full gallery) and a sample of part close-ups
    g_rows = [r for r in read_jsonl(kb / "data/processed/vision/global_rows.jsonl") if r.get("type_ids") == ["type:volkmann_rake_retractor"]]
    figs = []
    for r in g_rows:
        im = open_img(kb / r["local_path"])
        if r.get("bbox_xyxy"):
            im = im.crop(tuple(int(round(x)) for x in r["bbox_xyxy"]))
        figs.append(fig(b64(im, 160), f"{'FineG 代表图 · ' if r['image_id'] in img_path else ''}{'实拍' if r['modality'] == 'photo' else '插图'}"))
    body.append("<h2>审计：Volkmann Rake Retractor 的全部参考图（901 张图库）</h2><p class='lead'>基准里的 Rake Retractor（3/4/6 齿、钝头）通过分类表别名映射到这个类型。"
                "看这些参考图是否都是多齿耙状拉钩。</p><div class='figs'>" + "".join(figs) + "</div>")
    parts = read_jsonl(resolve_path(a.e4_kb) / "part_refs.jsonl")
    sample = random.Random(0).sample(parts, min(a.part_sample, len(parts)))
    pf = [fig(b64(open_img(resolve_path(a.e4_kb) / p["file"]), 150), f"{nm(p['type_id'])}<br>部件：{', '.join(p.get('part_names') or [])} · "
              f"{'实拍' if p.get('modality') == 'photo' else '插图'}") for p in sample]
    body.append(f"<h2>审计：零件特写抽查（随机 {len(sample)} 张，种子 0）</h2><p class='lead'>看部件标签与图像内容是否一致、粒度是否合适。</p><div class='figs'>" + "".join(pf) + "</div>")
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>Stage 3 intermediate results</title><style>" + CSS
                   + "</style></head><body>" + "\n".join(body) + "</body></html>", encoding="utf-8")
    print(out, round(out.stat().st_size / 1e6, 2), "MB")
    return 0


CSS = """
body{font:13.5px/1.5 -apple-system,'PingFang SC','Helvetica Neue',sans-serif;color:#1d1d1f;background:#f5f5f4;margin:0;padding:26px 34px}
h1{font-size:21px;margin:0 0 6px}h2{font-size:17px;margin:30px 0 4px}.vd{color:#666;font-size:12px;margin-bottom:8px}.lead,.note{max-width:1180px}.note{color:#666}
.case{background:#fff;border-radius:10px;padding:12px 14px;margin:10px 0 16px;box-shadow:0 1px 2px rgba(0,0,0,.06)}
.hd{margin-bottom:8px}.meta{color:#555;font-size:12.5px}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:9px;margin-right:8px}
.badge.ok{background:#e5f4e4;color:#1e6b2a}.badge.bad{background:#fbebeb;color:#a32424}.badge.fail{background:#eee;color:#444}
.pipe{display:flex;gap:18px;margin-bottom:10px;flex-wrap:wrap}.sl{font-size:12px;color:#6b6b6b;margin:4px 0}.figs{display:flex;gap:8px;flex-wrap:wrap}
figure{margin:0;width:172px}figure img{display:block;border:1px solid #e3e3e0;border-radius:5px;max-width:170px}
.enc img{border:2px solid #7a8cff}figcaption{font-size:11.5px;color:#555;margin-top:3px}
.cards{display:flex;gap:10px;flex-wrap:wrap}.card{border:1px solid #e3e3e0;border-radius:8px;padding:7px;width:268px}
.card.gt{border:2px solid #2e8b3e}.card.hub{border:2px solid #e39a2d}.card figure{width:126px}.card figure img{max-width:120px}
.ch{font-size:12.5px;margin-bottom:4px}.cl{font-size:11.5px;color:#555;margin:2px 0 4px}.tx{font-size:11px;color:#333;border-left:2px solid #ddd;padding-left:5px;margin:2px 0}
.tag{font-size:11px;font-weight:600;padding:0 6px;border-radius:8px;margin-left:3px}.tag.ok{background:#e5f4e4;color:#1e6b2a}.tag.hub{background:#f9eeda;color:#8a5a12}
"""

if __name__ == "__main__":
    sys.exit(main())
