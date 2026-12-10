#!/usr/bin/env python3
"""Phase 10A+ local case page (protocol section 15): reports/phase10aplus_cases.html. LOCAL ONLY - it embeds benchmark and
vendor images, so it is git-ignored, never committed and never sent to any external service.

Fixed sampling: per category the first `cases_per_category` records by sha256(sample_id). Categories: R14 wrong / A05
right, R14 right / A05 wrong, both right, both wrong, hemostatic failures (A05 wrong), foreground-unreliable or
lowest-foreground topCam images (label-free), hubness (local top-1 = the most frequent local top-1 type).
Per case: the query views, P00-P03 inputs with the patch grid and foreground shares, rankings, representative
references of the GT type and of the strongest competitor, mutual nearest-neighbour correspondences, the long axis,
the candidate-contrast map (red: supports A, blue: supports B, grey: |d| below the 50th percentile) and ranking changes.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import read_json, resolve_path  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import mutual_matching as MM  # noqa: E402
from surgir_bench.local_visual_matching import preprocessing as PP  # noqa: E402
from surgir_bench.retrieval import stage2  # noqa: E402

import phase10aplus_engine as ENG  # noqa: E402

SIZE = 384
THUMB = 220


def b64(im: Image.Image, w: int = THUMB) -> str:
    im = im.convert("RGB")
    h = max(1, int(round(im.height * w / im.width)))
    buf = io.BytesIO()
    im.resize((w, h), Image.BILINEAR).save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def model_view(im: Image.Image, pl: dict) -> Image.Image:
    """The model input as an image (PIL resize for display; the run used the processor's resize)."""
    x0, y0, x1, y1 = pl["box"]
    src = im.convert("RGB").crop((x0, y0, x1, y1))
    h2, w2 = pl["resize"]
    canvas = Image.new("RGB", (SIZE, SIZE), tuple(int(255 * c) for c in PP.border_median(src)))
    canvas.paste(src.resize((w2, h2), Image.BILINEAR), (pl["offset"][1], pl["offset"][0]))
    return canvas


def overlay(base: Image.Image, values: np.ndarray, cmap: str = "fg", valid: np.ndarray | None = None, grid: bool = True) -> Image.Image:
    im = base.convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for k, v in enumerate(values):
        r, c = divmod(k, 24)
        box = (c * 16, r * 16, c * 16 + 15, r * 16 + 15)
        if valid is not None and valid[k] <= 0:
            d.rectangle(box, fill=(0, 0, 0, 120))
            continue
        if cmap == "fg":
            d.rectangle(box, fill=(255, 200, 0, int(150 * min(1.0, max(0.0, v)))))
        elif cmap == "div":
            if v > 0:
                d.rectangle(box, fill=(220, 40, 40, int(170 * min(1.0, v))))
            elif v < 0:
                d.rectangle(box, fill=(40, 90, 220, int(170 * min(1.0, -v))))
            else:
                d.rectangle(box, fill=(128, 128, 128, 90))
        elif cmap == "axis":
            d.rectangle(box, fill=(int(255 * v), 60, int(255 * (1 - v)), 110))
        if grid:
            d.rectangle(box, outline=(255, 255, 255, 40))
    return Image.alpha_composite(im, ov).convert("RGB")


def correspondence_image(qimg: Image.Image, rimg: Image.Image, pairs: list[tuple[int, int]], sims: np.ndarray, k: int = 25) -> Image.Image:
    W = Image.new("RGB", (SIZE * 2 + 10, SIZE), (255, 255, 255))
    W.paste(qimg, (0, 0))
    W.paste(rimg, (SIZE + 10, 0))
    d = ImageDraw.Draw(W)
    top = sorted(pairs, key=lambda p: -sims[p[0]])[:k]
    for i, j in top:
        (ri, ci), (rj, cj) = divmod(i, 24), divmod(j, 24)
        a = (ci * 16 + 8, ri * 16 + 8)
        b = (SIZE + 10 + cj * 16 + 8, rj * 16 + 8)
        d.line([a, b], fill=(0, 200, 80), width=1)
        d.ellipse([a[0] - 2, a[1] - 2, a[0] + 2, a[1] + 2], fill=(0, 200, 80))
        d.ellipse([b[0] - 2, b[1] - 2, b[0] + 2, b[1] + 2], fill=(0, 200, 80))
    return W


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--kb-root", default="..")
    a = ap.parse_args()
    c = ENG.Ctx(a)
    R = read_json(resolve_path("reports") / "phase10aplus_eval.json")
    sel = R["selection"]
    ps = R["per_sample"]
    info = {p: ENG.load_prep(c, p, tokens=False) for p in ("P00", "P01", "P02", "P03") if (c.out / f"prep_{p}" / "info.npz").exists()}
    P00 = ENG.load_prep(c, "P00")
    fz = c.frozen()
    reps = read_json(c.out / "cclm_representatives.json")
    gtl = {s: {"type": v["gt_type"], "L1": v["gt_L1"]} for s, v in R["case_labels"].items()}
    k = int(c.cfg["cases_per_category"])
    order = sorted(c.ids, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    chain_local = next((st for st in ("A03", "A02", "A01") if sel["chain"].get(st, {}).get("kept") is True), "L04")
    loc_rk = {r["sample_id"]: r["ranking"] for r in ENG.read_jsonl(c.out / "rankings" / f"{chain_local}.jsonl")}
    a05 = ps["A05"]
    cats = {"R14 错 / A05 对": [s for s in order if a05[s]["pred"] == gtl[s]["type"] and ps["L00"][s]["pred"] != gtl[s]["type"]],
            "R14 对 / A05 错": [s for s in order if a05[s]["pred"] != gtl[s]["type"] and ps["L00"][s]["pred"] == gtl[s]["type"]],
            "两者都对": [s for s in order if a05[s]["pred"] == gtl[s]["type"] and ps["L00"][s]["pred"] == gtl[s]["type"]],
            "两者都错": [s for s in order if a05[s]["pred"] != gtl[s]["type"] and ps["L00"][s]["pred"] != gtl[s]["type"]],
            "止血钳失败（A05 错）": [s for s in order if s in set(R["subset_ids"]["hemostatic_forceps_kb_family"]) and a05[s]["pred"] != gtl[s]["type"]]}
    qmeta = info["P00"]["info"]["queries"]
    fg_rank = sorted(range(len(c.ids)), key=lambda i: (qmeta[c.top_rows[i]]["fg_reason"] == "ok", qmeta[c.top_rows[i]]["mask_pixel_share_source"]))
    cats["前景不可靠或前景最少（无标签）"] = [c.ids[i] for i in fg_rank]
    top1 = Counter(loc_rk[s][0] for s in c.ids)
    hub_t = top1.most_common(1)[0][0]
    cats[f"hubness（局部 Top-1 = {hub_t}）"] = [s for s in order if loc_rk[s][0] == hub_t]
    ev_of = R["eval_type_of"]
    col_of = lambda rr, ang: rr * c.n_ang + c.angles.index(ang)  # noqa: E731
    cards = []
    for cat, sids in cats.items():
        cards.append(f"<h2>{html.escape(cat)}（共 {len(sids)} 条，展示 {min(k, len(sids))}）</h2>")
        for s in sids[:k]:
            i = c.ids.index(s)
            tq, sq = c.top_rows[i], c.side_rows[i]
            qt = IN.load_query_image(c.data_root, c.qimgs[tq])
            qs = IN.load_query_image(c.data_root, c.qimgs[sq])
            parts = [f"<div class='card'><h3>{html.escape(s)} · GT {html.escape(gtl[s]['type'])}</h3>",
                     f"<div class='row'><figure><img src='{b64(qt)}'><figcaption>topCam</figcaption></figure>"
                     f"<figure><img src='{b64(qs)}'><figcaption>sideView</figcaption></figure>"]
            m = PP.source_mask(qt, "query", "topCam")
            for p in info:
                pl = PP.plan(qt, p, m, "query", c.cfg["preprocessing"]["safe_roi"], SIZE)
                v, f = PP.patch_fractions(pl, m, 24, 16)
                parts.append(f"<figure><img src='{b64(overlay(model_view(qt, pl), f, 'fg', v))}'><figcaption>{p} 输入 + 前景比例（{pl['crop_status'][:12]}）</figcaption></figure>")
            parts.append("</div>")

            def top5(rk):
                return " → ".join(("<b>" if ev_of.get(t, t) == gtl[s]["type"] else "") + html.escape(t.replace("type:", "")) +
                                  ("</b>" if ev_of.get(t, t) == gtl[s]["type"] else "") for t in rk[:5])
            rows = []
            for n, lab in (("L00", "R14"), ("L03", "Global I2I"), ("L04", "Uniform"), ("L05", "Foreground"), (chain_local, "链条局部"), ("C00-F", "L08-F"), ("A05", "A05")):
                rk = {r["sample_id"]: r["ranking"] for r in ENG.read_jsonl(c.out / "rankings" / f"{ENG.fname(n)}.jsonl")}[s]
                rows.append(f"<tr><td>{lab}</td><td>{top5(rk)}</td></tr>")
            parts.append("<table>" + "".join(rows) + "</table>")
            # GT type vs strongest competitor (R14 top-1 if wrong, else R14 top-2)
            head = fz["R14"][s][:10]
            gtk = next((t for t in head if ev_of.get(t, t) == gtl[s]["type"]), None)
            comp = head[0] if ev_of.get(head[0], head[0]) != gtl[s]["type"] else head[1]
            if gtk is not None:
                rep = reps[s]["R14"]["top"]
                ca, cb = rep["rep"][head.index(gtk)], rep["rep"][head.index(comp)]
                Q = P00["Qtok"][tq]
                imgs = []
                for col, lab in ((ca, f"GT 代表图 {gtk}"), (cb, f"竞争者代表图 {comp}")):
                    rr, ai = divmod(col, c.n_ang)
                    rim = stage2.rotate(IN.load_reference(c.assets["fkb"], c.reps[rr]), c.angles[ai])
                    pl = PP.plan(rim, "P00", np.zeros((rim.height, rim.width), bool), "reference", c.cfg["preprocessing"]["safe_roi"], SIZE)
                    imgs.append((model_view(rim, pl), col, lab))
                qv = model_view(qt, PP.plan(qt, "P00", m, "query", c.cfg["preprocessing"]["safe_roi"], SIZE))
                Aa = Q @ P00["Ptok"][ca].T
                Ab = Q @ P00["Ptok"][cb].T
                mu = MM.mutual_score(Aa, Aa, np.ones(576), np.ones(576, bool), np.ones(576), np.ones(576, bool))
                d = Aa.max(1) - Ab.max(1)
                thr = np.percentile(np.abs(d), 50)
                dd = np.where(np.abs(d) < thr, 0.0, d / max(np.abs(d).max(), 1e-9))
                uq = info["P00"]["q"]["u"][tq]
                parts.append("<div class='row'>")
                parts.append(f"<figure><img src='{b64(correspondence_image(qv, imgs[0][0], mu['pairs'], Aa.max(1)), 2 * THUMB)}'><figcaption>互最近邻（前 25 对）：查询 ↔ GT 代表图；覆盖率 {mu['coverage']:.2f}</figcaption></figure>")
                parts.append(f"<figure><img src='{b64(overlay(qv, dd, 'div'))}'><figcaption>候选对比 d_i(GT, 竞争者)：红 = 支持 GT，蓝 = 支持竞争者，灰 = 无区分</figcaption></figure>")
                axis_ok = bool(info["P00"]["q"]["geo"][tq])
                parts.append(f"<figure><img src='{b64(overlay(qv, uq, 'axis') if axis_ok else qv)}'><figcaption>长轴坐标 u（{'可靠' if axis_ok else '不可靠，几何回退'}）</figcaption></figure>")
                for im_, col, lab in imgs:
                    parts.append(f"<figure><img src='{b64(im_)}'><figcaption>{html.escape(lab)}</figcaption></figure>")
                parts.append("</div>")
            parts.append("</div>")
            cards.append("".join(parts))
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 10A+ cases (local only)</title><style>"
            "body{font-family:sans-serif;margin:16px}.card{border:1px solid #ccc;padding:8px;margin:10px 0}.row{display:flex;flex-wrap:wrap;gap:6px}"
            "figure{margin:0;width:auto}figcaption{font-size:11px;max-width:440px}table{font-size:12px}td{padding:2px 6px}</style></head><body>"
            "<h1>Phase 10A+ 案例（仅本地；含 benchmark 与厂商图像，不提交、不外发）</h1>"
            "<p>development-set exploratory evidence。Patch 相似度、候选差值与长轴位置都不是器械部件识别。抽样规则固定（sha256(sample_id) 排序），包含失败案例。</p>"
            + "".join(cards) + "</body></html>")
    out = resolve_path("reports") / "phase10aplus_cases.html"
    out.write_text(page)
    print(out, sum(1 for x in cards if x.startswith("<div")), "cards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
