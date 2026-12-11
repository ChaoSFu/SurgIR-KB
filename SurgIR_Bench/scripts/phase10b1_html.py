#!/usr/bin/env python3
"""Phase 10B.1 local HTML pages (never committed: they embed benchmark / vendor images; reports/ is git-ignored).

  python scripts/phase10b1_html.py loc      # reports/phase10b1_localization_audit.html (label-free engineering audit)
  python scripts/phase10b1_html.py cases    # reports/phase10b1_single_view_cases.html (after eval_phase10b1.py full)

Fixed sampling (protocol 5.3 / 6.3): random (seed 0), elongated ROI, small foreground, high reflection, fallback, largest
disagreement between methods - computed from label-free numbers only.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b1_common as PC  # noqa: E402

from surgir_bench.common import read_json, resolve_path  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching.localization import diagnostics as LD  # noqa: E402

COLORS = {"R01": (160, 160, 160), "R02": (255, 165, 0), "R03": (0, 200, 0), "R04": (0, 160, 255), "R05": (230, 0, 230)}
METHODS = ("R01", "R02", "R03", "R04", "R05")
THUMB = 300


def b64(im: Image.Image, side: int = THUMB) -> str:
    im = im.convert("RGB")
    s = side / float(max(im.size))
    if s < 1:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay(im: Image.Image, boxes: dict) -> Image.Image:
    o = im.convert("RGB").copy()
    d = ImageDraw.Draw(o)
    w = max(2, round(max(o.size) / 200))
    for m, b in boxes.items():
        d.rectangle(b, outline=COLORS.get(m, (255, 0, 0)), width=w)
    return o


def mask_overlay(im: Image.Image, mask: np.ndarray | None) -> Image.Image | None:
    if mask is None:
        return None
    m = Image.fromarray(mask.astype(np.uint8) * 255).resize(im.size, Image.Resampling.NEAREST)
    base = im.convert("RGB")
    red = Image.new("RGB", im.size, (255, 0, 0))
    return Image.composite(Image.blend(base, red, 0.45), base, m)


def load_locs(c: PC.Ctx) -> dict:
    out = {}
    for m in METHODS:
        p = c.out / "loc" / f"{m}_queries.json"
        if p.exists():
            out[m] = read_json(p)["results"]
    return out


def masks_of(c: PC.Ctx, m: str):
    p = c.out / "loc" / f"{m}_query_masks.npz"
    return np.load(p) if p.exists() else None


def loc_page(a) -> int:
    c = PC.Ctx(a)
    L = load_locs(c)
    n = len(c.qimgs)
    rng = np.random.default_rng(0)
    pick: dict[str, list[int]] = {"随机样本（seed 0）": sorted(rng.choice(n, 8, replace=False).tolist())}
    r3 = L.get("R03")
    if r3:
        asp = [max(r["roi_w"] / r["roi_h"], r["roi_h"] / r["roi_w"]) if not r["fallback"] else 0 for r in r3]
        pick["细长 ROI（R03 长宽比最大）"] = list(np.argsort(asp)[::-1][:4])
        share = [r["quality_diagnostics"].get("mask_share", 1.0) or 1.0 for r in r3]
        pick["小前景（R03 mask 占比最小）"] = list(np.argsort(share)[:4])
    refl = []
    for i, m in enumerate(c.qimgs):
        x = np.asarray(IN.load_query_image(c.data_root, m).convert("L").resize((128, 128)))
        refl.append(float((x > 235).mean()))
    pick["高反光（近白像素最多）"] = list(np.argsort(refl)[::-1][:4])
    fb = [i for i in range(n) if any(L[m][i]["fallback"] for m in ("R03", "R04", "R05") if m in L)]
    pick["自动回退（R03 / R04 / R05 任一）"] = fb[:: max(1, len(fb) // 6)][:6]
    dis = []
    for i in range(n):
        bs = [L[m][i]["bbox_xyxy"] for m in ("R02", "R03", "R04", "R05") if m in L]
        dis.append(min(LD.iou(x, y) for j, x in enumerate(bs) for y in bs[j + 1:]) if len(bs) > 1 else 1.0)
    pick["方法间差异最大（最小两两 IoU）"] = list(np.argsort(dis)[:6])
    MK = {m: masks_of(c, m) for m in ("R03", "R04", "R05")}
    parts = ["<!doctype html><meta charset='utf-8'><title>Phase 10B.1 localization audit</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:20px;max-width:1500px}figure{display:inline-block;margin:4px;vertical-align:top;font-size:12px}"
             "img{border:1px solid #ccc}h2{margin-top:28px}.k{display:inline-block;width:12px;height:12px;margin-right:4px}</style>",
             "<h1>Phase 10B.1 定位审计（本地页面，不提交）</h1>",
             "<p><b>Localization quality is assessed using engineering diagnostics, not annotated segmentation ground truth.</b> "
             "图像只在本机查看；页面未发送给任何外部服务；Agent 未查看图像。抽样规则固定，只用无标签数值。</p><p>" +
             " ".join(f"<span class='k' style='background:rgb{COLORS[m]}'></span>{m}" for m in METHODS) + "</p>"]
    for cat, idx in pick.items():
        parts.append(f"<h2>{html.escape(cat)}</h2>")
        for i in idx:
            i = int(i)
            m = c.qimgs[i]
            im = IN.load_query_image(c.data_root, m)
            boxes = {k: L[k][i]["bbox_xyxy"] for k in METHODS if k in L}
            parts.append(f"<div><p><b>{html.escape(c.image_id(i))}</b></p>")
            parts.append(f"<figure><img src='{b64(overlay(im, boxes))}'><figcaption>原图 + 全部 ROI</figcaption></figure>")
            for k in METHODS:
                if k not in L:
                    continue
                r = L[k][i]
                cap = f"{k} area {r['roi_area_ratio']:.2f} {'<b>fallback</b> ' + html.escape(r['status']) if r['fallback'] else 'ok'}"
                parts.append(f"<figure><img src='{b64(im.crop(tuple(r['bbox_xyxy'])), 200)}'><figcaption>{cap}</figcaption></figure>")
            for k in ("R03", "R04", "R05"):
                if MK.get(k) is not None and str(i) in MK[k].files:
                    mo = mask_overlay(im, MK[k][str(i)])
                    if mo is not None:
                        parts.append(f"<figure><img src='{b64(mo, 200)}'><figcaption>{k} mask</figcaption></figure>")
            parts.append("</div>")
    out = resolve_path("reports") / "phase10b1_localization_audit.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out, sum(len(v) for v in pick.values()), "cases")
    return 0


def cases_page(a) -> int:
    c = PC.Ctx(a)
    R = read_json(resolve_path("reports") / "phase10b1_eval.json")
    sel = (R.get("selection") or {}).get("stage4_localizer") or "R03"
    ps, lab = R["per_sample"], R["case_labels"]
    g0, g2, ql = "G0@top", f"G2-{sel}@top", f"Q-{sel}-L@top"
    L = read_json(c.out / "loc" / f"{sel}_queries.json")["results"]
    cats = {"纠正（F-T02 错，局部融合对）": [], "破坏（F-T02 对，局部融合错）": [], "都错且局部直接识别正确": []}
    for i, s in enumerate(c.ids):
        a0 = ps[g0][s]["pred"] == lab[s]["gt_type"]
        b0 = ps[g2][s]["pred"] == lab[s]["gt_type"]
        l0 = ps[ql][s]["pred"] == lab[s]["gt_type"]
        if b0 and not a0:
            cats["纠正（F-T02 错，局部融合对）"].append(i)
        elif a0 and not b0:
            cats["破坏（F-T02 对，局部融合错）"].append(i)
        elif not a0 and not b0 and l0:
            cats["都错且局部直接识别正确"].append(i)
    parts = ["<!doctype html><meta charset='utf-8'><title>Phase 10B.1 single-view cases</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:20px;max-width:1400px}figure{display:inline-block;margin:4px;font-size:12px}</style>",
             f"<h1>Phase 10B.1 TopCam 单视角案例（{sel}；本地页面，不提交；development-set exploratory evidence）</h1>"]
    for cat, idx in cats.items():
        parts.append(f"<h2>{html.escape(cat)}：{len(idx)}</h2>")
        for i in idx[:6]:
            s = c.ids[i]
            q = c.top_rows[i]
            im = IN.load_query_image(c.data_root, c.qimgs[q])
            r = L[q]
            parts.append(f"<div><figure><img src='{b64(overlay(im, {sel: r['bbox_xyxy']}))}'></figure><figure><img src='{b64(im.crop(tuple(r['bbox_xyxy'])), 220)}'></figure>"
                         f"<p>GT {html.escape(lab[s]['gt_type'])} | F-T02 {html.escape(str(ps[g0][s]['pred']))} (GT rank {ps[g0][s]['rank']}) | "
                         f"G2 {html.escape(str(ps[g2][s]['pred']))} | Local {html.escape(str(ps[ql][s]['pred']))} | ROI {r['roi_area_ratio']:.2f} {r['status']}</p></div>")
    out = resolve_path("reports") / "phase10b1_single_view_cases.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out, {k: len(v) for k, v in cats.items()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("page", choices=["loc", "cases"])
    PC.add_paths(ap)
    a = ap.parse_args()
    return loc_page(a) if a.page == "loc" else cases_page(a)


if __name__ == "__main__":
    sys.exit(main())
