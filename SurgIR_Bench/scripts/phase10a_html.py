#!/usr/bin/env python3
"""Phase 10A local pages (contain benchmark images and manufacturer reference images: never committed).

  python scripts/phase10a_html.py

reports/phase10a_foreground_diagnostics.html  original image, foreground mask, patch grid, kept / rejected patches;
    fixed sample: the first 6 unique query images per view and the first 6 references per form (each ordered by the
    sha256 of its id), plus every fallback image.
reports/phase10a_patch_matching_cases.html    the four protocol categories of L08-F vs R14 (each: unique-pair
    representatives ordered by sha256(sample_id), first 4); per case the query views with kept patches, R14 / L08-F top
    10, the global and local top-1 references and the GT's best reference, the query-patch max-similarity heat map and
    the 12 strongest mutual nearest-neighbour patch pairs (topCam view, native grid).
Evaluator pages: they show the GT type (read from retrieval/phase10a_dev_v2/predictions.csv, written by phase10a_eval.py).
"""
from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, load_yaml, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.local_visual_matching import foreground_patches as FP  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching.matching import correspondences  # noqa: E402
from surgir_bench.retrieval import stage2  # noqa: E402
from surgir_bench.retrieval.visual import load_fineg_kb  # noqa: E402

OUT = "retrieval/phase10a_dev_v2"
CONFIG = "configs/phase10a_local_matching.yaml"
DISCLAIMER = ("Patch 相似度不等于真实的器械部件对应关系；高相似度 Patch 不能自动视为判别性证据。"
              "是否关注到有区分意义的结构（尖端、钳口、锯齿等），需要结合正负候选的对照和图像本身判断，不能只凭热图下结论。")
CSS = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:16px;color:#222}h2{margin-top:28px}.row{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0}
.card{border:1px solid #ccc;border-radius:6px;padding:8px;margin:10px 0}.fig{text-align:center;font-size:12px}img{border:1px solid #ddd}
.note{background:#fff7e0;border:1px solid #e6c200;padding:8px;border-radius:4px}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:2px 6px}
.ok{color:#1a7f37;font-weight:bold}.bad{color:#c62828;font-weight:bold}"""


def b64(im: Image.Image, size: int = 256) -> str:
    im = im.convert("RGB").copy()
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def fig(im, cap, size=256):
    return f'<div class="fig"><img src="{b64(im, size)}"><br>{html.escape(cap)}</div>'


def grid_overlay(im: Image.Image, keep: np.ndarray, grid: int, side: int = 384, heat: np.ndarray | None = None) -> Image.Image:
    """The model's view (plain resize) with the patch grid; kept patches green, rejected dimmed red (or a heat map)."""
    base = im.convert("RGB").resize((side, side), Image.BILINEAR)
    ov = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    c = side / grid
    for k in range(grid * grid):
        i, j = divmod(k, grid)
        box = [j * c, i * c, (j + 1) * c - 1, (i + 1) * c - 1]
        if heat is not None:
            v = heat[k]
            if np.isfinite(v):
                d.rectangle(box, fill=(255, int(255 * (1 - v)), 0, int(40 + 150 * v)))
            else:
                d.rectangle(box, fill=(0, 0, 0, 110))
        elif keep[k]:
            d.rectangle(box, outline=(0, 200, 0, 255), fill=(0, 200, 0, 50))
        else:
            d.rectangle(box, fill=(200, 0, 0, 70))
    return Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")


def mask_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB")


def sha(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


def main() -> int:
    cfg = load_yaml(resolve_path(CONFIG))
    d = resolve_path(OUT)
    data_root = resolve_path(os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ids, _ = IN.dev_ids(resolve_path(cfg["sample_list"]))
    qidx = IN.query_index(resolve_path("benchmark/questions.jsonl"), ids)
    fkb = load_fineg_kb(resolve_path("knowledge/fineg_kb_v1"))
    reps = fkb.reps
    angles = [0, 90, 180, 270]
    z = np.load(d / "native" / "pairs.npz")
    man = read_json(d / "native" / "manifest.json")
    qd = np.load(d / "native" / f"query_{man['query_key']}.npz")
    grid = int(round(np.sqrt(qd["tokens"].shape[1])))
    out = resolve_path("reports")
    out.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ foreground diagnostics
    parts = [f"<html><head><meta charset='utf-8'><title>Phase 10A foreground diagnostics</title><style>{CSS}</style></head><body>",
             "<h1>Phase 10A：前景提取诊断（fgp_v2，原生 24 × 24 网格）</h1>",
             "<p class='note'>本地页面，含 benchmark 图像和厂商参考图，不提交。绿色为保留的 Patch（foreground_ratio ≥ 0.25），红色为排除的 Patch。"
             "抽样规则固定：每个视角取前 6 张唯一查询图，每种参考图形式取前 6 张（0 度），均按 id 的 sha256 排序；另列出全部回退图像。</p>"]
    qimgs = qidx["images"]
    for v in IN.VIEWS:
        parts.append(f"<h2>查询 {v}</h2>")
        sel = sorted([i for i, m in enumerate(qimgs) if m["view"] == v], key=lambda i: qimgs[i]["sha256"])[:6]
        sel += [i for i, m in enumerate(qimgs) if m["view"] == v and str(qd["status"][i]) != "ok" and i not in sel]
        for i in sel:
            im = IN.load_query_image(data_root, qimgs[i])
            mask = FP.query_mask(im, v)
            parts.append("<div class='card'><div class='row'>" + fig(im, f"原图（{qimgs[i]['sha256'][:8]}）") + fig(mask_image(mask), f"mask，前景像素 {100 * mask.mean():.1f}%")
                         + fig(grid_overlay(im, qd["keep"][i], grid), f"保留 {int(qd['keep'][i].sum())} / {grid * grid}，状态 {qd['status'][i]}", 384) + "</div></div>")
    for form in ("photo", "illustration"):
        parts.append(f"<h2>参考图：{form}</h2>")
        idx = sorted([j for j, r in enumerate(reps) if r.get("modality") == form], key=lambda j: sha(reps[j]["image_id"]))[:6]
        idx += [j for j, r in enumerate(reps) if r.get("modality") == form and str(z["ref_status"][j * 4]) != "ok" and j not in idx]
        for j in idx:
            im = IN.load_reference(fkb, reps[j])
            mask = FP.reference_mask(im, form)
            row = j * len(angles)
            parts.append("<div class='card'><div class='row'>" + fig(im, f"原图 {im.width}×{im.height}") + fig(mask_image(mask), f"mask（孔洞已填充），前景 {100 * mask.mean():.1f}%")
                         + fig(grid_overlay(im, z["ref_keep"][row], grid), f"保留 {int(z['ref_keep'][row].sum())} / {grid * grid}，状态 {z['ref_status'][row]}", 384) + "</div></div>")
    parts.append("</body></html>")
    (out / "phase10a_foreground_diagnostics.html").write_text("\n".join(parts))

    # ------------------------------------------------------------------ patch matching cases
    rows = {r["sample_id"]: r for r in csv.DictReader(open(d / "predictions.csv"))}
    gt_rows = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/dev_v2_ground_truth.jsonl"))}
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(d / "rankings" / f"{n}.jsonl")} for n in ("L00", "L08-F", "L03", "L05")}
    ev = {}
    for t in {r["type_id"] for r in reps}:
        ev[t] = t
    from surgir_bench.bp1 import taxonomy as bp1tax
    taxl = bp1tax.load(resolve_path("benchmark/phase1_taxonomy_v1.json"))
    ev.update(taxl["eval_type"])
    seen_units, reps_ids = set(), []
    for s in sorted(ids):
        u = bp1tax.unit_of(gt_rows[s])
        if u not in seen_units:
            seen_units.add(u)
            reps_ids.append(s)
    def ok(m, s):
        return rows[s][f"{m}_top1"] == rows[s]["gt_eval_type"]
    cats = {"Global wrong, Local correct（R14 错，L08-F 对）": [s for s in reps_ids if not ok("L00", s) and ok("L08-F", s)],
            "Global correct, Local wrong（R14 对，L08-F 错）": [s for s in reps_ids if ok("L00", s) and not ok("L08-F", s)],
            "Both correct": [s for s in reps_ids if ok("L00", s) and ok("L08-F", s)],
            "Both wrong": [s for s in reps_ids if not ok("L00", s) and not ok("L08-F", s)]}
    ref_types = np.array([r["type_id"] for r in reps])
    tok_files = sorted(f for f in (d / "native" / "ref_tokens").glob("tokens_*.npy") if not f.name.endswith(".pooled.npy"))
    P = np.concatenate([np.load(f, mmap_mode="r") for f in tok_files])
    gpair = qd["pooled"] @ z["ref_pooled"].T
    lpair = 0.5 * (z["qr_f"] + z["rq_f"])
    pos = {s: i for i, s in enumerate(ids)}

    def best_ref(pair_row, t):
        cols = [j * 4 + a for j in np.nonzero(ref_types == t)[0] for a in range(4)]
        k = cols[int(np.nanargmax(pair_row[cols]))]
        return k // 4, k % 4, float(pair_row[k])

    parts = [f"<html><head><meta charset='utf-8'><title>Phase 10A patch matching cases</title><style>{CSS}</style></head><body>",
             "<h1>Phase 10A：Patch 匹配案例（L08-F 对 R14）</h1>", f"<p class='note'>{DISCLAIMER}</p>",
             "<p class='note'>本地评价页面：显示 GT 类型，含 benchmark 图像和厂商参考图，不提交。抽样规则固定：每类在唯一图像对代表中按 sha256(sample_id) 排序取前 4 个，不只展示成功案例。"
             "对应关系只显示 topCam 视角（原生 24 × 24 网格、前景 Patch），热图为每个查询 Patch 的最大相似度（按该对的最小 / 最大值线性归一化），线段为最强的 12 对相互最近邻。</p>"]
    n_ang = 4
    for cat, ss in cats.items():
        parts.append(f"<h2>{html.escape(cat)}（共 {len(ss)} 个唯一图像对）</h2>")
        for s in sorted(ss, key=sha)[:4]:
            i = pos[s]
            ti, si = qidx["top_rows"][i], qidx["side_rows"][i]
            qt = IN.load_query_image(data_root, qimgs[ti])
            qs = IN.load_query_image(data_root, qimgs[si])
            gt = rows[s]["gt_eval_type"]
            r14, l08 = rk["L00"][s], rk["L08-F"][s]

            def lab(t):
                return f"<b>{html.escape(t)}</b>" if ev.get(t, t) == gt else html.escape(t)
            g_top1, l_top1 = rk["L03"][s][0], rk["L05"][s][0]
            refs_show = [("Global I2I top-1", g_top1, gpair[ti]), ("Local（L05）top-1", l_top1, lpair[ti])]
            gt_kb = [t for t in set(ref_types) if ev.get(t, t) == gt]
            if gt_kb:
                bt = max(gt_kb, key=lambda t: best_ref(lpair[ti], t)[2])
                refs_show.append(("GT 最佳参考图（局部分数）", bt, lpair[ti]))
            figs = [fig(grid_overlay(qt, qd["keep"][ti], grid), "查询 topCam（保留 Patch）", 300), fig(grid_overlay(qs, qd["keep"][si], grid), "查询 sideView（保留 Patch）", 300)]
            corr_figs = []
            for name, t, prow in refs_show:
                j, a, val = best_ref(prow, t)
                rim = stage2.rotate(IN.load_reference(fkb, reps[j]), angles[a])
                figs.append(fig(rim, f"{name}: {t}（{angles[a]}°，分数 {val:.3f}）", 220))
                row = j * n_ang + a
                c = correspondences(np.asarray(qd["tokens"][ti]), np.asarray(P[row]), qd["keep"][ti], z["ref_keep"][row])
                sim = np.where(qd["keep"][ti], c["sim"], np.nan)
                fin = sim[np.isfinite(sim)]
                heat = (sim - fin.min()) / max(fin.max() - fin.min(), 1e-6) if fin.size else sim
                left = grid_overlay(qt, qd["keep"][ti], grid, 300, heat)
                right = grid_overlay(rim, z["ref_keep"][row], grid, 300)
                canvas = Image.new("RGB", (610, 300), "white")
                canvas.paste(left, (0, 0))
                canvas.paste(right, (310, 0))
                dr = ImageDraw.Draw(canvas)
                cell = 300 / grid
                top = sorted(c["mutual"], key=lambda p: -c["sim"][p[0]])[:12]
                for qi_, pj in top:
                    (y1, x1), (y2, x2) = divmod(qi_, grid), divmod(pj, grid)
                    dr.line([(x1 * cell + cell / 2, y1 * cell + cell / 2), (310 + x2 * cell + cell / 2, y2 * cell + cell / 2)], fill=(0, 90, 255), width=2)
                corr_figs.append(fig(canvas, f"对应：查询 topCam ↔ {name}（{len(c['mutual'])} 对相互最近邻，显示 12 对）", 610))
            st = "纠正" if (not ok("L00", s) and ok("L08-F", s)) else ("改错" if (ok("L00", s) and not ok("L08-F", s)) else "不变")
            table = ("<table><tr><th>#</th><th>R14 Top-10</th><th>L08-F</th></tr>" +
                     "".join(f"<tr><td>{k + 1}</td><td>{lab(r14[k])}</td><td>{lab(l08[k])}</td></tr>" for k in range(10)) + "</table>")
            parts.append(f"<div class='card'><b>{html.escape(s)}</b> &nbsp; GT（评价用）：<b>{html.escape(gt)}</b> &nbsp; "
                         f"GT 排名：R14 {rows[s]['L00_gt_rank'] or '>94'}，Global I2I {rows[s]['L03_gt_rank'] or '-'}，Local L05 {rows[s]['L05_gt_rank'] or '-'}，"
                         f"L08-F {rows[s]['L08-F_gt_rank'] or '-'} &nbsp; 状态：<span class='{'ok' if st == '纠正' else ('bad' if st == '改错' else '')}'>{st}</span>"
                         f"<div class='row'>{''.join(figs)}</div><div class='row'>{''.join(corr_figs)}</div>{table}</div>")
    parts.append("</body></html>")
    (out / "phase10a_patch_matching_cases.html").write_text("\n".join(parts))
    print("written", out / "phase10a_foreground_diagnostics.html", out / "phase10a_patch_matching_cases.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
