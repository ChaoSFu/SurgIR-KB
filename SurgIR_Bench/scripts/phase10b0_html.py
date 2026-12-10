#!/usr/bin/env python3
"""Phase 10B.0 local case page: reports/phase10b0_test_v2_cases.html. LOCAL ONLY - it embeds test images and vendor
reference images, so it is git-ignored, never committed and never sent to any external service. GT is used here
(evaluation side) only to pick and label the cases.

Fixed sampling: per category the first 3 records by sha256(sample_id). Categories: R14 wrong / SurgIR-MG-v1 right,
F-T02 wrong / SurgIR-MG-v1 right, F-T02 right / SurgIR-MG-v1 wrong, F-T02 and SurgIR-MG-v1 both wrong.
Per case: TopCam, SideView, their P02 crops, R14 / F-T02 / P02-local / final top-10, the best-matching topCam reference
(P02 local) of the final top-1 and of the GT type, the GT type and the corrected / corrupted status.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_phase10b0_test as RUN  # noqa: E402
from surgir_bench.common import read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.local_visual_matching import aggregation as AG  # noqa: E402
from surgir_bench.local_visual_matching import diagnostics_v2 as DG  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import preprocessing as PP  # noqa: E402
from surgir_bench.retrieval import stage2  # noqa: E402


def b64(im: Image.Image, w: int = 220) -> str:
    im = im.convert("RGB")
    h = max(1, int(round(im.height * w / im.width)))
    buf = io.BytesIO()
    im.resize((w, h), Image.BILINEAR).save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def crop_view(im, pl):
    x0, y0, x1, y1 = pl["box"]
    return im.convert("RGB").crop((x0, y0, x1, y1)).resize((384, 384), Image.BILINEAR)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--kb-root", default="..")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    c = RUN.Ctx(a, "test")
    R = read_json(resolve_path("reports") / "phase10b0_test_eval.json")
    lab = R["case_labels"]
    ev = R["eval_type_of"]
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(c.out / "rankings" / f"{n}.jsonl")} for n in ("T03", "T05", "T06", "T07")}
    ok = {n: {s: ev.get(rk[n][s][0], rk[n][s][0]) == lab[s]["gt_type"] for s in c.ids} for n in rk}
    order = sorted(c.ids, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    cats = {"R14 错 / SurgIR-MG-v1 对": [s for s in order if not ok["T03"][s] and ok["T07"][s]],
            "F-T02 错 / SurgIR-MG-v1 对（纠正）": [s for s in order if not ok["T05"][s] and ok["T07"][s]],
            "F-T02 对 / SurgIR-MG-v1 错（破坏）": [s for s in order if ok["T05"][s] and not ok["T07"][s]],
            "F-T02 与 SurgIR-MG-v1 都错": [s for s in order if not ok["T05"][s] and not ok["T07"][s]]}
    P = np.load(c.out / "prep_P02" / "match_S00.npz")["score"]
    top_ref = AG.per_reference(P, len(c.reps), c.angles, "rotated_refs")[c.top_rows]
    best = DG.best_refs(top_ref, c.ref_types, c.types)
    rot = stage2.rotation_max(P.reshape(P.shape[0], len(c.reps), c.n_ang))[1][c.top_rows]
    col = {t: j for j, t in enumerate(c.types)}
    roi = c.plus["preprocessing"]["safe_roi"]
    cards = []
    for cat, sids in cats.items():
        cards.append(f"<h2>{html.escape(cat)}（共 {len(sids)} 条，展示 {min(3, len(sids))}）</h2>")
        for s in sids[:3]:
            i = c.ids.index(s)
            qt = IN.load_query_image(c.data_root, c.qimgs[c.top_rows[i]])
            qs = IN.load_query_image(c.data_root, c.qimgs[c.side_rows[i]])
            gt = lab[s]["gt_type"]
            status = "纠正" if (ok["T07"][s] and not ok["T05"][s]) else ("破坏" if (ok["T05"][s] and not ok["T07"][s]) else ("都对" if ok["T07"][s] else "都错"))
            parts = [f"<div class='card'><h3>{html.escape(s)} · GT {html.escape(gt.replace('type:', ''))} · 相对 F-T02：{status}</h3><div class='row'>"]
            parts.append(f"<figure><img src='{b64(qt)}'><figcaption>TopCam</figcaption></figure><figure><img src='{b64(qs)}'><figcaption>SideView</figcaption></figure>")
            for im, v in ((qt, "topCam"), (qs, "sideView")):
                pl = PP.plan(im, "P02", PP.source_mask(im, "query", v), "query", roi)
                parts.append(f"<figure><img src='{b64(crop_view(im, pl))}'><figcaption>P02 {v}（{pl['crop_status'][:12]}）</figcaption></figure>")
            parts.append("</div><table>")

            def fmt(r):
                return " → ".join(("<b>" if ev.get(t, t) == gt else "") + html.escape(t.replace("type:", "")) + ("</b>" if ev.get(t, t) == gt else "") for t in r[:10])
            for n, lab_ in (("T03", "R14"), ("T05", "F-T02"), ("T06", "P02 局部（94 类）"), ("T07", "SurgIR-MG-v1")):
                parts.append(f"<tr><td>{lab_}</td><td>{fmt(rk[n][s])}</td></tr>")
            parts.append("</table><div class='row'>")
            kb_gt = next((t for t in rk["T05"][s] if ev.get(t, t) == gt), None)
            for t, lab_ in ((rk["T07"][s][0], "最终 Top-1 的最佳 topCam 参考图"), (kb_gt, "GT 类型的最佳 topCam 参考图")):
                if t is None:
                    continue
                r = int(best[i, col[t]])
                ang = c.angles[int(rot[i, r])]
                rim = stage2.rotate(IN.load_reference(c.assets["fkb"], c.reps[r]), ang)
                parts.append(f"<figure><img src='{b64(rim)}'><figcaption>{lab_}：{html.escape(t.replace('type:', ''))}（{ang}°）</figcaption></figure>")
            parts.append("</div></div>")
            cards.append("".join(parts))
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 10B.0 test_v2 cases (local only)</title><style>body{font-family:sans-serif;margin:16px}"
            ".card{border:1px solid #ccc;padding:8px;margin:10px 0}.row{display:flex;flex-wrap:wrap;gap:6px}figure{margin:0}figcaption{font-size:11px;max-width:220px}"
            "table{font-size:12px}td{padding:2px 6px}</style></head><body><h1>Phase 10B.0 test_v2 案例（仅本地；含测试图像与厂商参考图，不提交、不外发）</h1>"
            "<p>Retrospective evaluation of a frozen development-selected method。抽样规则固定（sha256(sample_id) 排序，每类 3 条），包含破坏案例。粗体 = GT。</p>"
            + "".join(cards) + "</body></html>")
    out = resolve_path("reports") / "phase10b0_test_v2_cases.html"
    out.write_text(page)
    print(out, sum(1 for x in cards if x.startswith("<div")), "cards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
