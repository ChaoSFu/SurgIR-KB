#!/usr/bin/env python3
"""Phase 10B.7 local case page (never committed: it embeds test_v2 images) -> reports/phase10b7_cases.html

  python scripts/phase10b7_html.py      # after eval_phase10b7.py --split test

Per unique test_v2 TopCam image (first record): the raw image with the R03 (grey) and Qwen (blue) whole-instrument boxes, both crops,
the GT evaluation type, the GT rank and Top-3 under F-T02 (C07), A04 (C05), C10 and C11. Order: images where C10 or C11 changes the
F-T02 Top-1 outcome (corrected, then corrupted), then a fixed sample of unchanged images (first 15 of each kind in list order).
"""
from __future__ import annotations

import base64
import html
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import ImageDraw  # noqa: E402

from surgir_bench.common import read_json, read_jsonl, resolve_path, utc_now  # noqa: E402

RUN = __import__("run_phase10b7")
SHOW = ("C07", "C05", "C10", "C11")
LAB = {"C07": "F-T02", "C05": "A04", "C10": "C10 RRF(A04,T02)", "C11": "C11 Top-10 + A04"}


def uri(im) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def boxed(im, boxes, side):
    s = side / max(im.size)
    t = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    d = ImageDraw.Draw(t)
    for b, col in boxes:
        d.rectangle([b[0] * s, b[1] * s, b[2] * s - 1, b[3] * s - 1], outline=col, width=4)
    return uri(t)


def main() -> int:
    a = type("A", (), {"benchmark_root": "benchmark", "dataset_root": "FGVC12_CVPR2025_Datasets", "kb_root": ".."})()
    c = RUN.Ctx(a, "test")
    E = read_json(resolve_path("reports/phase10b7_test_eval.json"))
    fm = read_json(c.out / "features_manifest.json")
    rows = {x["sha256"]: x for x in fm["rows"]}
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(c.out / "rankings" / f"{n}.jsonl")} for n in SHOW}
    sha_of = {s: c.top[i]["sha256"] for i, s in enumerate(c.ids)}
    meta_of = {u["sha256"]: u for u in c.uniq}
    groups = {"C10 or C11 corrects F-T02": [], "C10 or C11 corrupts F-T02": [], "unchanged, all correct": [], "unchanged, all wrong": []}
    for s, v in E["per_image"].items():
        ok = {n: v["rank"][n] == 1 for n in SHOW}
        if not ok["C07"] and (ok["C10"] or ok["C11"]):
            groups["C10 or C11 corrects F-T02"].append(s)
        elif ok["C07"] and (not ok["C10"] or not ok["C11"]):
            groups["C10 or C11 corrupts F-T02"].append(s)
        elif ok["C07"]:
            groups["unchanged, all correct"].append(s)
        else:
            groups["unchanged, all wrong"].append(s)
    for k in ("unchanged, all correct", "unchanged, all wrong"):
        groups[k] = groups[k][:15]
    m = E["methods"]
    head = ["<html><head><meta charset='utf-8'><title>Phase 10B.7 test cases (local)</title><style>body{font:13px sans-serif;margin:16px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 6px}figure{display:inline-block;margin:4px;vertical-align:top}"
            "figcaption{font-size:11px;color:#555}.q{border-top:1px solid #999;margin-top:10px;padding-top:6px}.ok{background:#d8f5d8}.bad{background:#f8d8d8}</style></head><body>",
            "<h2>Phase 10B.7: frozen test_v2 TopCam-only evaluation (local; test_v2 used before, not a blind set)</h2>",
            "<table><tr><th>method</th><th>L2</th><th>Macro-F1</th><th>MRR</th><th>R@10</th></tr>"
            + "".join(f"<tr><td>{LAB[n]}</td><td>{m[n]['L2_acc']:.3f}</td><td>{m[n]['L2_macro_f1']:.3f}</td><td>{m[n]['MRR']:.3f}</td><td>{m[n]['R@10']:.3f}</td></tr>" for n in SHOW)
            + "</table><p>Boxes: R03 ROI (grey), Qwen instrument box (blue). One row per unique TopCam image (first record).</p>"]
    body = []
    for g, ids in groups.items():
        body.append(f"<h3>{html.escape(g)} ({len(ids)} images shown)</h3>")
        for s in ids:
            sh = sha_of[s]
            x, u = rows[sh], meta_of[sh]
            im = c.IN.load_query_image(c.data_root, u)
            v = E["per_image"][s]
            cells = "".join(f"<td class='{'ok' if v['rank'][n] == 1 else 'bad'}'>{LAB[n]}: GT rank {v['rank'][n]}<br>"
                            + "<br>".join(html.escape(t.replace('type:', '')) for t in rk[n][s][:3]) + "</td>" for n in SHOW)
            body.append(f"<div class='q'><b>{html.escape(s)}</b> GT <b>{html.escape(v['gt'].replace('type:', ''))}</b>"
                        f"{' (Qwen fallback: ' + x['qwen_fallback'] + ')' if x['qwen_fallback'] else ''}<br>"
                        f"<figure><img src='{boxed(im, [(x['r03_box'], '#888888'), (x['qwen_box'], '#1f4fd1')], 260)}'><figcaption>raw + R03 + Qwen</figcaption></figure>"
                        f"<figure><img src='{boxed(im.crop(tuple(x['r03_box'])), [], 150)}'><figcaption>R03 ROI</figcaption></figure>"
                        f"<figure><img src='{boxed(im.crop(tuple(x['qwen_box'])), [], 150)}'><figcaption>Qwen ROI</figcaption></figure>"
                        f"<table><tr>{cells}</tr></table></div>")
    out = resolve_path("reports/phase10b7_cases.html")
    out.write_text("\n".join(head + body + [f"<p>generated {utc_now()}</p></body></html>"]))
    print(out, round(out.stat().st_size / 1e6, 1), "MB", {k: len(v) for k, v in groups.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
