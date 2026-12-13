#!/usr/bin/env python3
"""Phase 10B.5 local case page (never committed: it embeds benchmark and reference images) -> reports/phase10b5_cases.html

  python scripts/phase10b5_html.py      # after run_phase10b5.py (boxes, encode, locdiag) and eval_phase10b5.py (stage0, full)

Per pilot query: the full image with the R03 / Qwen / human-reviewed instrument and working-end boxes, the Stage-0 status, and
for every evaluable GT-vs-other pair both candidates' pilot references (with their boxes) and the per-arm type scores and wins.
This is an evaluator-side page: it shows the GT representative type and the candidate types.
"""
from __future__ import annotations

import base64
import html
import io
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw  # noqa: E402

from surgir_bench.common import read_json, resolve_path, utc_now  # noqa: E402

RUN = __import__("run_phase10b5")
COLORS = {"V01": ("#888888", 2), "V02": ("#7fb3ff", 2), "V03": ("#1f4fd1", 4), "V04": ("#8fd18f", 2), "V05": ("#1a8a1a", 4)}
LEGEND = {"V01": "R03 ROI", "V02": "Qwen instrument", "V03": "Qwen working end", "V04": "human-reviewed instrument", "V05": "human-reviewed working end"}
ARMS = RUN.ARMS


def thumb(im: Image.Image, boxes: dict, side: int) -> str:
    s = side / max(im.size)
    t = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    d = ImageDraw.Draw(t)
    for arm, (col, w) in COLORS.items():
        b = boxes.get(arm)
        if b:
            d.rectangle([b[0] * s, b[1] * s, b[2] * s - 1, b[3] * s - 1], outline=col, width=w)
    buf = io.BytesIO()
    t.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    c = RUN.Ctx(type("A", (), {"benchmark_root": "benchmark", "dataset_root": "FGVC12_CVPR2025_Datasets", "kb_root": ".."})())
    B = read_json(c.out / "boxes.json")
    E = read_json(resolve_path("reports/phase10b5_eval.json"))
    S0 = read_json(resolve_path("reports/phase10b5_stage0.json"))
    LD = {r["id"]: r for r in read_json(resolve_path("reports/phase10b5_localization_diagnosis.json"))["rows"]}
    imgs = {x["id"]: x for x in B["images"]}
    refs_by_type = defaultdict(list)
    for x in B["images"]:
        if x["kind"] == "reference":
            refs_by_type[x["type_id"]].append(x)
    cache = {}

    def img_of(i: str, side: int) -> str:
        key = (i, side)
        if key not in cache:
            x = imgs[i]
            cache[key] = thumb(RUN.load_image(c, x), x["boxes"], side)
        return cache[key]

    legend = " ".join(f'<span style="border:3px solid {col};padding:0 4px">{html.escape(LEGEND[a])}</span>' for a, (col, _) in COLORS.items())
    pr = E["primary"]
    head = ["<html><head><meta charset='utf-8'><title>Phase 10B.5 cases (local)</title><style>body{font:13px sans-serif;margin:16px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 6px;text-align:right}.q{border-top:2px solid #333;margin-top:18px;padding-top:8px}"
            ".refs img{margin:2px;border:1px solid #ddd}.w1{background:#d8f5d8}.w0{background:#f8d8d8}</style></head><body>",
            "<h2>Phase 10B.5 Stage 1 cases (local, exploratory diagnostic; dev samples already used)</h2>",
            f"<p>Stage 0: <b>{S0['stage0_decision']}</b>: {S0['C']['unique_images']} evaluable unique queries "
            f"(pre-registered minimum {S0['min_sample']['primary_min_images']}), {S0['C']['pairs']} GT-vs-other pairs. "
            "Win rates below are descriptive only (no interval, no decision).</p>",
            "<p>Human-reviewed regions = AI pre-annotation + human review (not independent expert GT). Boxes: " + legend + "</p>",
            "<table><tr><th>comparison</th><th>diff (descriptive)</th><th>corrected</th><th>corrupted</th><th>images</th></tr>"
            + "".join(f"<tr><td style='text-align:left'>{k}</td><td>{v['diff']:+.3f}</td><td>{v['corrected']}</td><td>{v['corrupted']}</td><td>{v['units']}</td></tr>"
                      for k, v in pr.items()) + "</table>",
            "<table><tr><th>arm</th>" + "".join(f"<th>{m}</th>" for m in ARMS + ("F-T02 rank",)) + "</tr><tr><td>GT vs other</td>"
            + "".join(f"<td>{E['common']['gt_vs_other'][m]['win']:.3f}</td>" for m in ARMS + ("F-T02 rank",)) + "</tr></table>"]
    body = []
    for q in (x for x in B["images"] if x["kind"] == "query"):
        i = q["id"]
        st = S0["per_query"][i]
        ld = LD[i]["metrics"]["G03-P2"]["working_end"]
        status = ("evaluable" if st["pairs_C"] else ("GT not in the frozen Top-10" if not st["gt_in_top10"] else "GT type has no pilot reference"))
        body.append(f"<div class='q'><h3>{i}: {status}</h3><p>Qwen working end vs human-reviewed: IoU {ld['iou']:.2f}, coverage {ld['coverage']:.2f}, "
                    f"precision {('-' if ld['precision'] is None else format(ld['precision'], '.2f'))}; joint {LD[i]['joint']}; "
                    f"key structure visible {LD[i]['key_structure_visible']}</p><img src='{img_of(i, 420)}'>")
        for e in E["pairs_common"].get(i, []):
            g, o = e["gt"], e["other"]
            rg = "".join(f"<img src='{img_of(x['id'], 160)}' title='{x['id']}'>" for x in refs_by_type[g])
            ro = "".join(f"<img src='{img_of(x['id'], 160)}' title='{x['id']}'>" for x in refs_by_type[o])
            rows = "".join(f"<tr><td style='text-align:left'>{m}</td><td>{e['scores'][m][0]:.4f}</td><td>{e['scores'][m][1]:.4f}</td>"
                           f"<td class='w{int(e['w'][m] == 1.0) if e['w'][m] != 0.5 else ''}'>{e['w'][m]}</td></tr>" for m in ARMS)
            flags = ", ".join(f for f, v in (("same family", e["same_family"]), ("wrong Top-1", e["top1"])) if v)
            body.append(f"<table class='refs'><tr><th style='text-align:left'>GT {html.escape(g)} (rank {e['rank_gt']})</th>"
                        f"<th style='text-align:left'>other {html.escape(o)} (rank {e['rank_other']}){' - ' + flags if flags else ''}</th><th>scores</th></tr>"
                        f"<tr><td>{rg}</td><td>{ro}</td><td><table><tr><th>arm</th><th>GT</th><th>other</th><th>GT wins</th></tr>{rows}</table></td></tr></table>")
        body.append("</div>")
    out = resolve_path("reports/phase10b5_cases.html")
    out.write_text("\n".join(head + body + [f"<p>generated {utc_now()}</p></body></html>"]))
    print(out, round(out.stat().st_size / 1e6, 1), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
