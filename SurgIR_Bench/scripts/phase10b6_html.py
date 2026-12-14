#!/usr/bin/env python3
"""Phase 10B.6 local case page (never committed: it embeds benchmark and reference images) -> reports/phase10b6_cases.html

  python scripts/phase10b6_html.py      # after run_phase10b6_trackB.py and eval_phase10b6_trackB.py

Track B (60 pilot images): the raw image with the R03 and Qwen instrument boxes, the working-end crops, the whole ROI as the
encoder sees it (384 x 384) with its 24 x 24 token grid and the selected tokens (Qwen / human working end, human handle, one
random block), and for every evaluable GT-vs-other pair both candidates' references and the per-arm scores and wins
(success / failure of B04 marked). Track A panels are added in step 2, after the 94-query Qwen grounding.
"""
from __future__ import annotations

import base64
import html
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw  # noqa: E402

from surgir_bench.common import read_json, resolve_path, utc_now  # noqa: E402

RUN5 = __import__("run_phase10b5")
SHOW = ("B00", "B01", "B02-q", "B02-h", "B04-q", "B04-h", "B05-h", "B06-q", "B07-q", "B07-h")
OVER = {"we-q": (31, 79, 209), "we-h": (26, 138, 26), "ha-h": (230, 140, 20), "rand-q-0": (150, 60, 200)}


def uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def boxed(im: Image.Image, boxes: list[tuple[list[int], str, int]], side: int) -> str:
    s = side / max(im.size)
    t = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    d = ImageDraw.Draw(t)
    for b, col, w in boxes:
        if b:
            d.rectangle([b[0] * s, b[1] * s, b[2] * s - 1, b[3] * s - 1], outline=col, width=w)
    return uri(t)


def grid(roi_img: Image.Image, mask: np.ndarray, col: tuple[int, int, int], side: int = 192) -> str:
    """The ROI as the encoder sees it (plain 384 x 384 resize), 24 x 24 grid, selected tokens tinted."""
    t = roi_img.resize((384, 384)).convert("RGBA")
    ov = Image.new("RGBA", t.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for r, c in zip(*np.nonzero(mask)):
        d.rectangle([c * 16, r * 16, c * 16 + 15, r * 16 + 15], fill=(*col, 110))
    for k in range(25):
        d.line([(k * 16, 0), (k * 16, 384)], fill=(255, 255, 255, 60))
        d.line([(0, k * 16), (384, k * 16)], fill=(255, 255, 255, 60))
    return uri(Image.alpha_composite(t, ov).resize((side, side)))


def trackA_section(c5) -> list[str]:
    """Track A (step 2): all 94 TopCam queries with the R03 (grey) and Qwen (blue) whole-instrument boxes and the GT rank
    under each method; A03-vs-A01 corrected / corrupted images first. Empty before the step-2 evaluation."""
    f = resolve_path("reports/phase10b6_trackA_eval.json")
    if not f.exists():
        return ["<h2>Track A: not evaluated yet (step 2)</h2>"]
    from surgir_bench.local_visual_matching import inputs as IN
    E = read_json(f)
    qm = read_json(resolve_path("retrieval/phase10b6_dev_v2/trackA/qwen_manifest.json"))
    r03 = {r["image_id"]: r for r in read_json(resolve_path("retrieval/phase10b1_dev_v2/loc/R03_queries.json"))["results"]}
    _, c3 = c5.r3()
    meth = ("A00", "A01", "A03", "A06", "F-T02", "F-R03", "F-Qwen", "T10-Qwen") + (("A04", "A07") if "step3" in E else ())
    rows = []
    for s, v in E["per_image"].items():
        j = c3.cache_rows.index(v["topcam_row"])
        a01, a03 = v["rank"]["A01"] == 1, v["rank"]["A03"] == 1
        cls = "corrected" if a03 and not a01 else ("corrupted" if a01 and not a03 else ("both correct" if a03 else "both wrong"))
        rows.append((("corrected", "corrupted", "both correct", "both wrong").index(cls), j, s, v, cls))
    out = [f"<h2>Track A: query-only Qwen whole-instrument grounding ({len(rows)} TopCam queries; exploratory dev results)</h2>",
           f"<p>Fallback rate {qm['fallback_rate']}; Qwen latency median {round(qm['latency']['qwen_ms_median'])} ms per new call; "
           "boxes: R03 ROI (grey), Qwen instrument box (blue). Ranks are the GT rank in the full 94-type ranking. Order: A03-vs-A01 corrected, corrupted, both correct, both wrong.</p>"]
    for _, j, s, v, cls in sorted(rows):
        meta = c3.timgs[j]
        im = IN.load_query_image(c3.data_root, meta)
        rb = r03[meta["image_id"] if "image_id" in meta else f"topCam:{meta['sha256'][:16]}"]["bbox_xyxy"]
        qb = qm["boxes"][f"T{j:02d}"]
        ranks = "".join(f"<td>{v['rank'][m] if v['rank'][m] else '-'}</td>" for m in meth)
        out.append(f"<div class='q'><b>T{j:02d}</b> ({cls}; GT {html.escape(v['gt'])}; {v['records']} records)<div class='row'>"
                   f"<figure><img src='{boxed(im, [(rb, '#888888', 4), (qb, '#1f4fd1', 4)], 300)}'><figcaption>raw + R03 + Qwen</figcaption></figure>"
                   f"<figure><img src='{boxed(im.crop(tuple(rb)), [], 180)}'><figcaption>R03 ROI</figcaption></figure>"
                   f"<figure><img src='{boxed(im.crop(tuple(qb)), [], 180)}'><figcaption>Qwen ROI</figcaption></figure>"
                   f"<table><tr>{''.join(f'<th>{m}</th>' for m in meth)}</tr><tr>{ranks}</tr></table></div></div>")
    return out + ["<h2>Track B</h2>"]


def main() -> int:
    c5 = RUN5.Ctx(type("A", (), {"benchmark_root": "benchmark", "dataset_root": "FGVC12_CVPR2025_Datasets", "kb_root": ".."})())
    B = read_json(resolve_path("retrieval/phase10b5_dev_v2/boxes.json"))
    S = read_json(resolve_path("retrieval/phase10b6_dev_v2/trackB/scores.json"))
    E = read_json(resolve_path("reports/phase10b6_trackB_eval.json"))
    M = np.load(resolve_path("retrieval/phase10b6_dev_v2/trackB/masks.npz"))
    imgs = {x["id"]: x for x in B["images"]}
    rs = S["region_stats"]
    refs_by_type = defaultdict(list)
    for x in B["images"]:
        if x["kind"] == "reference":
            refs_by_type[x["type_id"]].append(x["id"])
    cache = {}

    def image(i):
        if i not in cache:
            cache[i] = RUN5.load_image(c5, imgs[i])
        return cache[i]

    def panel(i: str) -> str:
        im, x = image(i), imgs[i]
        roi = rs[i]["roi"]
        rimg = im.crop(tuple(roi))
        raw = boxed(im, [(x["boxes"]["V01"], "#888888", 3), (x["boxes"]["V02"], "#1f4fd1", 3)], 260)
        we = "".join(f"<img src='{boxed(im.crop(tuple(x['boxes'][v])), [], 110)}' title='{lab}'>" for v, lab in (("V03", "Qwen working-end crop"),
                                                                                                              ("V05", "human working-end crop")) if x["boxes"][v])
        g = "".join(f"<figure><img src='{grid(rimg, M[f'{i}|{r}'], col)}'><figcaption>{r} ({int(M[f'{i}|{r}'].sum())} tokens)</figcaption></figure>"
                    for r, col in OVER.items())
        return (f"<div class='row'><figure><img src='{raw}'><figcaption>raw + R03 (grey) + Qwen instrument (blue)</figcaption></figure>"
                f"<figure>{we}<figcaption>working-end crops (Qwen / human)</figcaption></figure>{g}</div>")

    win = E["win"]["gt_vs_other"]
    head = ["<html><head><meta charset='utf-8'><title>Phase 10B.6 cases (local)</title><style>body{font:13px sans-serif;margin:16px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 6px;text-align:right}figure{display:inline-block;margin:4px;vertical-align:top}"
            "figcaption{font-size:11px;color:#555}.q{border-top:2px solid #333;margin-top:18px}.ok{background:#d8f5d8}.bad{background:#f8d8d8}</style></head><body>",
            "<h2>Phase 10B.6 Track B: region-aware token matching (local; exploratory; 18 evaluable queries, descriptive only)</h2>",
            "<p>Whole ROI = Qwen instrument box on both sides. Human-reviewed regions = AI pre-annotation + human review (not independent expert GT). "
            "Token tints: Qwen working end (blue), human working end (green), human handle (orange), random block draw 0 (purple).</p>",
            "<table><tr>" + "".join(f"<th>{m}</th>" for m in win) + "</tr><tr>" + "".join(f"<td>{v['win']:.3f}</td>" for v in win.values()) + "</tr></table>",
            "<p>Track A panels (Raw / R03 / Qwen ROI of all 94 queries) are added in step 2.</p>"]
    body = []
    for q in (x for x in B["images"] if x["kind"] == "query"):
        i = q["id"]
        ents = E["pairs_detail"].get(i, [])
        tag = "evaluable" if ents else "not evaluable (Phase 10B.5 Stage 0)"
        body.append(f"<div class='q'><h3>{i}: {tag}</h3>{panel(i)}")
        for e in ents:
            g, o = e["gt"], e["other"]
            res = "ok" if e["w"]["B04-q"] == 1.0 else ("bad" if e["w"]["B04-q"] == 0.0 else "")
            rows = "".join(f"<td class='{'ok' if e['w'][m] == 1.0 else ('bad' if e['w'][m] == 0.0 else '')}'>{e['w'][m] if e['w'][m] is not None else '-'}</td>" for m in SHOW)
            body.append(f"<p class='{res}'>pair: GT <b>{html.escape(g)}</b> (rank {e['rank_gt']}) vs other <b>{html.escape(o)}</b> (rank {e['rank_other']})"
                        f"{' - same family' if e['same_family'] else ''}{' - wrong Top-1' if e['top1'] else ''}; B04-q {'success' if res == 'ok' else ('failure' if res == 'bad' else 'tie / partial')}</p>"
                        f"<table><tr>{''.join(f'<th>{m}</th>' for m in SHOW)}</tr><tr>{rows}</tr></table>")
            for side_, t in (("GT", g), ("other", o)):
                for r in refs_by_type[t]:
                    body.append(f"<div><b>{side_} reference {r}</b>{panel(r)}</div>")
        body.append("</div>")
    out = resolve_path("reports/phase10b6_cases.html")
    out.write_text("\n".join(head + trackA_section(c5) + body + [f"<p>generated {utc_now()}</p></body></html>"]))
    print(out, round(out.stat().st_size / 1e6, 1), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
