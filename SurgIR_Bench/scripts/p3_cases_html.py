#!/usr/bin/env python3
"""Local HTML of phase-3 intermediate results (evaluation side; holds benchmark and catalogue images: never committed).

  python scripts/p3_cases_html.py --dataset-root <UFG-SIC root>     # after scripts/eval_p3.py -> reports/p3_cases_dev_v2.html

For the recovered and degraded L2 samples of D0 vs A1, D1 vs D0, A20 vs A1 and C vs B (at most --per-list each, by
sample id; every sample shown once with all its tags): the query top / side views, the five R14 candidates with their
fixed (rank-0) and query-conditioned catalogue images (scores, matched rotation, image type), the GT and the L2 answer
of every run. Thumbnails are embedded, so the file is self-contained.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, rel_to_bench, resolve_path  # noqa: E402

LISTS = [("D0 vs A1", "image without text"), ("D1 vs D0", "query-conditioned vs fixed image"), ("A20 vs A1", "top 20 vs top 5 names"),
         ("C vs B", "image with text")]
SHOW = ("A1", "B", "C", "D0", "D1", "A20")


def thumb(path: Path, side: int) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default="reports/p3_dev_v2.json")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--fineg-kb", default="knowledge/fineg_kb_v1")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--per-list", type=int, default=8)
    ap.add_argument("--lists", nargs="*", default=[k for k, _ in LISTS], help="comparisons of the report to show")
    ap.add_argument("--thumb", type=int, default=170)
    ap.add_argument("--out", default="reports/p3_cases_dev_v2.html")
    a = ap.parse_args()
    rep = read_json(resolve_path(a.report))
    runs = {k: resolve_path(v["run"]) for k, v in rep["results"].items()}
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl")} for k, d in runs.items()}
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")} for k, d in runs.items()}
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl")}
    reps = {r["image_id"]: r for r in read_jsonl(resolve_path(a.fineg_kb) / "representatives.jsonl")}
    kb = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    root, froot = resolve_path(a.dataset_root), resolve_path(a.fineg_kb)
    tags: dict[str, list[str]] = {}
    for key in a.lists:
        c = rep["comparisons"].get(key)
        what = dict(LISTS).get(key) or (c or {}).get("what", "")
        if not c:
            continue
        for kind in ("recovered", "degraded"):
            for x in sorted(c["L2"][kind], key=lambda x: x["sample"])[: a.per_list]:
                tags.setdefault(x["sample"], []).append(f"{key} {kind} ({what})")
    cache: dict[str, str] = {}

    def img(path: Path) -> str:
        k = str(path)
        if k not in cache:
            cache[k] = thumb(path, a.thumb)
        return cache[k]

    H = ["<!doctype html><meta charset='utf-8'><title>Phase 3 cases (dev_v2, local)</title><style>",
         "body{font:13px system-ui,sans-serif;margin:16px;color:#222} .case{border:1px solid #ccc;border-radius:6px;padding:10px;margin:14px 0}",
         "table{border-collapse:collapse} td,th{border:1px solid #ddd;padding:4px;vertical-align:top;text-align:left} img{display:block}",
         ".ok{color:#0a6b2d;font-weight:600} .no{color:#a11;font-weight:600} .tag{display:inline-block;background:#eef;border-radius:4px;padding:1px 6px;margin:2px}",
         ".gt{background:#fff6d6}</style>",
         "<h1>Phase 3 intermediate results (dev_v2) - local file</h1>",
         "<p>Contains benchmark and manufacturer catalogue images: local research use only, not for the repository or for sharing. "
         "Rows: the five R14 candidates (the GT type highlighted); columns: fixed rank-0 image (C, D0) and query-conditioned image (D1).</p>",
         f"<p>{len(tags)} samples.</p>"]
    for s in sorted(tags):
        q = qs[s]
        g = ev["A1"][s]["gt"]
        shown = pred["D1"][s]["candidates"]["shown"]
        gt_type = rep["gt_types"][s]
        by_view = {im["view"]: im for im in q["images"]}
        H.append(f"<div class='case'><b>{html.escape(s)}</b> " + "".join(f"<span class='tag'>{html.escape(t)}</span>" for t in tags[s]))
        H.append(f"<p>GT: L1 {html.escape(str(g.get('L1')))} | L2 <b>{html.escape(str(g.get('L2')))}</b> | L3 {html.escape(str(g.get('L3')))} | "
                 f"KB type {html.escape(kb.get(rep['gt_types'][s], {}).get('canonical_name', rep['gt_types'][s]))}"
                 f"{'' if rep['gt_types'][s] in [c['type_id'] for c in pred['D1'][s]['candidates']['shown']] else ' (not in the top 5)'}</p>")
        H.append("<table><tr><th>query top view</th><th>query side view</th></tr><tr>"
                 + "".join(f"<td><img src='{img(root / by_view[v]['path'])}'></td>" for v in ("topCam", "sideView")) + "</tr></table>")
        H.append("<table><tr><th>#</th><th>candidate</th><th>fixed image (D0 / C)</th><th>query-conditioned image (D1)</th></tr>")
        d0 = {c["type_id"]: c for c in pred["D0"][s]["candidates"]["shown"]}
        for c in shown:
            t = c["type_id"]
            f_img, d_img = reps.get(d0[t]["reference"]), reps.get(c["reference"])
            sc = c.get("reference_scores") or {}
            H.append(f"<tr class='{'gt' if t == gt_type else ''}'><td>{c['rank']}</td><td>{html.escape(kb[t]['canonical_name'])}<br><small>{html.escape(t)}</small></td>"
                     f"<td>{'<img src=' + chr(39) + img(froot / f_img['file']) + chr(39) + '>' if f_img else '-'}<small>{html.escape(str((f_img or {}).get('modality')))}</small></td>"
                     f"<td>{'<img src=' + chr(39) + img(froot / d_img['file']) + chr(39) + '>' if d_img else '-'}<small>{html.escape(str(sc.get('image_type')))}; "
                     f"top {sc.get('topCam_similarity')}, side {sc.get('sideView_similarity')}, rot {sc.get('matched_rotation')}, score {sc.get('reference_score')}"
                     f"{'; same as fixed' if not sc.get('differs_from_fixed', True) else ''}</small></td></tr>")
        H.append("</table><table><tr><th>run</th><th>L2 answer</th><th>L2</th></tr>")
        for k in SHOW:
            if k in ev and s in ev[k]:
                r = ev[k][s]
                ok = r["L2"]["correct"]
                H.append(f"<tr><td>{html.escape(rep['results'][k]['label'])}</td><td>{html.escape(str((r.get('prediction') or {}).get('L2')))}</td>"
                         f"<td class='{'ok' if ok else 'no'}'>{'correct' if ok else 'wrong'}</td></tr>")
        if "A20" in pred and s in pred["A20"]:
            extra = [kb[t]["canonical_name"] for t in pred["A20"][s]["candidates"]["types"][5:]]
            H.append(f"<tr><td colspan='3'><small>A20 candidates 6-20: {html.escape('; '.join(extra))}</small></td></tr>")
        H.append("</table></div>")
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({len(tags)} samples, {out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
