#!/usr/bin/env python3
"""Phase 10B.2 local case page reports/phase10b2_single_view_cases.html (never committed: TopCam benchmark images and
manufacturer reference images; reports/ is git-ignored). GT is used only after evaluation, to label the cases.

Fixed sampling (first 4 records per category in sample-list order): F-T02 wrong / new right, F-T02 right / new wrong, both
right, both wrong (new = F-T02 + H01-corrected ROI Global, the correction that passed its entry rule); records whose original
best ROI-Global reference is the most frequent false reference; same-family confusions of F-T02; E04 correct and harmful
interventions.
"""
from __future__ import annotations

import base64
import html
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_phase10b2 as RB  # noqa: E402

from surgir_bench.common import read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402
from surgir_bench.local_visual_matching import reference_statistics as RS  # noqa: E402


def b64(im: Image.Image, side: int = 220) -> str:
    im = im.convert("RGB")
    s = side / float(max(im.size))
    if s < 1:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-root", default="benchmark")
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--kb-root", default="..")
    c = RB.Ctx(ap.parse_args())
    R = read_json(resolve_path("reports") / "phase10b2_eval.json")
    ps, lab = R["per_sample"], R["case_labels"]
    new = "FH-G-H01"
    loc = read_json(c.p10b1 / "loc" / "R03_queries.json")["results"]
    P = np.load(c.out / "baselines" / "per_reference.npz")
    z = np.load(c.out / "refsim" / "refsim.npz")
    G = RS.rotation_max_matrix(P["G_rot"], 4)
    L = RS.rotation_max_matrix(P["L_rot"], 4)
    Gc = G - 0.5 * z["Bg"][None, :]
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(c.out / d / "rankings" / f"{n}.jsonl")}
          for n, d in (("B04", "baselines"), ("D-G-H00", "ranking"), ("D-L-H00", "ranking"), ("E04", "ranking"), (new, "ranking"))}
    IV = read_json(c.out / "ranking" / "interventions.json")
    ok = lambda n, s: ps[n][s]["pred"] == lab[s]["gt_type"]  # noqa: E731
    top1 = G.argmax(axis=1)
    false_ref = Counter(int(top1[c.rec2t[i]]) for i, s in enumerate(c.ids) if c.ref_types[int(top1[c.rec2t[i]])] not in
                        [t for t in c.types if R["case_labels"][s]["gt_type"] in (t,)])
    hub = false_ref.most_common(1)[0][0] if false_ref else None
    cats = {"F-T02 错，新方法对": [s for s in c.ids if ok(new, s) and not ok("B04", s)], "F-T02 对，新方法错": [s for s in c.ids if ok("B04", s) and not ok(new, s)],
            "两者都对": [s for s in c.ids if ok("B04", s) and ok(new, s)], "两者都错": [s for s in c.ids if not ok("B04", s) and not ok(new, s)],
            "最频繁错误参考图（ROI Global）": [s for i, s in enumerate(c.ids) if hub is not None and int(top1[c.rec2t[i]]) == hub and not ok("D-G-H00", s)],
            "F-T02 同家族混淆": [s for s in c.ids if not ok("B04", s) and ps["B04"][s]["pred"] and lab[s]["gt_L1"] == R["case_labels"][s]["gt_L1"]
                            and c.family.get(rk["B04"][s][0]) == lab[s]["gt_L1"]],
            "E04 正确干预": [s for s in c.ids if IV["E04"][s] and ok("E04", s) and not ok("B04", s)],
            "E04 有害干预": [s for s in c.ids if IV["E04"][s] and ok("B04", s) and not ok("E04", s)]}
    fkb = c.assets["fkb"]
    parts = ["<!doctype html><meta charset='utf-8'><title>Phase 10B.2 single-view cases</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:20px;max-width:1500px}figure{display:inline-block;margin:3px;font-size:11px;vertical-align:top}"
             "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:2px 5px}</style>",
             "<h1>Phase 10B.2 TopCam-only 案例（本地页面，不提交；development-set exploratory evidence）</h1>",
             f"<p>新方法 = {new}（F-T02 + H01 校正 ROI Global）。相似度和参考图只是检索证据，不是已识别的专业医学属性。图像只在本机查看，Agent 未查看。</p>"]
    for cat, ss in cats.items():
        parts.append(f"<h2>{html.escape(cat)}：{len(ss)}</h2>")
        for s in ss[:4]:
            i = c.ids.index(s)
            j = int(c.rec2t[i])
            im = IN.load_query_image(c.data_root, c.timgs[j])
            box = loc[c.cache_rows[j]]["bbox_xyxy"]
            ov = im.copy()
            ImageDraw.Draw(ov).rectangle(box, outline=(0, 200, 0), width=6)
            head = rk["B04"][s][:10]
            refs_o = np.argsort(-G[j])[:3]
            refs_c = np.argsort(-Gc[j])[:3]

            def ref_fig(r, score, prior=None):
                with Image.open(fkb.root / c.reps[r]["file"]) as rim:
                    src = b64(rim, 120)
                cap = f"{c.ref_types[r].replace('type:', '')}<br>{c.reps[r].get('modality')} s={score:.3f}" + (f" B={prior:.3f}" if prior is not None else "")
                return f"<figure><img src='{src}'><figcaption>{cap}</figcaption></figure>"
            parts.append("<div style='border-top:1px solid #aaa;padding:6px 0'>")
            parts.append(f"<figure><img src='{b64(ov)}'><figcaption>TopCam + R03</figcaption></figure><figure><img src='{b64(im.crop(tuple(box)))}'><figcaption>R03 裁剪</figcaption></figure>")
            parts.append("<figure><b>原始最佳参考图（ROI Global）</b><br>" + "".join(ref_fig(int(r), G[j, r], z["Bg"][r]) for r in refs_o) + "</figure>")
            parts.append("<figure><b>校正后最佳参考图（H01）</b><br>" + "".join(ref_fig(int(r), Gc[j, r], z["Bg"][r]) for r in refs_c) + "</figure>")
            gl = [t for t in rk["D-G-H00"][s] if t in head][:5]
            ll = [t for t in rk["D-L-H00"][s] if t in head][:5]
            parts.append(f"<table><tr><th>GT</th><td>{html.escape(lab[s]['gt_type'])}</td></tr><tr><th>F-T02 Top-10</th><td>{', '.join(t.replace('type:', '') for t in head)}</td></tr>"
                         f"<tr><th>ROI Global（候选内）</th><td>{', '.join(t.replace('type:', '') for t in gl)}</td></tr><tr><th>ROI Local（候选内）</th><td>{', '.join(t.replace('type:', '') for t in ll)}</td></tr>"
                         f"<tr><th>{new} Top-1</th><td>{html.escape(str(ps[new][s]['pred']))}</td></tr><tr><th>E04 干预</th><td>{IV['E04'][s]} → {html.escape(str(ps['E04'][s]['pred']))}</td></tr>"
                         f"<tr><th>评价</th><td>F-T02 {'对' if ok('B04', s) else '错'}；新方法 {'对' if ok(new, s) else '错'}</td></tr></table></div>")
    out = resolve_path("reports") / "phase10b2_single_view_cases.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out, {k: len(v) for k, v in cats.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
