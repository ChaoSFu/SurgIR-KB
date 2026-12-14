#!/usr/bin/env python3
"""Phase 10B.8 local confusion-pair page (never committed: it embeds test_v2 and reference images) -> reports/phase10b8_cases.html

  python scripts/phase10b8_html.py [--split test]   # after phase10b8_analysis.py and phase10b8_knowledge.py

Per focus pair (GT -> confuser): up to 4 query images whose F-T02, A04 or C10 Top-1 is the confuser, all reference images of both
sides, the GT / confuser ranks under F-T02, A04, C10 and C11, the GT family and C10's predicted family, the KB attributes of both
sides (usable attributes, type-pair differences, KB card differences, comparable value differences) and the rule-based labels.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import read_json, read_jsonl, resolve_path, utc_now  # noqa: E402

RUN7 = __import__("run_phase10b7")
SHOW = ("C07", "C05", "C10", "C11")
LAB = {"C07": "F-T02", "C05": "A04", "C10": "C10", "C11": "C11"}


def uri(im, side):
    s = side / max(im.size)
    t = im.convert("RGB").resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    buf = io.BytesIO()
    t.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def short(t):
    return html.escape(str(t).replace("type:", "").replace("merged:", "merged:"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    a0 = ap.parse_args()
    a = type("A", (), {"benchmark_root": "benchmark", "dataset_root": "FGVC12_CVPR2025_Datasets", "kb_root": ".."})()
    c = RUN7.Ctx(a, a0.split)
    R = read_json(resolve_path(f"reports/phase10b8_{a0.split}.json"))
    K = read_json(resolve_path("reports/phase10b8_knowledge.json"))
    rk = {n: {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(f"retrieval/phase10b7_test_v2/{a0.split}/rankings/{n}.jsonl"))} for n in SHOW}
    fkb = c.assets["fkb"]
    ev = None
    from surgir_bench.bp1 import taxonomy as bp1tax
    tax = bp1tax.load(resolve_path("benchmark/phase1_taxonomy_v1.json"))
    ev = tax["eval_type"]
    erank = lambda r, e: next((i + 1 for i, t in enumerate(r) if ev.get(t, t) == e), None)  # noqa: E731
    head = ["<html><head><meta charset='utf-8'><title>Phase 10B.8 confusion pairs (local)</title><style>body{font:13px sans-serif;margin:16px}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 6px;vertical-align:top}figure{display:inline-block;margin:3px;vertical-align:top}"
            "figcaption{font-size:11px;color:#555}.pair{border-top:2px solid #333;margin-top:16px;padding-top:6px}</style></head><body>",
            f"<h2>Phase 10B.8 confusion pairs - {a0.split}_v2 TopCam-only (RETROSPECTIVE DIAGNOSTIC; test_v2 used before)</h2>",
            "<p>Labels are rule-based (protocol section 7). Image-information and visual-representation labels are hypotheses: inspect the images below; "
            "nothing here verifies a failure cause.</p>"]
    body = []
    for p in R["d05"]["focus_pairs"]:
        key = f"{p['gt']} -> {p['confuser']}"
        kv = K["pairs"][key]
        kb = kv["kb"]
        labels = kv["splits"].get(a0.split, {}).get("labels", [])
        body.append(f"<div class='pair'><h3>{short(p['gt'])} &rarr; {short(p['confuser'])} ({'same family' if p['same_family'] else 'cross family'}: "
                    f"{short(p['gt_family'])} / {short(p['confuser_family'])}){' - predefined' if p['predefined'] else ''}</h3>"
                    f"<p>GT queries {p['gt_queries']} ({p['unique_images']} images); errors GT&rarr;confuser: "
                    + ", ".join(f"{LAB.get(n, n)} {v}" for n, v in p["errors"].items()) + "; reverse: "
                    + ", ".join(f"{LAB.get(n, n)} {v}" for n, v in p["reverse_errors"].items())
                    + f"<br>GT-vs-confuser win rate per branch: " + ", ".join(f"{b} {v}" for b, v in p["branch_win"].items())
                    + f"<br><b>labels:</b> {', '.join(labels)}</p>")
        rows = "".join(f"<tr><td>{short(t)}</td><td>{', '.join(v) or '-'}</td></tr>" for t, v in kb["usable_attributes"].items())
        comp = "".join(f"<tr><td>{html.escape(x['attribute'])}</td><td>{html.escape(', '.join(x['gt_values'][:6]))}</td><td>{html.escape(', '.join(x['confuser_values'][:6]))}</td>"
                       f"<td>{'yes' if x['usable_both'] else 'no'}</td></tr>" for x in kb["comparable_value_differences"])
        body.append(f"<table><tr><th>KB type</th><th>usable attributes</th></tr>{rows}</table>"
                    f"<p>type-pair differences (usable, both sides): {html.escape(', '.join(kb['differing_attributes']) or 'none')}; KB card 'different': "
                    f"{html.escape(', '.join(kb['card_different_attributes']) or 'none')}; references GT {kb['references']['gt']} / confuser {kb['references']['confuser']}</p>"
                    f"<table><tr><th>attribute with differing values</th><th>GT values</th><th>confuser values</th><th>usable on both</th></tr>{comp}</table>")
        for side, ts in (("GT", p["gt_kb_types"]), ("confuser", p["confuser_kb_types"])):
            figs = "".join(f"<figure><img src='{uri(c.IN.load_reference(fkb, r), 130)}'><figcaption>{short(r['type_id'])} ({r.get('modality')})</figcaption></figure>"
                           for r in fkb.reps if r["type_id"] in ts)
            body.append(f"<div><b>{side} references</b><br>{figs}</div>")
        shown = 0
        seen = set()
        for i, s in enumerate(c.ids):
            v = R["per_record"][s]
            if v["gt"] != p["gt"] or v["image"] in seen or not any(v["pred"][n] == p["confuser"] for n in ("C07", "C05", "C10")):
                continue
            seen.add(v["image"])
            im = c.IN.load_query_image(c.data_root, c.top[i])
            cells = "".join(f"<td>{LAB[n]}: GT rank {erank(rk[n][s], p['gt'])}, confuser rank {erank(rk[n][s], p['confuser'])}<br>top-3: "
                            + ", ".join(short(t) for t in rk[n][s][:3]) + "</td>" for n in SHOW)
            body.append(f"<div><figure><img src='{uri(im, 240)}'><figcaption>{html.escape(s)}; GT family {short(v['gt_L1'])}; C10 family {short(v['C10_family'])}</figcaption></figure>"
                        f"<table><tr>{cells}</tr></table></div>")
            shown += 1
            if shown >= 4:
                break
        body.append("</div>")
    out = resolve_path(f"reports/phase10b8_cases_{a0.split}.html")
    out.write_text("\n".join(head + body + [f"<p>generated {utc_now()}</p></body></html>"]))
    print(out, round(out.stat().st_size / 1e6, 1), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
