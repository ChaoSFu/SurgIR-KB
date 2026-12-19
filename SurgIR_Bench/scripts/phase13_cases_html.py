#!/usr/bin/env python3
"""Phase 13 (CCEM) local case page (never committed: dataset images, vendor reference images, GT, knowledge).

Per query: the query image(s); per candidate: the reference image, the knowledge card, the per-attribute comparison of every mode
(query value, reference value, model relation, relation used and why it was voided, comparability, reason), Copeland scores,
the first-stage and final ranks; GT and corrected / broken flags.

  python scripts/phase13_cases_html.py --results results/phase13/main [--view V01] [--stage A]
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

from surgir_bench.bp1 import taxonomy as bp1tax  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.ccem import cards as K  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402

CONFIG = "configs/phase13.yaml"
SHOW = ("M00", "M02", "M03", "M04", "M05", "M06", "M07")


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def thumb(img, w: int = 300) -> str:
    im = img.copy()
    im.thumbnail((w, w))
    b = io.BytesIO()
    im.convert("RGB").save(b, format="JPEG", quality=80)
    return f"<img src='data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}'>"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--view", default="V01")
    ap.add_argument("--stage", default="A")
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--kb-root", default=None)
    ap.add_argument("--out", default="reports/phase13_cases.html")
    a = ap.parse_args()
    c = load_yaml(resolve_path(CONFIG))
    d = resolve_path(a.results)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    tax = bp1tax.load(resolve_path(c["base"]["taxonomy"]))
    gt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    root, kb = resolve_path(a.dataset_root), resolve_path(a.kb_root or c["references"]["kb_root"])
    rows = [x for x in read_jsonl(d / "compare.jsonl") if x["status"] == "success" and not x.get("control") and x["view"] == a.view]
    calls = {(x["mode"], x["top"], x["candidate"]): x for x in rows}
    name = lambda e: tax["type_name"].get(e, e)  # noqa: E731
    body = []
    for t in read_jsonl(d / "score" / a.view / "traces.jsonl"):
        if a.stage not in t["stages"]:
            continue
        s = t["sample_id"]
        r = man["records"][s]
        g = U.gt_labels(gt[s], tax)["type"] if s in gt else None
        pics = [thumb(IN.load_clean(root / man["images"][r["top"]]["top"]["path"]))]
        if a.view == "V02" and r.get("side"):
            pics.append(thumb(IN.load_clean(root / man["images"]["side:" + r["side"]]["side"]["path"])))
        flags = []
        for m in SHOW[1:]:
            o0, o1 = t["orders"]["M00"][0] == g, t["orders"][m][0] == g
            flags.append(f"{m}: {'corrected' if (o1 and not o0) else 'broken' if (o0 and not o1) else ('✓' if o1 else '✗')}")
        crow = []
        for i, e in enumerate(t["candidates"]):
            ref = man["references"][str(man["selection"][r["top"]][e]["ref_index"])]
            rimg = thumb(IN.load_clean(kb / ref["path"]), 180)
            cells = []
            for mode in ("C01", "C02", "C03"):
                mt = t["modes"][mode]
                x = calls.get((mode, r["top"], e))
                if not mt["complete"] or not x:
                    cells.append("<td>-</td>")
                    continue
                rel = mt["relations"].get(e, {})
                tab = "".join(f"<tr><td>{esc(cc['part'])}.{esc(cc['attribute'])}</td><td>{esc(cc['query_observation'])}</td><td>{esc(cc['reference_observation'])}</td>"
                              f"<td>{esc(cc['relation_model'])}</td><td><b>{esc(rel.get(cc['part'] + '.' + cc['attribute'], ['', ''])[0])}</b> {esc(rel.get(cc['part'] + '.' + cc['attribute'], ['', ''])[1] or '')}</td>"
                              f"<td>{esc(cc['comparability'])}</td><td>{esc(cc['reason'])}</td></tr>" for cc in x["parsed"]["comparisons"])
                cells.append(f"<td>S01 Copeland {mt['S01']['copeland'][e]} · S02 {mt['S02']['copeland'][e]} · evidence {mt['S01']['evidence_attributes'][e]}"
                             f"<details><summary>attributes</summary><table><tr><th>attribute</th><th>q</th><th>r</th><th>model</th><th>used</th><th>cmp</th><th>why</th></tr>{tab}</table></details></td>")
            ranks = "".join(f"<td>{t['orders'][m].index(e) + 1}</td>" for m in SHOW)
            crow.append(f"<tr class='{'gt' if e == g else ''}'><td>{i + 1}</td><td>{esc(name(e))}<br><small>ref {ref['index']} {esc(ref['modality'])} {esc(ref['flags_10b9'])}</small></td>"
                        f"<td>{rimg}</td><td><details><summary>card ({man['cards'][e]['n_facts']} facts)</summary><pre>{esc(K.card_text(man['cards'][e]))}</pre></details></td>"
                        + "".join(cells) + ranks + "</tr>")
        fb = {mode: (t["modes"][mode].get("S01") or {}).get("fallback") for mode in ("C01", "C02", "C03")}
        body.append(f"<section><h3>{esc(s)} · GT {esc(name(g))} · {' · '.join(flags)}</h3><div>{''.join(pics)}</div><p>R02 fallback (S01): {esc(fb)}</p>"
                    "<table><tr><th>#</th><th>candidate</th><th>reference</th><th>knowledge</th><th>C01</th><th>C02</th><th>C03</th>"
                    + "".join(f"<th>{m}</th>" for m in SHOW) + f"</tr>{''.join(crow)}</table></section>")
    css = ("body{font-family:-apple-system,sans-serif;margin:16px} img{max-width:300px;margin:2px} table{border-collapse:collapse;font-size:12px}"
           "td,th{border:1px solid #ccc;padding:3px;vertical-align:top} tr.gt{background:#eef8ee} section{border-top:2px solid #333;margin-top:18px} pre{white-space:pre-wrap;max-width:420px}")
    out = resolve_path(a.out)
    out.write_text(f"<!doctype html><meta charset='utf-8'><title>Phase 13 CCEM cases</title><style>{css}</style><h1>Phase 13 (CCEM) cases · {esc(a.view)} · stage {esc(a.stage)}</h1>"
                   f"<p>Local only (dataset and vendor images, GT, knowledge). Green row = GT. 'used' = relation after the frozen consistency rules.</p>{''.join(body)}")
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB), {len(body)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
