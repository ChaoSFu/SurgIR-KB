#!/usr/bin/env python3
"""Phase 12 (V2K) local case page (never committed: dataset images, GT and third-party-derived knowledge).

Per case: TopCam original, working-end crop, SideView; the merged part descriptions; the top-10 candidates with their part
knowledge, part scores and S03 evidence; the M00 / semantic / fused / selective orders; GT and corrected / broken flags.

  python scripts/phase12v2k_cases_html.py --results results/phase12v2k/main [--encoder bge] [--mode V01] [--max-b 60]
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
from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.kave import inputs as IN  # noqa: E402
from surgir_bench.v2k import knowledge_index as KI  # noqa: E402

CONFIG = "configs/phase12v2k.yaml"
SHOW = ("M00", "M04", "M05", "M08", "M09")


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def thumb(img, w: int = 360) -> str:
    im = img.copy()
    im.thumbnail((w, w))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=85)
    return f"<img src='data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}'>"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--encoder", default="bge")
    ap.add_argument("--mode", default="V01")
    ap.add_argument("--max-b", type=int, default=60)
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--out", default="reports/phase12v2k_cases.html")
    a = ap.parse_args()
    c = load_yaml(resolve_path(CONFIG))
    d = resolve_path(a.results)
    root = resolve_path(a.dataset_root)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    idx = read_json(resolve_path(c["outputs"]["index_local"]))
    C = read_json(resolve_path(c["outputs"]["candidates"]))
    tax = bp1tax.load(resolve_path(c["knowledge"]["taxonomy"]))
    gt = {r["sample_id"]: r for r in read_jsonl(resolve_path("benchmark/ground_truth.jsonl"))}
    od = d / "match" / a.encoder / a.mode
    traces = list(read_jsonl(od / "traces.jsonl"))
    name = lambda e: tax["type_name"].get(e, e)  # noqa: E731
    rows = []
    for t in traces:
        s = t["sample_id"]
        g = U.gt_labels(gt[s], tax)["type"] if s in gt else None
        ok = {m: t["orders"][m][0] == g for m in SHOW}
        flag = "corrected" if (not ok["M00"] and (ok["M08"] or ok["M09"])) else ("broken" if (ok["M00"] and not (ok["M08"] and ok["M09"])) else "")
        rows.append((t, g, ok, flag))
    a_rows = [r for r in rows if "A" in r[0]["stages"]]
    b_rows = [r for r in rows if "A" not in r[0]["stages"] and r[3]][: a.max_b]
    body = []
    for t, g, ok, flag in a_rows + b_rows:
        s = t["sample_id"]
        rec = man["records"][s]
        im = man["images"][rec["top"]]
        top = IN.load_clean(root / im["top"]["path"])
        pics = [thumb(top)]
        if (im.get("crop") or {}).get("box"):
            pics.append(thumb(IN.make_crop(top, im["crop"]["box"], 1000)[0]))
        if rec.get("side"):
            pics.append(thumb(IN.load_clean(root / man["images"]["side:" + rec["side"]]["side"]["path"])))
        q = t["query"]
        kn = {e: KI.texts(KI.eval_knowledge(idx, e, C["members"][e])) for e in t["candidates"]}
        cand_rows = []
        for i, e in enumerate(t["candidates"]):
            pp = {p: (v[i] if v[i] is not None else "-") for p, v in t["s02_per_part"].items()}
            cand_rows.append(f"<tr class='{'gt' if e == g else ''}'><td>{i + 1}</td><td>{esc(name(e))}</td>"
                             f"<td>{'<br>'.join(f'<b>{esc(p)}</b>: {esc(x)}' for p, x in kn[e]['K03'].items())}</td>"
                             f"<td>{esc(pp)}</td><td>{esc(t['scores']['M05'][i])}</td>"
                             + "".join(f"<td>{t['orders'][m].index(e) + 1}</td>" for m in SHOW) + "</tr>")
        body.append(f"<section><h3>{esc(s)} · stage {'/'.join(t['stages'])} · {esc(flag)} · GT {esc(name(g))}</h3><div>{''.join(pics)}</div>"
                    f"<p><b>Query parts</b>: {'<br>'.join(f'<b>{esc(p)}</b>: {esc(x)}' for p, x in q['parts'].items())}</p>"
                    f"<p><b>Observed</b>: {esc(t['observed'])} · S02 comparable parts {esc(t['s02_comparable_parts'])} · selective {esc(t['selective'])}</p>"
                    f"<p><b>S03 evidence</b>: {esc(t['s03_evidence'])}</p>"
                    f"<table><tr><th>#</th><th>candidate</th><th>part knowledge (K03)</th><th>S02 part scores</th><th>S03</th>"
                    + "".join(f"<th>{m}</th>" for m in SHOW) + f"</tr>{''.join(cand_rows)}</table>"
                    f"<p>top-1: " + ", ".join(f"{m} {'✓' if ok[m] else '✗'}" for m in SHOW) + "</p></section>")
    css = "body{font-family:-apple-system,sans-serif;margin:16px} img{max-width:360px;margin:2px} table{border-collapse:collapse;font-size:12px} td,th{border:1px solid #ccc;padding:3px;vertical-align:top} tr.gt{background:#eef8ee} section{border-top:2px solid #333;margin-top:18px}"
    out = resolve_path(a.out)
    out.write_text(f"<!doctype html><meta charset='utf-8'><title>Phase 12 V2K cases</title><style>{css}</style><h1>Phase 12 (V2K) cases · {esc(a.encoder)} · {esc(a.mode)}</h1>"
                   f"<p>Local only. Stage A: all 28 exposed items; stage B: up to {a.max_b} corrected / broken dev_v2 records.</p>{''.join(body)}")
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.1f} MB), {len(a_rows)} stage A + {len(b_rows)} stage B cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
