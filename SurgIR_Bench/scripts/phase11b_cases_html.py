#!/usr/bin/env python3
"""Phase 11B case report (local HTML, never committed: it embeds dataset images and the answer key).

  python scripts/phase11b_cases_html.py --results results/phase11b/main [--items V005,V079]

Per item: the inputs KAVE acquired, every method's choice in both orders (correct / wrong marked after the fact), the KAVE
trace (per view: jaw state, attribute value / visibility / UNKNOWN reason; verification: SUPPORT / CONTRADICT; decision or
F-T02 fallback) and the human E01 record. Post-hoc diagnostic only.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(BENCH / "scripts"))

from surgir_bench.common import read_json, read_jsonl, resolve_path  # noqa: E402
import phase11a2_prepare as PP  # noqa: E402


def thumb(path: Path, side: int = 360) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--items")
    ap.add_argument("--dataset-root", default="FGVC12_CVPR2025_Datasets")
    ap.add_argument("--out", default="reports/phase11b_cases.html")
    a = ap.parse_args()
    c = PP.cfg()
    d = resolve_path(a.results)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    key = read_json(resolve_path(c["items"]["key"]))["items"]
    ov = PP.overlay(c)
    e01 = {v["id"]: v["review"]["B"] for v in read_json(resolve_path(ov["review"]["file"]))["visual"]}
    rows = {m: read_jsonl(d / f"{m}.jsonl") for m in c["methods"] if (d / f"{m}.jsonl").exists()}
    want = set(a.items.split(",")) if a.items else None
    root = resolve_path(a.dataset_root)
    crops = resolve_path(c["outputs"]["crops_dir"])
    parts = ["<!doctype html><meta charset='utf-8'><title>Phase 11B cases</title><style>body{font-family:sans-serif;margin:16px}"
             "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:2px 5px}.ok{background:#e6f4ea}.no{background:#fce8e6}"
             "img{height:180px;margin-right:6px;border:1px solid #ccc}.card{border:1px solid #bbb;margin:12px 0;padding:8px}</style>",
             f"<h2>Phase 11B case report - {html.escape(d.name)} (post-hoc, contains GT; local only)</h2>"]
    for it in man["items"]:
        iid = it["id"]
        if want and iid not in want:
            continue
        gt = key[iid]["answer"]
        b8 = next((r for r in rows.get("B08", []) if r["item"] == iid), None)
        imgs = [("TopCam", thumb(root / it["top"]["path"])), ("crop", thumb(crops / f"{iid}_crop.png")), ("SideView", thumb(root / it["side"]["path"]))]
        parts.append(f"<div class='card'><b>{iid}</b> {it['pair']} · GT {gt} · A = {html.escape(it['candidates']['A']['name'])}, "
                     f"B = {html.escape(it['candidates']['B']['name'])} · F-T02 order {it['baseline']['order']}<br>" +
                     "".join(f"<img title='{t}' src='{s}'>" for t, s in imgs))
        parts.append("<table><tr><th>method</th><th>AB</th><th>BA</th><th>views</th></tr>")
        for m, rs in rows.items():
            mine = [r for r in rs if r["item"] == iid]
            if not mine:
                continue
            if "order" in mine[0]:
                o = {r["order"]: r["choice"] for r in mine}
                cells = "".join(f"<td class='{'ok' if o.get(x) == gt else 'no'}'>{o.get(x)}</td>" for x in ("AB", "BA"))
                views = "+".join(mine[0]["views"])
            elif m == "B08":
                cells = f"<td class='{'ok' if mine[0]['choice'] == gt else 'no'}' colspan=2>{mine[0]['choice']} ({mine[0]['decision_source']})</td>"
                views = "+".join(mine[0]["acquired"])
            else:
                cells = f"<td class='{'ok' if mine[0]['mapped_choice'] == gt else 'no'}' colspan=2>mapped {mine[0]['mapped_choice']}</td>"
                views = "+".join(mine[0]["views"])
            parts.append(f"<tr><td>{m}</td>{cells}<td>{views}</td></tr>")
        parts.append("</table>")
        if b8:
            parts.append("<p><b>KAVE trace</b></p><table><tr><th>step</th><th>view</th><th>trigger</th><th>jaw</th><th>attributes</th></tr>")
            for k, s in enumerate(b8["steps"], 1):
                at = "; ".join(f"{sid}={e['value']}/{e['visibility']}/{e['reason'] or ''}{' ✓' if e['definitive'] else ''}" for sid, e in s["evidence"].items())
                parts.append(f"<tr><td>{k}</td><td>{s['view']}</td><td>{html.escape(s['trigger'])}</td><td>{s['jaw_state'].get('value')}</td><td>{html.escape(at)}</td></tr>")
            v = b8["verification"]
            parts.append(f"</table><p>verification: support {v['support']}, contradict {v['contradict']}, conflicts {v['conflict_attributes']} → "
                         f"{html.escape(v['why'])}; final {b8['final']}</p>")
        h = e01.get(iid)
        if h:
            parts.append("<p>human E01: " + html.escape("; ".join(f"{an.split('.')[1]}={o['value']}/{o.get('visibility')}/{o.get('unknown_reason') or ''}"
                                                                  for an, o in h["obs"].items())) + "</p>")
        parts.append("</div>")
    out = resolve_path(a.out)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"-> {out} ({round(out.stat().st_size / 1e6, 1)} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
