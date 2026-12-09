#!/usr/bin/env python3
"""Phase 7A - CAKI diagnostic pages (local only, git-ignored: they embed benchmark images and manufacturer images).

  python scripts/phase7a_caki_html.py --dataset-root <UFG-SIC root>

reports/phase7a_caki_cases.html   per record: query views, I2I / I2T / R14 rankings, the R14 top-5 candidates with their
                                  best-matching reference (manufacturer, representation, independent groups), the
                                  (R14 top-1, c') pairs with their intervention states, R, Q, R_eff and PRF weights, the CAKI
                                  ranking when the fusion stage was run, and the GT (evaluation page). Filters by category.
reports/phase7a_kb_coverage.html  type x manufacturer / representation coverage of the frozen gallery (counts only).
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.phase7a_caki import assets as A  # noqa: E402
from surgir_bench.phase7a_caki import evaluation as EV  # noqa: E402
from surgir_bench.phase7a_caki import evidence as ev  # noqa: E402
from surgir_bench.phase7a_caki import fusion  # noqa: E402
from surgir_bench.phase7a_caki import pipeline as P  # noqa: E402
from surgir_bench.phase7a_caki import variants as V  # noqa: E402

CSS = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:16px;color:#222}h1{font-size:20px}
.case{border:1px solid #ccc;border-radius:6px;padding:10px;margin:12px 0}.hide{display:none}
img{max-height:150px;border:1px solid #ddd;margin:2px}table{border-collapse:collapse;font-size:12px;margin:6px 0}
td,th{border:1px solid #ddd;padding:2px 5px;text-align:right}th{background:#f4f4f4}td.l,th.l{text-align:left}
.ok{color:#0a7a2a;font-weight:600}.bad{color:#b00020;font-weight:600}.tag{display:inline-block;background:#eef;border-radius:4px;padding:1px 6px;margin:1px;font-size:11px}
.cands{display:flex;flex-wrap:wrap;gap:8px}.cand{font-size:11px;width:170px}.gt{outline:3px solid #0a7a2a}"""


def thumb(path: Path, side: int = 160) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=A.CONFIG)
    ap.add_argument("--out", default=P.OUT)
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    a = ap.parse_args()
    cfg = A.load_config(a.config)
    out, rep = resolve_path(a.out), resolve_path(a.reports)
    assets = A.load_assets(cfg, resolve_path(a.kb_root))
    types = assets.types
    tix = {t: j for j, t in enumerate(types)}
    name = {t: (assets.cards.get(t) or {}).get("canonical_name", t) for t in types}
    meta = read_jsonl(out / "reference_metadata.jsonl")
    gt = EV.GT(cfg, assets.ids, resolve_path)
    base = {k: P.read_rankings(out / "rankings" / f"{f}.jsonl") for k, f in (("i2i", "CAKI-B0_I2I"), ("i2t", "CAKI-B1_I2T"), ("r14", "CAKI-B2_R14"))}
    E = P.load_evidence(out / "evidence.npz")
    row_of = P.row_index(E)
    rel = ev.reliability(E["counts"], V.STRUCT, 2.0)
    gate = read_json(rep / "phase7a_gate.json") if (rep / "phase7a_gate.json").exists() else {"decision": "not evaluated"}
    caki = P.read_rankings(out / "variants" / "CAKI-08.jsonl") if (out / "variants" / "CAKI-08.jsonl").exists() else None
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(cfg["data"]["questions"]))}
    droot = resolve_path(a.dataset_root)
    from surgir_bench.retrieval.visual import load_fineg_kb
    fkb = load_fineg_kb(resolve_path(cfg["frozen"]["fineg_kb"]))
    ref_thumb = {}
    groups = defaultdict(set)
    mfrs = defaultdict(set)
    for m in meta:
        groups[m["class_id"]].add(m["duplicate_group_id"])
        mfrs[m["class_id"]].add(m["manufacturer"])
    k = int(cfg["candidates"]["k"])
    cases = []
    for qi, s in enumerate(assets.ids):
        g = gt.lab[s]
        r14 = base["r14"][s]
        tags = []
        i2i_ok = gt.eval_type(base["i2i"][s][0]) == g["type"]
        i2t_ok = gt.eval_type(base["i2t"][s][0]) == g["type"]
        r14_ok = gt.eval_type(r14[0]) == g["type"]
        tags.append("r14-correct" if r14_ok else "r14-wrong")
        if gt.eval_type(base["i2i"][s][0]) != gt.eval_type(base["i2t"][s][0]):
            tags.append("modality-disagreement")
        if (i2i_ok or i2t_ok) and not r14_ok:
            tags.append("recoverable")
        if len(mfrs[g["kb_type"]]) == 1:
            tags.append("insufficient-coverage")
        pair_rows, any_missing, sbw = [], False, False
        t0 = tix[r14[0]]
        for t in r14[1:k]:
            j = tix[t]
            i = row_of[(qi, min(t0, j), max(t0, j))]
            cnt = E["counts"][i]
            any_missing |= bool(cnt[[ev.FAM[f] for f in V.STRUCT], ev.MIS].sum() > 0)
            w = fusion.weights(float(rel["R_eff"][i]), 0.5)
            d = E["d0"][i, 0] * (1 if t0 < j else -1)
            st = " ".join(f"{f}:{cnt[ev.FAM[f], ev.SUP]}/{cnt[ev.FAM[f], ev.CON]}/{cnt[ev.FAM[f], ev.TIE]}/{cnt[ev.FAM[f], ev.MIS]}/{cnt[ev.FAM[f], ev.NOP]}"
                          for f in V.STRUCT)
            pair_rows.append(f"<tr><td class='l'>{html.escape(name[t])}</td><td>{d:+.4f}</td><td class='l'>{st}</td><td>{f3(rel['R'][i])}</td>"
                             f"<td>{f3(rel['Q'][i])}</td><td>{f3(rel['R_eff'][i])}</td><td>{w[0]:.3f} / {w[1]:.3f}</td></tr>")
        for t in r14[:k]:
            if t == g["kb_type"]:
                continue
            j, gi = tix[t], tix[g["kb_type"]]
            i = row_of.get((qi, min(gi, j), max(gi, j)))
            if i is not None and g["kb_type"] in r14[:k] and gt.eval_type(t) != g["type"]:
                dd = E["d0"][i, 0] * (1 if gi < j else -1)
                if dd < 0 and rel["R"][i] == 1.0:
                    sbw = True
        if any_missing:
            tags.append("missing-evidence")
        if sbw:
            tags.append("stable-but-wrong")
        if caki is not None:
            c_ok = gt.eval_type(caki[s][0]) == g["type"]
            if not r14_ok and c_ok:
                tags.append("r14-wrong-caki-correct")
            if r14_ok and not c_ok:
                tags.append("r14-correct-caki-wrong")
        imgs = ""
        for v in ("topCam", "sideView"):
            mm = next(x for x in qs[s]["images"] if x["view"] == v)
            p = droot / mm["path"]
            imgs += f"<img src='{thumb(p)}' title='{v}'>" if p.exists() else f"<span class='tag'>{v} image not found</span>"
        cand = []
        for t in r14[:5]:
            j = tix[t]
            cols = np.nonzero(assets.ref_type_idx == j)[0]
            best = cols[int(np.argmax(assets.S_top[qi, cols]))]
            r = assets.refs[best]
            if r["image_id"] not in ref_thumb:
                ref_thumb[r["image_id"]] = thumb(fkb.root / r["file"], 120)
            m = meta[best]
            cand.append(f"<div class='cand{' gt' if t == g['kb_type'] else ''}'><img src='{ref_thumb[r['image_id']]}'><br>{html.escape(name[t])}<br>"
                        f"{m['manufacturer']} / {m['representation_type']}<br>{len(groups[t])} groups, {len(mfrs[t])} manufacturers</div>")
        rk = lambda o: ", ".join(("<b>" + html.escape(name[x]) + "</b>") if x == g["kb_type"] else html.escape(name[x]) for x in o[:10])  # noqa: E731
        cases.append(f"<div class='case' data-tags='{' '.join(tags)}'><b>{html.escape(s)}</b> "
                     f"GT: <b>{html.escape(name.get(g['kb_type'], g['kb_type']))}</b> ({html.escape(g['L1'])}) "
                     f"<span class='{'ok' if r14_ok else 'bad'}'>R14 {'correct' if r14_ok else 'wrong'}</span> "
                     + "".join(f"<span class='tag'>{t}</span>" for t in tags) + f"<br>{imgs}"
                     f"<table><tr><th class='l'>I2I</th><td class='l'>{rk(base['i2i'][s])}</td></tr><tr><th class='l'>I2T</th><td class='l'>{rk(base['i2t'][s])}</td></tr>"
                     f"<tr><th class='l'>R14</th><td class='l'>{rk(r14)}</td></tr><tr><th class='l'>CAKI-08</th><td class='l'>"
                     f"{rk(caki[s]) if caki else 'not run (gate ' + html.escape(gate.get('decision', '?')) + ')'}</td></tr></table>"
                     f"<div class='cands'>{''.join(cand)}</div>"
                     f"<table><tr><th class='l'>R14 top-1 vs</th><th>I2I margin</th><th class='l'>states S/C/T/M/N per family</th><th>R</th><th>Q</th><th>R_eff</th>"
                     f"<th>PRF weight I2I / I2T</th></tr>{''.join(pair_rows)}</table></div>")
    filters = ["r14-wrong", "r14-correct", "modality-disagreement", "recoverable", "missing-evidence", "stable-but-wrong", "insufficient-coverage",
               "r14-wrong-caki-correct", "r14-correct-caki-wrong"]
    js = ("<script>function f(){const on=[...document.querySelectorAll('input.flt:checked')].map(x=>x.value);"
          "document.querySelectorAll('.case').forEach(c=>{const t=c.dataset.tags.split(' ');c.classList.toggle('hide',on.length>0&&!on.every(x=>t.includes(x)));});}</script>")
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 7A CAKI cases (dev_v2, local only)</title><style>{CSS}</style>{js}</head><body>"
            f"<h1>Phase 7A CAKI diagnostic cases - dev_v2 (local only: benchmark and manufacturer images)</h1>"
            f"<p>Gate: <b>{html.escape(str(gate.get('decision')))}</b>. Pair states per family: SUPPORT / CONFLICT / TIE / MISSING / NO_OP. "
            f"PRF weights use the protocol's mapping q = 0.5 + R_eff with I2T neutral (one-sided)"
            f"{'' if caki else '; they were not applied because the fusion stage did not run'}.</p><p>"
            + "".join(f"<label><input type='checkbox' class='flt' value='{x}' onchange='f()'> {x}</label> " for x in filters)
            + "</p>" + "".join(cases) + "</body></html>")
    (rep / "phase7a_caki_cases.html").write_text(page, encoding="utf-8")
    cov = read_json(out / "coverage_audit.json")
    ms = sorted(cov["manufacturers"])
    rows = "".join(f"<tr><td class='l'>{html.escape(name[t])}</td>" + "".join(f"<td style='background:rgba(40,120,200,{min(1, cov['class_x_manufacturer'][t][m] / 5):.2f})'>"
                                                                       f"{cov['class_x_manufacturer'][t][m]}</td>" for m in ms)
                   + "".join(f"<td>{cov['class_x_representation'][t][p]}</td>" for p in ("photo", "illustration"))
                   + f"<td>{len(groups[t])}</td><td>{len(mfrs[t])}</td></tr>" for t in types)
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 7A KB coverage</title><style>{CSS}</style></head><body>"
            f"<h1>Phase 7A - FineG KB v1 coverage (373 references, 94 types; counts only)</h1>"
            f"<table><tr><th class='l'>type</th>{''.join(f'<th>{m}</th>' for m in ms)}<th>photo</th><th>illustration</th><th>groups</th><th>manufacturers</th></tr>"
            f"{rows}</table></body></html>")
    (rep / "phase7a_kb_coverage.html").write_text(page, encoding="utf-8")
    print("written: reports/phase7a_caki_cases.html, reports/phase7a_kb_coverage.html")
    return 0


def f3(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


if __name__ == "__main__":
    sys.exit(main())
