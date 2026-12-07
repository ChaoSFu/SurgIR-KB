#!/usr/bin/env python3
"""Local per-sample page of Next Generation phase 1 (evaluation side; holds benchmark images: never committed).

  python scripts/ng1_cases_html.py --dataset-root <UFG-SIC root>     # after scripts/eval_ng1.py -> reports/ng1_cases_dev_v2.html

One block per dev record: the query top / side views, the GT (and its KB type and R14 rank), the R14 top 20 in its four
groups with each group answer (P4 / P5), the pairwise matrix of the R14 top 5 (P3, with the swapped answers where
checked), the final compact sets of P4 / P5 and every method's answer with its L2 / type-level correctness. A filter
selects the records by GT rank, by recovery or degradation against P0 / P1, or by P2 / P3 disagreement. Thumbnails are
embedded, so the file is self-contained.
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

METHODS = ("Top1", "P2", "P3", "P0", "P1", "P4", "P5")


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
    ap.add_argument("--report", default="reports/ng1_dev_v2.json")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--candidates", default="retrieval/candidates_p2_dev_v2")
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--thumb", type=int, default=170)
    ap.add_argument("--out", default="reports/ng1_cases_dev_v2.html")
    a = ap.parse_args()
    rep = read_json(resolve_path(a.report))
    runs = {k: resolve_path(v) for k, v in rep["runs"].items()}
    ev = {k: {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl")} for k, d in runs.items()}
    pred = {k: {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl")} for k, d in runs.items()}
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl")}
    kb = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    ranking = {r["sample_id"]: r["ranking"] for r in read_jsonl(resolve_path(a.candidates) / "B0" / "candidates.jsonl")}
    gtt, rank = rep["gt_types"], rep["gt_rank"]
    ids = sorted(gtt)
    comps = rep["comparisons"]
    root = resolve_path(a.dataset_root)
    name = lambda t: kb[t]["canonical_name"] if t in kb else str(t)  # noqa: E731

    def answer(k, s):
        if k == "Top1":
            return name(ranking[s][0]), None
        r = ev[k][s]
        p = (r.get("prediction") or {}).get("L2")
        return (p if p is not None else f"({r['status']})"), r["L2"]["correct"]

    def tags(s):
        t = []
        t.append("rank 1-5" if rank[s] and rank[s] <= 5 else "rank 6-20" if rank[s] and rank[s] <= 20 else "rank > 20")
        for key, lab in (("P4 vs P0", "P4"), ("P5 vs P0", "P5")):
            if s in comps[key]["L2"]["recovered"]:
                t.append(f"{lab} recovers vs P0")
            if s in comps[key]["L2"]["degraded"]:
                t.append(f"{lab} degrades vs P0")
        for key, lab in (("P4 vs P1", "P4"), ("P5 vs P1", "P5")):
            if s in comps[key]["L2"]["recovered"]:
                t.append(f"{lab} recovers vs P1")
        if pred["P4"][s]["comparison"].get("fallback"):
            t.append("all groups Unknown (fallback)")
        if (pred["P2"][s]["comparison"].get("selected_type")) != pred["P3"][s]["comparison"].get("winner_type"):
            t.append("P2 != P3")
        return t

    all_tags = sorted({x for s in ids for x in tags(s)})
    cache: dict[str, str] = {}

    def img(path: Path) -> str:
        if str(path) not in cache:
            cache[str(path)] = thumb(path, a.thumb)
        return cache[str(path)]

    H = ["<!doctype html><meta charset='utf-8'><title>Next Generation phase 1 cases (dev_v2, local)</title><style>",
         "body{font:13px system-ui,sans-serif;margin:16px;color:#222} .case{border:1px solid #ccc;border-radius:6px;padding:10px;margin:14px 0}",
         "table{border-collapse:collapse;margin:6px 0} td,th{border:1px solid #ddd;padding:3px 5px;vertical-align:top;text-align:left} img{display:block}",
         ".ok{color:#0a6b2d;font-weight:600} .no{color:#a11;font-weight:600} .tag{display:inline-block;background:#eef;border-radius:4px;padding:1px 6px;margin:2px}",
         ".gt{background:#fff1b8} .win{outline:2px solid #2a7;font-weight:600} small{color:#666}</style>",
         "<h1>Next Generation phase 1: small-set candidate comparison (dev_v2) - local file</h1>",
         "<p>Contains benchmark images: local research use only, not for the repository or for sharing. Exploratory dev results. "
         "Yellow = the GT type; green outline = a group winner / pairwise winner.</p>",
         "<p>Filter: <select id='f' onchange='flt()'><option value=''>all records</option>"
         + "".join(f"<option>{html.escape(t)}</option>" for t in all_tags) + "</select> <span id='n'></span></p>",
         "<script>function flt(){var v=document.getElementById('f').value,n=0;document.querySelectorAll('.case').forEach(function(c){"
         "var on=!v||c.dataset.tags.split('|').indexOf(v)>=0;c.style.display=on?'':'none';n+=on})"
         ";document.getElementById('n').textContent=n+' records'}</script>"]
    for s in ids:
        q, g, t = qs[s], ev["P0"][s]["gt"], tags(s)
        by_view = {im["view"]: im for im in q["images"]}
        H.append(f"<div class='case' data-tags='{html.escape('|'.join(t))}'><b>{html.escape(s)}</b> "
                 + "".join(f"<span class='tag'>{html.escape(x)}</span>" for x in t))
        H.append(f"<p>GT: L1 {html.escape(str(g.get('L1')))} | L2 <b>{html.escape(str(g.get('L2')))}</b> | L3 {html.escape(str(g.get('L3')))} | "
                 f"KB type {html.escape(name(gtt[s]))} | R14 rank {rank[s] or '-'}</p>")
        H.append("<table><tr><th>query top view</th><th>query side view</th></tr><tr>"
                 + "".join(f"<td><img src='{img(root / by_view[v]['path'])}'></td>" for v in ("topCam", "sideView")) + "</tr></table>")
        # R14 top 20 in groups, with the P4 group answers
        H.append("<table><tr><th>group</th><th colspan='5'>R14 candidates</th><th>group answer (P4 / P5)</th></tr>")
        for grp in pred["P4"][s]["comparison"]["groups"]:
            ans = grp["answer"]
            lab = f"candidate {ans['choice']}" if ans["status"] == "ok" else ans["status"]
            cells = "".join(f"<td class='{'gt' if x == gtt[s] else ''} {'win' if x == grp['winner'] else ''}'>{grp['ranks'][0] + i}. "
                            f"{html.escape(name(x))}</td>" for i, x in enumerate(grp["types"]))
            H.append(f"<tr><td>{grp['group']}</td>{cells}<td>{html.escape(lab)}</td></tr>")
        H.append("</table>")
        # pairwise matrix of the top 5
        c3 = pred["P3"][s]["comparison"]
        types = c3["types"]
        cell = {}
        for p in c3["pairs"]:
            txt = {"A": name(types[p["i"]]), "B": name(types[p["j"]])}.get(p["answer"], p["answer"] or "invalid")
            if "swapped_answer" in p:
                sw = {"A": name(types[p["j"]]), "B": name(types[p["i"]])}.get(p["swapped_answer"], p["swapped_answer"] or "invalid")
                txt += f"<br><small>swapped: {html.escape(sw)}{'' if p['consistent'] else ' (inconsistent)'}</small>"
            cell[(p["i"], p["j"])] = txt
        H.append("<table><tr><th>P3 pairwise (row vs column)</th>" + "".join(f"<th class='{'gt' if x == gtt[s] else ''}'>{i + 1}. {html.escape(name(x))}</th>"
                                                                            for i, x in enumerate(types)) + "<th>points</th></tr>")
        for i, x in enumerate(types):
            row = "".join(f"<td>{cell.get((i, j), '') if j > i else ''}</td>" for j in range(len(types)))
            H.append(f"<tr><th class='{'gt' if x == gtt[s] else ''} {'win' if x == c3['winner_type'] else ''}'>{i + 1}. {html.escape(name(x))}</th>{row}"
                     f"<td>{c3['points'][i]}</td></tr>")
        H.append(f"</table><small>decisive {c3['decisive']}/10; {'no decisive answer: R14 top 1 kept; ' if c3['prior_fallback'] else ''}"
                 f"{'tie broken by R14 rank; ' if c3['tie_broken_by_rank'] else ''}cycles {c3['cycles']}</small>")
        for k in ("P4", "P5"):
            c = pred[k][s]["comparison"]
            H.append(f"<p>{k} final set: " + ", ".join(f"<span class='{'gt' if x == gtt[s] else ''}'>{html.escape(name(x))}</span>" for x in c["final_set"])
                     + (f" <small>({html.escape(c['fallback'])})</small>" if c.get("fallback") else "") + "</p>")
        H.append("<table><tr><th>method</th><th>answer (L2)</th><th>L2</th></tr>")
        for k in METHODS:
            if k != "Top1" and (k not in ev or s not in ev[k]):
                continue
            ans, ok = answer(k, s)
            if ok is None:
                ok = ranking[s][0] == gtt[s]
            H.append(f"<tr><td>{k}</td><td>{html.escape(str(ans))}</td><td class='{'ok' if ok else 'no'}'>{'correct' if ok else 'wrong'}"
                     f"{' (type)' if k == 'Top1' else ''}</td></tr>")
        H.append("</table></div>")
    H.append("<script>flt()</script>")
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({len(ids)} records, {out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
