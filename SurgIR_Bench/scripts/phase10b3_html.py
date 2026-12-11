#!/usr/bin/env python3
"""Phase 10B.3 local pages (contain benchmark images and manufacturer reference images; never committed).

  python scripts/phase10b3_html.py review    # reports/phase10b3_part_review.html: fixed sample (seed 0) of 30 queries + 30 references;
                                              # image, foreground, PCA axis, region squares, roles, invalid / ambiguous reasons; NO GT
  python scripts/phase10b3_html.py cases     # reports/phase10b3_evidence_cases.html: success / failure / knowledge-insufficient /
                                              # localization-failure / wrong-visual-preference / fallback cases (post-hoc GT)
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import ENV_OVERRIDES, read_json, read_jsonl, resolve_path  # noqa: E402
from surgir_bench.kdver import matching as M  # noqa: E402
from surgir_bench.kdver import parts as PT  # noqa: E402
from surgir_bench.local_visual_matching import inputs as IN  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
RUN = __import__("run_phase10b3")
COL = {"END_A": (230, 60, 60), "CENTER": (60, 160, 60), "END_B": (60, 90, 230)}


def b64(im: Image.Image, side: int = 260) -> str:
    im = im.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def overlay(im: Image.Image, p: dict) -> Image.Image:
    o = im.convert("RGB").copy()
    dr = ImageDraw.Draw(o)
    ax = p["axial"]
    if ax.get("status") == "OK":
        c, u = np.array(ax["c"]), np.array(ax["u"])
        a, b = c + ax["t_min"] * u, c + ax["t_max"] * u
        dr.line([tuple(a), tuple(b)], fill=(255, 200, 0), width=max(2, o.width // 200))
        for r, g in p["axial_regions"].items():
            if r not in COL:
                continue
            ctr, s = np.array(g["center"]), g["side"] / 2
            v = np.array([-u[1], u[0]])
            pts = [ctr + s * (sx * u + sy * v) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            dr.polygon([tuple(x) for x in pts], outline=COL[r], width=max(2, o.width // 250))
    return o


def describe(p: dict) -> str:
    ax, ro = p["axial"], p["role"]
    s = f"axis: {ax.get('status')}"
    if ax.get("reason"):
        s += f" ({html.escape(str(ax['reason']))})"
    if "eig_ratio" in ax:
        s += f", λ2/λ1 {ax['eig_ratio']}"
    s += f"<br>role: {ro.get('status')}"
    if ro.get("working_end"):
        s += f", working end = {ro['working_end']}"
    if ro.get("d"):
        s += f" (d {ro['d']})"
    s += f"<br>180° consistent: {p.get('rotation_consistent')}"
    return s


def page(title: str, body: list[str], note: str) -> str:
    css = "body{font-family:sans-serif;margin:16px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px;vertical-align:top;font-size:12px}"
    return f"<html><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head><body><h2>{title}</h2><p>{note}</p>{''.join(body)}</body></html>"


def review(a) -> int:
    c = RUN.Ctx(a)
    Q = read_json(c.out / "parts" / "query_parts.json")
    R = read_json(c.out / "parts" / "reference_parts.json")
    rng = np.random.default_rng(0)
    qs, rs = sorted(rng.choice(len(Q), 30, replace=False).tolist()), sorted(rng.choice(len(R), 30, replace=False).tolist())
    rows = ["<h3>Queries (TopCam)</h3><table><tr><th>#</th><th>image + axis + regions</th><th>status</th></tr>"]
    for j in qs:
        im = IN.load_query_image(c.data_root, c.timgs[j])
        rows.append(f"<tr><td>q{j}</td><td>{b64(overlay(im, Q[j]), 320)}</td><td>{describe(Q[j])}<br>R03: {Q[j]['r03_status']}</td></tr>")
    rows.append("</table><h3>References</h3><table><tr><th>#</th><th>image + axis + regions</th><th>status</th></tr>")
    for i in rs:
        im = IN.load_reference(c.assets["fkb"], c.reps[i]).convert("RGB")
        rows.append(f"<tr><td>r{i} ({R[i]['modality']})</td><td>{b64(overlay(im, R[i]), 320)}</td><td>{describe(R[i])}</td></tr>")
    rows.append("</table><p>Review: is the axis along the instrument; are END_A (red) / CENTER (green) / END_B (blue) complete; is the "
                "working-end label on the jaws / blades / tip? Class labels and recognition results are deliberately not shown.</p>")
    out = resolve_path("reports/phase10b3_part_review.html")
    out.write_text(page("Phase 10B.3 part review (no GT)", rows, "Fixed sample, seed 0. Local file: contains benchmark and manufacturer images."))
    print(out)
    return 0


def cases(a) -> int:
    c = RUN.Ctx(a)
    E = read_json(resolve_path("reports/phase10b3_eval.json"))
    Q = read_json(c.out / "parts" / "query_parts.json")
    R = read_json(c.out / "parts" / "reference_parts.json")
    FT = RUN.Feats(c.out / "parts")
    rows = {(r["sample_id"], r["a"], r["b"]): r for r in read_jsonl(c.out / "evidence" / "pairs.jsonl")}
    names = {}
    for r in read_jsonl(c.kb / "data/knowledge_cards/instrument_type_cards.jsonl"):
        names[r["instrument_type_id"]] = r["canonical_name"]
    cats = {"success (part prefers GT, F-T02 Top-1 wrong)": [], "failure (part prefers the distractor)": [],
            "knowledge insufficient (no usable difference)": [], "localization failure / role ambiguous": [],
            "wrong visual preference despite selected knowledge": [], "no part evidence (final recognition not run)": []}
    used = {k: set() for k in cats}
    for s, ents in E["gt_pairs"].items():
        i = c.ids.index(s)
        j = int(c.rec2t[i])
        q = Q[j]
        for e in sorted(ents, key=lambda x: not x["top1"]):                # F-T02 Top-1 distractor pairs first
            v4, kn = e["vals"]["M04"], e["knowledge"]
            keys = []
            if q["axial"]["status"] != "OK" or q["role"]["status"] != "OK":
                keys.append("localization failure / role ambiguous")
            elif v4 is None:
                keys.append("no part evidence (final recognition not run)")
            else:
                if kn == "SELECTED" and v4 == 0:
                    keys.append("wrong visual preference despite selected knowledge")
                if kn in ("NO_KNOWLEDGE", "FULL_ONLY"):
                    keys.append("knowledge insufficient (no usable difference)")
                keys.append("success (part prefers GT, F-T02 Top-1 wrong)" if v4 == 1 and e["top1"] else
                            ("failure (part prefers the distractor)" if v4 == 0 else None))
            for key in keys:
                if key and len(cats[key]) < 6 and j not in used[key]:
                    cats[key].append((s, j, e))
                    used[key].add(j)
                    break
    body = []
    for cat, items in cats.items():
        body.append(f"<h3>{html.escape(cat)} ({len(items)})</h3><table><tr><th>query</th><th>pair / knowledge</th><th>query part</th><th>GT reference part</th>"
                    f"<th>distractor reference part</th><th>similarities</th></tr>")
        for s, j, e in items:
            gt, ot = e["gt"], e["other"]
            r = rows.get((s, gt, ot)) or rows.get((s, ot, gt))
            q = Q[j]
            im = IN.load_query_image(c.data_root, c.timgs[j])
            sem = PT.semantic_map(q["role"]) if q["axial"]["status"] == "OK" else {}
            part = (r["knowledge"]["region"] if r["knowledge"]["status"] == "SELECTED" else "WORKING_END")
            g = sem.get(part)
            qcrop = PT.affine_crop(im, q["axial_regions"][g]["center"], q["axial"]["u"], q["axial_regions"][g]["side"], q["fill"]) if g else None
            cells = []
            sims = []
            for t in (gt, ot):
                best, bk = None, None
                qf = FT.get(f"q{j}|axial|{g}|0") if g else None
                for x in R:
                    if x["type_id"] != t or x["axial"]["status"] != "OK":
                        continue
                    rg = PT.semantic_map(x["role"]).get(part)
                    for o in (0, 180):
                        k = f"r{x['index']}|axial|{rg}|{o}"
                        if qf is not None and rg and k in FT.pos:
                            v = float(FT.get(k) @ qf)
                            if best is None or v > best:
                                best, bk = v, (x, rg, o)
                if bk:
                    x, rg, o = bk
                    rim = IN.load_reference(c.assets["fkb"], c.reps[x["index"]]).convert("RGB")
                    cr = PT.affine_crop(rim, x["axial_regions"][rg]["center"], x["axial"]["u"], x["axial_regions"][rg]["side"], x["fill"])
                    cells.append(b64(cr.rotate(o), 200) + f"<br>{x['image_id']} ({x['modality']})")
                else:
                    cells.append("no valid reference part")
                sims.append(best)
            attrs = "; ".join(f"{d}: " + ", ".join(f"{at['attribute']} {at.get(gt) or at.get(r['a'])} vs {at.get(ot) or at.get(r['b'])}"
                                                    for at in v) for d, v in r["knowledge"]["dimensions"].items()) or "none"
            pref = "GT" if e["vals"]["M04"] == 1 else ("distractor" if e["vals"]["M04"] == 0 else ("tie" if e["vals"]["M04"] == 0.5 else "missing"))
            body.append(f"<tr><td>{b64(overlay(im, q), 220)}<br>{s}</td><td>GT (post hoc): {html.escape(names.get(gt, gt))}<br>distractor: "
                        f"{html.escape(names.get(ot, ot))} (is the F-T02 Top-1: {'yes' if e['top1'] else 'no'})<br>knowledge: {r['knowledge']['status']} {r['knowledge']['region'] or ''}"
                        f"<br>attributes: {html.escape(attrs)}<br>(sources: KB v1 type cards, fact ids in the attribute index)</td>"
                        f"<td>{b64(qcrop, 200) if qcrop else 'no query part'}<br>{part} = {g}</td><td>{cells[0]}</td><td>{cells[1]}</td>"
                        f"<td>GT {sims[0] if sims[0] is None else round(sims[0], 4)}<br>distractor {sims[1] if sims[1] is None else round(sims[1], 4)}"
                        f"<br>visual preference: {pref}</td></tr>")
        body.append("</table>")
    out = resolve_path("reports/phase10b3_evidence_cases.html")
    out.write_text(page("Phase 10B.3 evidence cases (post-hoc GT)", body, "Local file only: contains benchmark and manufacturer images. "
                        "Part similarity is category-preference evidence, not a verification of teeth, serrations or other attributes. "
                        "Final recognition was not run (evidence gate failed): no case shows a classification decision. "
                        "Display fix (Phase 10B.4 stage 0): the distractor column used to call every distractor the F-T02 Top-1."))
    print(out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("page", choices=["review", "cases"])
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    a = ap.parse_args()
    return {"review": review, "cases": cases}[a.page](a)


if __name__ == "__main__":
    sys.exit(main())
