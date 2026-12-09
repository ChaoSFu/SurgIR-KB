#!/usr/bin/env python3
"""HOSPI external validation, phase 2: evaluation of the frozen-KB single-view retrieval H01-H04 (evaluation side).

  python scripts/eval_hospi_retrieval.py            # after scripts/run_hospi_retrieval.py run

Writes reports/hospi_frozen_kb_retrieval.{md,json,csv} and the local case page reports/hospi_frozen_kb_cases.html
(embeds HOSPI images and manufacturer reference images: never commit). Refuses smoke outputs and runs whose freeze gate
was not approved. Tables B (G1), C (G2), D (domains), E (KB coverage); primary comparisons H04-H02, H04-H03, H04-H01 on
L2 accuracy of G1 + G2 (capture-folder and class cluster bootstrap, folder-level sign-flip test, Holm), the same within
G1 and G2 as secondary analyses, and the case analysis categories of the protocol (counts in the report, examples local).
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.bp1 import taxonomy as T  # noqa: E402
from surgir_bench.bp1 import unified as U  # noqa: E402
from surgir_bench.common import load_yaml, read_json, read_jsonl, rel_to_bench, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.dataset import hospi_taxonomy as ht  # noqa: E402
from surgir_bench.evaluation import hospi_eval as E  # noqa: E402

PROTOCOL = "configs/hospi_external/protocol.yaml"
RUN = "retrieval/hospi_frozen_kb_g12"
REPORT = "reports/hospi_frozen_kb_retrieval"
METHODS = {"H01": "DINOv2", "H02": "SigLIP2 I2I", "H03": "SigLIP2 I2T", "H04": "SurgIR-R"}
PRIMARY = [("H02", "H04"), ("H03", "H04"), ("H01", "H04")]
BOOT = {"n_resamples": 10000, "seed": 0}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def thumb(path: Path, size: int = 170) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--report", default=REPORT)
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_HOSPI_ROOT"))
    ap.add_argument("--cases-per-category", type=int, default=12)
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--cases", help="path of the local case page (default: derived from --report)")
    ap.add_argument("--exclude", help="image-level exclusion list (JSON with 'excluded': [{sample_id, reason}]), e.g. "
                                      "configs/hospi_external/amendment_1_single_instrument.json; the frozen run is scored on the rest")
    a = ap.parse_args()
    proto = load_yaml(resolve_path(a.protocol))
    root = resolve_path(a.dataset_root or proto["dataset"]["root"])
    man_dir = resolve_path(proto["outputs"]["manifests"])
    run = resolve_path(a.run)
    rm = read_json(run / "manifest.json")
    if rm["mode"] != "run" or not rm["freeze_gate"]["approved"]:
        raise SystemExit("only an approved formal run is evaluated (smoke outputs are never scored)")
    fr = read_json(man_dir / "hospi_freeze.json")
    if sha256_file(man_dir / "hospi_freeze.json") != rm["freeze_gate"]["freeze_sha256"]:
        raise SystemExit("hospi_freeze.json changed after the run")
    mapping = load_yaml(resolve_path(proto["taxonomy"]["mapping_table"]))
    tax = T.load(resolve_path(proto["taxonomy"]["frozen_taxonomy"]), fr["inputs"]["frozen_taxonomy"]["sha256"])
    l1map = ht.eval_l1_map(tax, mapping)
    rows = {}
    for g, fn in (("G1", "hospi_g1.jsonl"), ("G2", "hospi_g2.jsonl")):
        if sha256_file(man_dir / fn) != fr["outputs"][fn]:
            raise SystemExit(f"{fn} changed after the freeze")
        for r in read_jsonl(man_dir / fn):
            rows[r["sample_id"]] = r
    rk = {}
    for m in METHODS:
        if sha256_file(run / m / "rankings.jsonl") != rm["methods"][m]["sha256"]:
            raise SystemExit(f"{m} rankings changed after the run")
        rk[m] = {r["sample_id"]: r["ranking"] for r in read_jsonl(run / m / "rankings.jsonl")}
        if set(rk[m]) != set(rows):
            raise SystemExit(f"{m}: rankings do not cover exactly the G1 + G2 images")
    amendment = None
    if a.exclude:
        ex_path = resolve_path(a.exclude)
        ex_doc = read_json(ex_path)
        drop = {x["sample_id"] for x in ex_doc["excluded"]}
        if drop - set(rows):
            raise SystemExit(f"{len(drop - set(rows))} excluded sample ids are not G1 + G2 images")
        amendment = {"path": rel_to_bench(ex_path), "sha256": sha256_file(ex_path), "version": ex_doc.get("version"),
                     "criterion": ex_doc.get("criterion"), "n_excluded": len(drop), "n_before": len(rows),
                     "excluded_by_group": dict(Counter(rows[s]["experiment_group"] for s in drop))}
        rows = {s: r for s, r in rows.items() if s not in drop}
        rk = {m: {s: v for s, v in rk[m].items() if s in rows} for m in rk}
    gtl = {s: E.gt_label(r, tax, l1map) for s, r in rows.items()}
    folder = {s: r["collection_group_id"] for s, r in rows.items()}
    names = {t["type_id"]: t["canonical_name"] for t in tax["types"]}

    pops = {"G1+G2": sorted(rows), "G1": sorted(s for s, r in rows.items() if r["experiment_group"] == "G1"),
            "G2": sorted(s for s, r in rows.items() if r["experiment_group"] == "G2")}
    for g in ("G1+G2", "G1", "G2"):
        for sp, lab in (("General_Surgery", "GS"), ("Orthopaedics", "Ortho")):
            pops[f"{g} {lab}"] = [s for s in pops[g] if rows[s]["speciality"] == sp]
    pops["G2 pilot-exposed types"] = [s for s in pops["G2"] if rows[s]["type_in_hospi_pilot"]]
    pops["G2 unexposed types"] = [s for s in pops["G2"] if not rows[s]["type_in_hospi_pilot"]]
    res = {}
    for name, ids in pops.items():
        res[name] = {"all": {m: E.population(ids, rk[m], gtl, tax, l1map, folder) for m in METHODS},
                     "unique_images": {m: E.population(E.unique_ids([rows[s] for s in ids]), rk[m], gtl, tax, l1map, folder) for m in METHODS}}
    corr = {m: {s: E.prediction(rk[m][s], tax, l1map)["pred_type"] == gtl[s]["type"] for s in rows} for m in METHODS}
    paired = {}
    for fam in ("G1+G2", "G1", "G2"):
        ids = pops[fam]
        block = {}
        for ref, oth in PRIMARY:
            c = E.compare([corr[ref][s] for s in ids], [corr[oth][s] for s in ids], [folder[s] for s in ids], [gtl[s]["type"] for s in ids],
                          BOOT["n_resamples"], BOOT["seed"])
            for k in ("R@5", "R@20", "MRR"):
                c[f"delta_{k}"] = round(res[fam]["all"][oth]["eval_type"][k] - res[fam]["all"][ref]["eval_type"][k], 6)
            c["delta_L2_macro_f1"] = round((res[fam]["all"][oth]["L2_macro_f1"] or 0) - (res[fam]["all"][ref]["L2_macro_f1"] or 0), 6)
            block[f"{oth} - {ref}"] = c
        adj = U.holm({k: v["p_sign_flip"] for k, v in block.items()})
        for k in block:
            block[k]["p_holm"] = adj[k]
        paired[fam] = {"role": "primary" if fam == "G1+G2" else "secondary", "comparisons": block}

    # ---- case categories (descriptive)
    def top1(m, s):
        return corr[m][s]
    r14rank = {s: E.rank_of(rk["H04"][s], gtl[s], tax, "eval_type") for s in rows}
    cats = {"I2I correct, I2T wrong": [s for s in rows if top1("H02", s) and not top1("H03", s)],
            "I2T correct, I2I wrong": [s for s in rows if top1("H03", s) and not top1("H02", s)],
            "both channels wrong, R14 correct": [s for s in rows if top1("H04", s) and not top1("H02", s) and not top1("H03", s)],
            "a channel correct, R14 wrong": [s for s in rows if not top1("H04", s) and (top1("H02", s) or top1("H03", s))],
            "GT outside R14 top 20": [s for s in rows if r14rank[s] is None or r14rank[s] > 20],
            "R14 wrong type, same L1": [s for s in rows if not top1("H04", s) and E.prediction(rk["H04"][s], tax, l1map)["pred_L1"] == gtl[s]["L1"]]}
    confusions = Counter((gtl[s]["kb_type"], rk["H04"][s][0]) for s in rows if not top1("H04", s)).most_common(15)
    summary0 = read_json(resolve_path(proto["outputs"]["reports"]) / "hospi_phase0_summary.json")
    report = {"created_at": utc_now(), "evaluator": E.VERSION, "run": {"path": rel_to_bench(run), "created_at": rm["created_at"], "git": rm["git"],
                                                                       "freeze_gate": rm["freeze_gate"], "timing": rm["timing"]},
              "taxonomy_sha256": tax["sha256"], "mapping_sha256": fr["inputs"]["mapping_table"]["sha256"], "methods": METHODS,
              "n_images": len(rows), "amendment": amendment, "results": res, "paired": paired, "bootstrap": BOOT,
              "case_counts": {k: len(v) for k, v in cats.items()},
              "top_confusions_R14": [{"gt": names.get(g, g), "pred": names.get(p, p), "n": n} for (g, p), n in confusions],
              "coverage": summary0["coverage"], "groups": summary0["groups"],
              "units": "capture folder = one HOSPI tool folder (physical instrument identity unknown); class = canonical L2"}
    rep = resolve_path(a.report)
    write_json(rep.with_suffix(".json"), report)
    with open(rep.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["population", "unit", "method", "n", "L1_acc", "L2_acc", "L2_macro_f1", "L1_macro_f1", "R@1", "R@3", "R@5", "R@10", "R@20", "MRR",
                    "kb_R@5", "kb_R@20", "kb_MRR", "folder_macro_L2_acc", "n_folders"])
        for p, x in res.items():
            for unit, mm in x.items():
                for m, v in mm.items():
                    if v.get("n"):
                        e, k = v["eval_type"], v["kb_type"]
                        w.writerow([p, unit, m, v["n"], v["L1_acc"], v["L2_acc"], v["L2_macro_f1"], v["L1_macro_f1"], *(e[f"R@{i}"] for i in E.KS), e["MRR"],
                                    k["R@5"], k["R@20"], k["MRR"], v["folder_macro_L2_acc"], v["n_folders"]])
    rep.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    if not a.no_html:
        cases_path = resolve_path(a.cases) if a.cases else (rep.with_name(rep.name + "_cases.html") if a.exclude else rep.with_name("hospi_frozen_kb_cases.html"))
        write_cases(cases_path, cats, rows, rk, gtl, tax, l1map, names, root, a.cases_per_category)
    print(f"wrote {rel_to_bench(rep)}.{{md,json,csv}}")
    return 0


def table(res: dict, pop: str, unit: str = "all") -> list[str]:
    L = ["| Method | n | L1 Acc | L2 Acc | Macro-F1 | R@5 | R@20 | MRR | Folder-macro L2 |", "|---|---|---|---|---|---|---|---|---|"]
    for m, name in METHODS.items():
        v = res[pop][unit][m]
        if not v.get("n"):
            L.append(f"| {name} | 0 | | | | | | | |")
            continue
        e = v["eval_type"]
        L.append(f"| {name} | {v['n']} | {pct(v['L1_acc'])} | {pct(v['L2_acc'])} | {pct(v['L2_macro_f1'])} | {pct(e['R@5'])} | {pct(e['R@20'])} | "
                 f"{e['MRR']:.3f} | {pct(v['folder_macro_L2_acc'])} ({v['n_folders']}) |")
    return L


def markdown(r: dict) -> str:
    res = r["results"]
    L = ["# HOSPI-Tools phase 2: frozen-KB single-view retrieval", "",
         f"Evaluator {r['evaluator']}; {r['n_images']} G1 + G2 images; mapping sha256 {r['mapping_sha256'][:12]}; run {r['run']['path']} "
         f"(folder labels only: {r['run']['freeze_gate'].get('folder_labels_only')}). Type space: all 94 KB types. R@k at the evaluation-type level "
         "(duplicates removed before counting; KB-type level in the JSON). Units: " + r["units"] + ".", "",
         *([f"**Amendment:** {r['amendment']['n_excluded']} of {r['amendment']['n_before']} G1 + G2 images excluded by `{r['amendment']['path']}` "
            f"(sha256 {r['amendment']['sha256'][:12]}; criterion: {r['amendment']['criterion']}). Scored on the frozen rankings of the same run.", ""]
           if r.get("amendment") else []),
         "## Table B - G1 shared types", "", *table(res, "G1"), "", "## Table C - G2 novel types", "", *table(res, "G2"), "",
         "G2 split by previous exposure of the type in the 2026-11 HOSPI pilot:", "", "Pilot-exposed types:", "", *table(res, "G2 pilot-exposed types"), "",
         "Types never used before:", "", *table(res, "G2 unexposed types"), "",
         "## G1 + G2 (primary population)", "", *table(res, "G1+G2"), "", "Exact-deduplicated images:", "", *table(res, "G1+G2", "unique_images"), "",
         "## Table D - by domain (G1 + G2)", "", "| Method | General Surgery L2 | Orthopaedics L2 | General Surgery R@5 | Orthopaedics R@5 |", "|---|---|---|---|---|"]
    for m, name in METHODS.items():
        g, o = res["G1+G2 GS"]["all"][m], res["G1+G2 Ortho"]["all"][m]
        L.append(f"| {name} | {pct(g.get('L2_acc'))} (n={g['n']}) | {pct(o.get('L2_acc'))} (n={o['n']}) | {pct(g['eval_type']['R@5'] if g.get('n') else None)} | "
                 f"{pct(o['eval_type']['R@5'] if o.get('n') else None)} |")
    L += ["", "## Paired comparisons (L2 accuracy)", "", "| Population | Comparison | Delta | 95% CI folder | 95% CI class | folders | sign-flip p | Holm p | "
          "+/- images | Delta R@5 | Delta R@20 | Delta MRR | Delta Macro-F1 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam, blk in r["paired"].items():
        for k, c in blk["comparisons"].items():
            k2 = " - ".join(METHODS[x] for x in k.split(" - "))
            L.append(f"| {fam} ({blk['role']}) | {k2} | {100 * c['diff']:+.1f} | [{100 * c['ci_folder'][0]:+.1f}, {100 * c['ci_folder'][1]:+.1f}] | "
                     f"[{100 * c['ci_class'][0]:+.1f}, {100 * c['ci_class'][1]:+.1f}] | {c['n_folders']} | {c['p_sign_flip']:.3g} | {c['p_holm']:.3g} | "
                     f"+{c['gained']} / -{c['lost']} | {100 * c['delta_R@5']:+.1f} | {100 * c['delta_R@20']:+.1f} | {c['delta_MRR']:+.3f} | {100 * c['delta_L2_macro_f1']:+.1f} |")
    cov = r["coverage"]
    L += ["", "## Table E - KB coverage (single instruments with a reliable L2)", "",
          "| Domain | Eligible L2 types | KB-covered types | Type coverage | Image coverage |", "|---|---|---|---|---|"]
    for k, lab in (("General_Surgery", "General Surgery"), ("Orthopaedics", "Orthopaedics"), ("total", "Total")):
        c = cov[k]
        L.append(f"| {lab} | {c['eligible_L2_types']} | {c['kb_covered_L2_types']} | {pct(c['type_coverage'])} | {pct(c['image_coverage'])} |")
    L += ["", "Accuracies above are on the KB-covered images (G1 + G2) only; the uncovered G3 pool was not run in this phase.", "",
          "## Case categories (counts; examples in the local case page)", "", *[f"* {k}: {v}" for k, v in r["case_counts"].items()], "",
          "Most frequent R14 confusions:", "", "| GT | R14 top 1 | n |", "|---|---|---|", *[f"| {x['gt']} | {x['pred']} | {x['n']} |" for x in r["top_confusions_R14"]]]
    return "\n".join(L) + "\n"


def write_cases(path: Path, cats: dict, rows: dict, rk: dict, gtl: dict, tax: dict, l1map: dict, names: dict, root: Path, k: int) -> None:
    from surgir_bench.retrieval.visual import load_fineg_kb
    fkb = load_fineg_kb(resolve_path("knowledge/fineg_kb_v1"))
    first_ref = {}
    for rep in fkb.reps:
        first_ref.setdefault(rep["type_id"], resolve_path("knowledge/fineg_kb_v1") / rep["file"])
    ref_thumb = {}

    def rthumb(t):
        if t not in ref_thumb and t in first_ref:
            ref_thumb[t] = thumb(first_ref[t], 90)
        return ref_thumb.get(t, "")
    rnd = random.Random(0)
    out = ["<!doctype html><html><head><meta charset='utf-8'><title>HOSPI frozen-KB cases</title><style>body{font-family:sans-serif;font-size:12px;margin:12px}"
           "table{border-collapse:collapse;margin-bottom:18px}td,th{border:1px solid #ccc;padding:3px;vertical-align:top}.ok{background:#e6f4e6}.gt{outline:2px solid #2a2}"
           "img{max-height:90px}</style></head><body><h1>HOSPI phase 2 cases (local only: HOSPI and manufacturer images)</h1>"
           "<p>Failure explanations are hypotheses, not causal findings. Reference thumbnails: one FineG KB representative per type.</p>"]
    for cat, ids in cats.items():
        pick = sorted(rnd.sample(sorted(ids), min(k, len(ids))))
        out.append(f"<h2>{html.escape(cat)} ({len(ids)} images, {len(pick)} shown)</h2><table><tr><th>Query</th>"
                   + "".join(f"<th>{m} {METHODS[m]}</th>" for m in METHODS) + "</tr>")
        for s in pick:
            r = rows[s]
            cells = []
            for m in METHODS:
                gr = E.rank_of(rk[m][s], gtl[s], tax, "eval_type")
                items = "".join(f"<div class='{'gt' if tax['eval_type'].get(t) == gtl[s]['type'] else ''}'>{i + 1}. {html.escape(names.get(t, t))}<br>"
                                f"<img src='{rthumb(t)}'></div>" for i, t in enumerate(rk[m][s][:5]))
                cells.append(f"<td class='{'ok' if gr == 1 else ''}'>GT rank {gr}<br>{items}</td>")
            out.append(f"<tr><td><img src='{thumb(root / r['image_path'])}'><br>{html.escape(r['raw_label'])}<br><b>{html.escape(r['canonical_l2'])}</b>"
                       f" ({html.escape(r['canonical_l1'])})<br>{r['experiment_group']}</td>{''.join(cells)}</tr>")
        out.append("</table>")
    out.append("</body></html>")
    path.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
