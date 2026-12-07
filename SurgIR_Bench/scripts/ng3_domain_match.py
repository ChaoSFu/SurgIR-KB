#!/usr/bin/env python3
"""Next Generation phase 3B: domain-reducing whole-instrument matching in the KB (SurgIR-KB read-only; no benchmark data).

  python scripts/ng3_domain_match.py --make-review      # silhouette sheets + empty checklist docs/ng3_mask_review.csv
  (review every silhouette by eye: review_mask = ok | fail)
  python scripts/ng3_domain_match.py                    # G0-G4, all settings, report and local case page

Strictly the phase-2 protocol (scripts/ng2_kb_match.py, imported unchanged): the same product groups, review filters,
settings (main, cross_brand, photo_photo, drawing_drawing, photo_drawing, drawing_photo), query / reference pools,
related-group exclusion, type scoring (group = max over image pairs, type = max over groups), metrics and bootstrap.
Only `whole` global images are matched.

  G0  SigLIP2 on the original image (= phase-2 L0, reproduced and checked query by query)
  G1  SigLIP2 on the grayscale image                   G2  SigLIP2 on the fixed edge map (retrieval/domain_repr.py)
  G3  silhouette shape descriptors (aspect, width profile, contour descriptors); similarity = -distance
  G4  equal-weight RRF (k = 60) of G0 and G3
Every image is padded to a square (border-median colour; white for edge maps) before the encoder's resize, so nothing
is stretched. G3 / G4 run only if the silhouette audit passes (>= 90% of produced silhouettes right AND right ones
cover >= 50% of the images); they are evaluated on the images with a silhouette reviewed `ok`, with G0 re-scored on
exactly the same images and groups (G0v).

Continuation rule (fixed before the run): a representation shows a reliable gain when its R@1 difference against G0
(same pool) has a query-group bootstrap 95% lower bound > 0 in `main`, or in `cross_brand` while its `main` difference
is >= 0. Without one, the representation route stops.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import importlib.util
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, load_yaml, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, stable_hash, utc_now, write_json)
from surgir_bench.retrieval import domain_repr as dr  # noqa: E402
from surgir_bench.retrieval.encoders import make_encoder, pad_to_square  # noqa: E402
from surgir_bench.retrieval.ng2_kb import Inventory  # noqa: E402

_spec = importlib.util.spec_from_file_location("ng2_kb_match", Path(__file__).resolve().parent / "ng2_kb_match.py")
ng2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ng2)

MASK_CSV = "docs/ng3_mask_review.csv"
MASK_COLS = ["sheet", "idx", "image_id", "type_id", "brand", "modality", "mask_status", "review_mask", "review_note"]
PRECISION_MIN, COVERAGE_MIN = 0.90, 0.50
SETTINGS = {k: v for k, v in ng2.SETTINGS.items() if k != "main_we_face"}
EMB = ("G0", "G1", "G2")
PER_SHEET = 60


def transform(level: str, im):
    from PIL import Image
    if level == "G0":
        return pad_to_square(im)
    if level == "G1":
        return pad_to_square(dr.grayscale(im))
    if level == "G2":
        e = dr.edge_map(im)
        s = max(e.size)
        canvas = Image.new("RGB", (s, s), "white")
        canvas.paste(e, ((s - e.width) // 2, (s - e.height) // 2))
        return canvas
    raise ValueError(level)


def pool_images(inv, review, settings) -> list[str]:
    imgs = set()
    for name, (q_mod, g_mod, _, part_ok) in settings.items():
        qside, gside = ng2.build_pool(inv, review, part_ok, q_mod, g_mod)
        for side in (qside, gside):
            for v in side.values():
                imgs.update(v["global"])
    return sorted(imgs)


def load_image(inv, iid):
    from PIL import Image
    with Image.open(inv.path(iid)) as im:
        return im.convert("RGB")


def make_review(inv, imgs, sheets: Path) -> None:
    from PIL import Image, ImageDraw
    path = resolve_path(MASK_CSV)
    if path.exists():
        print(f"exists, not overwritten: {rel_to_bench(path)}")
        return
    rows = []
    for start in range(0, len(imgs), PER_SHEET):
        chunk = imgs[start:start + PER_SHEET]
        sh = f"mask_{start // PER_SHEET + 1:02d}"
        T, cols = 150, 10
        S = Image.new("RGB", (cols * T, ((len(chunk) + cols - 1) // cols) * T), "white")
        d = ImageDraw.Draw(S)
        for k, iid in enumerate(chunk):
            im = load_image(inv, iid)
            m, status = dr.silhouette(im)
            over = np.asarray(im).astype(np.float32)
            if status == "ok":
                over[m] = 0.45 * over[m] + 0.55 * np.array([230, 40, 40])
            vis = Image.fromarray(over.astype(np.uint8))
            vis.thumbnail((T - 4, T - 16))
            y, x = divmod(k, cols)
            S.paste(vis, (x * T + 2, y * T + 14))
            d.text((x * T + 2, y * T + 1), f"{k} {status if status != 'ok' else ''}", fill="blue")
            row = inv.global_rows[iid]
            rows.append({"sheet": sh, "idx": k, "image_id": iid, "type_id": row["type_ids"][0], "brand": inv.images[iid]["product_id"].split(":")[0],
                         "modality": row["modality"], "mask_status": status, "review_mask": "", "review_note": ""})
        sheets.mkdir(parents=True, exist_ok=True)
        S.save(sheets / f"{sh}.jpg", quality=80)
        print(f"sheet {sh}: {len(chunk)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MASK_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"written: {rel_to_bench(path)} ({len(rows)} rows)")


def mask_audit(rows: list[dict]) -> dict:
    produced = [r for r in rows if r["mask_status"] == "ok"]
    right = sum(r["review_mask"] == "ok" for r in produced)
    prec = right / len(produced) if produced else 0.0
    cov = right / len(rows) if rows else 0.0
    return {"images": len(rows), "produced": len(produced), "right": right, "precision": round(prec, 4), "coverage": round(cov, 4),
            "by_modality": {m: dict(Counter(r["review_mask"] for r in rows if r["modality"] == m)) for m in sorted({r["modality"] for r in rows})},
            "decision": "usable" if prec >= PRECISION_MIN and cov >= COVERAGE_MIN else "blocked"}


class Sim:
    """Image-by-image similarity per level over the global images of the pool."""

    def __init__(self, inv, imgs, enc_cfg, cache: Path):
        self.inv, self.imgs, self.pos = inv, imgs, {i: k for k, i in enumerate(imgs)}
        self.S, self.desc = {}, {}
        enc = None
        for lv in EMB:
            path = cache / f"{lv}_{stable_hash([lv, imgs, enc_cfg.get('model_revision'), dr.REPR_VERSION])[:16]}.npz"
            if path.exists():
                X = np.load(path)["X"]
            else:
                enc = enc or make_encoder("siglip2", enc_cfg).load()
                X = enc.encode_images([transform(lv, load_image(inv, i)) for i in imgs])
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, X=X)
            self.S[lv] = X @ X.T

    def add_shape(self, valid: list[str]) -> None:
        for i in valid:
            m, status = dr.silhouette(load_image(self.inv, i))
            self.desc[i] = dr.descriptors(m)
        self.metric = dr.ShapeMetric([self.desc[i] for i in valid])
        n = len(self.imgs)
        G = np.full((n, n), -np.inf)
        for i in valid:
            for j in valid:
                G[self.pos[i], self.pos[j]] = -self.metric.distance(self.desc[i], self.desc[j])
        self.S["G3"] = G

    def get(self, lv, a, b) -> float:
        return float(self.S[lv][self.pos[a], self.pos[b]])


def evaluate(inv, sim, qside, gside, rel, brand_rule, levels, keep=None) -> dict:
    """Phase-2 scoring on whole global images only; `keep` restricts every image (and so every group) to a subset."""
    sel = lambda v: [i for i in v["global"] if keep is None or i in keep]  # noqa: E731
    pool_q = {g: sel(v) for g, v in qside.items() if sel(v)}
    pool_g = {g: sel(v) for g, v in gside.items() if sel(v)}
    out = {lv: {} for lv in levels}
    for q, qi in sorted(pool_q.items()):
        qb = set(inv.groups[q]["brands"])
        gal = [g for g in sorted(pool_g) if g != q and g not in rel.get(q, set())
               and (brand_rule == "any" or not (set(inv.groups[g]["brands"]) & qb))]
        gt = inv.groups[q]["type_id"]
        if gt not in {inv.groups[g]["type_id"] for g in gal}:
            continue
        orders = {}
        for lv in [x for x in levels if x != "G4"]:
            best, src = {}, {}
            for g in gal:
                t = inv.groups[g]["type_id"]
                for i in qi:
                    for j in pool_g[g]:
                        s = sim.get("G0" if lv == "G0v" else lv, i, j)
                        if s > best.get(t, -np.inf):
                            best[t], src[t] = s, (g, j)
            order = ng2.ranking(best)
            orders[lv] = order
            top = order[0]
            qm = {inv.modality(i) for i in qi}
            out[lv][q] = ng2.record(inv, gt, order) | {"top1_ref": src[top][1], "top1_ref_same_modality": inv.modality(src[top][1]) in qm if len(qm) == 1 else None,
                                                       "best": {t: [src[t][0], [src[t][1]]] for t in order[:3]}}
        if "G4" in levels:
            rr = {t: 1.0 / (ng2.RRF_K + orders["G0v"].index(t) + 1) + 1.0 / (ng2.RRF_K + orders["G3"].index(t) + 1) for t in orders["G0v"]}
            out["G4"][q] = ng2.record(inv, gt, ng2.ranking(rr))
    return out


def metrics(recs: dict) -> dict:
    m = ng2.metrics(recs)
    same = [x["top1_ref_same_modality"] for x in recs.values() if x.get("top1_ref_same_modality") is not None]
    if m.get("n"):
        m["same_modality_top1"] = round(float(np.mean(same)), 4) if same else None
        m["same_modality_n"] = len(same)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-review", action="store_true")
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--review", default="docs/ng2_kb_image_review.csv")
    ap.add_argument("--phase2", default="reports/ng2_kb_match.json")
    ap.add_argument("--encoders", default="configs/retrieval_stage3.yaml")
    ap.add_argument("--cache", default="retrieval/ng3_kb/_cache")
    ap.add_argument("--sheets", default="reports/ng3_mask_sheets")
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out", default="reports/ng3_domain_match.md")
    ap.add_argument("--page", default="reports/ng3_domain_match_cases.html")
    a = ap.parse_args()
    types = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    inv = Inventory(resolve_path(a.kb_root), types)
    review = ng2.read_review(resolve_path(a.review))
    imgs = pool_images(inv, review, SETTINGS)
    if a.make_review:
        make_review(inv, imgs, resolve_path(a.sheets))
        return 0
    with open(resolve_path(MASK_CSV), newline="", encoding="utf-8") as f:
        mrows = list(csv.DictReader(f))
    if sorted(r["image_id"] for r in mrows) != imgs or not all(r["review_mask"] for r in mrows):
        raise SystemExit("the silhouette checklist does not match the pool images or is not fully reviewed")
    audit = mask_audit(mrows)
    valid = sorted(r["image_id"] for r in mrows if r["mask_status"] == "ok" and r["review_mask"] == "ok")
    enc_cfg = load_yaml(resolve_path(a.encoders))["encoders"]["siglip2"]
    sim = Sim(inv, imgs, enc_cfg, resolve_path(a.cache))
    run_g3 = audit["decision"] == "usable"
    if run_g3:
        sim.add_shape(valid)
    rel = ng2.related_groups(inv, sorted(inv.groups))
    rep = {"phase": "Next Generation phase 3B: domain-reducing whole-instrument matching in the KB", "exploratory": True, "created_at": utc_now(),
           "repr_version": dr.REPR_VERSION, "edge": dr.EDGE, "profile_bins": dr.PROFILE_BINS, "rrf_k": ng2.RRF_K,
           "mask_audit": audit, "mask_checklist_sha256": sha256_file(resolve_path(MASK_CSV)), "review_sha256": sha256_file(resolve_path(a.review)),
           "kb_sources": inv.sources, "siglip2": {k: enc_cfg.get(k) for k in ("model_id", "model_revision")}, "images": len(imgs), "valid_silhouettes": len(valid),
           "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}, "settings": {}, "g3": "run" if run_g3 else "blocked (silhouette audit)"}
    if run_g3:
        rep["shape_metric_scale"] = [round(float(x), 6) for x in sim.metric.scale]
    recs_all = {}
    for name, (q_mod, g_mod, brand_rule, part_ok) in SETTINGS.items():
        qside, gside = ng2.build_pool(inv, review, part_ok, q_mod, g_mod)
        res = {"pool": evaluate(inv, sim, qside, gside, rel, brand_rule, EMB)}
        if run_g3:
            res["valid"] = evaluate(inv, sim, qside, gside, rel, brand_rule, ("G0v", "G3", "G4"), keep=set(valid))
        s = {"queries": len(res["pool"]["G0"])}
        if run_g3:
            s["queries_valid"] = len(res["valid"]["G0v"])
            s["valid_coverage"] = round(s["queries_valid"] / s["queries"], 4) if s["queries"] else None
        comps = {"pool": [("G1", "G0"), ("G2", "G0")], "valid": [("G3", "G0v"), ("G4", "G0v")]}
        for pool, lv in res.items():
            s[pool] = {x: metrics(r) for x, r in lv.items()}
            s[f"{pool}_comparisons"] = {f"{n} vs {r}": {f"R@{k}": ng2.compare(inv, res[pool][n], res[pool][r], k, a.n_resamples) for k in (1, 5)}
                                        for n, r in comps[pool] if res[pool][n]}
        if name == "main":
            p2 = json.loads(resolve_path(a.phase2).read_text())["records"]["main"]["pool"]["L0"]
            mism = [q for q, x in res["pool"]["G0"].items() if p2.get(q, {}).get("rank") != x["rank"]] + sorted(set(p2) - set(res["pool"]["G0"]))
            s["G0_reproduces_phase2_L0"] = {"queries": len(p2), "mismatches": len(mism)}
            s["per_family_R@1"] = {lv: ng2.per_family(inv, res["pool"][lv]) for lv in EMB}
        rep["settings"][name] = s
        recs_all[name] = res
    m = rep["settings"]["main"]
    cb = rep["settings"]["cross_brand"]
    dec = {}
    for pool, pairs in (("pool", ("G1", "G2")), ("valid", ("G3", "G4"))):
        for lv in pairs:
            key = f"{lv} vs {'G0' if pool == 'pool' else 'G0v'}"
            if f"{pool}_comparisons" not in m or key not in m[f"{pool}_comparisons"]:
                dec[lv] = {"status": "blocked"}
                continue
            mm, cc = m[f"{pool}_comparisons"][key]["R@1"], cb[f"{pool}_comparisons"][key]["R@1"]
            gain = mm["ci95_group"][0] > 0 or (cc["ci95_group"][0] > 0 and mm["diff"] >= 0)
            dec[lv] = {"main_dR@1": mm["diff"], "main_lb": mm["ci95_group"][0], "cross_brand_dR@1": cc["diff"], "cross_brand_lb": cc["ci95_group"][0],
                       "reliable_gain": bool(gain)}
    dec["continue_representation_route"] = any(v.get("reliable_gain") for v in dec.values() if isinstance(v, dict))
    rep["decision"] = dec
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep | {"records": {k: v for k, v in recs_all.items() if k in ("main", "cross_brand")}})
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    cases(resolve_path(a.page), inv, recs_all["main"], m)
    return 0


def markdown(rep: dict) -> str:
    L = [f"# {rep['phase']} (exploratory)", "", f"* {rep['created_at']}; {rep['repr_version']}; edge {rep['edge']}; G3 {rep['g3']}",
         f"* silhouette audit: {json.dumps(rep['mask_audit'])}", ""]
    for name, s in rep["settings"].items():
        L += [f"## {name}", "", f"* queries {s['queries']}" + (f"; with a reviewed silhouette {s['queries_valid']} ({s['valid_coverage']:.1%})" if "queries_valid" in s else "")
              + (f"; G0 vs phase-2 L0: {s['G0_reproduces_phase2_L0']}" if "G0_reproduces_phase2_L0" in s else ""), ""]
        for pool in ("pool", "valid"):
            if pool not in s:
                continue
            L += [f"| {pool} | n | R@1 | R@5 | MRR | family R@1 | top-1 same modality |", "|---|---|---|---|---|---|---|"]
            for lv, x in s[pool].items():
                if x.get("n"):
                    L.append(f"| {lv} | {x['n']} | {x['R@1']:.1%} | {x['R@5']:.1%} | {x['MRR']:.3f} | "
                             f"{'-' if x['family_R@1'] is None else format(x['family_R@1'], '.1%')} | "
                             f"{'-' if x.get('same_modality_top1') is None else format(x['same_modality_top1'], '.1%')} |")
            L.append("")
            comps = s.get(f"{pool}_comparisons") or {}
            if comps:
                L += ["| comparison | k | diff | +/- (p) | CI groups | CI types |", "|---|---|---|---|---|---|"]
                for c, d in comps.items():
                    for k, x in d.items():
                        L.append(f"| {c} | {k} | {x['diff'] * 100:+.1f} | +{x['gained']}/-{x['lost']} ({x['mcnemar_p']:.3g}) | "
                                 f"[{x['ci95_group'][0] * 100:+.1f}, {x['ci95_group'][1] * 100:+.1f}] | [{x['ci95_type'][0] * 100:+.1f}, {x['ci95_type'][1] * 100:+.1f}] |")
                L.append("")
        if "per_family_R@1" in s:
            L.append(f"* per-family R@1: {json.dumps(s['per_family_R@1'])}")
        L.append("")
    L += ["## Decision", "", f"* {json.dumps(rep['decision'])}"]
    return "\n".join(L) + "\n"


def cases(out: Path, inv, res, m) -> None:
    """Local page: queries recovered or degraded by G1 / G2 / G3 against G0, with each representation's top-1 reference."""
    def tb(im):
        im = im.convert("RGB")
        im.thumbnail((140, 140))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    H = ["<!doctype html><meta charset='utf-8'><title>NG phase 3B cases (local)</title><style>body{font:13px system-ui;margin:16px}"
         ".c{border:1px solid #ccc;margin:8px 0;padding:6px} img{margin:2px;vertical-align:top} .gt{outline:3px solid #2a7}</style>",
         "<h1>NG phase 3B: whole-instrument representations, main setting - local file</h1><p>Manufacturer images: local research use only. "
         "Per query: original, grayscale, edge map, silhouette; then the top-1 reference of each level (green outline = right type).</p>"]
    pairs = [("pool", "G1", "G0"), ("pool", "G2", "G0"), ("valid", "G3", "G0v")]
    for pool, new, ref in pairs:
        key = f"{new} vs {ref}"
        comp = (m.get(f"{pool}_comparisons") or {}).get(key)
        if not comp:
            continue
        for title, ids in (("recovered", comp["R@1"]["gained_ids"]), ("degraded", comp["R@1"]["lost_ids"])):
            H.append(f"<h2>{key}: {title} ({len(ids)})</h2>")
            for q in ids[:40]:
                g = inv.groups[q]
                gt = g["type_id"]
                src = [i for i in g["global"] if i in inv.global_rows][:1]
                row = [f"<div class='c'><b>{html.escape(q)}</b> ({html.escape(gt[5:])}, {'+'.join(g['brands'])})<br>"]
                if src:
                    o = load_image(inv, src[0])
                    sil, st = dr.silhouette(o)
                    row += [f"<img src='{tb(o)}'>", f"<img src='{tb(dr.grayscale(o))}'>", f"<img src='{tb(dr.edge_map(o))}'>"]
                    if st == "ok":
                        from PIL import Image
                        row.append(f"<img src='{tb(Image.fromarray((~sil * 255).astype(np.uint8)))}'>")
                for lv in (ref, new):
                    r = res[pool][lv][q]
                    t1 = r["top5"][0]
                    row.append(f"<br>{lv}: top-1 {html.escape(t1[5:])} (GT rank {r['rank']}) <img class='{'gt' if t1 == gt else ''}' src='{tb(load_image(inv, r['top1_ref']))}'>")
                H.append("".join(row) + "</div>")
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
