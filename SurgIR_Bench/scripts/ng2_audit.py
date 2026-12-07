#!/usr/bin/env python3
"""Next Generation phase 2A-0: resource and ROI audit (dev_v2 query images, SurgIR-KB read-only; no matching, no VLM,
no ground truth).

  python scripts/ng2_audit.py --make-review --dataset-root <UFG-SIC root>   # contact sheets + empty checklists
  (fill the review columns of the two checklists by eye)
  python scripts/ng2_audit.py --dataset-root <UFG-SIC root>                 # summary, ROI decisions, local page

Checklists:
* docs/ng2_kb_image_review.csv (tracked: ids and labels only) - every eligible KB image of the phase-2 inventory
  (src/surgir_bench/retrieval/ng2_kb.py), with its automatic flags. Part images get review_view in
  {we, face, not_we, broken, multi, mismatch}; global images get review_view in {whole, partial, multi, broken,
  mismatch} and review_handle in {ok, wrong} for a ring-pair box or {missed, -} without one.
* reports/ng2_query_roi_review.csv (local: dev sample ids) - one row per unique dev image pair: review_side in
  {we, partial, absent}; review_we / review_handle in {ok, wrong} for a produced box, {-} otherwise.
--make-review never overwrites a checklist that exists.

ROI decision rule (fixed before the review): an ROI source is usable when its produced boxes are right in at least
90% of the reviewed items AND right boxes cover at least 50% of the items. Otherwise it is blocked and nothing is
cropped with it.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import (ENV_OVERRIDES, git_info, read_json, read_jsonl, rel_to_bench, resolve_path,  # noqa: E402
                                 sha256_file, utc_now, write_json)
from surgir_bench.retrieval import part_roi  # noqa: E402
from surgir_bench.retrieval.ng2_kb import DUP_COS, INVENTORY_VERSION, Inventory, brand  # noqa: E402

PRECISION_MIN, COVERAGE_MIN = 0.90, 0.50
KB_CSV, Q_CSV = "docs/ng2_kb_image_review.csv", "reports/ng2_query_roi_review.csv"
KB_COLS = ["sheet", "idx", "set", "image_id", "type_id", "brand", "modality", "source_type", "n_products", "auto_flags",
           "ring_status", "review_view", "review_handle", "review_note"]
Q_COLS = ["sheet", "idx", "sample_id", "duplicates", "top_we_status", "top_handle_status", "review_side", "review_we",
          "review_handle", "review_note"]
PER_SHEET, COLS, THUMB = 60, 10, 150


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def refuse_test(sl_path: Path, sl: dict) -> None:
    if str(sl.get("name", "")).startswith("test") or sl_path.name.startswith("test"):
        raise SystemExit("Next Generation phase 2 runs on dev_v2 only: test splits are never read")


def load_dev(a) -> tuple[dict, list[str], dict]:
    sl_path = resolve_path(a.sample_list)
    sl = read_json(sl_path)
    refuse_test(sl_path, sl)
    ids = set(sl["sample_ids"])
    qs = {q["sample_id"]: q for q in read_jsonl(resolve_path(a.benchmark_root) / "questions.jsonl") if q["sample_id"] in ids}
    groups = defaultdict(list)
    for s in sorted(qs):
        groups[tuple(im["sha256"] for im in qs[s]["images"])].append(s)
    uniq = [v[0] for v in groups.values()]
    dups = {v[0]: v[1:] for v in groups.values()}
    return qs, sorted(uniq), dups


def view_path(root: Path, q: dict, view: str) -> Path:
    return root / next(im["path"] for im in q["images"] if im["view"] == view)


def thumb_b64(im, side: int) -> str:
    im = im.convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def sheet(items, out: Path, label) -> None:
    """items: [(PIL image, [boxes with colours])]; one numbered tile each."""
    from PIL import Image, ImageDraw
    rows = (len(items) + COLS - 1) // COLS
    S = Image.new("RGB", (COLS * THUMB, rows * THUMB), "white")
    d = ImageDraw.Draw(S)
    for k, (im, boxes) in enumerate(items):
        im = im.convert("RGB")
        if boxes:
            im = im.copy()
            dd = ImageDraw.Draw(im)
            for box, colour in boxes:
                dd.rectangle(box, outline=colour, width=max(3, im.width // 120))
        im.thumbnail((THUMB - 4, THUMB - 16))
        y, x = divmod(k, COLS)
        S.paste(im, (x * THUMB + 2, y * THUMB + 14))
        d.text((x * THUMB + 2, y * THUMB + 1), label(k), fill="red")
    out.parent.mkdir(parents=True, exist_ok=True)
    S.save(out, quality=80)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def kb_flags(inv: Inventory, iid: str) -> list[str]:
    im = inv.images[iid]
    f = []
    if im.get("quality_status") == "low_resolution":
        f.append("low_res")
    if len(im.get("product_ids") or []) > 1:
        f.append(f"shared_by_{len(im['product_ids'])}_skus")
    if im.get("near_duplicate_of"):
        f.append("phash_near_duplicate")
    if im.get("role_review_status") != "assistant_spot_checked":
        f.append("role_unreviewed")
    if im.get("source_type") == "official_pdf_render_crop":
        f.append("pdf_region_render")
    if iid in inv.part_rows:
        card = inv.cards.get((inv.part_rows[iid].get("part_ids") or [None])[0]) or {}
        if card.get("review_status") != "assistant_spot_checked":
            f.append("part_card_unreviewed")
    return f


def make_review(a, inv: Inventory, qs, uniq, dups, root: Path) -> None:
    from PIL import Image
    sheets = resolve_path(a.sheets)
    kb_csv, q_csv = resolve_path(KB_CSV), resolve_path(Q_CSV)
    tname = lambda t: t.split(":", 1)[1][:18]  # noqa: E731
    if kb_csv.exists():
        print(f"exists, not overwritten: {rel_to_bench(kb_csv)}")
    else:
        rows = []
        order = [("part", i) for g in sorted(inv.groups.values(), key=lambda g: (g["type_id"], g["group_id"])) for i in g["part"]]
        order += [("global", i) for g in sorted(inv.groups.values(), key=lambda g: (g["type_id"], g["group_id"])) for i in g["global"]]
        seen, uniq_order = set(), []
        for s, i in order:
            if i not in seen:
                seen.add(i)
                uniq_order.append((s, i))
        for setname in ("part", "global"):
            items = [i for s, i in uniq_order if s == setname]
            for start in range(0, len(items), PER_SHEET):
                chunk = items[start:start + PER_SHEET]
                sh = f"{setname}_{start // PER_SHEET + 1:02d}"
                tiles = []
                for k, iid in enumerate(chunk):
                    with Image.open(inv.path(iid)) as im:
                        im.load()
                        im = im.convert("RGB")
                    row = inv.global_rows.get(iid) or inv.part_rows.get(iid)
                    ring = part_roi.ring_pair(im) if setname == "global" else None
                    boxes = []
                    if ring:
                        boxes = [(r, "orange") for r in ring["rings"]] + ([(ring["box"], "red")] if ring["box"] else [])
                    tiles.append((im, boxes))
                    rows.append({"sheet": sh, "idx": k, "set": setname, "image_id": iid, "type_id": row["type_ids"][0],
                                 "brand": brand(inv.images[iid]["product_id"]), "modality": row["modality"],
                                 "source_type": row["source_type"], "n_products": len(inv.images[iid].get("product_ids") or []),
                                 "auto_flags": ";".join(kb_flags(inv, iid)), "ring_status": ring["status"] if ring else "",
                                 "review_view": "", "review_handle": "", "review_note": ""})
                tids = [(inv.global_rows.get(i) or inv.part_rows.get(i))["type_ids"][0] for i in chunk]
                sheet(tiles, sheets / f"{sh}.jpg", lambda k: f"{k} {tname(tids[k])}")
                print(f"sheet {sh}: {len(chunk)} images")
        write_csv(kb_csv, KB_COLS, rows)
        print(f"written: {rel_to_bench(kb_csv)} ({len(rows)} rows)")
    if q_csv.exists():
        print(f"exists, not overwritten: {rel_to_bench(q_csv)}")
        return
    rows = []
    for start in range(0, len(uniq), PER_SHEET // 2):
        chunk = uniq[start:start + PER_SHEET // 2]
        sh = f"query_{start // (PER_SHEET // 2) + 1:02d}"
        tiles = []
        for k, s in enumerate(chunk):
            with Image.open(view_path(root, qs[s], "topCam")) as im:
                top = im.convert("RGB")
            with Image.open(view_path(root, qs[s], "sideView")) as im:
                side = im.convert("RGB")
            r = part_roi.query_top_rois(top)
            boxes = [(x["box"], c) for x, c in ((r["working_end"], "red"), (r["handle"], "yellow")) if x["box"]]
            tiles += [(top, boxes), (side, [])]
            rows.append({"sheet": sh, "idx": k, "sample_id": s, "duplicates": len(dups[s]), "top_we_status": r["working_end"]["status"],
                         "top_handle_status": r["handle"]["status"], "review_side": "", "review_we": "", "review_handle": "", "review_note": ""})
        sheet(tiles, sheets / f"{sh}.jpg", lambda k: f"{k // 2} {'top' if k % 2 == 0 else 'side'}")
        print(f"sheet {sh}: {len(chunk)} pairs")
    write_csv(q_csv, Q_COLS, rows)
    print(f"written: {rel_to_bench(q_csv)} ({len(rows)} rows)")


def roi_decision(produced_right: int, produced: int, n_items: int) -> dict:
    prec = produced_right / produced if produced else None
    cov = produced_right / n_items if n_items else None
    usable = bool(prec is not None and prec >= PRECISION_MIN and cov is not None and cov >= COVERAGE_MIN)
    return {"items": n_items, "produced": produced, "right": produced_right, "precision": None if prec is None else round(prec, 4),
            "precision_ci95": wilson(produced_right, produced), "coverage": None if cov is None else round(cov, 4),
            "decision": "usable" if usable else "blocked"}


def summarize(a, inv: Inventory, qs, uniq, dups, root: Path) -> dict:
    kb_rows = read_csv(resolve_path(KB_CSV))
    q_rows = read_csv(resolve_path(Q_CSV))
    missing = [r["image_id"] for r in kb_rows if not r["review_view"]] + [r["sample_id"] for r in q_rows if not r["review_side"]]
    if missing:
        raise SystemExit(f"{len(missing)} checklist rows have no review label yet (e.g. {missing[:3]}): fill them first")
    rep = {"phase": "Next Generation phase 2A-0: resource and ROI audit", "split": "dev_v2", "exploratory": True, "created_at": utc_now(),
           "inventory_version": INVENTORY_VERSION, "roi_version": part_roi.ROI_VERSION, "roi_params": {"ring": part_roi.RING, "top": part_roi.TOP},
           "dup_cos": DUP_COS, "kb_sources": inv.sources, "kb_vision_encoder": {k: inv.vis_meta.get(k) for k in ("model_id", "revision", "image_size", "preprocess_version", "feature")},
           "decision_rule": {"precision_min": PRECISION_MIN, "coverage_min": COVERAGE_MIN},
           "checklists": {KB_CSV: sha256_file(resolve_path(KB_CSV)), Q_CSV: sha256_file(resolve_path(Q_CSV))},
           "evaluator_git": {k: v for k, v in git_info().items() if k != "dirty_files"}}
    # ---- KB resources
    fineg = read_jsonl(resolve_path(a.fineg) / "representatives.jsonl")
    card_list = list(inv.cards.values())
    rep["kb"] = {
        "fineg_representatives": {"n": len(fineg), "types": len({r["type_id"] for r in fineg}), "modality": dict(Counter(r["modality"] for r in fineg)),
                                  "shared_by_several_products": sum(len(r["product_ids"]) > 1 for r in fineg),
                                  "in_phase2_inventory": sum(r["image_id"] in inv.global_rows for r in fineg)},
        "part_cards": {"n": len(card_list), "part_name": dict(Counter(c["part_name"] for c in card_list)),
                       "review_status": dict(Counter(c["review_status"] for c in card_list)),
                       "with_box": sum(c.get("bbox_xyxy") is not None for c in card_list),
                       "handle_parts": sum(c["part_name"] not in ("jaws", "blades", "blade", "tips", "working_end") for c in card_list)},
        "eligible_images": {"global": len(inv.global_rows), "part": len(inv.part_rows)},
        "eligible_products": len(inv.products), "product_groups": len(inv.groups),
        "group_size": dict(sorted(Counter(min(len(g["products"]), 6) for g in inv.groups.values()).items())),
        "brands_of_groups": dict(Counter("+".join(g["brands"]) for g in inv.groups.values())),
        "types_with_groups": len({g["type_id"] for g in inv.groups.values()})}
    # ---- KB review
    by = defaultdict(Counter)
    for r in kb_rows:
        by[(r["set"], r["brand"], r["modality"])][r["review_view"]] += 1
    rep["kb_review"] = {f"{s} | {b} | {m}": dict(c) for (s, b, m), c in sorted(by.items())}
    rep["kb_review_totals"] = {s: dict(Counter(r["review_view"] for r in kb_rows if r["set"] == s)) for s in ("part", "global")}
    rep["kb_review_flags"] = {s: dict(Counter(f for r in kb_rows if r["set"] == s for f in r["auto_flags"].split(";") if f)) for s in ("part", "global")}
    good = {r["image_id"] for r in kb_rows if r["review_view"] in ("we", "whole")}
    g_ok = {gid: (any(i in good for i in g["global"]), any(i in good for i in g["part"])) for gid, g in inv.groups.items()}
    rep["kb_groups_after_review"] = {"groups": len(g_ok), "with_reviewed_global_and_part": sum(a_ and b_ for a_, b_ in g_ok.values())}
    tcount = defaultdict(set)
    tbrand = defaultdict(set)
    for gid, (ga, pa) in g_ok.items():
        if ga and pa:
            tcount[inv.groups[gid]["type_id"]].add(gid)
            tbrand[inv.groups[gid]["type_id"]].update(inv.groups[gid]["brands"])
    rep["kb_groups_after_review"].update(types=len(tcount), types_with_2_groups=sum(len(v) >= 2 for v in tcount.values()),
                                         types_with_2_brands=sum(len(v) >= 2 for v in tbrand.values()))
    # ring-pair handle ROI on the KB global images
    gl = [r for r in kb_rows if r["set"] == "global" and r["review_view"] == "whole"]
    produced = [r for r in gl if r["ring_status"] == "ok"]
    rep["roi"] = {"kb_handle_ring_pair": roi_decision(sum(r["review_handle"] == "ok" for r in produced), len(produced),
                                                      sum(r["review_handle"] in ("ok", "missed") for r in gl) or len(gl))}
    rep["roi"]["kb_handle_ring_pair"]["status"] = dict(Counter(r["ring_status"] for r in gl))
    rep["roi"]["kb_handle_ring_pair"]["items_note"] = "items = whole-instrument global images where two finger rings are visible (review ok or missed)"
    rep["roi"]["kb_working_end"] = {"source": "official part images (no crop)", "reviewed_we": sum(r["review_view"] == "we" for r in kb_rows if r["set"] == "part"),
                                    "part_images": sum(r["set"] == "part" for r in kb_rows), "decision": "usable where review_view = we"}
    # query ROIs
    n = len(q_rows)
    we_prod = [r for r in q_rows if r["top_we_status"] == "ok"]
    h_prod = [r for r in q_rows if r["top_handle_status"] == "ok"]
    rep["roi"]["query_side_view_working_end"] = roi_decision(sum(r["review_side"] == "we" for r in q_rows), n, n)
    rep["roi"]["query_side_view_working_end"]["labels"] = dict(Counter(r["review_side"] for r in q_rows))
    rep["roi"]["query_top_working_end"] = roi_decision(sum(r["review_we"] == "ok" for r in we_prod), len(we_prod), n)
    rep["roi"]["query_top_working_end"]["status"] = dict(Counter(r["top_we_status"] for r in q_rows))
    rep["roi"]["query_top_handle"] = roi_decision(sum(r["review_handle"] == "ok" for r in h_prod), len(h_prod), n)
    rep["roi"]["query_top_handle"]["status"] = dict(Counter(r["top_handle_status"] for r in q_rows))
    rep["query"] = {"unique_pairs": len(uniq), "records": sum(1 + len(v) for v in dups.values())}
    return rep


def markdown(rep: dict) -> str:
    L = [f"# {rep['phase']} (dev_v2, local, exploratory)", "", f"* created {rep['created_at']}; inventory {rep['inventory_version']}; ROI {rep['roi_version']}",
         f"* decision rule: precision >= {rep['decision_rule']['precision_min']:.0%} and coverage >= {rep['decision_rule']['coverage_min']:.0%}", "", "## KB resources", ""]
    L += [f"* {k}: {v}" for k, v in rep["kb"].items()]
    L += ["", "## KB image review", ""] + [f"* {k}: {v}" for k, v in rep["kb_review_totals"].items()]
    L += [f"* {k}: {v}" for k, v in rep["kb_review"].items()]
    L += [f"* flags {k}: {v}" for k, v in rep["kb_review_flags"].items()]
    L += [f"* groups after review: {rep['kb_groups_after_review']}", "", "## ROI decisions", ""]
    L += ["| ROI source | items | produced | right | precision | 95% CI | coverage | decision | detail |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in rep["roi"].items():
        if "precision" not in v:
            L.append(f"| {k} | {v.get('part_images')} | - | {v.get('reviewed_we')} | - | - | - | {v['decision']} | {v['source']} |")
            continue
        det = v.get("status") or v.get("labels") or ""
        L.append(f"| {k} | {v['items']} | {v['produced']} | {v['right']} | {v['precision']} | {v['precision_ci95']} | {v['coverage']} | **{v['decision']}** | {det} |")
    return "\n".join(L) + "\n"


def page(a, rep, inv: Inventory, qs, uniq, root: Path) -> None:
    """Local audit page (benchmark and manufacturer images: never committed)."""
    from PIL import Image, ImageDraw
    kb_rows = read_csv(resolve_path(KB_CSV))
    q_rows = read_csv(resolve_path(Q_CSV))
    H = ["<!doctype html><meta charset='utf-8'><title>NG phase 2A-0 audit (dev_v2, local)</title><style>body{font:13px system-ui;margin:16px}"
         ".t{display:inline-block;width:170px;vertical-align:top;margin:3px;border:1px solid #ddd;padding:2px} img{display:block;max-width:166px}"
         "small{color:#555} .bad{background:#fde2e2} h2{margin-top:28px}</style>",
         "<h1>Next Generation phase 2A-0: resource and ROI audit (dev_v2) - local file</h1>",
         "<p>Benchmark and manufacturer images: local research use only. Red = automatic ROI box, orange = ring candidates, "
         "yellow = query handle box. Pink tiles = not usable after review.</p>", f"<pre>{html.escape(markdown(rep))}</pre>"]

    def boxed(im, boxes):
        im = im.convert("RGB").copy()
        d = ImageDraw.Draw(im)
        for b, c in boxes:
            d.rectangle(b, outline=c, width=max(3, im.width // 120))
        return thumb_b64(im, 166)

    H.append("<h2>Dev queries: automatic ROIs</h2>")
    for r in q_rows:
        q = qs[r["sample_id"]]
        with Image.open(view_path(root, q, "topCam")) as im:
            top = im.convert("RGB")
        with Image.open(view_path(root, q, "sideView")) as im:
            side = im.convert("RGB")
        roi = part_roi.query_top_rois(top)
        bad = r["review_side"] != "we" or r["review_we"] not in ("ok",)
        H.append(f"<div class='t {'bad' if bad else ''}'><img src='{boxed(top, [(x['box'], c) for x, c in ((roi['working_end'], 'red'), (roi['handle'], 'yellow')) if x['box']])}'>"
                 f"<img src='{thumb_b64(side, 166)}'><small>{html.escape(r['sample_id'])}<br>side {r['review_side']} | top WE {r['top_we_status']}/{r['review_we']} | "
                 f"handle {r['top_handle_status']}/{r['review_handle']}</small></div>")
    for setname in ("part", "global"):
        H.append(f"<h2>KB {setname} images (review)</h2>")
        for r in kb_rows:
            if r["set"] != setname:
                continue
            with Image.open(inv.path(r["image_id"])) as im:
                im = im.convert("RGB")
            boxes = []
            if setname == "global":
                ring = part_roi.ring_pair(im)
                boxes = [(x, "orange") for x in ring["rings"]] + ([(ring["box"], "red")] if ring["box"] else [])
            bad = r["review_view"] not in ("we", "whole")
            H.append(f"<div class='t {'bad' if bad else ''}'><img src='{boxed(im, boxes)}'><small>{html.escape(r['type_id'][5:])}<br>{r['brand']} {r['modality']} | "
                     f"{r['review_view']}{(' | handle ' + r['ring_status'] + '/' + r['review_handle']) if setname == 'global' else ''}"
                     f"{('<br>' + html.escape(r['review_note'])) if r['review_note'] else ''}</small></div>")
    out = resolve_path(a.page)
    out.write_text("\n".join(H), encoding="utf-8")
    print(f"written: {rel_to_bench(out)} ({out.stat().st_size // 1024} KB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-review", action="store_true")
    ap.add_argument("--sample-list", default="benchmark/splits/dev_v2_seed42.json")
    ap.add_argument("--dataset-root", default=os.environ.get(ENV_OVERRIDES["dataset_root"], "FGVC12_CVPR2025_Datasets"))
    ap.add_argument("--benchmark-root", default=os.environ.get(ENV_OVERRIDES["benchmark_root"], "benchmark"))
    ap.add_argument("--kb-root", default=os.environ.get(ENV_OVERRIDES["knowledge_base_root"], ".."))
    ap.add_argument("--candidate-kb", default="knowledge/candidate_kb_v1")
    ap.add_argument("--fineg", default="knowledge/fineg_kb_v1")
    ap.add_argument("--sheets", default="reports/ng2_review_sheets")
    ap.add_argument("--out", default="reports/ng2_audit_dev_v2.md")
    ap.add_argument("--page", default="reports/ng2_audit_dev_v2.html")
    a = ap.parse_args()
    types = {r["type_id"]: r for r in read_jsonl(resolve_path(a.candidate_kb) / "types.jsonl")}
    inv = Inventory(resolve_path(a.kb_root), types)
    qs, uniq, dups = load_dev(a)
    root = resolve_path(a.dataset_root)
    if a.make_review:
        make_review(a, inv, qs, uniq, dups, root)
        return 0
    rep = summarize(a, inv, qs, uniq, dups, root)
    out = resolve_path(a.out)
    write_json(out.with_suffix(".json"), rep)
    out.write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    page(a, rep, inv, qs, uniq, root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
