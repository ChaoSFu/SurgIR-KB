#!/usr/bin/env python3
"""Phase 10B.4 pilot evaluation against REAL human annotations (docs/phase10b4_protocol.md sections 4, 7 and 9). Queries
and references are reported separately. Qwen self-assessments are never used as ground truth.

  python scripts/eval_phase10b4_grounding.py --annotations <exported phase10b4_annotations_*.json>
  -> reports/phase10b4_grounding_eval.json (local) and the step-2 entry decision
Amendment 2: everything is reported under the frozen parser P0 and the format-tolerant parser P2 (from
grounding_a1/pilot_parsed_a2.json); the step-2 decision is taken under P2 (post hoc) and reported under P0 too. Parse success,
part coverage and localization accuracy are separate metric families. Primary accuracy uses images marked done whose
annotation was not modified after the predictions were revealed; modified images are only counted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402

PARTS = ("instrument", "working_end", "handle", "joint", "fixture")
ERRORS = {"correct", "on_fixture_or_tray", "working_end_handle_swapped", "partial_instrument", "background", "other"}
METHODS = ("G00", "G01", "G02", "G03")


def validate(ann: dict, man: dict) -> list[str]:
    """Structural validation against docs/phase10b4_annotation_schema.json (no external dependency)."""
    bad = []
    if ann.get("schema") != "phase10b4-annotation/v2":
        bad.append("schema (phase10b4-annotation/v2 expected)")
    if ann.get("pilot_manifest_sha256") != man["sha256"]:
        bad.append("annotations were made on another pilot manifest")
    size = {e["id"]: e["size"] for e in man["images"]}
    for iid, r in (ann.get("images") or {}).items():
        if iid not in size:
            bad.append(f"{iid}: not a pilot image")
            continue
        W, H = size[iid]
        for p in PARTS:
            b = (r.get("boxes") or {}).get(p)
            if b is None:
                continue
            if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
                bad.append(f"{iid}.{p}: not four numbers")
            elif not (0 <= b[0] < b[2] <= W + 0.5 and 0 <= b[1] < b[3] <= H + 0.5):
                bad.append(f"{iid}.{p}: outside the image or inverted")
        for m, es in (r.get("method_errors") or {}).items():
            if m not in METHODS or not set(es) <= ERRORS:
                bad.append(f"{iid}.method_errors.{m}")
        for k in ("done", "predictions_revealed", "gt_modified_after_reveal"):
            if not isinstance(r.get(k), bool):
                bad.append(f"{iid}.{k}: not a boolean")
        if r.get("predictions_revealed") and not r.get("done"):
            bad.append(f"{iid}: predictions revealed before the annotation was done")
    return bad


def pred_boxes(hist: dict, ground: dict, iid: str, m: str) -> dict:
    if m in ("G00", "G01"):
        h = hist[iid][m]
        return {"instrument": h["instrument"], "working_end": h["working_end"], "handle": h["handle"], "joint": h["joint"], "fixture": None}
    r = ground.get(iid)
    reg = (r or {}).get("parsed", {}).get("regions", {})
    b = {p: (reg.get(p) or {}).get("bbox") for p in PARTS}
    if m == "G02":
        return {"instrument": b["instrument"], "working_end": None, "handle": None, "joint": None, "fixture": None}
    return b


def metrics(ids: list[str], ann: dict, hist: dict, ground: dict, m: str) -> dict:
    out = {}
    for p in ("instrument", "working_end", "handle"):
        if m == "G02" and p != "instrument":
            continue
        ious = [GR.iou(pred_boxes(hist, ground, i, m)[p], ann[i]["boxes"][p]) for i in ids if ann[i]["boxes"][p] is not None]
        out[f"{p}_iou_mean"] = round(float(np.mean(ious)), 4) if ious else None
        out[f"{p}_success_iou50"] = round(float(np.mean([v >= 0.5 for v in ious])), 4) if ious else None
        out[f"{p}_n"] = len(ious)
    key = "instrument" if m == "G02" else "working_end"
    out["effective_coverage"] = round(float(np.mean([pred_boxes(hist, ground, i, m)[key] is not None for i in ids])), 4) if ids else None
    if m != "G02":
        conf, comp = [], []
        for i in ids:
            pb, gw, gh = pred_boxes(hist, ground, i, m)["working_end"], ann[i]["boxes"]["working_end"], ann[i]["boxes"]["handle"]
            if pb is not None and gw is not None and gh is not None:
                conf.append(GR.iou(pb, gh) > GR.iou(pb, gw))
            if pb is not None and gw is not None:
                comp.append(GR.inter_over(gw, pb) >= 0.9)
        out["working_end_handle_confusion"] = round(float(np.mean(conf)), 4) if conf else None
        out["working_end_completeness_ge90"] = round(float(np.mean(comp)), 4) if comp else None
    fx = []
    for i in ids:
        pr = pred_boxes(hist, ground, i, m)
        f = ann[i]["boxes"]["fixture"]
        flagged = "on_fixture_or_tray" in (ann[i].get("method_errors") or {}).get(m, [])
        boxes = [b for b in (pr["instrument"], pr.get("working_end")) if b is not None]
        if boxes:
            fx.append(flagged or (f is not None and any(GR.inter_over(b, f) >= 0.5 for b in boxes)))
    out["fixture_mislocalization"] = round(float(np.mean(fx)), 4) if fx else None
    return out


def gate(q: dict, r: dict, fail_rate: float) -> dict:
    """Protocol section 7 (thresholds unchanged by amendment 2)."""
    best_hist = max([v for v in (q["G00"]["working_end_success_iou50"], q["G01"]["working_end_success_iou50"]) if v is not None], default=0.0)
    g3 = q["G03"]
    items = {"1_query_we_success_ge60_and_hist_plus20": g3["working_end_success_iou50"] is not None and g3["working_end_success_iou50"] >= 0.60
             and g3["working_end_success_iou50"] >= best_hist + 0.20,
             "2_query_confusion_and_fixture_le10": (g3["working_end_handle_confusion"] or 0) <= 0.10 and (g3["fixture_mislocalization"] or 0) <= 0.10,
             "3_reference_we_success_ge60": (r["G03"]["working_end_success_iou50"] or 0) >= 0.60,
             "4_coverage_ge90_failures_le5": min(q["G02"]["effective_coverage"] or 0, q["G03"]["effective_coverage"] or 0,
                                                r["G02"]["effective_coverage"] or 0, r["G03"]["effective_coverage"] or 0) >= 0.90 and fail_rate <= 0.05}
    return {**items, "best_historical_query_we_success": best_hist, "failures_per_image": round(fail_rate, 4), "pass": all(items.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--grounding", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot.json")
    ap.add_argument("--parsed-a2", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot_parsed_a2.json")
    a = ap.parse_args()
    d = resolve_path("retrieval/phase10b4_dev_v2/pilot")
    man = read_json(d / "manifest.json")
    man["sha256"] = sha256_file(d / "manifest.json")
    hist = read_json(d / "historical.json")["images"]
    G = read_json(resolve_path(a.grounding))
    if G.get("mock"):
        raise SystemExit("mock Qwen results cannot be evaluated")
    if not (G.get("amendment") == "A1" and (G.get("smoke_gate") or {}).get("pass")):
        raise SystemExit("only the amendment-1 pilot run after a passing smoke gate is evaluated (protocol section 9)")
    A2 = read_json(resolve_path(a.parsed_a2))
    if A2.get("pilot_sha256") != sha256_file(resolve_path(a.grounding)):
        raise SystemExit("pilot_parsed_a2.json was made from another pilot.json: rerun scripts/phase10b4_reparse.py")
    grounds = {"P0": {r["id"]: {"parsed": r["parsed"]} for r in G["rows"]},
               "P2": {r["id"]: {"parsed": r["parsed_p2"]} for r in A2["rows"]}}
    ann = read_json(Path(a.annotations))
    bad = validate(ann, man)
    if bad:
        raise SystemExit("annotation file invalid: " + "; ".join(bad[:10]))
    done = {k: v for k, v in ann["images"].items() if v.get("done")}
    A = {k: v for k, v in done.items() if not v.get("gt_modified_after_reveal")}
    res = {"created_at": utc_now(), "annotator": ann.get("annotator"), "annotation_sha256": sha256_file(Path(a.annotations)),
           "n_done": len(done), "n_primary": len(A), "excluded_gt_modified_after_reveal": sorted(set(done) - set(A)),
           "n_predictions_revealed": sum(bool(v.get("predictions_revealed")) for v in done.values()),
           "self_assessment_used_as_gt": False, "pilot_parsed_a2_sha256": sha256_file(resolve_path(a.parsed_a2)),
           "metric_families": A2["metric_families"],
           "parsing_and_coverage_all_images": {p: A2["summary"][p] for p in ("P0", "P2")}, "results": {}, "entry_gate": {}}
    for parser, ground in grounds.items():
        res["results"][parser] = {}
        for kind, pre in (("query", "Q"), ("reference", "R")):
            ids = sorted(i for i in A if i.startswith(pre))
            res["results"][parser][kind] = {"n": len(ids), **{m: metrics(ids, A, hist, ground, m) for m in METHODS}}
        q, r = res["results"][parser]["query"], res["results"][parser]["reference"]
        res["entry_gate"][parser] = gate(q, r, A2["summary"][parser]["all"]["parsing"]["failures_per_image"])
    ok = res["entry_gate"]["P2"]["pass"]
    res["decision"] = ("PROCEED to step 2 under P2 (depends on post-hoc amendment 2)" if ok else
                       "STOP: Qwen grounding does not clearly beat the historical methods (P2)")
    res["decision_under_P0"] = "PROCEED" if res["entry_gate"]["P0"]["pass"] else "STOP"
    write_json(resolve_path("reports/phase10b4_grounding_eval.json"), res)
    print({p: g["pass"] for p, g in res["entry_gate"].items()}, res["decision"])
    return 0

if __name__ == "__main__":
    sys.exit(main())
