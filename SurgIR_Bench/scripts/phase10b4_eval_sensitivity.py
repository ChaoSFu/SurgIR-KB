#!/usr/bin/env python3
"""Phase 10B.4 pilot: sensitivity of the localization evaluation to the provenance of the annotation (diagnostic only).

  python scripts/phase10b4_eval_sensitivity.py --annotations <final export> [--draft <AI pre-annotation draft>]
  -> reports/phase10b4_eval_sensitivity.json (local)

The final annotation was made by reviewing and editing an AI pre-annotation draft. This script reports, without changing
the evaluation or the step-2 gate of eval_phase10b4_grounding.py:
  1. provenance: per region, how many boxes the review kept unchanged, moved or added / removed relative to the draft;
  2. edit direction: for every working-end box the review changed, IoU with the G03 box before and after the edit;
  3. agreement of the final boxes with each method (agreement, NOT accuracy: a high value can mean a shared origin);
  4. the gate recomputed with the draft as ground truth (how much the review changed the decision);
  5. G03 working-end success at IoU 0.3-0.6 and the Wilson 95% interval at 0.5;
  6. per-image G03 working-end outcome (OK / CONFUSED with the handle / MISS) by joint presence, completeness and provenance.
Everything is under parser P2 (the parser that decides the gate); P0 differs only on the images P0 cannot read.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402

_spec = importlib.util.spec_from_file_location("eval_phase10b4_grounding", Path(__file__).resolve().parent / "eval_phase10b4_grounding.py")
EV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EV)
PARTS = EV.PARTS
THRESHOLDS = (0.3, 0.4, 0.5, 0.6)


def maxdiff(a, b) -> float | None:
    return None if a is None or b is None else round(max(abs(x - y) for x, y in zip(a, b)), 1)


def provenance(draft: dict, final: dict) -> dict:
    """Per region: boxes identical to the draft, moved, added or removed; plus the non-box fields the review changed."""
    out = {}
    for p in PARTS:
        c = {"identical": 0, "moved": 0, "added": 0, "removed": 0, "both_empty": 0}
        for i in final:
            a, b = draft[i]["boxes"].get(p), final[i]["boxes"].get(p)
            if a is None and b is None:
                c["both_empty"] += 1
            elif a is None:
                c["added"] += 1
            elif b is None:
                c["removed"] += 1
            else:
                c["identical" if maxdiff(a, b) == 0 else "moved"] += 1
        out[p] = c
    for f in ("not_applicable", "completeness", "key_structure_visible", "method_errors", "notes"):
        out[f"changed_{f}"] = sum(draft[i].get(f) != final[i].get(f) for i in final)
    out["images_with_a_box_change"] = sorted(i for i in final if any(draft[i]["boxes"].get(p) != final[i]["boxes"].get(p) for p in PARTS))
    return out


def edit_direction(draft: dict, final: dict, pred) -> dict:
    """Working-end boxes the review changed: did the edit move the box towards or away from the G03 prediction?"""
    rows = []
    for i in sorted(final):
        a, b = draft[i]["boxes"].get("working_end"), final[i]["boxes"].get("working_end")
        if a == b or b is None:
            continue
        q = pred(i, "G03")["working_end"]
        rows.append({"id": i, "kind": "added" if a is None else "moved", "iou_g03_before": None if a is None else round(GR.iou(a, q), 3),
                     "iou_g03_after": round(GR.iou(b, q), 3)})
    moved = [r for r in rows if r["kind"] == "moved"]
    return {"n_changed": len(rows), "n_moved": len(moved), "n_added": len(rows) - len(moved),
            "moved_towards_g03": sum(r["iou_g03_after"] > r["iou_g03_before"] for r in moved),
            "moved_away_from_g03": sum(r["iou_g03_after"] < r["iou_g03_before"] for r in moved), "rows": rows}


def agreement(final: dict, pred, ids: list[str]) -> dict:
    """Median IoU and the number of boxes within 5 px of each method. Agreement only: not an accuracy."""
    out = {}
    for p in PARTS:
        for m in EV.METHODS:
            v = [(GR.iou(final[i]["boxes"][p], pred(i, m)[p]), maxdiff(final[i]["boxes"][p], pred(i, m)[p])) for i in ids
                 if final[i]["boxes"].get(p) is not None and pred(i, m).get(p) is not None]
            if v:
                out[f"{p}.{m}"] = {"n": len(v), "median_iou": round(float(np.median([x for x, _ in v])), 3), "within_5px": sum(y <= 5 for _, y in v)}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(c - h), 3), round(float(c + h), 3)]


def we_outcomes(ann: dict, draft: dict | None, pred, ids: list[str]) -> list[dict]:
    """Per image with a human working-end box: G03 IoU with the working end and the handle, and the outcome."""
    rows = []
    for i in ids:
        gw, gh = ann[i]["boxes"]["working_end"], ann[i]["boxes"]["handle"]
        if gw is None:
            continue
        w = pred(i, "G03")["working_end"]
        iw, ih = GR.iou(w, gw), (GR.iou(w, gh) if gh is not None else None)
        rows.append({"id": i, "iou_working_end": round(iw, 3), "iou_handle": None if ih is None else round(ih, 3),
                     "outcome": "OK" if iw >= 0.5 else ("CONFUSED" if ih is not None and ih > iw else "MISS"),
                     "joint": "not_applicable" if (ann[i].get("not_applicable") or {}).get("joint") else "present",
                     "completeness": (ann[i].get("completeness") or {}).get("working_end"),
                     "provenance": None if draft is None else ("kept_from_draft" if draft[i]["boxes"].get("working_end") == gw else "edited_or_added")})
    return rows


def tally(rows: list[dict], key: str) -> dict:
    out = {}
    for v in sorted({str(r[key]) for r in rows}):
        s = [r for r in rows if str(r[key]) == v]
        out[v] = {"n": len(s), **{o: sum(r["outcome"] == o for r in s) for o in ("OK", "CONFUSED", "MISS")}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--draft", help="the AI pre-annotation draft the review started from")
    ap.add_argument("--grounding", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot.json")
    ap.add_argument("--parsed-a2", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot_parsed_a2.json")
    a = ap.parse_args()
    d = resolve_path("retrieval/phase10b4_dev_v2/pilot")
    man = read_json(d / "manifest.json")
    man["sha256"] = sha256_file(d / "manifest.json")
    hist = read_json(d / "historical.json")["images"]
    A2 = read_json(resolve_path(a.parsed_a2))
    if A2.get("pilot_sha256") != sha256_file(resolve_path(a.grounding)):
        raise SystemExit("pilot_parsed_a2.json was made from another pilot.json")
    ground = {r["id"]: {"parsed": r["parsed_p2"]} for r in A2["rows"]}
    fail = A2["summary"]["P2"]["all"]["parsing"]["failures_per_image"]
    pred = lambda i, m: EV.pred_boxes(hist, ground, i, m)  # noqa: E731
    ann_file = read_json(Path(a.annotations))
    bad = EV.validate(ann_file, man)
    if bad:
        raise SystemExit("annotation file invalid: " + "; ".join(bad[:10]))
    final = {k: v for k, v in ann_file["images"].items() if v.get("done") and not v.get("gt_modified_after_reveal")}
    draft = None
    if a.draft:
        dfile = read_json(Path(a.draft))
        if EV.validate(dfile, man):
            raise SystemExit("draft file invalid")
        draft = {k: copy.deepcopy(dfile["images"][k]) for k in final}
    res = {"created_at": utc_now(), "parser": "P2", "annotation_sha256": sha256_file(Path(a.annotations)),
           "draft_sha256": sha256_file(Path(a.draft)) if a.draft else None, "n_images": len(final),
           "note": "diagnostic; the step-2 decision is the one of eval_phase10b4_grounding.py and is not changed here", "subsets": {}}

    def gate_for(ann: dict) -> dict:
        q = {m: EV.metrics(sorted(i for i in ann if i[0] == "Q"), ann, hist, ground, m) for m in EV.METHODS}
        r = {m: EV.metrics(sorted(i for i in ann if i[0] == "R"), ann, hist, ground, m) for m in EV.METHODS}
        keys = ("working_end_success_iou50", "working_end_handle_confusion", "fixture_mislocalization", "instrument_success_iou50")
        return {"query_G03": {k: q["G03"][k] for k in keys}, "reference_G03": {k: r["G03"][k] for k in keys}, "gate": EV.gate(q, r, fail)}

    res["final_as_gt"] = gate_for(final)
    if draft is not None:
        res["provenance"] = provenance(draft, final)
        res["edit_direction_working_end"] = edit_direction(draft, final, pred)
        for v in draft.values():
            v["done"], v["gt_modified_after_reveal"] = True, False
        res["draft_as_gt"] = gate_for(draft)
    for kind, pre in (("query", "Q"), ("reference", "R")):
        ids = sorted(i for i in final if i.startswith(pre))
        rows = we_outcomes(final, draft, pred, ids)
        ious = [r["iou_working_end"] for r in rows]
        k50 = sum(v >= 0.5 for v in ious)
        res["subsets"][kind] = {
            "agreement_not_accuracy": agreement(final, pred, ids),
            "g03_working_end_success_by_threshold": {f"iou>={t}": round(float(np.mean([v >= t for v in ious])), 4) for t in THRESHOLDS},
            "g03_working_end_success_iou50": {"k": k50, "n": len(ious), "wilson95": wilson(k50, len(ious))},
            "g03_working_end_outcome": tally(rows, "outcome"), "by_joint": tally(rows, "joint"),
            "by_completeness": tally(rows, "completeness"), **({"by_provenance": tally(rows, "provenance")} if draft is not None else {}),
            "rows": rows}
    write_json(resolve_path("reports/phase10b4_eval_sensitivity.json"), res)
    print({"final": res["final_as_gt"]["gate"]["pass"], "draft": (res.get("draft_as_gt") or {}).get("gate", {}).get("pass")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
