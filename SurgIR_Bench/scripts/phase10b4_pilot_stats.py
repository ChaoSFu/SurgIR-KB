#!/usr/bin/env python3
"""Phase 10B.4 step 1: GT-free automatic statistics of the grounding pilot -> reports/phase10b4_pilot_stats.json (local).

  python scripts/phase10b4_pilot_stats.py

Reads only the smoke / pilot outputs of the server runner and the Mac-side historical G00 / G01 boxes (no class label, no
annotation). Reports calls, latency, tokens, GPU memory, cache hits, parse / coordinate failures, response formats, box
coverage per method and region, near-identical part boxes, and the GT-free part of entry-gate item 4 under the frozen rules.
The format-tolerant reading at the end is a SENSITIVITY count only: it is not the frozen parser and decides nothing.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402

D = "retrieval/phase10b4_dev_v2"
PARTS = ("instrument", "working_end", "handle", "joint", "fixture")


def med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 1) if v else None


def smoke_block(path: Path) -> dict:
    s = read_json(path)
    new = [r for r in s["rows"] if not r["cache_hit"]]
    return {"file_sha256": sha256_file(path), "created_at": s["created_at"], "amendment": s.get("amendment"), "summary": s["summary"],
            "decision": s["decision"], "qwen_calls": len(new), "cache_hits": len(s["rows"]) - len(new),
            "latency_ms_median_new_calls": med([r["latency_ms"] for r in new]), "gpu_peak_mb": s.get("gpu_peak_mb"),
            "rows": [{"i": r["i"], "size": r["size"], "model_input_resolution": r["model_input_resolution"], "cache_hit": r["cache_hit"],
                      "relative_1000_iou": r["relative_1000"]["iou"], "relative_1000_status": r["relative_1000"]["status"],
                      "absolute_resized_iou": r["absolute_resized"]["iou"], "absolute_resized_status": r["absolute_resized"]["status"]}
                     for r in s["rows"]]}


def tolerant(raw: str | None, W: int, H: int, tf: dict) -> dict:
    """SENSITIVITY ONLY (not the frozen parser): a list answer is read by its "label" fields; a box of four nulls is MISSING."""
    obj = GR.extract_json(raw)
    if GR.response_shape(raw) == "labelled_box_list":
        import json
        import re
        t = re.search(r"\[.*\]", raw, re.S)
        try:
            lst = json.loads(t.group(0)) if t else []
        except json.JSONDecodeError:
            lst = []
        obj = {d.get("label"): d for d in lst if isinstance(d, dict) and d.get("label") in GR.REGIONS}
    if not isinstance(obj, dict):
        return {"status": "PARSE_FAILURE", "regions": {}, "coordinate_failures": 0}
    for v in obj.values():
        if isinstance(v, dict) and isinstance(v.get("bbox_2d"), list) and all(x is None for x in v["bbox_2d"]):
            v["bbox_2d"] = None
    import json
    return GR.parse_grounding(json.dumps(obj), W, H, "relative_1000", None, tf)


def coverage(rows, get) -> dict:
    return {p: round(float(np.mean([get(r, p) is not None for r in rows])), 4) for p in PARTS}


def main() -> int:
    P = read_json(resolve_path(f"{D}/grounding_a1/pilot.json"))
    O = read_json(resolve_path(f"{D}/grounding/pilot.json"))
    H = read_json(resolve_path(f"{D}/pilot/historical.json"))["images"]
    if P.get("mock") or not (P.get("amendment") == "A1" and P["smoke_gate"]["pass"]):
        raise SystemExit("only the amendment-1 pilot after a passing smoke gate is summarised")
    out = {"created_at": utc_now(), "ground_truth_read": False, "annotations_read": False,
           "inputs": {"pilot_a1_sha256": sha256_file(resolve_path(f"{D}/grounding_a1/pilot.json")),
                      "pilot_original_sha256": sha256_file(resolve_path(f"{D}/grounding/pilot.json")),
                      "historical_sha256": sha256_file(resolve_path(f"{D}/pilot/historical.json")),
                      "manifest_sha256": P["manifest_sha256"], "prompt_sha256": P["prompt_sha256"]},
           "model": {"name": P["model"].get("name"), "checkpoint": P["fingerprint"]["checkpoint"], "runtime_versions": P["fingerprint"]["runtime_versions"],
                     "thinking_effective": P["model"]["thinking"]["effective"], "generation": P["generation"],
                     "processor": P["model"]["runtime"]["processor_class"], "normalization": P["normalization"]},
           "smoke_original": smoke_block(resolve_path(f"{D}/grounding/smoke.json")),
           "smoke_a1": smoke_block(resolve_path(f"{D}/grounding_a1/smoke.json")),
           "pilot_original_deviation": {"summary": O["summary"], "note": "run after the failed smoke gate; not evaluated (protocol section 9)"},
           "pilot_a1": {"summary": P["summary"]}, "subsets": {}}
    for kind in ("query", "reference"):
        rows = [r for r in P["rows"] if r["kind"] == kind]
        ids = [r["id"] for r in rows]
        reg = lambda r, p: (r["parsed"].get("regions", {}).get(p) or {})  # noqa: E731
        st = collections.Counter((p, reg(r, p).get("status")) for r in rows for p in PARTS)
        vis = collections.Counter((p, reg(r, p).get("visibility")) for r in rows for p in PARTS)
        why = collections.Counter((p, reg(r, p).get("reason")) for r in rows for p in PARTS if reg(r, p).get("status") == "COORDINATE_FAILURE")
        shapes = collections.Counter(GR.response_shape(r["raw"]) for r in rows)
        nulls = collections.Counter(p for r in rows for p in PARTS
                                    if isinstance(reg(r, p).get("raw"), list) and all(x is None for x in reg(r, p)["raw"]))
        box = lambda r, p: reg(r, p).get("bbox")  # noqa: E731
        near = lambda r, a, b: box(r, a) is not None and box(r, b) is not None and GR.iou(box(r, a), box(r, b)) >= 0.95  # noqa: E731
        tol = {r["id"]: tolerant(r["raw"], r["size"][0], r["size"][1], r["normalization"]) for r in rows}
        tbox = lambda r, p: (tol[r["id"]]["regions"].get(p) or {}).get("bbox")  # noqa: E731
        hist_role = {g: collections.Counter(H[i][g]["role"]["status"] for i in ids) for g in ("G00", "G01")}
        hist_axis = {g: collections.Counter(H[i][g]["axis"]["status"] for i in ids) for g in ("G00", "G01")}
        out["subsets"][kind] = {
            "n": len(rows), "sizes": dict(collections.Counter(f"{w}x{h}" for w, h in (r["size"] for r in rows))),
            "normalised_identity": sum(r["normalization"]["identity"] for r in rows),
            "cache_hits_in_a1_run": sum(r["cache_hit"] for r in rows),
            "latency_ms_median_of_actual_calls": med([r["latency_ms"] for r in rows]),
            "input_tokens": int(sum(r["input_tokens"] or 0 for r in rows)), "output_tokens": int(sum(r["output_tokens"] or 0 for r in rows)),
            "finish_reasons": dict(collections.Counter(r["finish_reason"] for r in rows)),
            "response_shapes": dict(shapes), "labelled_box_list_ids": sorted(r["id"] for r in rows if GR.response_shape(r["raw"]) == "labelled_box_list"),
            "region_status": {f"{p}|{s}": n for (p, s), n in sorted(st.items(), key=str)},
            "region_visibility": {f"{p}|{v}": n for (p, v), n in sorted(vis.items(), key=str)},
            "coordinate_failure_reasons": {f"{p}|{w}": n for (p, w), n in sorted(why.items(), key=str)},
            "all_null_box_slots": dict(nulls),
            "coverage": {"G00": coverage(ids, lambda i, p: H[i]["G00"].get(p) if p != "fixture" else None),
                         "G01": coverage(ids, lambda i, p: H[i]["G01"].get(p) if p != "fixture" else None),
                         "G02": {"instrument": round(float(np.mean([box(r, "instrument") is not None for r in rows])), 4)},
                         "G03": coverage(rows, box)},
            "g03_near_identical_boxes_iou95": {"working_end=instrument": sum(near(r, "working_end", "instrument") for r in rows),
                                               "handle=instrument": sum(near(r, "handle", "instrument") for r in rows),
                                               "working_end=handle": sum(near(r, "working_end", "handle") for r in rows)},
            "historical_role_status": {g: dict(c) for g, c in hist_role.items()},
            "historical_axis_status": {g: dict(c) for g, c in hist_axis.items()},
            "sensitivity_format_tolerant": {
                "note": "not the frozen parser; list answers read by label, four-null boxes as missing",
                "coordinate_failures": sum(t["coordinate_failures"] for t in tol.values()),
                "parse_failures": sum(t["status"] == "PARSE_FAILURE" for t in tol.values()),
                "coverage_G03": coverage(rows, tbox),
                "coverage_G02_instrument": round(float(np.mean([tbox(r, "instrument") is not None for r in rows])), 4)}}
    s = P["summary"]
    fr = (s["parse_failures"] + s["coordinate_failures"]) / max(1, s["images"])
    cov = [out["subsets"][k]["coverage"]["G02"]["instrument"] for k in ("query", "reference")] + \
          [out["subsets"][k]["coverage"]["G03"]["working_end"] for k in ("query", "reference")]
    out["gate_item4_gt_free"] = {
        "rule": "min(G02 / G03 effective coverage, query and reference) >= 0.90 and (parse + coordinate failures) / images <= 0.05",
        "parse_plus_coordinate_failure_rate": round(fr, 4), "failure_part_passes": fr <= 0.05,
        "coverage_if_all_images_annotated": min(cov), "coverage_part_passes_if_all_annotated": min(cov) >= 0.90,
        "item4_can_pass": fr <= 0.05 and min(cov) >= 0.90,
        "per_region_slot_failure_rate": round((s["parse_failures"] + s["coordinate_failures"]) / (5 * s["images"]), 4)}
    write_json(resolve_path("reports/phase10b4_pilot_stats.json"), out)
    print(resolve_path("reports/phase10b4_pilot_stats.json"), out["gate_item4_gt_free"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
