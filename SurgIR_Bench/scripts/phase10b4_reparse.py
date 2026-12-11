#!/usr/bin/env python3
"""Phase 10B.4 protocol amendment 2: re-parse the SAVED amendment-1 pilot responses with parser P2 (no reinference, no
coordinate change, no correction) -> retrieval/phase10b4_dev_v2/grounding_a1/pilot_parsed_a2.json (local).

  python scripts/phase10b4_reparse.py
Keeps the raw response, the frozen P0 parse (re-checked: re-parsing must reproduce the stored one exactly) and the P2 parse of
every image, plus per-subset summaries under both parsers, reported as separate metric families:
  parse success (a region structure was read), failures (parse + coordinate + label), part coverage (a valid box exists).
Localization accuracy needs the human annotation (eval_phase10b4_grounding.py).
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402
from surgir_bench.kdver import grounding as GR  # noqa: E402


def summarise(rows: list[dict], parser: str) -> dict:
    """Separate metric families for one parser over one subset (no annotation involved)."""
    n = len(rows)
    key = "parsed_p0" if parser == "P0" else "parsed_p2"
    if parser == "P0":
        read = [GR.p0_regions_read(r["raw"]) > 0 for r in rows]
        lab = [0] * n
    else:
        read = [r[key]["status"] == "OK" and r[key]["regions_read"] > 0 for r in rows]
        lab = [r[key]["label_failures"] for r in rows]
    pf = [r[key]["status"] == "PARSE_FAILURE" for r in rows]
    cf = [r[key]["coordinate_failures"] for r in rows]
    fails = sum(pf) + sum(cf) + sum(lab)
    st = collections.Counter((p, (r[key]["regions"].get(p) or {}).get("status")) for r in rows for p in GR.REGIONS)
    return {"n_images": n,
            "parsing": {"parse_success_rate": round(sum(read) / max(1, n), 4), "parse_failures": int(sum(pf)), "coordinate_failures": int(sum(cf)),
                        "label_failures": int(sum(lab)), "failures_total": int(fails), "failures_per_image": round(fails / max(1, n), 4)},
            "coverage": {p: round(sum((r[key]["regions"].get(p) or {}).get("bbox") is not None for r in rows) / max(1, n), 4) for p in GR.REGIONS},
            "region_status": {f"{p}|{s}": c for (p, s), c in sorted(st.items(), key=str)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot.json")
    ap.add_argument("--out", default="retrieval/phase10b4_dev_v2/grounding_a1/pilot_parsed_a2.json")
    a = ap.parse_args()
    src = resolve_path(a.pilot)
    P = read_json(src)
    if P.get("mock") or not (P.get("amendment") == "A1" and (P.get("smoke_gate") or {}).get("pass")):
        raise SystemExit("only the amendment-1 pilot after a passing smoke gate is re-parsed")
    rows = []
    for r in P["rows"]:
        W, H = r["size"]
        res = r.get("model_input_resolution")
        p0 = GR.parse_grounding(r["raw"], W, H, "relative_1000", res, r["normalization"])
        if p0 != r["parsed"]:
            raise SystemExit(f"{r['id']}: the frozen parser no longer reproduces the stored parse")
        rows.append({"id": r["id"], "kind": r["kind"], "size": [W, H], "normalization": r["normalization"], "raw": r["raw"],
                     "format": GR.response_shape(r["raw"]), "parsed_p0": r["parsed"],
                     "parsed_p2": GR.parse_grounding_a2(r["raw"], W, H, "relative_1000", res, r["normalization"])})
    summ = {}
    for parser in ("P0", "P2"):
        summ[parser] = {"all": summarise(rows, parser)}
        for kind in ("query", "reference"):
            summ[parser][kind] = summarise([r for r in rows if r["kind"] == kind], parser)
    out = {"created_at": utc_now(), "amendment": "A2", "parser": "P2", "label_map": GR.LABEL_MAP, "pilot_file": a.pilot,
           "pilot_sha256": sha256_file(src), "reinference": False, "coordinates_modified": False, "ground_truth_read": False,
           "metric_families": {"parse_success_rate": "images whose response yields a region structure (any region field, box or null)",
                               "failures_per_image": "(parse + coordinate + label failures) / images; section-7 gate item 4 uses this",
                               "coverage": "images with a valid box for the part; not an accuracy",
                               "localization_accuracy": "IoU vs human boxes: only in eval_phase10b4_grounding.py"},
           "summary": summ, "rows": rows}
    write_json(resolve_path(a.out), out)
    for parser in ("P0", "P2"):
        print(parser, {k: v["parsing"] for k, v in summ[parser].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
