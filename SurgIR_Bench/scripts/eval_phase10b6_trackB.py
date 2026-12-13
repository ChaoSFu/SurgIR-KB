#!/usr/bin/env python3
"""Phase 10B.6 Track B evaluation side (reads class GT; docs/phase10b6_protocol.md section 2.3). Descriptive only: the
Phase 10B.5 common subset has 18 < 20 unique queries, so no interval and no significance claim.

  python scripts/eval_phase10b6_trackB.py     # -> reports/phase10b6_trackB_eval.json (local)

Pairs = the Phase 10B.5 GT-vs-other pairs on its common subset (same queries, candidate pairs and pilot references).
Every comparison uses the pairs where both arms have evidence. B06 wins are the mean over the 10 frozen random draws.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgir_bench.common import load_yaml, read_json, resolve_path, sha256_file, utc_now, write_json  # noqa: E402

CONFIG = "configs/phase10b6.yaml"
EV5 = __import__("eval_phase10b5")
TB = __import__("run_phase10b6_trackB")
ARMS = TB.ARMS


def pair_win(m: str, sg, so) -> float | None:
    """Win of the GT candidate; B06 entries are lists over random draws (mean of the per-draw wins)."""
    if isinstance(sg, list):
        w = [EV5.win(a, b) for a, b in zip(sg, so)]
        w = [x for x in w if x is not None]
        return float(np.mean(w)) if w else None
    return EV5.win(sg, so)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default="benchmark")
    a = ap.parse_args()
    cfg = load_yaml(resolve_path(CONFIG))
    out = resolve_path(cfg["out_dir"]) / "trackB"
    S = read_json(out / "scores.json")
    if S["ground_truth_read"] or S["masks_sha256"] != sha256_file(out / "masks.npz") or not S["kb_v1_hash"]["unchanged"]:
        raise SystemExit("Track B scores are not the GT-free output of this run")
    E = EV5.Ev(a)                                        # Phase 10B.5 evaluator context (pairs, GT, families)
    Uv = E.universe()
    sc = {q["id"]: q for q in S["queries"]}
    units = {}
    for i, u in Uv.items():
        T = sc[i]["types"]
        ents = []
        for e in u["pairs"]:
            if not e["common"]:
                continue
            g, o = e["gt"], e["other"]
            w = {m: pair_win(m, T[g][m], T[o][m]) for m in ARMS}
            w["F-T02 rank"] = 1.0 if e["rank_gt"] < e["rank_other"] else 0.0
            ents.append({**e, "w": w})
        units[i] = ents
    res = {"created_at": utc_now(), "exploratory": True, "descriptive_only": True, "reason": "18 < 20 unique queries (Phase 10B.5 Stage 0)",
           "units": sum(1 for v in units.values() if v), "pairs": sum(len(v) for v in units.values())}
    res["coverage_pairs"] = {m: round(sum(x["w"][m] is not None for v in units.values() for x in v) / max(1, res["pairs"]), 4) for m in ARMS}
    res["coverage_unique_queries"] = {m: sum(1 for v in units.values() if any(x["w"][m] is not None for x in v)) for m in ARMS}
    res["win"] = {mn: {m: EV5.agg(units, m, mp) for m in ARMS + ("F-T02 rank",)} for mn, mp in EV5.METRICS.items()}
    comps = {}
    for s in TB.SOURCES:
        for x, y in (("B04", "B02"), ("B04", "B03"), ("B04", "B06"), ("B04", "B05"), ("B07", "B00"), ("B03", "B02")):
            xa, ya = f"{x}-{s}", (y if y == "B00" else f"{y}-{s}")
            comps[f"{xa}-vs-{ya}"] = {mn: EV5.compare(units, xa, ya, 0, 0, False, mp) for mn, mp in EV5.METRICS.items()}
    comps["B01-vs-B00"] = {mn: EV5.compare(units, "B01", "B00", 0, 0, False, mp) for mn, mp in EV5.METRICS.items()}
    res["comparisons"] = comps
    # visibility / joint groups (unique images; GT-vs-other)
    meta = {x["id"]: x for x in E.B["images"]}
    groups = {"key_visible": lambda i: meta[i]["key_structure_visible"] is True, "key_not_visible": lambda i: meta[i]["key_structure_visible"] is False,
              "joint_present": lambda i: meta[i]["joint"] == "present", "joint_not_applicable": lambda i: meta[i]["joint"] == "not_applicable"}
    res["groups"] = {g: {"units": sum(1 for i, v in units.items() if v and f(i)),
                         **{m: EV5.agg({i: v for i, v in units.items() if f(i)}, m)["win"] for m in ARMS}} for g, f in groups.items()}
    # token counts and region areas (evaluable queries and the pilot references)
    rs = S["region_stats"]
    ev_q = [i for i, v in units.items() if v]
    def dist(ids, r, k):  # noqa: E306
        v = [rs[i][r][k] for i in ids]
        return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "zero": int(sum(x == 0 for x in v))}
    refs = [x["id"] for x in E.R]
    res["regions"] = {kind: {r: {"tokens": dist(ids, r, "tokens"), "area_share_of_roi": dist(ids, r, "area_share_of_roi")}
                             for r in ("we-q", "we-h", "ha-q", "ha-h")} for kind, ids in (("evaluable_queries", ev_q), ("references", refs))}
    # regression against Phase 10B.5 (same queries / references / boxes): B00 = V02, B02-q = V03, B02-h = V05
    s5 = {q["id"]: q for q in read_json(resolve_path("retrieval/phase10b5_dev_v2/scores.json"))["queries"]}
    diff = {"B00~V02": 0.0, "B02-q~V03": 0.0, "B02-h~V05": 0.0}
    for i, q in sc.items():
        for t, v in q["types"].items():
            for k, (m6, m5) in {"B00~V02": ("B00", "V02"), "B02-q~V03": ("B02-q", "V03"), "B02-h~V05": ("B02-h", "V05")}.items():
                diff[k] = max(diff[k], abs(v[m6] - s5[i]["types"][t]["common"][m5]))
    res["regression_vs_10b5_max_abs_diff"] = diff
    # decision mapping of protocol section 3 (descriptive signal only)
    sig = all(comps[f"B04-{s}-vs-{y}"]["gt_vs_other"].get("diff", -1) > 0 for s in TB.SOURCES for y in (f"B02-{s}", f"B06-{s}", f"B05-{s}")) and \
        all(comps[f"B07-{s}-vs-B00"]["gt_vs_other"].get("diff", -1) > 0 for s in TB.SOURCES)
    res["track_b_signal"] = {"extra_discrimination_shown": sig,
                             "rule": "both sources: B04 beats B02, B06 and B05, and B07 - B00 > 0 (GT vs other, descriptive)"}
    res["pairs_detail"] = units
    write_json(resolve_path("reports/phase10b6_trackB_eval.json"), res)
    print("units", res["units"], "pairs", res["pairs"], "| regression", diff, "| signal", sig)
    print({m: v["win"] for m, v in res["win"]["gt_vs_other"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
