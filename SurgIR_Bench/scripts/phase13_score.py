#!/usr/bin/env python3
"""Phase 13 (CCEM) second stage on the Mac: cached comparisons -> evidence (relation rules, cross-candidate consistency) ->
S01 / S02 pairwise scores -> R01 / R02 orders of every method. No model call; GT is never read here.

  python scripts/phase13_score.py --results results/phase13/main [--views V01]
  -> <results>/score/<view>/<method>.jsonl (full evaluation-type rankings), traces.jsonl, score_manifest.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.ccem import evidence as E  # noqa: E402
from surgir_bench.common import git_info, load_yaml, read_json, read_jsonl, resolve_path, sha256_file, utc_now, write_json, write_jsonl  # noqa: E402
from surgir_bench.v2k import rerank as RR  # noqa: E402

CONFIG = "configs/phase13.yaml"
CALL_METHODS = ("M02", "M03", "M04", "M05", "M06", "M07", "A01", "A02", "A03")


def complete(mode: str, cands: list[str], parsed: dict, cards: dict) -> bool:
    need = [e for e in cands if mode != "C01" or cards[e]["n_facts"]]
    return all(parsed.get(e) is not None and parsed[e].get("ok") for e in need)


def score_record(r: dict, by_mode: dict, cards: dict, c: dict) -> tuple[dict, dict]:
    cands = r["candidates"]
    orders, trace = {"M00": list(cands)}, {"sample_id": r["sample_id"], "stages": r["stages"], "candidates": cands, "modes": {}}
    for mode in ("C01", "C02", "C03"):
        parsed = by_mode.get(mode, {})
        ok = complete(mode, cands, parsed, cards)
        ev = E.evidence(mode, cands, parsed, cards, c["evidence"]) if ok else None
        mt = {"complete": ok}
        if ok:
            for sc in ("S01", "S02"):
                rr = E.rerank(cands, ev["v"], sc, cards, c["evidence"])
                mt[sc] = {k: rr[k] for k in ("R01", "R02", "fallback", "challenger", "d_challenger_top1", "copeland", "evidence_attributes", "discriminative")}
            mt["relations"] = {e: {k: list(v) for k, v in d.items()} for e, d in ev["relations"].items()}
            mt["consistency"] = ev["consistency"]
        trace["modes"][mode] = mt
    for m, spec in c["methods"].items():
        if m not in CALL_METHODS:
            continue
        mt = trace["modes"][spec["mode"]]
        orders[m] = mt[spec["scoring"]][spec["rerank"]] if mt["complete"] else list(cands)
    trace["orders"] = orders
    return orders, trace


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--views", default="V01")
    a = ap.parse_args()
    c = load_yaml(resolve_path(CONFIG))
    d = resolve_path(a.results)
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    rows = [x for x in read_jsonl(d / "compare.jsonl") if x["status"] == "success" and not x.get("control")]
    calls = {}
    for x in rows:
        calls[(x["view"], x["mode"], x["top"], x["side"], x["candidate"])] = x["parsed"]
    m01 = {x["sample_id"]: x["ranking"] for x in read_jsonl(resolve_path(c["methods"]["M01"]["file"]))} if resolve_path(c["methods"]["M01"]["file"]).exists() else {}
    k = int(c["candidates"]["top_k"])
    out = {"schema": "phase13-score/v1", "created_at": utc_now(), "git": git_info(), "config_sha256": sha256_file(resolve_path(CONFIG)),
           "compare_sha256": sha256_file(d / "compare.jsonl"), "manifest_sha256": sha256_file(resolve_path(c["outputs"]["manifest"])), "views": {}}
    for view in [v for v in a.views.split(",") if v]:
        ranks = {m: [] for m in ("M00", "M01", *CALL_METHODS)}
        traces = []
        for s, r in sorted(man["records"].items()):
            side = r.get("side") if view == "V02" else None
            if view == "V02" and not side:
                continue
            by_mode = {mode: {e: calls.get((view, mode, r["top"], side, e)) for e in r["candidates"]} for mode in ("C01", "C02", "C03")}
            if not any(v for bm in by_mode.values() for v in bm.values()):
                continue
            orders, tr = score_record(r, by_mode, man["cards"], c)
            traces.append(tr)
            for m, o in orders.items():
                ranks[m].append({"sample_id": s, "ranking": RR.full(o, r["full"], k)})
            if s in m01:
                ranks["M01"].append({"sample_id": s, "ranking": m01[s]})
        od = d / "score" / view
        for m, rr in ranks.items():
            write_jsonl(od / f"{m}.jsonl", rr)
        write_jsonl(od / "traces.jsonl", traces)
        out["views"][view] = {"records": len(traces), "complete": {mode: sum(t["modes"][mode]["complete"] for t in traces) for mode in ("C01", "C02", "C03")},
                              "rankings_sha256": {m: sha256_file(od / f"{m}.jsonl") for m in ranks}}
        print(view, out["views"][view]["records"], "records; complete", out["views"][view]["complete"])
    write_json(d / "score" / "score_manifest.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
