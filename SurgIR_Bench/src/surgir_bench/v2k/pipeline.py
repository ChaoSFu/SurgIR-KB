"""Per-record method computation of Phase 12 (V2K): one merged query description, the frozen top-K candidates (evaluation
types with their KB members) and one text encoder -> the top-K order of every method plus a trace.

  M00 first stage (frozen)          M02 S01 overall query vs K02     M03 S01 full query vs K02     M04 S02 parts vs K03
  M05 S03 (+ S02 tie-break)         M06 RRF(M00, M03)                M07 RRF(M00, M04)              M08 RRF(M00, M05)
  M09 selective(M00, M05)           K00 / K01 / K02 S01 full query vs names / general / flat visual (K03 = M04, K04 = M05)
M02-M05 and K00-K02 are R01 (semantic re-ranking of the top K). M01 (Qwen direct classification) is reused, never recomputed.
"""
from __future__ import annotations

from . import describe as D
from . import knowledge_index as KI
from . import match as MT
from . import rerank as RR

SEMANTIC = ("M02", "M03", "M04", "M05", "K00", "K01", "K02")
FUSED = ("M06", "M07", "M08", "M09")


def record(cands: list[str], kn: dict[str, dict], merged: dict, enc: MT.TextEncoder, cfg: dict) -> dict:
    q = D.query_texts(merged)
    T = {c: KI.texts(kn[c]) for c in cands}
    st = {c: KI.structured(kn[c]) for c in cands}
    r = {"M00": list(cands)}
    trace = {"query": q, "observed": {f"{p}.{a}": v for (p, a), v in D.observed(merged).items()}}
    sc = {}
    for m, qt, kk in (("M02", q["overall"], "K02"), ("M03", q["flat"], "K02"), ("K00", q["flat"], "K00"), ("K01", q["flat"], "K01"),
                      ("K02", q["flat"], "K02")):
        s = MT.s01(enc, qt, [T[c][kk] for c in cands])
        sc[m] = s
        r[m] = RR.semantic_order(cands, s["scores"]) if s["signal"] else list(cands)
    s2 = MT.s02(enc, q["parts"], [T[c]["K03"] for c in cands])
    sc["M04"] = s2
    r["M04"] = RR.semantic_order(cands, s2["scores"]) if s2["signal"] else list(cands)
    s3 = MT.s03(D.observed(merged), [st[c] for c in cands])
    sc["M05"] = s3
    r["M05"] = RR.semantic_order(cands, s3["scores"], tie=s2["scores"]) if s3["signal"] else list(cands)
    k = int(cfg["rrf_k"])
    r["M06"] = RR.rrf(cands, r["M03"], k)
    r["M07"] = RR.rrf(cands, r["M04"], k)
    r["M08"] = RR.rrf(cands, r["M05"], k)
    r["M09"], sel = RR.selective(cands, s3["scores"], r["M05"], float(cfg["selective"]["tau"]), float(cfg["selective"]["margin"]), k)
    trace.update({"signal": {m: bool(sc[m]["signal"]) for m in sc}, "selective": sel, "s02_comparable_parts": s2["comparable_parts"],
                  "s03_evidence": s3["evidence"],
                  "scores": {m: [None if v is None else round(v, 5) for v in sc[m]["scores"]] for m in sc},
                  "s02_per_part": {p: [None if v is None else round(v, 5) for v in vs] for p, vs in s2["per_part"].items()},
                  "knowledge_parts": {c: sorted(T[c]["K03"]) for c in cands}})
    return {"orders": r, "trace": trace}
