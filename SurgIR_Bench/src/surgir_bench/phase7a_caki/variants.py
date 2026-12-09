"""The frozen Phase 7A experiment matrix (docs/phase7a_caki_protocol.md section 10) and how each variant re-orders the
fixed frozen-R14 top-K candidates of one query. Inference side only.

level  none   frozen R14
       query  one weight per modality and query (weighted RRF)
       pair   pairwise reliability fusion (PRF)
signal entropy / rotation (query-level native signals), src (cross-source agreement), rel (intervention reliability from
       the evidence counts), pairconf (sigmoid of the z-score gap).
Modalities without a signal are neutral (R_eff = 0.5, q = 1). Query-level aggregation of a pairwise signal: the mean over
all unordered candidate pairs with unavailable pairs at 0.5, except CAKI-05, which skips them (0.5 when none is left).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import evidence as ev
from . import fusion, signals

STRUCT = ["MFR", "RG", "REP", "BAL"]


def _rel(families, nu=2.0, shrink=True, missing="ignore", counts="counts"):
    return {"families": list(families), "nu": nu, "shrink": shrink, "missing": missing, "counts": counts}


VARIANTS: dict[str, dict] = {
    "CAKI-00": {"name": "Frozen R14", "level": "none"},
    "CAKI-01": {"name": "Confidence RRF", "level": "query", "signal": "entropy"},
    "CAKI-02": {"name": "Query Stability RRF", "level": "query", "signal": "rotation"},
    "CAKI-03": {"name": "Source Agreement RRF", "level": "query", "signal": "src"},
    "CAKI-04": {"name": "Random Removal RRF", "level": "query", "signal": "rel", "i2i": _rel(["RND"])},
    "CAKI-05": {"name": "Intervention RRF", "level": "query", "signal": "rel", "i2i": _rel(STRUCT, shrink=False), "skip_unavailable": True},
    "CAKI-06": {"name": "Coverage-aware Intervention RRF", "level": "query", "signal": "rel", "i2i": _rel(STRUCT)},
    "CAKI-07": {"name": "Confidence Pairwise Fusion", "level": "pair", "signal": "pairconf"},
    "CAKI-08": {"name": "CAKI", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT)},
    "KI-01": {"name": "CAKI, manufacturer only", "level": "pair", "signal": "rel", "i2i": _rel(["MFR"])},
    "KI-02": {"name": "CAKI, reference group only", "level": "pair", "signal": "rel", "i2i": _rel(["RG"])},
    "KI-03": {"name": "CAKI, representation only", "level": "pair", "signal": "rel", "i2i": _rel(["REP"])},
    "KI-04": {"name": "CAKI, balanced subset only", "level": "pair", "signal": "rel", "i2i": _rel(["BAL"])},
    "KI-06": {"name": "CAKI + I2T text-field intervention (exploratory)", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT),
              "i2t": _rel(["TXT"])},
    "CC-1": {"name": "Missing as conflict, no shrinkage (naive control)", "level": "pair", "signal": "rel",
             "i2i": _rel(STRUCT, shrink=False, missing="conflict")},
    "CC-2": {"name": "Ignore missing, no shrinkage", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT, shrink=False)},
    "CAKI-08-nu0": {"name": "CAKI, nu = 0", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT, nu=0.0)},
    "CAKI-08-nu5": {"name": "CAKI, nu = 5", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT, nu=5.0)},
    "CAKI-08-strict": {"name": "CAKI, coverage needs >= 2 groups", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT, counts="strict")},
    "CAKI-08-K5": {"name": "CAKI, top 5", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT), "k": 5},
    "CAKI-08-K20": {"name": "CAKI, top 20", "level": "pair", "signal": "rel", "i2i": _rel(STRUCT), "k": 20},
}
ALIASES = {"KI-05": "CAKI-08", "CC-3": "CAKI-08"}
PRIMARY = [("CAKI-08", "CAKI-00"), ("CAKI-08", "CAKI-06"), ("CAKI-08", "CAKI-04")]


def pair_arrays(spec: dict | None, E: dict) -> dict | None:
    """Per evidence row: R_eff (neutral 0.5 when unavailable), R, availability - for one modality's reliability spec."""
    if spec is None:
        return None
    r = ev.reliability(E[spec["counts"]], spec["families"], spec["nu"], spec["shrink"], spec["missing"])
    return r


@dataclass
class QueryContext:
    qi: int
    r14: list[int]                  # full R14 order (type indices)
    b: np.ndarray                   # [2, n_types]
    z: np.ndarray                   # [2, n_types] z-scores of the I2I / I2T scores
    conf: tuple[float, float]       # 1 - normalised entropy, I2I / I2T
    rot: tuple[float, float]        # rotation consistency, I2I / I2T (nan if not encoded)


def rerank(vid: str, q: QueryContext, row_of: dict, arrays: dict, k_default: int = 10) -> dict:
    """-> {"ranking": full order of type indices, "k", "weights": ...} for one query and one variant."""
    spec = VARIANTS[vid]
    k = int(spec.get("k", k_default))
    cands = q.r14[:k]
    if spec["level"] == "none":
        return {"ranking": list(q.r14), "k": k}

    def pair_rel(c, c2):
        key = (q.qi, min(c, c2), max(c, c2))
        if spec["signal"] == "pairconf":
            return signals.pair_conf(q.z[0], c, c2), signals.pair_conf(q.z[1], c, c2)
        i = row_of[key]
        r1 = arrays[vid]["i2i"]["R_eff"][i] if arrays[vid]["i2i"] is not None else 0.5
        r2 = arrays[vid]["i2t"]["R_eff"][i] if arrays[vid]["i2t"] is not None else 0.5
        return float(r1), float(r2)

    if spec["level"] == "pair":
        order, S, detail = fusion.pairwise(cands, q.b, pair_rel)
        return {"ranking": fusion.merge(order, q.r14), "k": k, "S": {int(c): float(v) for c, v in S.items()},
                "pairs": {f"{c}|{c2}": [round(w1, 6), round(w2, 6), float(e)] for (c, c2), (w1, w2, e) in detail.items()},
                **fusion.cycles(cands, detail)}
    if spec["signal"] in ("entropy", "rotation"):
        r = q.conf if spec["signal"] == "entropy" else q.rot
        r = tuple(0.5 if not np.isfinite(x) else float(x) for x in r)
    else:
        pairs = [(cands[i], cands[j]) for i in range(len(cands)) for j in range(i + 1, len(cands))]
        rows = [row_of[(q.qi, min(c, c2), max(c, c2))] for c, c2 in pairs]
        vals = []
        for m in ("i2i", "i2t"):
            a = arrays[vid][m]
            if a is None:
                vals.append(0.5)
                continue
            if spec.get("skip_unavailable"):
                ok = [a["R"][i] for i in rows if a["available"][i]]
                vals.append(float(np.mean(ok)) if ok else 0.5)
            else:
                vals.append(float(np.mean([a["R_eff"][i] for i in rows])) if rows else 0.5)
        r = tuple(vals)
    w = fusion.weights(*r)
    order, S = fusion.query_level(cands, q.b, w)
    return {"ranking": fusion.merge(order, q.r14), "k": k, "weights": [round(w[0], 6), round(w[1], 6)], "signal": [round(x, 6) for x in r]}


def variant_arrays(E: dict) -> dict:
    """Reliability arrays for every variant (src: cross-source agreement, neutral where unavailable)."""
    out = {}
    for vid, spec in VARIANTS.items():
        if spec.get("signal") == "src":
            A = ev.source_agreement(E["counts"])
            out[vid] = {"i2i": {"R_eff": np.where(np.isfinite(A), A, 0.5), "R": A, "available": np.isfinite(A)}, "i2t": None}
        elif spec.get("signal") == "rel":
            out[vid] = {"i2i": pair_arrays(spec.get("i2i"), E), "i2t": pair_arrays(spec.get("i2t"), E)}
        else:
            out[vid] = {"i2i": None, "i2t": None}
    return out
