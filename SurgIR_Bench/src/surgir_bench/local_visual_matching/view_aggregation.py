"""Phase 10A+ view aggregation alternatives (protocol section 6). The same rule for every representation.

Inputs per record: topCam and sideView type scores [records, types] (topCam: best rotation per reference, best
reference per type; sideView: 0 degree references), and for V04 the per-reference view scores.
  V00  (top + side) / 2                                   Phase 10A
  V01  mean of the two view ranks (diag.ranks, ties by type id), ascending; ties by min rank, then type id
  V02  1 / (60 + r_top) + 1 / (60 + r_side), ties by type id
  V03  per-view z-score over the types (population std; zero std -> zeros), mean
  V04  max over the type's references r of 0.5 (S_top(r) + S_side(r)), S_top(r) the best rotation of r
V01 / V02 return pseudo-scores whose descending order (diag.order: ties by type id) is the stated order.
"""
from __future__ import annotations

import numpy as np

from ..retrieval import diag
from ..retrieval.views import mean_views

VAGG_VERSION = "vagg_v1"
RRF_K = 60


def v00(T: np.ndarray, S: np.ndarray) -> np.ndarray:
    return mean_views([T, S])


def v01(T: np.ndarray, S: np.ndarray, types: list[str]) -> np.ndarray:
    rt, rs = diag.ranks(T, types), diag.ranks(S, types)
    n = len(types)
    mean = (rt + rs) / 2.0
    mn = np.minimum(rt, rs)
    # descending pseudo-score: lower mean first (mean moves in steps of 0.5, i.e. n + 1 > any min-rank difference
    # after the factor 2 (n + 1)), then lower min rank; the type-id tie-break comes from diag.order
    return -(2.0 * mean * (n + 1) + mn) / (4.0 * (n + 1) * (n + 1))


def v02(T: np.ndarray, S: np.ndarray, types: list[str], k: int = RRF_K) -> np.ndarray:
    rt, rs = diag.ranks(T, types), diag.ranks(S, types)
    return 1.0 / (k + rt) + 1.0 / (k + rs)


def zrow(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return np.where(sd > 0, (X - mu) / np.where(sd > 0, sd, 1.0), 0.0)


def v03(T: np.ndarray, S: np.ndarray) -> np.ndarray:
    return 0.5 * (zrow(T) + zrow(S))


def v04(top_ref: np.ndarray, side_ref: np.ndarray, ref_types: list[str], types: list[str]) -> np.ndarray:
    """top_ref / side_ref [records, references] (best rotation / 0 degrees) -> [records, types]."""
    return diag.type_max(0.5 * (top_ref + side_ref), ref_types, types)[1]
