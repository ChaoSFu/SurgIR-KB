"""Phase 10B.2 within-type reference aggregation H00-H03 (docs/phase10b2_protocol.md section 6.5). Version RAGG_VERSION.

Inputs are per-reference scores [queries, references] with rotations already merged (max over the 4 angles, TopCam).
  H00  max over the type's references                      (= diag.type_max, the frozen R12b / S00 aggregation)
  H01  H00 on corrected scores S - lambda * B(r)
  H02  per independent group the max, then the mean of the 2 best groups (1 group: its score)
  H03  H02 on corrected scores
Ties and orders never depend on the reference order inside a type (tests).
"""
from __future__ import annotations

import numpy as np

RAGG_VERSION = "ragg_v1"


def correct(S_ref: np.ndarray, B: np.ndarray, lam: float) -> np.ndarray:
    return S_ref - lam * B[None, :]


def type_max(S_ref: np.ndarray, ref_types: list[str], types: list[str]) -> np.ndarray:
    out = np.full((S_ref.shape[0], len(types)), -np.inf)
    rt = np.array(ref_types)
    for j, t in enumerate(types):
        m = rt == t
        if m.any():
            out[:, j] = S_ref[:, m].max(axis=1)
    return out


def type_topk_groups(S_ref: np.ndarray, ref_types: list[str], types: list[str], groups: np.ndarray, k: int = 2) -> np.ndarray:
    out = np.full((S_ref.shape[0], len(types)), -np.inf)
    rt = np.array(ref_types)
    for j, t in enumerate(types):
        idx = np.flatnonzero(rt == t)
        if not len(idx):
            continue
        gids = sorted(set(groups[idx].tolist()))
        G = np.stack([S_ref[:, idx[groups[idx] == g]].max(axis=1) for g in gids], axis=1)      # [q, n_groups]
        G = -np.sort(-G, axis=1)                                                                 # -inf (excluded / not scored) last
        top = G[:, :min(k, G.shape[1])]
        fin = np.isfinite(top)
        cnt = fin.sum(axis=1)
        s = np.where(fin, top, 0.0).sum(axis=1)
        out[:, j] = np.where(cnt > 0, s / np.maximum(cnt, 1), -np.inf)                           # groups without a score are ignored
    return out


def aggregate(S_ref: np.ndarray, ref_types: list[str], types: list[str], groups: np.ndarray, method: str, B: np.ndarray | None = None,
              lam: float = 0.5, k: int = 2) -> np.ndarray:
    if method in ("H01", "H03"):
        if B is None:
            raise ValueError(f"{method} needs a background prior")
        S_ref = correct(S_ref, B, lam)
    if method in ("H00", "H01"):
        return type_max(S_ref, ref_types, types)
    if method in ("H02", "H03"):
        return type_topk_groups(S_ref, ref_types, types, groups, k)
    raise ValueError(method)
