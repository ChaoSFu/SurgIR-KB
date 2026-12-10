"""Reference, rotation and view aggregation, identical to the frozen R12b (retrieval/views.py, stage2.rotation_max):
  topCam   ("rotated_refs")  per original reference the best of its 0 / 90 / 180 / 270 degree rotations - the rotations
                             of one image are never independent references - then the best reference per type (max)
  sideView ("upright_refs")  the unrotated references only, best reference per type
  record   (topCam + sideView) / 2   (views.mean_views)
Pair scores are [query images, references * angles] (angle-minor, the frozen R layout); a record picks its topCam and
sideView image rows. keep: optional reference mask (photo-only / illustration-only diagnostics); a type without a kept
reference gets -inf.
"""
from __future__ import annotations

import numpy as np

from ..retrieval import diag, stage2
from ..retrieval.views import mean_views


def per_reference(S: np.ndarray, n_refs: int, angles: list[int], protocol: str) -> np.ndarray:
    S3 = S.reshape(S.shape[0], n_refs, len(angles))
    if protocol == "rotated_refs":
        return stage2.rotation_max(S3)[0]
    if protocol == "upright_refs":
        return S3[:, :, angles.index(0)]
    raise ValueError(protocol)


def type_scores(S_ref: np.ndarray, ref_types: list[str], types: list[str], keep: np.ndarray | None = None) -> np.ndarray:
    if keep is not None:
        S_ref = np.where(keep[None, :], S_ref, -np.inf)
    return diag.type_max(S_ref, ref_types, types)[1]


def record_scores(S_top_img: np.ndarray, S_side_img: np.ndarray, top_rows: list[int], side_rows: list[int], angles: list[int],
                  ref_types: list[str], types: list[str], keep: np.ndarray | None = None) -> dict:
    """-> {"top": [records, types], "side": [records, types], "dual": [records, types]}"""
    n_refs = len(ref_types)
    T = type_scores(per_reference(S_top_img, n_refs, angles, "rotated_refs"), ref_types, types, keep)[top_rows]
    Sd = type_scores(per_reference(S_side_img, n_refs, angles, "upright_refs"), ref_types, types, keep)[side_rows]
    return {"top": T, "side": Sd, "dual": mean_views([T, Sd])}


def finite_for_ranking(sc: np.ndarray) -> np.ndarray:
    """Phase 8 convention for restricted reference sets: an uncovered type is ranked last (score -1e9), not dropped."""
    return np.where(np.isfinite(sc), sc, -1e9)
