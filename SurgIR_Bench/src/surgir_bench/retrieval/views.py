"""Frozen retrievers with any number of query views (HOSPI external validation, phase 1).

A query is Q = {I_1, ..., I_M}; every view m has a reference protocol, and the per-view type scores are averaged over
the M views (sum in view order, then / M). With M = 2 (UFG-SIC topCam + sideView) every function computes exactly the
arithmetic of the frozen dual-view code (scripts/confirm_test_v2_retrieval.py, scripts/bp1_direct_retrieval.py):
  R2   (DINOv2, B12)  per view the best reference per type, mean over views          (diag.fuse_views "type_mean")
  R12b (SigLIP2, B13) topCam: best of the 4 reference rotations per reference, then the best reference per type;
                      sideView: the unrotated references, best per type; mean over views
  R13  (SigLIP2, B14) per view cosine to the mean type-text vector; mean over views
  R14  (B15)          RRF k = 60 of the R12b and R13 rankings (a type missing from a ranking gets rank T + 1)
View protocols are fixed, not tuned:
  "rotated_refs"  the UFG-SIC topCam protocol (references at 0 / 90 / 180 / 270 degrees); the HOSPI single view uses it
                  because the in-plane orientation of a HOSPI photo is unknown (pre-specified adaptation)
  "upright_refs"  the UFG-SIC sideView protocol (references at 0 degrees only)
R2 and R13 have no view protocol (no reference rotation in the frozen R2 / R13).
"""
from __future__ import annotations

import numpy as np

from . import diag, stage2

VIEW_PROTOCOLS = ("rotated_refs", "upright_refs")
UFG_VIEW_PROTOCOL = {"topCam": "rotated_refs", "sideView": "upright_refs"}
HOSPI_VIEW_PROTOCOL = "rotated_refs"
RRF_K = 60


def mean_views(per_view: list[np.ndarray]) -> np.ndarray:
    """Sum in view order, then / M (for M = 2: (a + b) / 2.0, the frozen expression)."""
    if not per_view:
        raise ValueError("a query needs at least one view")
    acc = per_view[0]
    for x in per_view[1:]:
        acc = acc + x
    return acc / float(len(per_view))


def r12b_view(q: np.ndarray, R: np.ndarray, angles: list[int], ref_types: list[str], types: list[str], protocol: str) -> np.ndarray:
    """[queries, d] one view against the rotated-reference matrix R ([refs * angles, d], angle-minor) -> [queries, types]."""
    n_ang = len(angles)
    n_refs = R.shape[0] // n_ang
    if protocol == "rotated_refs":
        S, _ = stage2.rotation_max((q @ R.T).reshape(q.shape[0], n_refs, n_ang))
    elif protocol == "upright_refs":
        S = q @ R.reshape(n_refs, n_ang, -1)[:, angles.index(0)].T
    else:
        raise ValueError(f"view protocol must be one of {VIEW_PROTOCOLS}")
    return diag.type_max(S, ref_types, types)[1]


def r12b_scores(views: list[np.ndarray], protocols: list[str], R: np.ndarray, angles: list[int], ref_types: list[str],
                types: list[str]) -> np.ndarray:
    if len(views) != len(protocols):
        raise ValueError("one protocol per view")
    return mean_views([r12b_view(q, R, angles, ref_types, types, p) for q, p in zip(views, protocols)])


def r13_scores(views: list[np.ndarray], T0: np.ndarray) -> np.ndarray:
    return mean_views([q @ T0.T for q in views])


def r2_scores(views: list[np.ndarray], G: np.ndarray, ref_types: list[str], types: list[str]) -> np.ndarray:
    return mean_views([diag.type_max(q @ G.T, ref_types, types)[1] for q in views])


def rrf(rank_a: list[str], rank_b: list[str], types: list[str], k: int = RRF_K) -> np.ndarray:
    """Same rule as R14 (scripts/retrieval_stage3.py)."""
    pa = {t: i + 1 for i, t in enumerate(rank_a)}
    pb = {t: i + 1 for i, t in enumerate(rank_b)}
    big = len(types) + 1
    return np.array([1.0 / (k + pa.get(t, big)) + 1.0 / (k + pb.get(t, big)) for t in types])


def r14_rows(rows_i2i: list[dict], rows_i2t: list[dict], types: list[str], k: int = RRF_K) -> list[dict]:
    """RRF of two ranking row lists (same sample order) -> ranking rows (diag.rankings format)."""
    if [r["sample_id"] for r in rows_i2i] != [r["sample_id"] for r in rows_i2t]:
        raise ValueError("R12b and R13 rows must list the same samples in the same order")
    sc = np.stack([rrf(a["ranking"], b["ranking"], types, k) for a, b in zip(rows_i2i, rows_i2t)]) if rows_i2i else np.zeros((0, len(types)))
    return diag.rankings(sc, types, [r["sample_id"] for r in rows_i2i])


def type_text_matrix(E: np.ndarray, flat: list[tuple[str, str]], types: list[str]) -> np.ndarray:
    """R13 type vectors: per type the L2-normalised mean of its normalised text embeddings (frozen rule)."""
    from .encoders import l2n
    return np.stack([l2n(E[[k for k, (tt, _) in enumerate(flat) if tt == t]].mean(axis=0)) for t in types])
