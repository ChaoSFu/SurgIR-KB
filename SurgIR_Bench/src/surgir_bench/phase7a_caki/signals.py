"""Baseline reliability signals of one modality's ranking (no parameters, never the ground truth).

  max_sim      score of the top-1 type
  margin       top-1 minus top-2 score
  confidence   1 - normalised entropy: softmax of the per-query z-scored type scores, entropy / log(n_types)
  rotation     query rotation consistency: share of the lossless 90 / 180 / 270 degree rotations of both query views
               whose top-1 type equals the unrotated top-1
  pair_conf    pairwise ordinary confidence sigmoid(|z(a) - z(b)|) in [0.5, 1) (CAKI-07)
"""
from __future__ import annotations

import numpy as np

from .scoring import zscores


def max_sim(scores: np.ndarray) -> float:
    s = scores[np.isfinite(scores)]
    return float(s.max()) if s.size else float("nan")


def margin(scores: np.ndarray) -> float:
    s = np.sort(scores[np.isfinite(scores)])[::-1]
    return float(s[0] - s[1]) if s.size >= 2 else float("nan")


def confidence(scores: np.ndarray) -> float:
    z = zscores(scores)
    z = z[np.isfinite(z)]
    if z.size < 2:
        return float("nan")
    p = np.exp(z - z.max())
    p /= p.sum()
    h = -(p * np.log(np.where(p > 0, p, 1.0))).sum()
    return float(1.0 - h / np.log(z.size))


def rotation_consistency(top1: str, rotated_top1: list[str]) -> float:
    return float(np.mean([t == top1 for t in rotated_top1])) if rotated_top1 else float("nan")


def pair_conf(z: np.ndarray, a: int, b: int) -> float:
    if not (np.isfinite(z[a]) and np.isfinite(z[b])):
        return 0.5
    return float(1.0 / (1.0 + np.exp(-abs(z[a] - z[b]))))
