"""Phase 10A+ candidate-contrastive local matching (CCLM, working name; protocol section 9). Version CCLM_VERSION.

No novelty is claimed. For the K frozen candidates of one record and one view, s_i(c) is query patch i's support for
candidate c (its row maximum against c's representative reference, or a correspondence-constrained version);
d_i(A, B) = s_i(A) - s_i(B) and
    D_v(A, B) = sum_i omega_i d_i / sum_i omega_i,   omega_i = w_i (mode "uniform", D00) or w_i |d_i| (mode "contrast")
with w_i the same query-side weights for every candidate pair (validity, or the foreground weights of D02 / D04).
d is antisymmetric and |d| symmetric, so D(A, B) = -D(B, A) exactly. A comparison is neutral (D = 0) when sum(omega)
= 0 or the effective number of patches n_eff = (sum omega)^2 / sum omega^2 is below min_neff. Record level:
D = 0.5 (D_top + D_side); S_contrast(c) = sum_{b != c} D(c, b) / (K - 1) (neutral counted as 0, fixed denominator).
D00's ranking equals ranking by the plain mean support mean_i s_i(c) (an equivalence control, not a new mechanism).
"""
from __future__ import annotations

import numpy as np

CCLM_VERSION = "cclm_v1"
MODES = ("uniform", "contrast")


def view_contrast(S: np.ndarray, w: np.ndarray, mode: str, min_neff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """S [K, m] supports, w [m] >= 0 query weights -> (D [K, K], neutral [K, K] bool, n_eff [K, K])."""
    if mode not in MODES:
        raise ValueError(mode)
    d = S[:, None, :] - S[None, :, :]                                        # [K, K, m]
    om = w[None, None, :] * (np.abs(d) if mode == "contrast" else 1.0)
    om = np.broadcast_to(om, d.shape)
    s1 = om.sum(axis=2)
    s2 = (om * om).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.where(s1 > 0, (om * d).sum(axis=2) / np.where(s1 > 0, s1, 1.0), 0.0)
        neff = np.where(s2 > 0, s1 * s1 / np.where(s2 > 0, s2, 1.0), 0.0)
    neutral = (s1 <= 0) | (neff < min_neff)
    D = np.where(neutral, 0.0, D)
    np.fill_diagonal(neutral, True)
    np.fill_diagonal(D, 0.0)
    return D, neutral, neff


def record_contrast(views: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """[(D_view, neutral_view)] -> mean over views (a neutral view contributes 0), neutral where every view is."""
    D = sum(v[0] for v in views) / len(views)
    neutral = np.logical_and.reduce([v[1] for v in views])
    return np.where(neutral, 0.0, D), neutral


def candidate_scores(D: np.ndarray) -> np.ndarray:
    K = D.shape[0]
    return D.sum(axis=1) / max(K - 1, 1)


def local_order(head: list[str], score: np.ndarray) -> list[str]:
    """Candidates by contrast score (desc), ties by the generator order."""
    return [head[i] for i in sorted(range(len(head)), key=lambda i: (-score[i], i))]


def tournament(D: np.ndarray, neutral: np.ndarray, eps: float = 1e-9) -> dict:
    K = D.shape[0]
    off = ~np.eye(K, dtype=bool)
    tie = (neutral | (np.abs(D) < eps)) & off
    win = (D >= eps) & ~neutral & off
    loss = (D <= -eps) & ~neutral & off
    beats = win
    cyc = 0
    for a in range(K):
        for b in range(K):
            if not beats[a, b]:
                continue
            for c in range(K):
                if beats[b, c] and beats[c, a]:
                    cyc += 1
    return {"wins": win.sum(axis=1).tolist(), "losses": loss.sum(axis=1).tolist(), "ties": tie.sum(axis=1).tolist(),
            "coverage": round(float((~neutral & off).sum() / off.sum()), 6) if K > 1 else None, "cycles": cyc // 3}
