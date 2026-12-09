"""Coverage-aware evidence assessment (CEA): evidence states, intervention stability R, valid coverage Q, R_eff.

For a pair (a, b) of types and one modality, every intervention j gets one state per query:
  NO_OP         the intervention leaves the knowledge of both types unchanged
  MISSING       a type keeps fewer than `min_groups` independent groups (I2I) / no text (I2T) - never a conflict
  INVALID       a non-finite score
  BASELINE_TIE  |Delta_0| < eps: the full KB gives no direction (R is then unavailable)
  TIE           |Delta_j| < eps
  SUPPORT       sign(Delta_j) == sign(Delta_0)
  CONFLICT      sign(Delta_j) == -sign(Delta_0)
Delta = score(a) - score(b) within the modality (Delta_0 on the full / base KB, Delta_j after the intervention).
Per family: R_f = (N_S + 0.5 N_T) / N_V with N_V = N_S + N_C + N_T; Q_f = N_V / N_E with N_E = N_V + N_M + N_I + N_BT
(the interventions that change the pair's knowledge). Unavailable (nan) when a denominator is 0 - never 0 or 1.
Families are aggregated with equal weight over those with N_V > 0 (R) / N_E > 0 (Q); N_valid is summed.
R_eff = 0.5 + h (R - 0.5), h = Q N_valid / (N_valid + nu); R_eff = 0.5 (neutral) when R or Q is unavailable.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import interventions as iv
from . import scoring

STATES = ("SUPPORT", "CONFLICT", "TIE", "MISSING", "NO_OP", "INVALID", "BASELINE_TIE")
SUP, CON, TIE, MIS, NOP, INV, BTIE = range(7)
FAM = {f: k for k, f in enumerate(iv.FAMILIES)}


class Engine:
    """Scores every intervention of a pair for all queries at once (query-independent masks, cached subset scores)."""

    def __init__(self, gal: iv.Gallery, txt: iv.TextGallery | None, types: list[str], eps: float, min_groups: int,
                 bal_subsets: int, rnd_replicates: int, text_fields: list[str]):
        self.gal, self.txt, self.types = gal.with_types(len(types)), txt, types
        self.eps, self.min_groups = float(eps), int(min_groups)
        self.bal_subsets, self.rnd_replicates, self.text_fields = int(bal_subsets), int(rnd_replicates), list(text_fields)
        self.n_q = gal.S_top.shape[0]
        self._cache: dict = {}
        self.rnd_match = [0, 0]                        # matched, total (RND controls)

    # ------------------------------------------------------------------ scores
    def s_i2i(self, subset: frozenset) -> np.ndarray:
        key = ("i2i", subset)
        if key not in self._cache:
            self._cache[key] = scoring.subset_i2i(self.gal.S_top, self.gal.S_side, subset)
        return self._cache[key]

    def s_i2t(self, subset: frozenset) -> np.ndarray:
        key = ("i2t", subset)
        if key not in self._cache:
            self._cache[key] = scoring.subset_i2t(self.txt.Q_top, self.txt.Q_side, self.txt.E, subset)
        return self._cache[key]

    def covered(self, subset: frozenset, mod: str, min_groups: int | None = None) -> bool:
        if mod == "i2t":
            return len(subset) >= 1
        return len(self.gal.groups(subset)) >= (self.min_groups if min_groups is None else min_groups)

    # ------------------------------------------------------------------ states
    def states(self, mod: str, A: frozenset | None, B: frozenset | None, x: iv.Intervention, d0: np.ndarray,
               min_groups: int | None = None) -> np.ndarray:
        if A is not None and x.a == A and x.b == B:
            return np.full(self.n_q, NOP)
        if not (self.covered(x.a, mod, min_groups) and self.covered(x.b, mod, min_groups)):
            return np.full(self.n_q, MIS)
        s = self.s_i2i if mod == "i2i" else self.s_i2t
        d = s(x.a) - s(x.b)
        with np.errstate(invalid="ignore"):
            st = np.where(np.sign(d) == np.sign(d0), SUP, CON)
            st = np.where(np.abs(d) < self.eps, TIE, st)
            st = np.where(np.abs(d0) < self.eps, BTIE, st)
            st = np.where(~np.isfinite(d) | ~np.isfinite(d0), INV, st)
        return st

    def pair(self, a: int, b: int, text: bool = True) -> dict:
        """Evidence of the pair (a, b) for all queries: counts [n_q, n_families, n_states], Delta_0, margin statistics."""
        n_f = len(iv.FAMILIES)
        counts = np.zeros((self.n_q, n_f, len(STATES)), dtype=np.int16)
        strict = np.zeros((self.n_q, n_f, len(STATES)), dtype=np.int16)        # coverage needs >= 2 groups (sensitivity)
        A, B = self.gal.by_type[a], self.gal.by_type[b]
        d0 = self.s_i2i(A) - self.s_i2i(B)
        rows = np.arange(self.n_q)
        aligned = []
        for x in iv.i2i(self.gal, self.types, a, b, self.bal_subsets, self.rnd_replicates):
            f = FAM[x.family]
            st = self.states("i2i", A, B, x, d0)
            counts[rows, f, st] += 1
            strict[rows, f, self.states("i2i", A, B, x, d0, min_groups=2)] += 1
            if x.family == "RND":
                self.rnd_match[0] += bool(x.match)
                self.rnd_match[1] += 1
            if x.family in iv.STRUCTURED and st[0] not in (NOP, MIS):
                d = self.s_i2i(x.a) - self.s_i2i(x.b)
                aligned.append(np.where(np.isin(st, (SUP, CON, TIE)), np.sign(d0) * d, np.nan))
        for x in iv.source_views(self.gal, a, b):
            st = self.states("i2i", None, None, x, d0, min_groups=1)    # never NO_OP: each source on its own
            counts[rows, FAM["SRC"], st] += 1
            strict[rows, FAM["SRC"], st] += 1
        d0t = np.full(self.n_q, np.nan)
        if text and self.txt is not None:
            TA, TB = self.txt.by_type[a], self.txt.by_type[b]
            d0t = self.s_i2t(TA) - self.s_i2t(TB)
            for x in iv.i2t(self.txt, a, b, self.text_fields):
                st = self.states("i2t", TA, TB, x, d0t)
                counts[rows, FAM["TXT"], st] += 1
                strict[rows, FAM["TXT"], st] += 1
        M = np.stack(aligned, axis=1) if aligned else np.full((self.n_q, 1), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(M, axis=1)
            q75, q25 = np.nanpercentile(M, 75, axis=1), np.nanpercentile(M, 25, axis=1)
            margins = np.stack([med, np.nanmin(M, axis=1), q75 - q25, 1.0 - med / np.abs(d0)], axis=1)
        return {"counts": counts, "strict": strict, "d0": np.stack([d0, d0t], axis=1), "margins": margins}


# ---------------------------------------------------------------------------------------------------------- stability
def family_stats(c: np.ndarray, missing: str = "ignore") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """c: [..., n_states] for one family -> (R_f, Q_f, N_valid, N_eligible); nan where unavailable.
    missing="conflict": the naive negative control - MISSING enters the stability denominator as a conflict."""
    S, C, T, M = (c[..., k].astype(float) for k in (SUP, CON, TIE, MIS))
    V = S + C + T
    E = V + M + c[..., INV] + c[..., BTIE]
    den = V + M if missing == "conflict" else V
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.where(den > 0, (S + 0.5 * T) / np.where(den > 0, den, 1), np.nan)
        Q = np.where(E > 0, V / np.where(E > 0, E, 1), np.nan)
    return R, Q, V, E


def reliability(counts: np.ndarray, families: list[str], nu: float = 2.0, shrink: bool = True, missing: str = "ignore") -> dict:
    """counts: [n, n_families, n_states] -> R, Q, N_valid, R_eff (neutral 0.5 when unavailable), available."""
    Rs, Qs, Ns = [], [], []
    for f in families:
        R, Q, V, _ = family_stats(counts[:, FAM[f]], missing)
        Rs.append(R)
        Qs.append(Q)
        Ns.append(V)
    Rs, Qs = np.stack(Rs, 1), np.stack(Qs, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        R = np.nanmean(Rs, axis=1)
        Q = np.nanmean(Qs, axis=1)
    N = np.stack(Ns, 1).sum(1)
    avail = np.isfinite(R)
    if shrink:
        h = np.where(np.isfinite(Q) & avail, np.nan_to_num(Q) * N / (N + nu) if nu > 0 else np.nan_to_num(Q), 0.0)
        reff = np.where(avail, 0.5 + h * (np.nan_to_num(R, nan=0.5) - 0.5), 0.5)
    else:
        reff = np.where(avail, R, 0.5)
    return {"R": R, "Q": Q, "N": N, "R_eff": reff, "available": avail}


def source_agreement(counts: np.ndarray) -> np.ndarray:
    """Cross-source agreement A_src = (agree + 0.5 tie) / sources covering both types; nan when unavailable."""
    R, _, _, _ = family_stats(counts[:, FAM["SRC"]])
    return R
