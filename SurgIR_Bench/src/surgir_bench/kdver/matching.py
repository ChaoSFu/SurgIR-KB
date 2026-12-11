"""Stage 3-4: contrastive part matching and the controlled methods M00-M06 (pairwise; missing evidence never scores).

delta_p(a, b) = score_a(p) - score_b(p), score_c(p) = max cosine of the SAME query region q_p over the valid reference parts p
of type c (both orientations). Missing on either side -> None. delta_p(a, b) = -delta_p(b, a) by construction.
"""
from __future__ import annotations

import numpy as np

SEMANTIC = ("WORKING_END", "CENTRAL_REGION", "HANDLE")
GEOMETRIC = ("END_A", "CENTER", "END_B")


def max_cos(q: np.ndarray | None, R: np.ndarray | None) -> float | None:
    if q is None or R is None or len(R) == 0:
        return None
    return float((R @ q).max())


def delta(sa: float | None, sb: float | None) -> float | None:
    return None if sa is None or sb is None else float(sa - sb)


def win(d: float | None) -> float | None:
    """Preference of the first candidate: 1 / 0.5 / 0 (None = missing)."""
    if d is None:
        return None
    return 1.0 if d > 0 else (0.5 if d == 0 else 0.0)


def mean_delta(ds: list[float | None]) -> float | None:
    v = [d for d in ds if d is not None]
    return float(np.mean(v)) if v else None


def method_value(m: str, ev: dict) -> float | None:
    """Expected win of the first candidate of the pair for method m (M05 / shuffled: exact expectation over the choice).
    ev: {"M00": d, "geo": {"M01": [d x3], "M02": [d x3]}, "parts": {semantic: d}, "knowledge": {"status", "region"}, "shuffle": {region: prob}}"""
    parts = ev["parts"]
    avail = [p for p in SEMANTIC if parts.get(p) is not None]
    if m == "M00":
        return win(ev.get("M00"))
    if m in ("M01", "M02"):
        return win(mean_delta(ev["geo"][m]))
    if m == "M03":
        return win(mean_delta([parts.get(p) for p in avail]))
    if m == "M04":
        return win(parts.get("WORKING_END"))
    if m == "M05":
        return float(np.mean([win(parts[p]) for p in avail])) if avail else None
    if m == "M06":
        k = ev.get("knowledge") or {}
        return win(parts.get(k["region"])) if k.get("status") == "SELECTED" else None
    if m == "M06-shuffled":
        sh = ev.get("shuffle")
        if not sh:
            return None
        return float(sum(pr * win(parts[p]) for p, pr in sh.items()))
    raise KeyError(m)


def method_delta(m: str, ev: dict) -> float | None:
    """Signed pairwise preference used by the final aggregation (M05 has no single delta)."""
    parts = ev["parts"]
    if m == "M03":
        return mean_delta([parts.get(p) for p in SEMANTIC])
    if m == "M04":
        return parts.get("WORKING_END")
    if m == "M06":
        k = ev.get("knowledge") or {}
        return parts.get(k["region"]) if k.get("status") == "SELECTED" else None
    raise KeyError(m)


def shuffle_distribution(own_available: list[str], others_selected: list[str]) -> dict[str, float] | None:
    """Shuffled-knowledge control: the empirical distribution of other pairs' knowledge selections, restricted to the parts
    available for this pair (exact expectation, no seed)."""
    pool = [r for r in others_selected if r in own_available]
    if not pool:
        return None
    vals, cnt = np.unique(pool, return_counts=True)
    return {str(v): float(c / cnt.sum()) for v, c in zip(vals, cnt)}


def part_scores(head: list[str], pair_delta) -> tuple[dict[str, float], dict[str, int]]:
    """Final aggregation: part_score(c) = sum of signed pairwise preferences / (K - 1); ties and missing = 0."""
    K = len(head)
    s = {c: 0.0 for c in head}
    n = {c: 0 for c in head}
    for i, a in enumerate(head):
        for b in head[i + 1:]:
            d = pair_delta(a, b)
            if d is None:
                continue
            n[a] += 1
            n[b] += 1
            if d > 0:
                s[a] += 1
                s[b] -= 1
            elif d < 0:
                s[a] -= 1
                s[b] += 1
    return {c: v / (K - 1) for c, v in s.items()}, n
