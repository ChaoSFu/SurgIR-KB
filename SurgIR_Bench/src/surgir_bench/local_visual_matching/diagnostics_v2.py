"""Phase 10A+ label-free diagnostics (ranking side; protocol sections 6, 8, 11.3).

hubness      top-1 concentration of a ranking set (largest single-type share, entropy in bits, distinct top-1 types)
best_refs    per record and type the index of the best reference (topCam: best rotation) - which reference a type's
             score came from, for same-reference / same-product / same-vendor statistics and reference frequencies
vendor_of    the vendor prefix of a KB product id ("aesculap:BD700R" -> "aesculap")
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def hubness(rankings: dict[str, list[str]], ids: list[str]) -> dict:
    top = Counter(rankings[s][0] for s in ids if rankings[s])
    n = sum(top.values())
    p = np.array([c / n for c in top.values()]) if n else np.array([])
    t, c = top.most_common(1)[0] if top else (None, 0)
    return {"n": n, "distinct_top1": len(top), "max_type": t, "max_share": round(c / n, 6) if n else None,
            "entropy_bits": round(float(-(p * np.log2(p)).sum()), 6) if n else None}


def best_refs(per_ref: np.ndarray, ref_types: list[str], types: list[str]) -> np.ndarray:
    """per_ref [records, references] -> [records, types] index of the best reference of each type (-1 if none)."""
    col = {t: j for j, t in enumerate(types)}
    rc = np.array([col.get(t, -1) for t in ref_types])
    out = np.full((per_ref.shape[0], len(types)), -1, dtype=np.int64)
    for j in range(len(types)):
        cols = np.nonzero(rc == j)[0]
        if len(cols):
            out[:, j] = cols[np.argmax(per_ref[:, cols], axis=1)]
    return out


def vendor_of(product_id: str | None) -> str | None:
    if not product_id:
        return None
    return product_id.split(":", 1)[0]
