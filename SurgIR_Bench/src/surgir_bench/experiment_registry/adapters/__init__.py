"""Per-phase adapters. Each module exposes `ingest(ctx)` and reads only frozen artifacts through ctx.L."""
from __future__ import annotations

from typing import Any


def run_pred(ctx, run_rel: str | None, checkout: str = "main", prefix: str = "SurgIR_Bench/") -> str | None:
    """Logical location of a run's raw predictions (predictions.jsonl / .csv / rankings), else of the run folder."""
    if not run_rel:
        return None
    base = f"{checkout}:{prefix}{run_rel}" if checkout == "main" else f"wt:{checkout}:{prefix}{run_rel}"
    for name in ("predictions.jsonl", "predictions.csv", "rankings.jsonl", "ranking.jsonl", "evaluated_results.jsonl"):
        loc = f"{base}/{name}"
        if ctx.L.exists(loc):
            return loc
    return base


def dig(o: Any, *path: Any) -> Any:
    for p in path:
        if isinstance(o, dict):
            o = o.get(p)
        elif isinstance(o, list) and isinstance(p, int) and 0 <= p < len(o):
            o = o[p]
        else:
            return None
    return o


def num(v: Any) -> Any:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
