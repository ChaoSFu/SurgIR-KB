"""Retrieval diagnostics, stage 2, evaluation side (reads ground truth): fixed-size candidate pools, complementarity of
two rankings, score gaps, E1 / visual cross-tables and per-sample correctness parsed from a compare_runs report."""
from __future__ import annotations

import re
from collections import Counter


def pool_hits(pools: dict[str, list[str]], gt_type: dict[str, str]) -> dict[str, bool]:
    return {s: gt_type[s] in p for s, p in pools.items()}


def merged_pool(a: list[str], b: list[str], n_a: int, n_b: int, n: int = 5) -> list[str]:
    """Top n_a of ranking a + top n_b of ranking b, duplicates removed, filled in a's order to exactly n."""
    out: list[str] = []
    for t in a[:n_a] + b[:n_b] + a:
        if t not in out:
            out.append(t)
        if len(out) == n:
            break
    return out


def score_gaps(rows: dict[str, dict], gt_rank: dict[str, int | None]) -> dict:
    """rows: sample -> {ranking, scores}. Gaps between consecutive candidates and, for a GT at rank 6-20, its gap to rank 5."""
    g12, g56, gt5 = [], [], []
    for s, r in rows.items():
        sc = r["scores"]
        g12.append(sc[0] - sc[1])
        g56.append(sc[4] - sc[5])
        k = gt_rank.get(s)
        if k and 6 <= k <= 20:
            gt5.append(sc[4] - sc[k - 1])

    def q(x):
        if not x:
            return None
        xs = sorted(x)
        pick = lambda p: xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]  # noqa: E731
        return {"n": len(xs), "median": round(pick(0.5), 4), "p25": round(pick(0.25), 4), "p75": round(pick(0.75), 4)}
    return {"top1_minus_top2": q(g12), "top5_minus_top6": q(g56), "rank5_minus_gt_for_gt_at_6_20": q(gt5)}


def crosstab(a: dict[str, bool], b: dict[str, bool]) -> dict:
    ids = sorted(a)
    return {"both": sum(a[s] and b[s] for s in ids), "only_a": sum(a[s] and not b[s] for s in ids),
            "only_b": sum(b[s] and not a[s] for s in ids), "neither": sum(not a[s] and not b[s] for s in ids)}


def parse_compare_samples(text: str) -> dict[str, dict[str, dict[str, bool]]]:
    """Per-sample section of a compare_runs --samples report -> {sample: {label: {"L1": bool, "L2": bool}}}."""
    out: dict[str, dict] = {}
    cur = None
    for line in text.split("## Per sample", 1)[-1].splitlines():
        m = re.match(r"\* `(\S+)` GT:", line)
        if m:
            cur = out.setdefault(m.group(1), {})
            continue
        m = re.match(r"\s+\* (\S+) \[(..)(..)\]", line)
        if m and cur is not None:
            cur[m.group(1)] = {"L1": m.group(2) == "L1", "L2": m.group(3) == "L2"}
    return out


def transitions(base_ok: dict[str, bool], new_ok: dict[str, bool]) -> dict:
    """Correction (base wrong, new right), regression, retention, persistent failure."""
    ids = sorted(set(base_ok) & set(new_ok))
    c = Counter((base_ok[s], new_ok[s]) for s in ids)
    return {"n": len(ids), "correction": c[(False, True)], "regression": c[(True, False)], "retention": c[(True, True)],
            "persistent_failure": c[(False, False)]}
