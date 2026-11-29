"""Stage-1 retrieval diagnostics, evaluation side: scores the type rankings written by scripts/retrieval_diag.py
against the GT type (GT class -> KB type via the SurgIR-KB audit label rules). Only this module reads ground truth.

Metrics per variant: Recall@1/3/5/10/20, macro Recall@5/20 (mean over GT types of the per-type recall), MRR (a GT
type missing from a ranking counts 0), recall per GT family, wrong Kelly/Crile top-1 (top-1 is Kelly or Crile and is
not the GT type), samples gained / lost against a baseline at a cutoff, and for channel rankings the recall of the
union of two channels' top-k.
"""
from __future__ import annotations

from collections import Counter, defaultdict

KS = (1, 3, 5, 10, 20)
KELLY_CRILE = ("type:kelly_hemostatic_forceps", "type:crile_hemostatic_forceps")


def gt_rank(ranking: list[str], gt_type: str | None) -> int | None:
    if not gt_type or gt_type not in ranking:
        return None
    return ranking.index(gt_type) + 1


def _hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def summarize(ranks: dict[str, int | None], gt_type: dict[str, str], family: dict[str, str], top1: dict[str, str],
              ks=KS) -> dict:
    ids = sorted(ranks)
    n = len(ids)
    by_type = defaultdict(list)
    for s in ids:
        by_type[gt_type[s]].append(s)
    out = {"n": n, "recall": {str(k): round(sum(_hit(ranks[s], k) for s in ids) / n, 4) for k in ks},
           "macro_recall": {str(k): round(sum(sum(_hit(ranks[s], k) for s in ss) / len(ss) for ss in by_type.values()) / len(by_type), 4)
                            for k in (5, 20)},
           "mrr": round(sum(1.0 / ranks[s] for s in ids if ranks[s]) / n, 4),
           "median_rank": _median([ranks[s] for s in ids if ranks[s]]),
           "n_gt_types": len(by_type),
           "kelly_crile_wrong_top1": sum(1 for s in ids if top1.get(s) in KELLY_CRILE and top1.get(s) != gt_type[s]),
           "top1_most_common": Counter(top1[s] for s in ids if s in top1).most_common(5)}
    fam = defaultdict(list)
    for s in ids:
        fam[family[s]].append(s)
    out["per_family"] = {f: {"n": len(ss), "R@5": sum(_hit(ranks[s], 5) for s in ss), "R@20": sum(_hit(ranks[s], 20) for s in ss)}
                         for f, ss in sorted(fam.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    return out


def _median(xs: list[int]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    m = len(xs) // 2
    return float(xs[m]) if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def gained_lost(base: dict[str, int | None], new: dict[str, int | None], k: int) -> tuple[list[str], list[str]]:
    gained = sorted(s for s in new if _hit(new[s], k) and not _hit(base.get(s), k))
    lost = sorted(s for s in new if not _hit(new[s], k) and _hit(base.get(s), k))
    return gained, lost


def union_recall(a: dict[str, list[str]], b: dict[str, list[str]], gt_type: dict[str, str], k: int) -> dict:
    """Candidate set = top-k of channel a plus top-k of channel b."""
    ids = sorted(a)
    hits, sizes = 0, []
    for s in ids:
        cand = set(a[s][:k]) | set(b.get(s, [])[:k])
        sizes.append(len(cand))
        hits += gt_type[s] in cand
    return {"k_per_channel": k, "recall": round(hits / len(ids), 4), "mean_candidates": round(sum(sizes) / len(sizes), 2)}
