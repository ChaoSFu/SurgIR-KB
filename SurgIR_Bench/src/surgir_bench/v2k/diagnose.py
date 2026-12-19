"""Phase 12.1 failure-analysis helpers (docs/phase12_1_protocol.md). Pure functions over existing V2K outputs: no model call,
no rule change. GT enters only through the arguments of the evaluation helpers (diagnosis, never selection).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from . import describe as D
from . import knowledge_index as KI
from . import vocab as V


# ------------------------------------------------------------------------------------------------ ranks and scores
def random_top1(cands: list[list[str]], gts: list[str]) -> float:
    """Expected top-1 accuracy of a uniformly random order of each record's candidates (0 when the GT is not a candidate)."""
    return float(np.mean([(1.0 / len(c)) if (g in c and c) else 0.0 for c, g in zip(cands, gts)])) if cands else 0.0


def sem_order(cands: list[str], scores: list[float | None]) -> list[str]:
    """Score descending; missing scores last; ties keep the first-stage order (same rule as rerank.semantic_order)."""
    return [cands[i] for i in sorted(range(len(cands)), key=lambda i: (-(scores[i] if scores[i] is not None else float("-inf")), i))]


def rank_of(order: list[str], target: str) -> int | None:
    return order.index(target) + 1 if target in order else None


def gap(cands: list[str], scores: list[float | None], target: str) -> float | None:
    """Target score minus the best other candidate's score (None if the target is not scored)."""
    if target not in cands:
        return None
    i = cands.index(target)
    if scores[i] is None:
        return None
    other = [s for j, s in enumerate(scores) if j != i and s is not None]
    return float(scores[i] - max(other)) if other else None


def displacement(a: list[str], b: list[str]) -> float:
    """Mean absolute position change of the shared items between two orders."""
    pb = {x: i for i, x in enumerate(b)}
    d = [abs(i - pb[x]) for i, x in enumerate(a) if x in pb]
    return float(np.mean(d)) if d else 0.0


def concentration(winners: list[str]) -> dict:
    c = Counter(winners)
    n = len(winners)
    top = c.most_common(1)[0] if c else (None, 0)
    return {"n": n, "distinct": len(c), "top_share": round(top[1] / n, 4) if n else None, "top3_share": round(sum(v for _, v in c.most_common(3)) / n, 4) if n else None}


def corr(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


# ------------------------------------------------------------------------------------------------ information
def entropy(xs: list) -> float:
    n = len(xs)
    return -sum((v / n) * math.log(v / n) for v in Counter(xs).values()) if n else 0.0


def nmi(xs: list, ys: list) -> float:
    """Normalised mutual information sqrt-normalised (0 = independent, 1 = one determines the other)."""
    hx, hy = entropy(xs), entropy(ys)
    if hx == 0 or hy == 0:
        return 0.0
    n = len(xs)
    joint = Counter(zip(xs, ys))
    cx, cy = Counter(xs), Counter(ys)
    mi = sum((v / n) * math.log((v / n) / ((cx[a] / n) * (cy[b] / n))) for (a, b), v in joint.items())
    return float(mi / math.sqrt(hx * hy))


def nn_accuracy(vecs: np.ndarray, labels: list, groups: list) -> float | None:
    """1-nearest-neighbour label accuracy, the neighbour taken from another group (another physical instrument)."""
    if len(labels) < 2:
        return None
    sim = vecs @ vecs.T
    ok, n = 0, 0
    for i in range(len(labels)):
        cand = [j for j in range(len(labels)) if groups[j] != groups[i]]
        if not cand:
            continue
        j = max(cand, key=lambda k: sim[i, k])
        ok += labels[j] == labels[i]
        n += 1
    return round(ok / n, 4) if n else None


def pair_similarity(vecs: np.ndarray, label: list, group: list, family: list) -> dict:
    """Mean cosine of description pairs: same instrument (group), same class other instrument, same family other class,
    other family."""
    sim = vecs @ vecs.T
    acc = defaultdict(list)
    for i in range(len(label)):
        for j in range(i + 1, len(label)):
            if group[i] == group[j]:
                k = "same_instrument"
            elif label[i] == label[j]:
                k = "same_class_other_instrument"
            elif family[i] == family[j]:
                k = "same_family_other_class"
            else:
                k = "other_family"
            acc[k].append(float(sim[i, j]))
    return {k: {"pairs": len(v), "mean": round(float(np.mean(v)), 4)} for k, v in acc.items()}


# ------------------------------------------------------------------------------------------------ query variants
def human_merged(obs: dict, human_map: dict) -> dict:
    """AI-assisted human observations -> the merged-description structure (attributes only, no free text). Only definitive
    human values that the map knows are kept; an UNKNOWN or unmapped human value is dropped, never converted."""
    out = {p: {"description": "", "attributes": {}} for p in V.PARTS}
    for aid, h in (obs or {}).items():
        if aid not in human_map:
            continue
        (part, att), vm = human_map[aid]
        v = vm.get((h or {}).get("value"))
        if v:
            out[part]["attributes"][att] = {"value": v, "source": "human", "conflict": None}
    return out


def strip(merged: dict, descriptions: bool = True, attributes: bool = True, keys: set | None = None) -> dict:
    """A copy of a merged description keeping the free-text descriptions and / or the attribute values (only `keys` if given)."""
    out = {}
    for p, blk in merged.items():
        attrs = {a: x for a, x in (blk.get("attributes") or {}).items() if attributes and (keys is None or (p, a) in keys)}
        out[p] = {"description": blk.get("description", "") if descriptions else "", "attributes": attrs}
    return out


def type_only(k: dict) -> dict:
    """Candidate knowledge without the variant-level facts (diagnostic of the level effect)."""
    return {**k, "facts": [f for f in k["facts"] if f["level"] != "variant"]}


def observed_keys(merged: dict) -> set:
    return set(D.observed(merged))


# ------------------------------------------------------------------------------------------------ knowledge per record
def knowledge_profile(cands: list[str], kn: dict, observed: dict) -> dict:
    """GT-free view of what the candidates' knowledge can say about one record's observations."""
    st = [KI.structured(kn[c]) for c in cands]
    keys = {k for s in st for k in s}
    common = [k for k in keys if len([s for s in st if s.get(k)]) >= 2 and len({frozenset(s[k]) for s in st if s.get(k)}) == 1]
    differ = [k for k in keys if len([s for s in st if s.get(k)]) >= 2 and len({frozenset(s[k]) for s in st if s.get(k)}) >= 2]
    obs_doc1 = [k for k in observed if any(s.get(k) for s in st)]
    obs_doc2 = [k for k in observed if len([s for s in st if s.get(k)]) >= 2]
    obs_diff = [k for k in observed if k in differ]
    nfacts = [sum(KI.matchable(f) for f in kn[c]["facts"]) for c in cands]
    return {"candidates": len(cands), "with_matchable": sum(n > 0 for n in nfacts), "with_vocab": sum(bool(s) for s in st),
            "keys_documented": len(keys), "keys_common": len(common), "keys_differ": len(differ),
            "observed": len(observed), "observed_documented_1": len(obs_doc1), "observed_documented_2": len(obs_doc2),
            "observed_discriminative": len(obs_diff), "n_facts": nfacts}
