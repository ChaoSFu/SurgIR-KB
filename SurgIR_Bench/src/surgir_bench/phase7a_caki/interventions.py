"""Knowledge interventions (KI): query-independent virtual subsets of the reference gallery and of the R13 type texts.

Nothing is deleted or rewritten: an intervention is the pair of index subsets that remain for the two compared types.
Families (docs/phase7a_caki_protocol.md section 6):
  MFR  leave one manufacturer out (every manufacturer of the gallery; NO_OP when neither type has one of its images)
  RG   leave one independent reference group of either type out (a group spanning both types leaves both)
  REP  remove all photographs / all illustrations
  BAL  the larger type keeps n = min(G_a, G_b) of its groups: all combinations if there are at most `bal_subsets`,
       otherwise `bal_subsets` distinct seeded draws (NO_OP when G_a == G_b)
  RND  control of MFR: per relevant manufacturer and replicate, the same number of references removed at random inside
       each of the two types (same removal counts, so the same remaining coverage)
  SRC  cross-source agreement baseline (not an intervention): each manufacturer's references alone
  TXT  I2T text-field intervention (name / family / attribute texts of one type left out) - a field intervention,
       NOT a knowledge-source intervention: the texts carry no source provenance and all of them contain the name
Every random draw is seeded by a stable hash of (family, type, manufacturer or subset size, replicate, the type's
reference ids) - never by the query or the ground truth.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..common import stable_hash

STRUCTURED = ("MFR", "RG", "REP", "BAL")
FAMILIES = ("MFR", "RG", "REP", "BAL", "RND", "SRC", "TXT")
REPRESENTATIONS = ("photo", "illustration")


def seed_of(*obj) -> int:
    return int(stable_hash(list(obj))[:16], 16)


@dataclass
class Gallery:
    """A (virtual) reference gallery with reference-level similarities of every query."""
    S_top: np.ndarray            # [n_q, n_refs]
    S_side: np.ndarray           # [n_q, n_refs]
    type_idx: np.ndarray         # [n_refs]
    mfr: np.ndarray              # [n_refs] manufacturer
    rep: np.ndarray              # [n_refs] representation
    group: np.ndarray            # [n_refs] independent reference group id
    ref_ids: list[str]
    by_type: list[frozenset] = field(default_factory=list)

    def __post_init__(self):
        n_types = int(self.type_idx.max()) + 1 if len(self.type_idx) else 0
        self.by_type = [frozenset(int(i) for i in np.nonzero(self.type_idx == j)[0]) for j in range(n_types)]

    def with_types(self, n_types: int) -> "Gallery":
        if len(self.by_type) < n_types:
            self.by_type = self.by_type + [frozenset()] * (n_types - len(self.by_type))
        return self

    def subset(self, keep: np.ndarray, n_types: int) -> "Gallery":
        k = np.nonzero(keep)[0]
        g = Gallery(self.S_top[:, k], self.S_side[:, k], self.type_idx[k], self.mfr[k], self.rep[k], self.group[k],
                    [self.ref_ids[i] for i in k])
        return g.with_types(n_types)

    def with_duplicates(self, which: np.ndarray, n_types: int) -> "Gallery":
        """Append one exact copy of every reference in `which` (same embedding, same independent group)."""
        w = np.asarray(which, dtype=int)
        cat = lambda x: np.concatenate([x, x[w]])  # noqa: E731
        g = Gallery(np.concatenate([self.S_top, self.S_top[:, w]], axis=1), np.concatenate([self.S_side, self.S_side[:, w]], axis=1),
                    cat(self.type_idx), cat(self.mfr), cat(self.rep), cat(self.group),
                    self.ref_ids + [f"{self.ref_ids[i]}#copy" for i in w])
        return g.with_types(n_types)

    def groups(self, subset) -> set:
        return {int(self.group[i]) for i in subset}


@dataclass
class TextGallery:
    Q_top: np.ndarray            # [n_q, d]
    Q_side: np.ndarray
    E: np.ndarray                # [n_texts, d]
    type_idx: np.ndarray         # [n_texts]
    kind: np.ndarray             # [n_texts] name / family / attribute
    by_type: list[frozenset] = field(default_factory=list)

    def __post_init__(self):
        n_types = int(self.type_idx.max()) + 1 if len(self.type_idx) else 0
        self.by_type = [frozenset(int(i) for i in np.nonzero(self.type_idx == j)[0]) for j in range(n_types)]


@dataclass(frozen=True)
class Intervention:
    family: str
    label: str
    a: frozenset                 # what remains of type a
    b: frozenset                 # what remains of type b
    match: bool | None = None    # RND only: the remaining group counts equal those of the matched MFR removal


def i2i(gal: Gallery, types: list[str], a: int, b: int, bal_subsets: int, rnd_replicates: int) -> list[Intervention]:
    A, B = gal.by_type[a], gal.by_type[b]
    out = []
    for m in sorted(set(gal.mfr.tolist())):
        Am = frozenset(i for i in A if gal.mfr[i] != m)
        Bm = frozenset(i for i in B if gal.mfr[i] != m)
        out.append(Intervention("MFR", f"-{m}", Am, Bm))
        if (Am, Bm) == (A, B):
            continue
        ids_a, ids_b = sorted(gal.ref_ids[i] for i in A), sorted(gal.ref_ids[i] for i in B)
        for j in range(rnd_replicates):
            Ar = _drop_random(A, len(A) - len(Am), seed_of("RND", types[a], m, j, ids_a))
            Br = _drop_random(B, len(B) - len(Bm), seed_of("RND", types[b], m, j, ids_b))
            match = len(gal.groups(Ar)) == len(gal.groups(Am)) and len(gal.groups(Br)) == len(gal.groups(Bm))
            out.append(Intervention("RND", f"rnd(-{m})#{j}", Ar, Br, match))
    for g in sorted(gal.groups(A) | gal.groups(B)):
        out.append(Intervention("RG", f"-g{g}", frozenset(i for i in A if gal.group[i] != g), frozenset(i for i in B if gal.group[i] != g)))
    for p in REPRESENTATIONS:
        out.append(Intervention("REP", f"-{p}", frozenset(i for i in A if gal.rep[i] != p), frozenset(i for i in B if gal.rep[i] != p)))
    ga, gb = sorted(gal.groups(A)), sorted(gal.groups(B))
    if len(ga) == len(gb) or not ga or not gb:
        out.append(Intervention("BAL", "balanced(no-op)", A, B))
    else:
        big, small = (a, b) if len(ga) > len(gb) else (b, a)
        G = ga if big == a else gb
        n = min(len(ga), len(gb))
        S = gal.by_type[big]
        for combo in _combos(G, n, bal_subsets, seed_of("BAL", types[big], G, n)):
            keep = frozenset(i for i in S if int(gal.group[i]) in combo)
            out.append(Intervention("BAL", f"bal{list(combo)}", keep if big == a else A, keep if big == b else B))
    return out


def source_views(gal: Gallery, a: int, b: int) -> list[Intervention]:
    A, B = gal.by_type[a], gal.by_type[b]
    return [Intervention("SRC", f"only-{m}", frozenset(i for i in A if gal.mfr[i] == m), frozenset(i for i in B if gal.mfr[i] == m))
            for m in sorted(set(gal.mfr.tolist()))]


def i2t(txt: TextGallery, a: int, b: int, fields: list[str]) -> list[Intervention]:
    A, B = txt.by_type[a], txt.by_type[b]
    out = []
    for f in fields:
        fa = frozenset(i for i in A if txt.kind[i] == f)
        if fa:
            out.append(Intervention("TXT", f"a-{f}", A - fa, B))
        fb = frozenset(i for i in B if txt.kind[i] == f)
        if fb:
            out.append(Intervention("TXT", f"b-{f}", A, B - fb))
    return out


def _drop_random(S: frozenset, k: int, seed: int) -> frozenset:
    if k <= 0:
        return S
    order = sorted(S)
    rng = np.random.default_rng(seed)
    drop = set(rng.choice(len(order), size=min(k, len(order)), replace=False).tolist())
    return frozenset(x for i, x in enumerate(order) if i not in drop)


def _combos(G: list[int], n: int, k: int, seed: int) -> list[tuple]:
    total = 1
    for i in range(n):
        total = total * (len(G) - i) // (i + 1)
    if total <= k:
        return [tuple(c) for c in itertools.combinations(G, n)]
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < k:
        c = tuple(sorted(int(x) for x in rng.choice(G, size=n, replace=False)))
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out
