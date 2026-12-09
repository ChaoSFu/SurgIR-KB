"""Outer knowledge-base conditions for the robustness stress test (section 11; inference side, no ground truth).

Every condition is derived from the frozen gallery by masks (or appended exact copies), seeded by a stable hash of the
condition and seed only:
  O0 original; O1 / O2 random 10% / 30% of the independent reference groups removed; O3 one manufacturer removed;
  O4 one exact copy of every reference of a random 30% of the groups (same group: max aggregation must not change);
  O5 a random half of the types keep one random group each.
Inside a condition everything is recomputed on that condition's knowledge only: I2I scores and ranking, R14 (the I2T
ranking does not depend on the reference gallery) and CAKI's own interventions - CAKI never sees the original gallery.
"""
from __future__ import annotations

import numpy as np

from . import interventions as iv


def conditions(gal: iv.Gallery, seeds: list[int]) -> list[dict]:
    groups = sorted(set(int(g) for g in gal.group))
    out = [{"id": "O0", "label": "original KB", "seed": None, "kind": "keep", "keep": np.ones(len(gal.ref_ids), bool)}]
    for cid, frac in (("O1", 0.10), ("O2", 0.30)):
        for s in seeds:
            rng = np.random.default_rng(iv.seed_of(cid, s))
            drop = set(rng.choice(groups, size=int(round(frac * len(groups))), replace=False).tolist())
            out.append({"id": cid, "label": f"random {int(frac * 100)}% of reference groups removed", "seed": s, "kind": "keep",
                        "keep": np.array([int(g) not in drop for g in gal.group])})
    for m in sorted(set(gal.mfr.tolist())):
        out.append({"id": "O3", "label": f"manufacturer {m} removed", "seed": m, "kind": "keep", "keep": gal.mfr != m})
    for s in seeds:
        rng = np.random.default_rng(iv.seed_of("O4", s))
        dup = set(rng.choice(groups, size=int(round(0.3 * len(groups))), replace=False).tolist())
        out.append({"id": "O4", "label": "exact duplicates of 30% of reference groups injected", "seed": s, "kind": "duplicate",
                    "dup": np.array([i for i, g in enumerate(gal.group) if int(g) in dup], dtype=int)})
    n_types = len(gal.by_type)
    for s in seeds:
        rng = np.random.default_rng(iv.seed_of("O5", s))
        chosen = sorted(rng.choice(n_types, size=n_types // 2, replace=False).tolist())
        keep = np.ones(len(gal.ref_ids), bool)
        for t in chosen:
            gs = sorted(gal.groups(gal.by_type[t]))
            if len(gs) > 1:
                g_keep = int(np.random.default_rng(iv.seed_of("O5", s, t)).choice(gs))
                for i in gal.by_type[t]:
                    keep[i] = int(gal.group[i]) == g_keep
        out.append({"id": "O5", "label": "imbalanced: a random half of the types keep one random group", "seed": s, "kind": "keep",
                    "keep": keep, "reduced_types": len(chosen)})
    return out


def apply(gal: iv.Gallery, cond: dict, n_types: int) -> iv.Gallery:
    if cond["kind"] == "duplicate":
        return gal.with_duplicates(cond["dup"], n_types)
    return gal.subset(cond["keep"], n_types)


def describe(gal: iv.Gallery, g2: iv.Gallery, cond: dict) -> dict:
    return {"id": cond["id"], "seed": cond["seed"], "label": cond["label"], "n_references": len(g2.ref_ids),
            "n_groups": len(set(int(g) for g in g2.group)), "types_without_references": sum(1 for s in g2.by_type if not s),
            "removed_reference_ids": sorted(set(gal.ref_ids) - set(g2.ref_ids)), "injected_copies": len(g2.ref_ids) - len(gal.ref_ids) if cond["kind"] == "duplicate" else 0}
