"""Paired comparison of evaluated runs (evaluation side only; used by scripts/compare_runs.py).

* `paired_bootstrap`: cluster bootstrap of the accuracy difference (other - reference) on the common samples. Clusters,
  not single samples, are resampled: `duplicate_group` (byte-identical image pairs kept in both trays go together, every
  other sample is its own cluster) or the GT `class` (conservative: all photos of one instrument class go together).
* `mcnemar_exact`: exact two-sided McNemar test on the discordant samples (sample level, ignores clusters).
* `comparability`: which conditions differ between runs (library versions, Python env, checkpoint, generation,
  benchmark, ground truth, parser, alias dictionary, scoring rules, image preprocessing, ordered sample list).
  Fields an old run did not record are reported as unknown, never as a crash.
"""
from __future__ import annotations

from math import comb

import numpy as np

from ..common import stable_hash

CLUSTER_UNITS = ("duplicate_group", "class", "sample")
_MISSING = object()


def cluster_key(row: dict, unit: str) -> str:
    if unit == "duplicate_group":
        return row.get("duplicate_group") or row["sample_id"]
    if unit == "class":
        return row["class_id"]
    if unit == "sample":
        return row["sample_id"]
    raise ValueError(f"cluster unit must be one of {CLUSTER_UNITS}")


def paired_bootstrap(ref: list[bool], other: list[bool], clusters: list[str], n_resamples: int = 10000, seed: int = 0,
                     alpha: float = 0.05, chunk: int = 1000) -> dict:
    """Percentile CI of mean(other) - mean(ref), resampling whole clusters with replacement."""
    if not (len(ref) == len(other) == len(clusters)) or not ref:
        raise ValueError("paired_bootstrap needs equally long, non-empty inputs")
    a, b = np.asarray(ref, dtype=float), np.asarray(other, dtype=float)
    index: dict[str, int] = {}
    cid = np.array([index.setdefault(c, len(index)) for c in clusters])
    n_cl = len(index)
    d = np.bincount(cid, weights=b - a, minlength=n_cl)
    n = np.bincount(cid, minlength=n_cl).astype(float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for s in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - s)
        draw = rng.integers(0, n_cl, size=(k, n_cl))
        diffs[s:s + k] = d[draw].sum(axis=1) / n[draw].sum(axis=1)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float((b - a).mean()), "ci_low": float(lo), "ci_high": float(hi), "level": 1 - alpha,
            "n_samples": len(a), "n_clusters": n_cl, "n_resamples": n_resamples, "seed": seed}


def mcnemar_exact(only_ref: int, only_other: int) -> float:
    """Exact two-sided McNemar p-value (binomial test of the discordant pairs against 1/2)."""
    m = only_ref + only_other
    if m == 0:
        return 1.0
    tail = sum(comb(m, k) for k in range(min(only_ref, only_other) + 1))
    return min(1.0, 2 * tail / 2 ** m)


def _get(obj, path: str):
    for k in path.split("."):
        if not isinstance(obj, dict) or k not in obj:
            return _MISSING
        obj = obj[k]
    return obj


# (check name, source, dotted path, required): required=False -> compared only when every run recorded it
CHECKS = [
    ("transformers version", "meta", "runtime.packages.transformers", True),
    ("torch version", "meta", "runtime.packages.torch", True),
    ("python env", "meta", "runtime.python_env", False),
    ("model backend", "meta", "model.backend", True),
    ("model name", "meta", "model.name", True),
    ("checkpoint config sha256", "meta", "model.checkpoint.config_sha256", True),
    ("checkpoint weights index sha256", "meta", "model.checkpoint.weights_index_sha256", True),
    ("checkpoint weight shards", "meta", "model.checkpoint.weight_shards", True),
    ("torch dtype", "meta", "model.torch_dtype", True),
    ("thinking", "meta", "model.thinking.effective", True),
    ("generation do_sample", "gen", "do_sample", True),
    ("generation max_new_tokens", "gen", "max_new_tokens", True),
    ("generation temperature", "gen", "temperature", True),
    ("generation top_p", "gen", "top_p", True),
    ("generation top_k", "gen", "top_k", True),
    ("generation repetition_penalty", "gen", "repetition_penalty", True),
    ("image preprocessing", "meta", "image_preprocessing", True),
    ("benchmark questions sha256", "meta", "benchmark.questions_sha256", True),
    ("benchmark content hash", "meta", "benchmark.content_hash", True),
    ("ground truth version", "meta", "ground_truth_version", True),
    ("parser version", "metrics", "parser_version", True),
    ("alias dictionary version", "metrics", "aliases_version", True),
    ("alias dictionary sha256", "metrics", "aliases_sha256", True),
    ("scoring rules", "metrics", "scoring_rules", True),
]


def _value(run: dict, source: str, path: str):
    if source == "gen":                       # an unset generation parameter means the default: missing == None
        g = run["meta"].get("generation")
        return _MISSING if g is None else g.get(path)
    return _get(run["meta"] if source == "meta" else run["metrics"], path)


def show(v) -> str:
    if v is _MISSING:
        return "unknown"
    if isinstance(v, (dict, list)):
        return f"sha {stable_hash(v)[:12]}"
    return str(v)


def comparability(runs: list[dict], labels: list[str], restrict: list[str] | None = None) -> list[dict]:
    """-> one entry per check: {check, status: same | differs | unknown | not_recorded, required, values: {label: shown}}.
    With `restrict` (a split's sample ids), the ordered sample list is compared on that split only, and every run must
    contain the whole split (e.g. full-benchmark runs and runs made on the split itself are comparable)."""
    out = []
    for name, source, path, required in CHECKS:
        vals = [_value(r, source, path) for r in runs]
        known = [v for v in vals if v is not _MISSING]
        if not known:
            status = "not_recorded"
        elif len(known) < len(vals):
            status = "unknown"
        else:
            status = "same" if all(stable_hash(v) == stable_hash(known[0]) for v in known) else "differs"
        out.append({"check": name, "status": status, "required": required, "values": {lab: show(v) for lab, v in zip(labels, vals)}})
    ids = [r["meta"].get("sample_ids") for r in runs]
    if restrict is not None:
        want = set(restrict)
        ids = [None if x is None else [s for s in x if s in want] for x in ids]
    if any(x is None for x in ids):
        status = "unknown"
    elif all(x == ids[0] for x in ids) and (restrict is None or len(ids[0]) == len(set(restrict))):
        status = "same"
    else:
        status = "differs"
    of = "" if restrict is None else f" of {len(set(restrict))} split samples"
    vals = {lab: ("unknown" if x is None else f"{len(x)}{of or ' samples'}, sha {stable_hash(x)[:12]}"
                  + ("" if x is None or ids[0] is None or x == ids[0] or sorted(x) != sorted(ids[0]) else " (same set, other order)"))
            for lab, x in zip(labels, ids)}
    out.append({"check": "ordered sample list" + ("" if restrict is None else " (on the split)"), "status": status, "required": True,
                "values": vals})
    return out


def strict_failures(checks: list[dict]) -> list[dict]:
    """Checks that make runs not comparable in --strict mode: a difference, or a required field one run did not record."""
    return [c for c in checks if c["status"] == "differs" or (c["status"] == "unknown" and c["required"])]
