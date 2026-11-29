#!/usr/bin/env python3
"""Compare evaluated runs on their common samples (e.g. E1 vs E3, or E3 variants on the dev split).

  python scripts/compare_runs.py --runs results/E1/local/Qwen3.5-9B/<run_id> results/E3/local/Qwen3.5-9B/<run_id>
  python scripts/compare_runs.py --runs <run_a> <run_b> <run_c> --labels E1 E3 E3-top3 --samples --out reports/compare_dev30.md

  python scripts/compare_runs.py --runs <E1 run> <E4 run> --strict          # refuse unless the runs share every condition
  python scripts/compare_runs.py --runs <E1 full> <E3 full> <E4 test run> --sample-list benchmark/splits/test_v2_seed42.json --strict

--sample-list restricts every run to a split (e.g. full-benchmark runs scored on test_v2 only); every run must contain the
whole split, and run-level retrieval diagnostics (computed on each run's own samples) are left out.

Reads only evaluated outputs (evaluated_results.jsonl, predictions.jsonl, metrics.json) of finished runs.
Prints / writes: comparability checks, overall metrics (strict and Clamps+Forceps-merged L1), paired differences of each run
against the first one (cluster bootstrap 95% CI and exact McNemar test), retrieval diagnostics, per-GT-family counts,
L1/L2 transitions against the first run, and optionally the per-sample predictions.

--strict refuses (exit code 2, nothing written) when the runs differ in library versions, Python env (when recorded),
model checkpoint, generation parameters, image preprocessing, benchmark, ground truth, parser, alias dictionary, scoring
rules or the ordered sample list, or when a run did not record one of these. Without it the same checks are printed as
warnings and the comparison is diagnostic only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import BENCH_ROOT, read_json, read_jsonl, rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.evaluation.paired import (CLUSTER_UNITS, cluster_key, comparability, mcnemar_exact,  # noqa: E402
                                            paired_bootstrap, strict_failures)

LEVELS = (("L2", lambda x: x["L2"]["correct"]), ("L1", lambda x: x["L1"]["correct"]),
          ("L1 merged", lambda x: x["L1"]["correct_merged"]))


def find_run(arg: str) -> Path:
    """A run directory, or just its run id (e.g. 20261127-101502_2d3f6ddd), looked up under results/."""
    d = resolve_path(arg)
    if d.is_dir():
        return d
    hits = sorted(p for p in (BENCH_ROOT / "results").glob(f"*/*/*/{Path(arg).name}") if p.is_dir())
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise SystemExit(f"run id {arg} matches several directories - pass the full path: " + ", ".join(rel_to_bench(h) for h in hits))
    raise SystemExit(f"run directory not found: {arg} (pass results/E*/<backend>/<model>/<run_id> or a run id under results/)")


def load_run(d: Path) -> dict:
    for f in ("evaluated_results.jsonl", "metrics.json", "experiment_metadata.json"):
        if not (d / f).exists():
            raise SystemExit(f"{rel_to_bench(d)}: {f} missing - evaluate the run first (scripts/evaluate.py --run-dir ...)")
    preds = {r["sample_id"]: r for r in read_jsonl(d / "predictions.jsonl", tolerant=True)} if (d / "predictions.jsonl").exists() else {}
    return {"dir": d, "rows": {r["sample_id"]: r for r in read_jsonl(d / "evaluated_results.jsonl")}, "metrics": read_json(d / "metrics.json"),
            "meta": read_json(d / "experiment_metadata.json"), "preds": preds}


def pct(n, d):
    return f"{n / d:.3f} ({n}/{d})" if d else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directories (results/E*/<backend>/<model>/<run_id>) or bare run ids")
    ap.add_argument("--labels", nargs="+", help="short names (default: experiment id + method params)")
    ap.add_argument("--samples", action="store_true", help="also list every sample with GT and each run's prediction")
    ap.add_argument("--out", help="write the comparison as Markdown (e.g. reports/compare_dev30.md; reports/ is git-ignored)")
    ap.add_argument("--strict", action="store_true", help="refuse unless the runs share every recorded condition (see above)")
    ap.add_argument("--bootstrap", type=int, default=10000, help="bootstrap resamples for the paired CIs (0 = off; default 10000)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    ap.add_argument("--sample-list", help="restrict the comparison to a split (JSON with sample_ids, e.g. benchmark/splits/test_v2_seed42.json)")
    ap.add_argument("--cluster", choices=CLUSTER_UNITS, default="duplicate_group",
                    help="resampling unit: duplicate_group (default; identical image pairs together), class (conservative), sample")
    a = ap.parse_args()
    runs = [load_run(find_run(r)) for r in a.runs]
    labels = list(a.labels or [])
    for i, r in enumerate(runs):
        if i >= len(labels):
            mp = r["meta"].get("method_params") or {}
            extra = f" m={mp.get('top_m')} {mp.get('augmentation', '')}".rstrip() if mp and "top_m" in mp else ""
            labels.append(f"{r['meta']['experiment_id']}{extra}")
    seen = defaultdict(int)
    for i, lab in enumerate(labels):                     # unique labels (e.g. two E2 runs)
        seen[lab] += 1
        if seen[lab] > 1:
            labels[i] = f"{lab}-{seen[lab]}"
    labels = labels[:len(runs)]
    split, split_file = None, None
    if a.sample_list:
        split_file = resolve_path(a.sample_list)
        sl = read_json(split_file)
        split = list(sl["sample_ids"] if isinstance(sl, dict) else sl)
    checks = comparability(runs, labels, restrict=split)
    fails = strict_failures(checks)
    if a.strict and fails:
        print("STRICT: the runs are not comparable - " + ", ".join(labels), file=sys.stderr)
        for c in fails:
            print(f"  - {c['check']} ({c['status']}): " + "; ".join(f"{k}: {v}" for k, v in c["values"].items()), file=sys.stderr)
        print("Re-run in one environment with the same settings, or compare without --strict (diagnostic only).", file=sys.stderr)
        return 2
    common = set.intersection(*(set(r["rows"]) for r in runs))
    if split is not None:
        common &= set(split)
    common = sorted(common)
    L = [f"# Run comparison ({len(common)} common samples)", ""]
    if split is not None:
        L.append(f"* split: `{rel_to_bench(split_file)}` ({len(set(split))} samples); every run is restricted to it, run-level retrieval "
                 "diagnostics are left out")
    envs = {}
    for lab, r in zip(labels, runs):
        rt = r["meta"].get("runtime") or {}
        pk, pe = rt.get("packages") or {}, rt.get("python_env") or {}
        envs[lab] = (pk.get("transformers"), pk.get("torch"))
        where = f", env {pe.get('kind')} '{pe.get('name')}' {pe.get('prefix_hash')}" if pe else ""
        L.append(f"* **{lab}**: `{rel_to_bench(r['dir'])}` ({len(r['rows'])} samples; transformers {envs[lab][0]}, torch {envs[lab][1]}{where})")
    if len(set(envs.values())) > 1:
        L.append("* **WARNING: the runs were produced with different library versions** - greedy outputs can differ between versions; "
                 "re-run in one environment before reporting differences")
    if split is not None:
        for lab, r in zip(labels, runs):
            miss = len(set(split) - set(r["rows"]))
            if miss:
                L.append(f"* **WARNING: {lab} lacks {miss} split samples** - only the common samples are compared below")
    elif any(len(r["rows"]) != len(common) for r in runs):
        L.append("* note: runs differ in their samples - only the common samples are compared below")
    if a.strict:
        L.append(f"* strict mode: all {len(checks)} comparability checks passed")
    elif fails:
        L.append(f"* **WARNING: diagnostic comparison only** - {len(fails)} condition(s) differ or were not recorded "
                 "(see Comparability); `--strict` would refuse")

    # ---- comparability
    other = [c for c in checks if c["status"] != "same"]
    L += ["", "## Comparability", "", f"{len(checks) - len(other)} of {len(checks)} checks identical."
          + (" Differences and unrecorded fields:" if other else "")]
    if other:
        L += ["", "| check | status | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(runs)]
        for c in other:
            st = c["status"] + ("" if c["required"] or c["status"] == "differs" else " (optional)")
            L.append(f"| {c['check']} | {st} | " + " | ".join(c["values"][lab] for lab in labels) + " |")

    # ---- overall (recomputed on the common samples)
    L += ["", "## Overall (common samples, end-to-end)", "",
          "| run | L1 | L1 Clamps+Forceps merged | L2 | L3 strict | hierarchical exact | L3 Unknown | follows retrieved type | retrieval type / KB family hit |",
          "|---|---|---|---|---|---|---|---|---|"]
    for lab, r in zip(labels, runs):
        rows = [r["rows"][s] for s in common]
        l3 = [x for x in rows if x["l3_evaluable"]]
        rd = (r["metrics"].get("retrieval_diagnostics") or {}) if split is None else {}
        fol = rd.get("prediction_follows_group1_type")
        hit = rd.get("type_hit_group1")
        fh = rd.get("kb_family_hit_group1")
        L.append(f"| {lab} | {pct(sum(x['L1']['correct'] for x in rows), len(rows))} | {pct(sum(x['L1']['correct_merged'] for x in rows), len(rows))} | "
                 f"{pct(sum(x['L2']['correct'] for x in rows), len(rows))} | {pct(sum(bool(x['L3']['strict']) for x in l3), len(l3))} | "
                 f"{pct(sum(x['hierarchical_exact'] for x in rows), len(rows))} | {sum(x['L3']['unknown'] for x in rows)} | "
                 f"{pct(fol['n'], fol['of_valid']) if fol else '-'} | "
                 f"{(pct(hit['n'], hit['of_mappable']) + ' / ' + pct(fh['n'], fh['of_mappable'])) if hit and fh else (pct(hit['n'], hit['of_mappable']) if hit else '-')} |")

    # ---- paired differences against the first run
    if len(runs) >= 2 and common:
        A = runs[0]["rows"]
        clusters = [cluster_key(A[s], a.cluster) for s in common]
        n_cl = len(set(clusters))
        unit = {"duplicate_group": "duplicate_group (byte-identical image pairs resampled together, other samples alone)",
                "class": "GT class (all samples of a class resampled together; conservative)", "sample": "single samples"}[a.cluster]
        L += ["", f"## Paired differences vs {labels[0]} (common samples, end-to-end)", ""]
        L.append((f"Cluster bootstrap: unit {unit}, {n_cl} clusters from {len(common)} samples, {a.bootstrap} resamples, "
                  f"seed {a.seed}, 95% percentile CI." if a.bootstrap > 0 else "Bootstrap disabled (--bootstrap 0).")
                 + " McNemar: exact two-sided test on the discordant samples, at sample level (it ignores the clusters).")
        L += ["", f"| run | level | {labels[0]} | run | difference | 95% CI | only {labels[0]} / only run correct | McNemar p |",
              "|---|---|---|---|---|---|---|---|"]
        for lab, r in zip(labels[1:], runs[1:]):
            B = r["rows"]
            for lv, f in LEVELS:
                ra, rb = [bool(f(A[s])) for s in common], [bool(f(B[s])) for s in common]
                o_ref = sum(x and not y for x, y in zip(ra, rb))
                o_oth = sum(y and not x for x, y in zip(ra, rb))
                ci = "-"
                if a.bootstrap > 0:
                    bs = paired_bootstrap(ra, rb, clusters, a.bootstrap, a.seed)
                    ci = f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}]"
                diff = (sum(rb) - sum(ra)) / len(common)
                L.append(f"| {lab} | {lv} | {pct(sum(ra), len(common))} | {pct(sum(rb), len(common))} | {diff:+.3f} | {ci} | "
                         f"{o_ref} / {o_oth} | {mcnemar_exact(o_ref, o_oth):.3g} |")

    # ---- per GT family
    fams = defaultdict(list)
    for s in common:
        fams[runs[0]["rows"][s]["gt"]["L1"]].append(s)
    L += ["", "## Per ground-truth family (L1 correct / L2 correct)", "", "| GT family | n | " + " | ".join(labels) + " |",
          "|---|---|" + "---|" * len(runs)]
    for f in sorted(fams, key=lambda k: (-len(fams[k]), k)):
        ss = fams[f]
        cells = [f"{sum(r['rows'][s]['L1']['correct'] for s in ss)} / {sum(r['rows'][s]['L2']['correct'] for s in ss)}" for r in runs]
        L.append(f"| {f} | {len(ss)} | " + " | ".join(cells) + " |")

    # ---- transitions against the first run
    for lab, r in zip(labels[1:], runs[1:]):
        A, B = runs[0]["rows"], r["rows"]
        L += ["", f"## Transitions {labels[0]} -> {lab}", "", "| level | both correct | only " + labels[0] + " | only " + lab + " | both wrong |",
              "|---|---|---|---|---|"]
        for lv in ("L1", "L2"):
            c = defaultdict(int)
            for s in common:
                c[(A[s][lv]["correct"], B[s][lv]["correct"])] += 1
            L.append(f"| {lv} | {c[(True, True)]} | {c[(True, False)]} | {c[(False, True)]} | {c[(False, False)]} |")
    # ---- per sample
    if a.samples:
        L += ["", "## Per sample", ""]
        for s in common:
            g = runs[0]["rows"][s]["gt"]
            L.append(f"* `{s}` GT: {g['L1']} | {g['L2']} | {g['L3']}")
            for lab, r in zip(labels, runs):
                x = r["rows"][s]
                p = x["prediction"] or {}
                mark = ("L1" if x["L1"]["correct"] else "--") + ("L2" if x["L2"]["correct"] else "--")
                ret = [gr["type_name"] for gr in ((r["preds"].get(s) or {}).get("retrieval") or {}).get("groups", [])]
                L.append(f"  * {lab} [{mark}] {p.get('L1')} | {p.get('L2')} | {p.get('L3')}" + (f"  <- retrieved: {ret}" if ret else ""))
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        out = resolve_path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"written: {rel_to_bench(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
