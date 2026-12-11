#!/usr/bin/env python3
"""Build the SurgIR Experiment Registry (read-only scan of every checkout; no model is run).

  python scripts/build_experiment_registry.py                 # -> <repo>/reports/experiment_registry/
  python scripts/build_experiment_registry.py --out <dir>     # another output folder
  python scripts/build_experiment_registry.py --no-html       # skip index.html

Re-running is safe and deterministic: identical sources give byte-identical outputs. A previous build in the output folder
is used for the incremental comparison (NEW / UNCHANGED / CHANGED sources, changed values, carried-over records).
See docs/experiment_result_schema.md for the summary format new phases should write.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.experiment_registry import build as B  # noqa: E402
from surgir_bench.experiment_registry import dashboard, reports_md  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "experiment_registry")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--final-summary", type=Path, default=REPO / "reports" / "experiment_registry_final_summary.md")
    a = ap.parse_args()
    res = B.build(a.out, REPO)
    summ = B.write_outputs(res, a.out)
    reports_md.write_all(res, summ, a.out)
    if a.final_summary:
        a.final_summary.write_text(reports_md.final_summary_md(res, summ, a.out, REPO).rstrip() + "\n")
    if not a.no_html:
        dashboard.write(a.out)
    print(json.dumps({k: summ[k] for k in ("n_evaluation_records", "n_unique_evaluations_after_dedup", "n_independent_runs",
                                          "n_phases", "n_conflicts", "n_validation_errors", "n_source_hash_mismatches")}, indent=1))
    return 1 if summ["n_validation_errors"] or summ["n_source_hash_mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
