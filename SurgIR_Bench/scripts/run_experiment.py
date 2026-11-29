#!/usr/bin/env python3
"""Run an E1 zero-shot experiment (inference + evaluation).

  python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --smoke
  python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --limit 30 --seed 42
  python scripts/run_experiment.py --config configs/e1_closed_vlm_api.server.yaml --limit 1
  python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml            # full benchmark
  python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --resume
  python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --overlay configs/decoding/thinking_local_qwen.yaml

By default an existing run with an identical configuration and sample list is continued (finished
samples are never re-sent); --new-run forces a fresh run directory.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import rel_to_bench, resolve_path  # noqa: E402
from surgir_bench.runner import Runner, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="experiment YAML (e.g. configs/e1_qwen35_9b_local.server.yaml)")
    sel = ap.add_argument_group("sample selection")
    sel.add_argument("--sample-id", action="append", help="sample id(s); repeatable or comma-separated")
    sel.add_argument("--tray", nargs="+", choices=["eye", "major", "minor"])
    sel.add_argument("--class-name", nargs="+", help="class folder name(s), case-insensitive, e.g. 'SCISSORS METZ CURVED 7'")
    sel.add_argument("--limit", type=int, help="max samples (seeded round-robin over trays and class folders)")
    sel.add_argument("--seed", type=int, help="selection / generation seed (default: experiment.seed)")
    sel.add_argument("--sample-list", help="JSON file with sample_ids (e.g. sample_list.json of an earlier run)")
    sel.add_argument("--smoke", action="store_true", help="the confirmed Metzenbaum smoke sample (minor, SCISSORS METZ CURVED 7, pair 09)")
    ov = ap.add_argument_group("overrides")
    ov.add_argument("--dataset-root")
    ov.add_argument("--benchmark-root")
    ov.add_argument("--model-path")
    ov.add_argument("--model-name")
    ov.add_argument("--output-dir", help="results root (default: output.root, i.e. results/)")
    ov.add_argument("--overlay", dest="overlays", action="append", metavar="YAML",
                    help="merge a partial config on top of --config (repeatable), e.g. configs/decoding/thinking_local_qwen.yaml")
    ov.add_argument("--set", dest="sets", action="append", metavar="KEY=VALUE",
                    help="override any config value, e.g. --set fineg.top_m=3 --set fineg.augmentation=description_only")
    rn = ap.add_argument_group("run control")
    rn.add_argument("--resume", action="store_true", help="continue the latest run (must match model/prompt/benchmark/generation/method)")
    rn.add_argument("--run-id", help="continue this specific run id")
    rn.add_argument("--new-run", action="store_true", help="start a fresh run even if an identical one exists")
    rn.add_argument("--yes", action="store_true", help="confirm API runs above run.api_confirm_threshold samples (cost authorised)")
    rn.add_argument("--no-eval", action="store_true", help="skip evaluation after inference")
    a = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("surgir_bench").setLevel(logging.INFO)
    cfg_path = resolve_path(a.config)
    if not cfg_path.is_file():
        print(f"config not found: {cfg_path}", file=sys.stderr)
        return 1
    cfg = load_config(cfg_path, {"dataset_root": a.dataset_root, "benchmark_root": a.benchmark_root, "model_path": a.model_path,
                                 "model_name": a.model_name, "output_dir": a.output_dir, "seed": a.seed}, a.sets, a.overlays)
    runner = Runner(cfg, a)
    runner.prepare()
    run_dir = runner.run()
    if not a.no_eval and cfg["evaluation"].get("run_after_inference", True):
        from surgir_bench.evaluation.evaluate import evaluate_run      # GT is loaded only here, after inference
        m = evaluate_run(run_dir, resolve_path(cfg["dataset"]["benchmark_root"]), resolve_path(cfg["evaluation"]["aliases"]))
        print(f"report  : {rel_to_bench(run_dir / 'report.md')}")
        o = m["overall"]
        print(f"L1 {o['L1_accuracy']['e2e']}  L2 {o['L2_accuracy']['e2e']}  L3 strict {o['L3_strict_accuracy']['e2e']}  "
              f"HEM {o['hierarchical_exact_match']['e2e']}  (end-to-end; denominators in metrics.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
