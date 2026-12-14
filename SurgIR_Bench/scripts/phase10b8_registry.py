#!/usr/bin/env python3
"""Phase 10B.8 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b8_registry_summary.json.

  python scripts/phase10b8_registry.py --results-commit <sha>
RETROSPECTIVE DIAGNOSTIC records only (no new model output): the family-oracle rows of the 10B.7 methods, the within-family rows of the
D02 branches, the D03 hierarchical probe, per split (dev_v2 / test_v2). Not leaderboard-eligible.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path, sha256_file  # noqa: E402

WT = "wt:phase10b8-hierarchical-discrimination:SurgIR_Bench/"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-commit", required=True)
    a = ap.parse_args()
    cfg = load_yaml(resolve_path("configs/phase10b8.yaml"))
    recs = []
    for split in ("dev", "test"):
        f = resolve_path(f"reports/phase10b8_{split}.json")
        R = read_json(f)
        sp = cfg["splits"][split]
        base = {"status": "COMPLETED", "run_date": "2026-12-14", "git_branch": "research/phase10b8-hierarchical-discrimination", "git_commit": a.results_commit,
                "experiment_role": "DIAGNOSTIC", "training_free": True, "model_frozen": True, "uses_task_labels": False, "uses_llm": False,
                "uses_external_kb": True, "kb_version": "KB v1 + FineG KB v1", "dataset": "UFG-SIC", "dataset_group": f"{split}_v2", "split": split,
                "split_version": "v2_seed42", "sample_manifest": sp["path"], "sample_manifest_hash": sp.get("sha256"), "subset_name": "all",
                "n_records": R["n_records"], "n_unique_images": R["n_unique_topcam_images"], "input_view": "TOPCAM_ONLY", "is_strict_single_view": True,
                "n_input_images": 1, "candidate_space": "KB94", "n_candidate_types": 94, "n_reference_images": 373, "metric_unit": "fraction (0-1)",
                "metric_level": "RECORD", "metric_type_basis": "EVAL_TYPE", "is_oracle": False, "evaluation_taxonomy_version": "bp1_taxonomy_v1",
                "protocol_file": "SurgIR_Bench/docs/phase10b8_protocol.md", "config_file": "SurgIR_Bench/configs/phase10b8.yaml",
                "report_file": "reports/phase10b8_final_summary.md", "evaluation_file": WT + f"reports/phase10b8_{split}.json",
                "source_file": WT + f"reports/phase10b8_{split}.json", "source_sha256": sha256_file(f), "verification_status": "VERIFIED_ARTIFACT",
                "leaderboard_eligible": False, "leaderboard_exclusion_reason": "retrospective diagnostic on used dev / test data (no new model output)",
                "uses_precomputed_cache": True, "llm_api_calls": 0, "hardware": "Mac (analysis only)"}
        for n, v in R["d01"].items():
            recs.append({**base, "original_method_id": f"D01-{n}@{split}", "canonical_method_name": f"Phase 10B.8 family oracle of 10B.7 {n}",
                         "method_family": "family-conditioned oracle (diagnostic)", "is_oracle": True, "experiment_role": "ORACLE",
                         "method_description": "frozen 10B.7 ranking filtered to the GT L1 family (GT-conditioned; not deployable)",
                         "evaluation_protocol": "protocol section 3 (D01)", "source_line_or_json_key": f"d01.{n}",
                         "l1_accuracy": v["L1"], "l2_accuracy": v["family_conditioned_L2"],
                         "extra_metrics": {"original_L2": v["L2"], "oracle_gain": v["oracle_gain"]["diff"], "oracle_gain_ci95": v["oracle_gain"]["ci95"],
                                           "cross_family_errors": v["cross_family_errors"], "same_family_errors": v["same_family_errors"],
                                           "L2_given_L1_correct": v["L2_given_L1_correct"]},
                         "notes": "GT-family-conditioned oracle of a fixed ranker; not a deployable method or a general upper bound"})
        for b, v in R["d02"]["branches"].items():
            x = v["all"]
            recs.append({**base, "original_method_id": f"D02-{b}@{split}", "canonical_method_name": f"Phase 10B.8 within-family discrimination: {b}",
                         "method_family": "within-family discrimination (diagnostic)", "method_description": f"branch {b} restricted to GT + same-family negatives",
                         "evaluation_protocol": "protocol section 4 (D02), scope 1 (all same-family candidates)", "source_line_or_json_key": f"d02.branches.{b}",
                         "extra_metrics": {"win_same_family": x["win_same"], "win_cross_family": x["win_cross"], "win_strongest_same": x["win_strongest_same"],
                                           "family_mrr": x["family_mrr"], "family_top1": x["top1"], "family_top3": x["top3"], "family_top5": x["top5"],
                                           "family_top1_minus_f_t02": v["top1_vs_f_t02_all"].get("diff"), "family_top1_minus_f_t02_ci95": v["top1_vs_f_t02_all"].get("ci95"),
                                           "top10_scope_family_top1": v["top10"]["top1"], "top10_scope_records": v["top10"]["n_records"]},
                         "notes": "uses the GT family to define the candidate set (diagnostic)"})
        p = R["d03"]["probe"]
        recs.append({**base, "original_method_id": f"D03-probe@{split}", "canonical_method_name": "Phase 10B.8 hierarchical probe: F-T02 inside the C10-predicted family",
                     "method_family": "hierarchical probe (exploratory)", "experiment_role": "DIAGNOSTIC",
                     "method_description": "F-T02 ranking filtered to the L1 family of C10's top-1 (no filter when unknown); no gate / threshold search",
                     "evaluation_protocol": "protocol section 5 (D03); exploratory on used data", "source_line_or_json_key": "d03.probe",
                     "l2_accuracy": p["L2"], "comparison_baseline_id": "C07", "l2_ci_low": p["probe_minus_F-T02"]["ci95"][0], "l2_ci_high": p["probe_minus_F-T02"]["ci95"][1],
                     "p_value": p["probe_minus_F-T02"]["p"], "corrected": p["rescued"], "corrupted": p["correct_excluded_by_wrong_family"],
                     "net_correction": p["rescued"] - p["correct_excluded_by_wrong_family"],
                     "extra_metrics": {"F-T02_L2": p["F-T02_L2"], "gt_family_oracle_L2": p["F-T02_gt_family_oracle_L2"], "diff": p["probe_minus_F-T02"]["diff"]},
                     "notes": "not a confirmatory algorithm; test_v2 already used"})
    K = read_json(resolve_path("reports/phase10b8_knowledge.json"))
    out = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B8", "order": 41, "label": "Phase 10B.8 hierarchical discrimination bottleneck analysis (retrospective diagnostic)",
                     "branch": "research/phase10b8-hierarchical-discrimination", "results_commit": a.results_commit, "date": "2026-12-14",
                     "protocol": "SurgIR_Bench/docs/phase10b8_protocol.md", "report": "reports/phase10b8_final_summary.md", "config": "SurgIR_Bench/configs/phase10b8.yaml",
                     "hypothesis": "the bottleneck has moved to within-family fine-grained discrimination (not candidate recall or localization)",
                     "modules": "D01 family oracle, D02 within-family discrimination, D03 family probe, D04 candidate complementarity, D05 confusion / KB analysis",
                     "outcome": ("test: F-T02 0.382 -> 0.434 under the GT family; best within-family top-1 0.434 (F-T02) < 0.70; C10-family probe +2.9 pp; "
                                 f"only {K['pairs_with_observable_differences']} / {K['pairs_total']} focus confusion pairs have a usable observable KB difference"),
                     "decision": "no new hierarchical method (rule); prioritise a new fine-grained visual representation over more RRF branches; owner decides",
                     "kept": "diagnostic findings", "dropped": "further retrieval / fusion branches"},
           "records": recs}
    pth = Path(__file__).resolve().parents[2] / "reports" / "phase10b8_registry_summary.json"
    pth.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(pth, len(recs), "records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
