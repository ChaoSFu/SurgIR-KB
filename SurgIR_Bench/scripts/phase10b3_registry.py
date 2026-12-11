#!/usr/bin/env python3
"""Phase 10B.3 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b3_registry_summary.json.

  python scripts/phase10b3_registry.py --results-commit <sha>
Pairwise mechanism arms are DIAGNOSTIC records (win rates in extra_metrics, L2 fields null: they are not recognition
accuracies); the final-recognition arms are GATE_NOT_PASSED records with null metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, resolve_path, sha256_file  # noqa: E402

DESC = {"M00": "whole R03 ROI pooled vs P00 references (= R03 ROI Global)", "M01": "fixed grid regions (mask bbox, 3 intervals), mean delta",
        "M02": "PCA axial regions END_A / CENTER / END_B, mean delta", "M03": "uniform semantic parts (working end / central / handle), mean delta",
        "M04": "fixed working end", "M05": "random available semantic part (exact expectation)", "M06": "knowledge-guided semantic part (KB v1)",
        "M03-S00": "M03 with frozen S00 token matching (pre-registered control)", "M04-S00": "M04 with frozen S00 token matching (pre-registered control)"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-commit", required=True)
    a = ap.parse_args()
    E = read_json(resolve_path("reports/phase10b3_eval.json"))
    man = read_json(resolve_path("retrieval/phase10b3_dev_v2/evidence/manifest.json"))
    common = {"status": "COMPLETED", "dataset": "UFG-SIC", "dataset_group": "dev_v2", "split": "dev", "split_version": "v2_seed42",
              "sample_manifest": "SurgIR_Bench/benchmark/splits/dev_v2_seed42.json",
              "sample_manifest_hash": sha256_file(resolve_path("benchmark/splits/dev_v2_seed42.json")),
              "n_records": 124, "n_unique_images": 94, "input_view": "TOPCAM_ONLY", "is_strict_single_view": True, "n_input_images": 1,
              "global_i2i_view": "TopCam", "global_i2t_view": "TopCam", "local_matching_view": "TopCam", "candidate_generation_view": "TopCam",
              "inference_input_view": "TopCam", "training_regime": "TRAINING_FREE", "training_free": True, "uses_task_labels": False,
              "uses_vlm": False, "uses_llm": False, "uses_external_kb": True, "kb_version": "KB v1 + FineG KB v1", "kb_fingerprint": "7ffc2306…",
              "n_reference_images": 373, "candidate_space": "KB94", "n_candidate_types": 94, "candidate_top_k": 10, "candidate_generator": "F-T02 (TopCam)",
              "evaluation_taxonomy_version": "bp1_taxonomy_v1", "image_encoder": "google/siglip2-base-patch16-384",
              "image_encoder_revision": "f775b65a79762255128c981547af89addcfe0f88", "query_roi_method": "R03 gfg_v2 + PCA axial parts",
              "reference_roi_method": "fgp_v2 + PCA axial parts", "metric_unit": "fraction (0-1)",
              "evaluation_file": "wt:phase10b3-knowledge-guided-evidence:SurgIR_Bench/reports/phase10b3_eval.json",
              "config_file": "SurgIR_Bench/configs/phase10b3.yaml", "protocol_file": "SurgIR_Bench/docs/phase10b3_protocol.md",
              "report_file": "reports/phase10b3_final_summary.md", "git_branch": "research/phase10b3-knowledge-guided-evidence",
              "git_commit": a.results_commit, "run_date": "2026-12-11", "hardware": "Mac MPS"}
    recs = []
    for m, d in DESC.items():
        t = E["tables"]["S1_all_own_coverage"]
        x = {k: t[k][m]["unique"] for k in ("gt_vs_other", "gt_vs_wrong_top1", "same_family")}
        recs.append({**common, "original_method_id": f"{m}@top", "canonical_method_name": f"KDVER pairwise {m}", "method_family": "local part matching (pairwise mechanism)",
                     "method_description": d, "experiment_role": "BASELINE" if m == "M00" else "DIAGNOSTIC", "metric_level": "UNIQUE_IMAGE",
                     "metric_type_basis": "EVAL_TYPE", "evaluation_protocol": "pairwise GT-vs-candidate win rate inside the F-T02 Top-10 (phase10b3)",
                     "evaluation_mode": "RANKING", "l2_accuracy": None, "local_patch_matching": "S00" if m.endswith("S00") else "pooled cosine, max over references",
                     "extra_metrics": {"pairwise_win_gt_vs_other": x["gt_vs_other"]["win"], "pairwise_win_gt_vs_wrong_top1": x["gt_vs_wrong_top1"]["win"],
                                       "pairwise_win_same_family": x["same_family"]["win"], "units_images": x["gt_vs_other"]["units"],
                                       "pairs": x["gt_vs_other"]["pairs"], "coverage_gt_pairs": E["coverage"].get(m)},
                     "prediction_file": "wt:phase10b3-knowledge-guided-evidence:SurgIR_Bench/retrieval/phase10b3_dev_v2/evidence/pairs.jsonl",
                     "prediction_sha256": man["pairs_sha256"], "verification_status": "VERIFIED_ARTIFACT", "leaderboard_eligible": False,
                     "leaderboard_exclusion_reason": "pairwise mechanism metric on a subset, not a recognition accuracy",
                     "source_line_or_json_key": f"tables.S1_all_own_coverage.*.{m}.unique"})
    for arm, d in (("FT02+UniformParts", "F-T02 + uniform semantic part ranking, RRF k=60"), ("FT02+WorkingEnd", "F-T02 + working-end part ranking, RRF k=60"),
                   ("FT02+KnowledgeParts", "F-T02 + knowledge-guided part ranking, RRF k=60")):
        recs.append({**common, "original_method_id": f"{arm}@top", "canonical_method_name": f"KDVER {arm}", "method_family": "global-local fusion",
                     "method_description": d, "experiment_role": "MAIN_METHOD", "status": "GATE_NOT_PASSED", "verification_status": "GATE_NOT_PASSED",
                     "l1_accuracy": None, "l2_accuracy": None, "l2_macro_f1": None, "mrr": None, "metric_level": "RECORD", "metric_type_basis": "EVAL_TYPE",
                     "fusion_method": "top-10 RRF", "rrf_k": 60, "leaderboard_eligible": False,
                     "notes": "not executed: the pre-registered evidence gate failed (protocol section 8)"})
    out = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B3", "order": 36, "label": "Phase 10B.3 KDVER: knowledge-guided discriminative visual evidence retrieval",
                     "branch": "research/phase10b3-knowledge-guided-evidence", "results_commit": a.results_commit, "date": "2026-12-11",
                     "protocol": "SurgIR_Bench/docs/phase10b3_protocol.md", "report": "reports/phase10b3_final_summary.md", "config": "SurgIR_Bench/configs/phase10b3.yaml",
                     "hypothesis": "knowledge-guided part selection beats knowledge-free part selection at equal model, candidates, references and region budget",
                     "modules": "KB v1 attribute index and pairwise differences; PCA axial parts with SigLIP2 roles; contrastive part matching; M00-M06",
                     "outcome": "KB v1 differences only at the working end (selection = fixed working end); feasibility 0/20 images; part matching far below whole ROI",
                     "decision": E["decision"], "kept": "KB attribute index / audit, part review page", "dropped": "knowledge-guided fusion, part-level pooled / S00 matching"},
           "records": recs}
    p = Path(__file__).resolve().parents[2] / "reports" / "phase10b3_registry_summary.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(p, len(recs), "records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
