#!/usr/bin/env python3
"""Phase 10B.5 Stage-1 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b5_registry_summary.json.

  python scripts/phase10b5_registry.py --results-commit <sha>
All records are DIAGNOSTIC. Stage 0 did not reach the pre-registered minimum (GATE_NOT_PASSED), so the V00-V07 pairwise win
rates are descriptive (no interval) and no decision is taken. Recognition accuracy fields stay null (pairwise evidence only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path, sha256_file  # noqa: E402

WT = "wt:phase10b5-vlm-evidence-retrieval:SurgIR_Bench/"
D = "retrieval/phase10b5_dev_v2"
ROI = {"V00": "full image", "V01": "R03 ROI (10B.1, safe box)", "V02": "Qwen3.5-9B instrument box (10B.4, parser P2)",
       "V03": "Qwen3.5-9B working-end box (10B.4, parser P2)", "V04": "human-reviewed instrument box (AI pre-annotation + review)",
       "V05": "human-reviewed working-end box (AI pre-annotation + review)", "V06": "R03 ROI + Qwen working end (equal-weight cosines)",
       "V07": "R03 ROI + human-reviewed working end (equal-weight cosines)"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-commit", required=True)
    a = ap.parse_args()
    cfg = load_yaml(resolve_path("configs/phase10b5.yaml"))
    f0, fe, fl = (resolve_path(f"reports/phase10b5_{n}.json") for n in ("stage0", "eval", "localization_diagnosis"))
    S0, E, L = read_json(f0), read_json(fe), read_json(fl)
    sc = read_json(resolve_path(f"{D}/scores.json"))
    base = {"status": "COMPLETED", "run_date": "2026-12-13", "git_branch": "research/phase10b5-vlm-evidence-retrieval", "git_commit": a.results_commit,
            "experiment_role": "DIAGNOSTIC", "training_free": True, "training_regime": "TRAINING_FREE", "model_frozen": True, "uses_task_labels": False,
            "uses_llm": False, "uses_external_kb": True, "kb_version": "KB v1 + FineG KB v1", "kb_fingerprint": "7ffc2306…",
            "dataset": "UFG-SIC dev_v2 TopCam + FineG KB v1 references", "dataset_group": "dev_v2", "split": "dev", "split_version": "v2_seed42",
            "subset_name": "Phase 10B.4 pilot (30 TopCam queries, 30 references)", "sample_manifest": "retrieval/phase10b4_dev_v2/pilot/manifest.json (local)",
            "sample_manifest_hash": sha256_file(resolve_path(cfg["inputs"]["pilot_manifest"]["path"])), "input_view": "TOPCAM_ONLY",
            "is_strict_single_view": True, "n_input_images": 1, "inference_input_view": "TopCam", "metric_unit": "fraction (0-1)",
            "metric_level": "UNIQUE_IMAGE", "metric_type_basis": "EVAL_TYPE", "is_oracle": False, "leaderboard_eligible": False,
            "protocol_file": "SurgIR_Bench/docs/phase10b5_protocol.md", "config_file": "SurgIR_Bench/configs/phase10b5.yaml",
            "verification_status": "VERIFIED_ARTIFACT", "image_encoder": "google/siglip2-base-patch16-384",
            "image_encoder_revision": "f775b65a79762255128c981547af89addcfe0f88", "hardware": "Mac MPS", "llm_api_calls": 0,
            "candidate_space": "TOPK_CANDIDATES", "candidate_top_k": 10, "candidate_generator": "F-T02 (TopCam, frozen B04 ranking)",
            "evaluation_taxonomy_version": "bp1_taxonomy_v1", "n_reference_images": 30, "reference_rotation": "0 / 90 / 180 / 270, max",
            "reference_aggregation": "max over the type's pilot references x angles"}
    recs = []
    m0 = S0["min_sample"]
    recs.append({**base, "original_method_id": "STAGE0-FEASIBILITY", "canonical_method_name": "Phase 10B.5 Stage-0 evidence feasibility audit",
                 "method_family": "evidence feasibility audit", "status": "GATE_NOT_PASSED", "verification_status": "GATE_NOT_PASSED",
                 "method_description": "coverage of GT and frozen Top-10 candidates by the 30 pilot references; pre-registered minimum 20 unique queries",
                 "n_records": S0["C"]["pairs"], "n_unique_images": S0["C"]["unique_images"],
                 "evaluation_protocol": "protocol section 2 (pair rules, minimum evaluable sample fixed before any count)",
                 "evaluation_file": WT + "reports/phase10b5_stage0.json", "source_file": WT + "reports/phase10b5_stage0.json", "source_sha256": sha256_file(f0),
                 "source_line_or_json_key": "C / min_sample / needed_references",
                 "extra_metrics": {k: S0[k] for k in ("queries_gt_has_pilot_reference", "queries_gt_in_top10", "queries_gt_in_top10_and_gt_rep_has_pilot_reference",
                                                      "queries_top1_correct")}
                 | {"C_pairs": S0["C"]["pairs"], "C_unique_images": S0["C"]["unique_images"], "C_same_family_images": S0["C_same_family"]["unique_images"],
                    "C_wrong_top1_images": S0["C_wrong_top1"]["unique_images"], "pilot_kb_types": S0["references"]["pilot_kb_types"],
                    "min_images": m0["primary_min_images"], "needed_types_min": S0["needed_references"]["c_smallest_to_reach_min"]["kb_types"],
                    "needed_types_gt_plus_wrong": S0["needed_references"]["a_gt_plus_best_ranked_wrong"]["kb_types"],
                    "needed_types_full_top10": S0["needed_references"]["b_full_top10"]["kb_types"]},
                 "leaderboard_exclusion_reason": "feasibility audit", "notes": "18 < 20 evaluable unique queries: Stage 1 INCONCLUSIVE"})
    for kind in ("query", "reference"):
        s = L["subsets"][kind]
        g = s["all"]["G03-P2"]
        recs.append({**base, "original_method_id": f"LOCDIAG-G03-P2@pilot-{kind}", "canonical_method_name": "Qwen3.5-9B generic part grounding, localization diagnosis",
                     "method_family": "zero-shot VLM grounding (diagnosis)", "uses_vlm": True, "training_regime": "ZERO_SHOT", "vlm_model": "Qwen3.5-9B (local snapshot)",
                     "uses_precomputed_cache": True, "timing_notes": "Qwen boxes reused from Phase 10B.4; no new call",
                     "method_description": "coverage / precision / area ratio of the Qwen boxes against the human-reviewed boxes",
                     "dataset_group": "dev_v2" if kind == "query" else "fineg_kb_v1_references", "split": "dev" if kind == "query" else "external",
                     "input_view": "TOPCAM_ONLY" if kind == "query" else "SINGLE_IMAGE", "n_records": s["all"]["n"], "n_unique_images": s["all"]["n"],
                     "candidate_space": None, "candidate_top_k": None, "candidate_generator": None, "metric_type_basis": "NONE",
                     "evaluation_protocol": "protocol section 3 against AI pre-annotation + human review (not independent expert GT)",
                     "evaluation_file": WT + "reports/phase10b5_localization_diagnosis.json", "source_file": WT + "reports/phase10b5_localization_diagnosis.json",
                     "source_sha256": sha256_file(fl), "source_line_or_json_key": f"subsets.{kind}",
                     "extra_metrics": {**{f"working_end_{k}": v for k, v in g["working_end"].items()}, "confusion": g["confusion"]["rate"],
                                       "joint_present_working_end_success": s["joint_present"]["G03-P2"]["working_end"]["success_iou50"],
                                       "joint_not_applicable_working_end_success": s["joint_not_applicable"]["G03-P2"]["working_end"]["success_iou50"],
                                       "joint_not_applicable_working_end_area_ratio_median": s["joint_not_applicable"]["G03-P2"]["working_end"]["area_ratio_median"]},
                     "leaderboard_exclusion_reason": "diagnostic localization", "notes": "explains the visual matching; no gate or decision"})
    cmn = E["common"]
    for m, roi in ROI.items():
        qwen = m in ("V02", "V03", "V06")
        extra = {f"{mn}_win": cmn[mn][m]["win"] for mn in cmn} | {f"{mn}_units": cmn[mn][m]["units"] for mn in cmn} | {"coverage": E["coverage"][m]}
        for c, v in E["primary"].items():
            if c.startswith(m + "-vs-"):
                extra.update({f"{c}_diff": v["diff"], f"{c}_corrected": v["corrected"], f"{c}_corrupted": v["corrupted"]})
        vf = E["vs_f_t02_rank"][m]
        extra.update({"vs_f_t02_rank_corrected": vf["corrected"], "vs_f_t02_rank_corrupted": vf["corrupted"]})
        recs.append({**base, "original_method_id": f"{m}@pilot-common18", "canonical_method_name": f"Phase 10B.5 {m}: {roi}",
                     "method_family": "pairwise visual evidence (pooled SigLIP2)", "method_description": f"{roi} on both sides; pooled cosine, max over pilot references x 4 angles",
                     "uses_vlm": qwen, "training_regime": "ZERO_SHOT" if qwen else "TRAINING_FREE", "vlm_model": "Qwen3.5-9B (local snapshot)" if qwen else None,
                     "uses_precomputed_cache": True, "timing_notes": "Qwen boxes reused from Phase 10B.4; no new call" if qwen else None,
                     "query_roi_method": roi, "reference_roi_method": roi, "fusion_method": "equal-weight mean of raw cosines" if m in ("V06", "V07") else None,
                     "input_resolution": "box crop, plain resize to 384x384", "n_records": E["C_pairs"], "n_unique_images": E["C_units"],
                     "evaluation_protocol": "GT-vs-other pairwise win rate on the common subset C (protocol section 5); DESCRIPTIVE ONLY: Stage-0 minimum not met, no interval",
                     "comparison_baseline_id": None, "evaluation_file": WT + "reports/phase10b5_eval.json", "source_file": WT + "reports/phase10b5_eval.json",
                     "source_sha256": sha256_file(fe), "source_line_or_json_key": f"common.*.{m} / primary / vs_f_t02_rank.{m}",
                     "prediction_file": WT + f"{D}/scores.json", "prediction_sha256": sha256_file(resolve_path(f"{D}/scores.json")),
                     "extra_metrics": extra, "leaderboard_exclusion_reason": "diagnostic pairwise evidence on 18 already-used dev queries",
                     "notes": ("human-assisted regions (AI pre-annotation + human review), not an oracle upper bound; " if m in ("V04", "V05", "V07") else "")
                     + "descriptive only (18 < 20 pre-registered unique queries)"})
    out = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B5", "order": 38, "label": "Phase 10B.5 VLM-grounded visual evidence retrieval (Stage 1)",
                     "branch": "research/phase10b5-vlm-evidence-retrieval", "results_commit": a.results_commit, "date": "2026-12-13",
                     "protocol": "SurgIR_Bench/docs/phase10b5_protocol.md", "report": "reports/phase10b5_final_summary.md", "config": "SurgIR_Bench/configs/phase10b5.yaml",
                     "hypothesis": "imperfect Qwen instrument / working-end localization improves fine-grained SigLIP2 pairwise discrimination",
                     "modules": "V00-V07 region arms on the 60 Phase 10B.4 pilot images; Stage-0 feasibility audit; localization diagnosis",
                     "outcome": (f"Stage 0: {S0['C']['unique_images']} evaluable queries ({S0['C']['pairs']} pairs) < 20; descriptive: working-end-only crops "
                                 f"near chance (V03 {cmn['gt_vs_other']['V03']['win']}, V05 {cmn['gt_vs_other']['V05']['win']}), human working end below "
                                 f"human instrument ({E['primary']['V05-vs-V04']['diff']}), no complement to R03 (V06 {E['primary']['V06-vs-V01']['diff']}, "
                                 f"V07 {E['primary']['V07-vs-V01']['diff']})"),
                     "decision": "INCONCLUSIVE (pre-registered minimum sample not met); descriptive direction: no benefit from part localization",
                     "kept": "Stage-0 audit, localization diagnosis, case page", "dropped": "none (no decision taken)"},
           "records": recs}
    p = Path(__file__).resolve().parents[2] / "reports" / "phase10b5_registry_summary.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(p, len(recs), "records", "| scores sha", sc["features_sha256"][:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
