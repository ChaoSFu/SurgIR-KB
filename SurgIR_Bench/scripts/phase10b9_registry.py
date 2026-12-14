#!/usr/bin/env python3
"""Phase 10B.9 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b9_registry_summary.json.

  python scripts/phase10b9_registry.py --results-commit <sha>
AUDIT / RETROSPECTIVE DIAGNOSTIC records only (no new model output, not leaderboard-eligible): the Stage B reference-matching rows
(A00 / A04 per split), the Stage A reference audit, the Stage C preprocessing audit and the Stage E data audit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10b9_common as K  # noqa: E402
from surgir_bench.common import read_json, resolve_path, sha256_file  # noqa: E402

WT = "wt:phase10b9-reference-quality-audit:SurgIR_Bench/"


def base(a, cfg: dict, split: str | None, src: str, report: str) -> dict:
    sp = cfg["splits"].get(split or "", {})
    f = resolve_path(src)
    return {"status": "COMPLETED", "run_date": "2026-12-14", "git_branch": "research/phase10b9-reference-quality-audit", "git_commit": a.results_commit,
            "experiment_role": "DIAGNOSTIC", "training_free": True, "model_frozen": True, "uses_task_labels": False, "uses_llm": False,
            "uses_external_kb": True, "kb_version": "KB v1 + FineG KB v1", "dataset": "UFG-SIC", "dataset_group": f"{split}_v2" if split else "reference_kb",
            "split": split or "none", "split_version": "v2_seed42", "sample_manifest": sp.get("path"), "sample_manifest_hash": sp.get("sha256"),
            "subset_name": "all", "input_view": "TOPCAM_ONLY", "is_strict_single_view": True, "n_input_images": 1, "candidate_space": "KB94",
            "n_candidate_types": 94, "n_reference_images": 373, "metric_unit": "fraction (0-1)", "metric_level": "UNIQUE_IMAGE", "metric_type_basis": "EVAL_TYPE",
            "is_oracle": False, "evaluation_taxonomy_version": "bp1_taxonomy_v1", "protocol_file": "SurgIR_Bench/docs/phase10b9_protocol.md",
            "config_file": "SurgIR_Bench/configs/phase10b9.yaml", "report_file": report, "evaluation_file": WT + src, "source_file": WT + src,
            "source_sha256": sha256_file(f), "verification_status": "VERIFIED_ARTIFACT", "leaderboard_eligible": False,
            "leaderboard_exclusion_reason": "audit / retrospective diagnostic (no new model output)", "uses_precomputed_cache": True,
            "llm_api_calls": 0, "hardware": "Mac (analysis only)"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-commit", required=True)
    a = ap.parse_args()
    cfg = K.cfg()
    recs = []
    for split in ("dev", "test"):
        src = f"reports/phase10b9_matching_{split}.json"
        M = read_json(resolve_path(src))
        for br, v in M["branches"].items():
            n = v["top1_correct_units"] + v["error_units"]
            dep = v["single_ref_dependent_top1"]
            recs.append({**base(a, cfg, split, src, "reports/phase10b9_reference_matching_diagnosis.md"),
                         "n_records": M["n_records"], "n_unique_images": M["n_images"],
                         "original_method_id": f"B-{br}@{split}", "canonical_method_name": f"Phase 10B.9 reference-matching diagnosis of 10B.7 {br}",
                         "method_family": "reference-level matching diagnosis", "method_description":
                         f"winning reference per query and type from cached SigLIP2 features ({br}; max over rotations and references)",
                         "evaluation_protocol": "protocol section 3 (Stage B)", "source_line_or_json_key": f"branches.{br}",
                         "l2_accuracy": round(v["top1_correct_units"] / n, 4),
                         "extra_metrics": {"units": n, "error_units": v["error_units"], "distinct_error_winners": v["distinct_error_winners"],
                                           "error_share_top10_refs": v["error_share_top10_refs"], "top_error_ref": v["error_refs_top"][0]["rid"],
                                           "top_error_ref_wins": v["error_refs_top"][0]["error_wins"],
                                           "single_ref_dependent_share": round(dep["all"] / dep["n_all"], 4),
                                           "types_dominant_ref_ge_0_8": v["dominance"]["types_max_share_ge_0.8"],
                                           "square_winner_share": round(sum(1 for u in v["units"] if u["winner"] in SQUARE) / len(v["units"]), 4),
                                           "stage0_consistent": v["stage0"]["consistent"]},
                         "notes": "L2 is per unique (image, GT) unit and equals the 10B.7 branch; retrospective on test; detail-reference share pending the human review"})
    A = read_json(resolve_path("reports/phase10b9_reference_audit.json"))
    recs.append({**base(a, cfg, None, "reports/phase10b9_reference_audit.json", "reports/phase10b9_reference_provenance_audit.md"),
                 "n_records": A["n_references"], "n_unique_images": A["n_references"], "metric_level": "UNIQUE_IMAGE", "metric_type_basis": "KB_TYPE",
                 "original_method_id": "A-reference-audit", "canonical_method_name": "Phase 10B.9 reference provenance and duplicate audit",
                 "method_family": "reference audit", "method_description": "provenance trace, rule-based check items, duplicate tiers (revision R1)",
                 "evaluation_protocol": "protocol section 2 (Stage A) + revision R1", "source_line_or_json_key": "summary",
                 "extra_metrics": {"flag_counts": A["summary"]["flag_counts"], "duplicate_tiers": A["summary"]["tiers"],
                                   "kb_role_global_share": 1.0, "mapping_unreviewed_links": A["summary"]["mapping_status"].get("rule_matched_unreviewed")},
                 "notes": "check items are prompts, not verdicts; human annotation pending"})
    P = read_json(resolve_path("reports/phase10b9_preprocess.json"))
    recs.append({**base(a, cfg, None, "reports/phase10b9_preprocess.json", "reports/phase10b9_preprocessing_audit.md"),
                 "n_records": P["references"]["n"], "n_unique_images": P["references"]["n"] + P["queries_dev"]["n"] + P["queries_test"]["n"],
                 "original_method_id": "C-preprocessing-audit", "canonical_method_name": "Phase 10B.9 SigLIP2 preprocessing audit",
                 "method_family": "preprocessing audit", "method_description": "real image processor on synthetic images; box / token geometry",
                 "evaluation_protocol": "protocol section 4 (Stage C)", "source_line_or_json_key": "processor, references, queries_*",
                 "extra_metrics": {"aspect_preserved": P["processor"]["aspect_preserved"], "refs_raw_anisotropy_ge_2": P["references"]["raw_anisotropy_ge_2"],
                                   "refs_raw_anisotropy_median": P["references"]["raw_anisotropy"]["median"],
                                   "test_query_crop_anisotropy_median": P["queries_test"]["crop_anisotropy"]["median"],
                                   "test_query_we_tokens_raw_median": P["queries_test"]["we_raw_input_tokens"]["median"]},
                 "notes": "geometry only; no re-encoding, no recognition experiment"})
    D = read_json(resolve_path("reports/phase10b9_data_audit.json"))
    recs.append({**base(a, cfg, None, "reports/phase10b9_data_audit.json", "reports/phase10b9_training_data_audit.md"),
                 "n_records": D["splits"]["dev"]["records"] + D["splits"]["test"]["records"],
                 "n_unique_images": D["splits"]["dev"]["unique_topcam"] + D["splits"]["test"]["unique_topcam"],
                 "original_method_id": "E-data-audit", "canonical_method_name": "Phase 10B.9 metric-learning data feasibility audit",
                 "method_family": "data audit", "method_description": "class folders, split sharing, cross-split near duplicates",
                 "evaluation_protocol": "protocol section 6 (Stage E)", "source_line_or_json_key": "folder_sharing, cross_split_duplicates",
                 "extra_metrics": {"folders": D["folder_sharing"]["folders_total"], "folders_in_both_splits": D["folder_sharing"]["folders_in_both_splits"],
                                   "test_images_siglip2_ge_0_97_to_dev": D["cross_split_duplicates"]["top"]["test_images_siglip2_ge_thr"],
                                   "types_with_one_folder": sum(1 for v in D["per_eval_type"].values() if v["independent_folders"] == 1)},
                 "notes": "no instance id in the data; folder = instrument is a hypothesis; no training"})
    out = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B9", "order": 42, "label": "Phase 10B.9 reference quality and visual discriminability audit",
                     "branch": "research/phase10b9-reference-quality-audit", "results_commit": a.results_commit, "date": "2026-12-14",
                     "protocol": "SurgIR_Bench/docs/phase10b9_protocol.md", "report": "reports/phase10b9_reference_matching_diagnosis.md",
                     "config": "SurgIR_Bench/configs/phase10b9.yaml",
                     "hypothesis": "reference quality, preprocessing geometry and data isolation limit within-family discrimination (to be verified by human review)",
                     "modules": "A reference review page + provenance; B reference matching; C preprocessing; D blind A/B page; E data feasibility",
                     "outcome": ("A00 errors driven by few hub references (test: top-10 refs 97% of errors, F095 157/297), 85% square winners; SigLIP2 "
                                 "preprocessing stretches 67% of references >= 2x; dev / test share all 47 class folders (322/382 test images cos >= 0.97 to dev); "
                                 "several priority-type references have product names of other instruments (human review pending)"),
                     "decision": "human review of 373 references and of the A/B page first; no KB change, no training; new instance-disjoint evaluation images needed",
                     "kept": "audit pages and reports", "dropped": "none"},
           "records": recs}
    pth = resolve_path("../reports/phase10b9_registry_summary.json")
    pth.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(pth, len(recs), "records")
    return 0


SQUARE = {r["rid"] for r in read_json(resolve_path("reports/phase10b9_reference_audit.json"))["references"] if r["aspect"] <= 1.1}

if __name__ == "__main__":
    sys.exit(main())
