#!/usr/bin/env python3
"""Phase 10B.6 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b6_registry_summary.json.

  python scripts/phase10b6_registry.py --results-commit <sha>
Step 1: Track B arms (DIAGNOSTIC, descriptive: 18 < 20 unique queries) and one NOT_EXECUTED record for the Track-A
query-only grounding evaluation (step 2, server run pending). Recognition accuracy fields stay null.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path, sha256_file  # noqa: E402

WT = "wt:phase10b6-semantic-visual-retrieval:SurgIR_Bench/"
DESC = {"B00": "whole ROI (Qwen instrument box) pooled", "B01": "whole ROI S00 (576 tokens)", "B02": "working-end crop pooled",
        "B03": "working-end crop S00", "B04": "working-end tokens selected inside the whole ROI, S00", "B05": "handle tokens inside the whole ROI, S00",
        "B06": "size-matched random-block tokens inside the whole ROI, S00 (10 frozen draws)", "B07": "0.5 z(B00) + 0.5 z(B04), GT-free z over all scored entries"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-commit", required=True)
    a = ap.parse_args()
    cfg = load_yaml(resolve_path("configs/phase10b6.yaml"))
    fe, fa = resolve_path("reports/phase10b6_trackB_eval.json"), resolve_path("reports/phase10b6_cache_audit.json")
    E, AU = read_json(fe), read_json(fa)
    sc = resolve_path(cfg["out_dir"]) / "trackB" / "scores.json"
    base = {"status": "COMPLETED", "run_date": "2026-12-13", "git_branch": "research/phase10b6-semantic-visual-retrieval", "git_commit": a.results_commit,
            "experiment_role": "DIAGNOSTIC", "training_free": True, "model_frozen": True, "uses_task_labels": False, "uses_llm": False,
            "uses_external_kb": True, "kb_version": "KB v1 + FineG KB v1", "kb_fingerprint": "7ffc2306…", "dataset": "UFG-SIC dev_v2 TopCam + FineG KB v1 references",
            "dataset_group": "dev_v2", "split": "dev", "split_version": "v2_seed42", "input_view": "TOPCAM_ONLY", "is_strict_single_view": True,
            "n_input_images": 1, "inference_input_view": "TopCam", "metric_unit": "fraction (0-1)", "metric_level": "UNIQUE_IMAGE",
            "metric_type_basis": "EVAL_TYPE", "is_oracle": False, "leaderboard_eligible": False, "protocol_file": "SurgIR_Bench/docs/phase10b6_protocol.md",
            "config_file": "SurgIR_Bench/configs/phase10b6.yaml", "verification_status": "VERIFIED_ARTIFACT", "image_encoder": "google/siglip2-base-patch16-384",
            "image_encoder_revision": "f775b65a79762255128c981547af89addcfe0f88", "hardware": "Mac MPS", "llm_api_calls": 0,
            "evaluation_taxonomy_version": "bp1_taxonomy_v1"}
    recs = []
    win = E["win"]
    for arm in E["coverage_pairs"]:
        b, src = (arm.split("-") + [None])[:2]
        human = src == "h"
        qwen_used = True                                   # the whole ROI is the Qwen instrument box for every arm
        extra = {f"{mn}_win": win[mn][arm]["win"] for mn in win} | {f"{mn}_units": win[mn][arm]["units"] for mn in win} | \
                {"coverage_pairs": E["coverage_pairs"][arm], "coverage_unique_queries": E["coverage_unique_queries"][arm]}
        for c, v in E["comparisons"].items():
            if c.startswith(arm + "-vs-"):
                g = v["gt_vs_other"]
                extra.update({f"{c}_diff": g.get("diff"), f"{c}_corrected": g.get("corrected"), f"{c}_corrupted": g.get("corrupted")})
        recs.append({**base, "original_method_id": f"{arm}@pilot-common18", "canonical_method_name": f"Phase 10B.6 Track B {arm}",
                     "method_family": "region-aware token matching (SigLIP2)", "method_description": DESC[b] + (f"; region source {'human-reviewed' if human else 'Qwen P2'}" if src else ""),
                     "uses_vlm": qwen_used, "training_regime": "ZERO_SHOT", "vlm_model": "Qwen3.5-9B (local snapshot)", "uses_precomputed_cache": True,
                     "timing_notes": "Qwen boxes reused from Phase 10B.4; no new call", "query_roi_method": "Qwen instrument box (P2)",
                     "reference_roi_method": "Qwen instrument box (P2)", "local_patch_matching": "S00 uniform symmetric NN on selected tokens" if b not in ("B00", "B02") else None,
                     "fusion_method": "equal-weight z-scores" if b == "B07" else None, "input_resolution": "box crop, plain resize to 384x384; 24 x 24 tokens",
                     "candidate_space": "TOPK_CANDIDATES", "candidate_top_k": 10, "candidate_generator": "F-T02 (TopCam, frozen B04 ranking)",
                     "n_reference_images": 30, "reference_rotation": "0 / 90 / 180 / 270, max", "n_records": E["pairs"], "n_unique_images": E["units"],
                     "evaluation_protocol": "GT-vs-other pairwise win rate on the Phase 10B.5 common subset; DESCRIPTIVE ONLY (18 < 20 unique queries)",
                     "evaluation_file": WT + "reports/phase10b6_trackB_eval.json", "source_file": WT + "reports/phase10b6_trackB_eval.json",
                     "source_sha256": sha256_file(fe), "source_line_or_json_key": f"win.*.{arm} / comparisons", "prediction_file": WT + "retrieval/phase10b6_dev_v2/trackB/scores.json",
                     "prediction_sha256": sha256_file(sc), "extra_metrics": extra, "leaderboard_exclusion_reason": "diagnostic pairwise evidence on 18 already-used dev queries",
                     "notes": ("human-assisted regions (AI pre-annotation + human review), not an oracle upper bound; " if human else "") + "descriptive only"})
    g = AU["grounding_cache"]
    recs.append({**base, "original_method_id": "TRACKA-QUERY-GROUNDING", "canonical_method_name": "Phase 10B.6 Track A query-only Qwen global grounding retrieval",
                 "method_family": "zero-shot VLM grounding + global visual retrieval", "status": "NOT_EXECUTED", "verification_status": "NOT_AVAILABLE",
                 "method_description": "Qwen instrument box on the 94 dev_v2 TopCam queries (frozen full-image fallback), SigLIP2 pooled / S00 against the 373 raw references; F-T02 integration by the frozen RRF",
                 "uses_vlm": True, "training_regime": "ZERO_SHOT", "vlm_model": "Qwen3.5-9B (local snapshot)", "candidate_space": "KB94", "n_candidate_types": 94,
                 "n_reference_images": 373, "n_records": 124, "n_unique_images": 94, "metric_level": "RECORD",
                 "evaluation_protocol": "protocol section 1.4 (step 2, after the server grounding run)", "evaluation_file": None,
                 "source_file": WT + "reports/phase10b6_cache_audit.json", "source_sha256": sha256_file(fa), "source_line_or_json_key": "grounding_cache / reference_instrument_area_share",
                 "extra_metrics": {"queries_cached": g["cached"], "queries_to_infer": g["to_infer"], "reference_gate_G2_share": AU["reference_instrument_area_share"]["share_below_0.90"]},
                 "leaderboard_exclusion_reason": "not executed yet", "notes": "step 2 pending: 64 new Qwen calls on the A100 server; GT-free baselines reproduce R12b and F-T02 exactly"})
    out = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B6", "order": 39, "label": "Phase 10B.6 semantic global grounding and region-aware visual retrieval (step 1)",
                     "branch": "research/phase10b6-semantic-visual-retrieval", "results_commit": a.results_commit, "date": "2026-12-13",
                     "protocol": "SurgIR_Bench/docs/phase10b6_protocol.md", "report": "reports/phase10b6_final_summary.md", "config": "SurgIR_Bench/configs/phase10b6.yaml",
                     "hypothesis": "H1 Qwen whole-instrument grounding improves visual retrieval; H2 region tokens inside the whole ROI beat working-end crops",
                     "modules": "Track A query grounding preparation (cache audit, baselines, server flow); Track B region-aware token matching B00-B07",
                     "outcome": (f"Track B (descriptive, 18 queries): working-end tokens inside the whole ROI beat working-end crops "
                                 f"(B04 {win['gt_vs_other']['B04-q']['win']} / {win['gt_vs_other']['B04-h']['win']} vs B02 {win['gt_vs_other']['B02-q']['win']} / "
                                 f"{win['gt_vs_other']['B02-h']['win']}) but not size-matched random tokens (B06 {win['gt_vs_other']['B06-q']['win']} / "
                                 f"{win['gt_vs_other']['B06-h']['win']}) and do not complement the whole ROI (B07 {win['gt_vs_other']['B07-q']['win']} / "
                                 f"{win['gt_vs_other']['B07-h']['win']} vs B00 {win['gt_vs_other']['B00']['win']}); Track A step 2 pending"),
                     "decision": "Track B: no extra discrimination shown (descriptive) -> stop knowledge-guided part localization and local token selection; Track A: pending",
                     "kept": "whole-ROI evidence; Track A query grounding pipeline", "dropped": "working-end token selection (descriptive)"},
           "records": recs}
    p = Path(__file__).resolve().parents[2] / "reports" / "phase10b6_registry_summary.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(p, len(recs), "records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
