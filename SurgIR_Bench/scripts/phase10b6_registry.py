#!/usr/bin/env python3
"""Phase 10B.6 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b6_registry_summary.json.

  python scripts/phase10b6_registry.py --results-commit <sha>
Steps 1-2: Track B arms (DIAGNOSTIC, descriptive: 18 < 20 unique queries; recognition fields null), Track A methods (124 records,
recognition metrics filled) and one NOT_EXECUTED record for step 3 (reference grounding).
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
    # ---- Track A (step 2): full 94-type retrieval and F-T02 integration, 124 records / 94 unique images
    fta = resolve_path("reports/phase10b6_trackA_eval.json")
    TA = read_json(fta)
    qm = read_json(resolve_path(cfg["out_dir"]) / "trackA" / "qwen_manifest.json")
    ARM = {"K00": ("SigLIP2 name-only zero-shot (control)", "raw", None, None), "T02": ("I2T text branch alone (control)", "raw", None, None),
           "A00": ("raw query + raw references, pooled (= R12b)", "raw", "raw", "pooled"), "A01": ("R03 query + raw references, pooled", "R03 ROI", "raw", "pooled"),
           "A02": ("R03 query + R03 references, pooled", "R03 ROI", "R03 ROI", "pooled"), "A03": ("Qwen query box + raw references, pooled", "Qwen instrument box", "raw", "pooled"),
           "A05": ("R03 query + R03 references, S00", "R03 ROI", "R03 ROI", "S00"), "A05r": ("R03 query + raw references, S00 (control)", "R03 ROI", "raw", "S00"),
           "A06": ("Qwen query box + raw references, S00", "Qwen instrument box", "raw", "S00"), "F-T02": ("RRF(A00, T02), k = 60 (= frozen B04)", "raw", "raw", "pooled"),
           "F-R03": ("RRF(A01, T02), k = 60", "R03 ROI", "raw", "pooled"), "F-Qwen": ("RRF(A03, T02), k = 60", "Qwen instrument box", "raw", "pooled"),
           "F-Qwen-S00": ("RRF(A06, T02), k = 60", "Qwen instrument box", "raw", "S00"),
           "T10-R03": ("F-T02 Top-10 re-ranked with A01 scores (secondary)", "R03 ROI", "raw", "pooled"),
           "T10-Qwen": ("F-T02 Top-10 re-ranked with A03 scores (secondary)", "Qwen instrument box", "raw", "pooled")}
    if "step3" in TA:                                   # step 3: Qwen boxes on all 373 references
        ARM.update({"A04": ("Qwen query box + Qwen reference boxes, pooled (step 3)", "Qwen instrument box", "Qwen instrument box", "pooled"),
                    "A07": ("Qwen query box + Qwen reference boxes, S00 (step 3)", "Qwen instrument box", "Qwen instrument box", "S00")})
    prim = {c.split("-vs-")[0]: (c, v) for c, v in TA["primary"].items()}
    prim.update({c.split("-vs-")[0]: (c, {**v, "holm_p": v["holm_p_over_2"]}) for c, v in (TA.get("step3") or {}).get("comparisons", {}).items()})
    for n, (desc, qroi, rroi, score) in ARM.items():
        m = TA["methods"][n]
        qwen = "Qwen" in qroi
        rec = {**base, "original_method_id": f"{n}@dev_v2-topcam", "canonical_method_name": f"Phase 10B.6 Track A {n}", "method_description": desc,
               "method_family": "global visual retrieval" if n not in ("K00", "T02") else "zero-shot I2T", "metric_level": "RECORD",
               "uses_vlm": qwen, "training_regime": "ZERO_SHOT" if qwen or n in ("K00", "T02") else "TRAINING_FREE",
               "vlm_model": "Qwen3.5-9B (local snapshot)" if qwen else None, "query_roi_method": qroi, "reference_roi_method": rroi,
               "local_patch_matching": "S00 uniform symmetric NN" if score == "S00" else None,
               "fusion_method": "RRF k = 60 with the frozen T02 branch" if n.startswith("F-") else ("rrf_topk on the F-T02 Top-10" if n.startswith("T10") else None),
               "candidate_space": "KB94", "n_candidate_types": 94, "n_reference_images": 373, "reference_rotation": "0 / 90 / 180 / 270, max",
               "input_resolution": "box crop, plain resize to 384x384", "n_records": TA["n_records"], "n_unique_images": TA["n_unique_images"],
               "l1_accuracy": m["L1_acc"], "l2_accuracy": m["L2_acc"], "l2_macro_f1": m["L2_macro_f1"], "mrr": m["MRR"], "recall_at_5": m.get("R@5"),
               "recall_at_10": m.get("R@10"), "recall_at_20": m.get("R@20"), "unique_image_l2_accuracy": m["unique_image_L2_acc"],
               "uses_precomputed_cache": True,
               "timing_notes": (f"Qwen grounding {round(qm['latency']['qwen_ms_median'])} ms per new call (A100); "
                                f"Mac crop + encode {qm['latency']['mac_crop_encode_ms_median']} ms per query") if qwen else "frozen historical features",
               "evaluation_protocol": "protocol section 1.4: 124 records, cluster bootstrap over 94 unique TopCam images",
               "evaluation_file": WT + "reports/phase10b6_trackA_eval.json", "source_file": WT + "reports/phase10b6_trackA_eval.json", "source_sha256": sha256_file(fta),
               "source_line_or_json_key": f"methods.{n}", "prediction_file": WT + f"retrieval/phase10b6_dev_v2/trackA/rankings/{n}.jsonl",
               "prediction_sha256": sha256_file(resolve_path(cfg["out_dir"]) / "trackA" / "rankings" / f"{n}.jsonl"),
               "extra_metrics": {"grounding_coverage": qm["grounding_coverage"], "fallback_rate": qm["fallback_rate"]} if qwen else {},
               "leaderboard_exclusion_reason": "exploratory dev_v2 diagnostic", "notes": "exploratory; no generalisation claim"}
        if n in prim:
            c, v = prim[n]
            rec.update({"comparison_baseline_id": c.split("-vs-")[1], "corrected": v["records"]["corrected"], "corrupted": v["records"]["corrupted"],
                        "net_correction": v["records"]["corrected"] - v["records"]["corrupted"], "l2_ci_low": v["dL2"]["ci95"][0],
                        "l2_ci_high": v["dL2"]["ci95"][1], "p_value": v["dL2"]["p"], "adjusted_p_value": v["holm_p"]})
            rec["extra_metrics"].update({"dL2": v["dL2"]["diff"], "dL2_unique": v["dL2_unique"], "dMRR": v["dMRR"]["diff"], "verdict": v["verdict"]})
        recs.append(rec)
    gate = TA["reference_gate"]
    s3 = "step3" in TA
    rm = read_json(resolve_path(cfg["out_dir"]) / "trackA" / "references_manifest.json") if s3 else None
    recs.append({**base, "original_method_id": "TRACKA-STEP3-REFERENCE-GROUNDING", "canonical_method_name": "Phase 10B.6 Track A reference grounding (A04 / A07)",
                 "method_family": "zero-shot VLM grounding + global visual retrieval", "experiment_role": "ENGINEERING_TEST" if s3 else "DIAGNOSTIC",
                 "status": "COMPLETED" if s3 else "NOT_EXECUTED", "verification_status": "VERIFIED_ARTIFACT" if s3 else "NOT_AVAILABLE",
                 "llm_api_calls": rm["latency"]["qwen_new_calls"] if s3 else 0, "vlm_latency_ms_per_call": rm["latency"]["qwen_ms_median"] if s3 else None,
                 "hardware": "NVIDIA A100 (GPU server) + Mac MPS" if s3 else "Mac MPS",
                 "method_description": "Qwen instrument box on the remaining 343 references; A04 / A07", "uses_vlm": True, "training_regime": "ZERO_SHOT",
                 "vlm_model": "Qwen3.5-9B (local snapshot)", "candidate_space": "KB94", "n_candidate_types": 94, "n_reference_images": 373, "n_records": 124,
                 "n_unique_images": 94, "metric_level": "RECORD", "evaluation_protocol": "protocol section 1.6 reference gate",
                 "evaluation_file": WT + "reports/phase10b6_trackA_eval.json", "source_file": WT + "reports/phase10b6_trackA_eval.json",
                 "source_sha256": sha256_file(fta), "source_line_or_json_key": "reference_gate",
                 "extra_metrics": {f"gate_{k}": v for k, v in gate.items()} | ({"reference_fallback_rate": rm["fallback_rate"], "reference_box_area_share_median": rm["box_area_share"]["median"],
                                                                                 "reference_box_area_below_0.90": rm["box_area_share"]["below_0.90"], "cache_hits": rm["latency"]["cache_hits"]} if s3 else {}),
                 "leaderboard_exclusion_reason": "grounding run record (metrics in the A04 / A07 records)" if s3 else "not executed",
                 "notes": ("reference grounding run after the frozen gate passed (G1 on a point estimate); 343 new calls, 15 / 373 full-image fallbacks"
                           if s3 else "frozen gate passed (G1 on a point estimate; P1 interval includes 0); step 3 awaits the owner's server run")})
    out = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B6", "order": 39, "label": "Phase 10B.6 semantic global grounding and region-aware visual retrieval (steps 1-3)",
                     "branch": "research/phase10b6-semantic-visual-retrieval", "results_commit": a.results_commit, "date": "2026-12-13",
                     "protocol": "SurgIR_Bench/docs/phase10b6_protocol.md", "report": "reports/phase10b6_final_summary.md", "config": "SurgIR_Bench/configs/phase10b6.yaml",
                     "hypothesis": "H1 Qwen whole-instrument grounding improves visual retrieval; H2 region tokens inside the whole ROI beat working-end crops",
                     "modules": "Track A query grounding preparation (cache audit, baselines, server flow); Track B region-aware token matching B00-B07",
                     "outcome": (f"Track B (descriptive, 18 queries): working-end tokens inside the whole ROI beat working-end crops "
                                 f"(B04 {win['gt_vs_other']['B04-q']['win']} / {win['gt_vs_other']['B04-h']['win']} vs B02 {win['gt_vs_other']['B02-q']['win']} / "
                                 f"{win['gt_vs_other']['B02-h']['win']}) but not size-matched random tokens (B06 {win['gt_vs_other']['B06-q']['win']} / "
                                 f"{win['gt_vs_other']['B06-h']['win']}) and do not complement the whole ROI (B07 {win['gt_vs_other']['B07-q']['win']} / "
                                 f"{win['gt_vs_other']['B07-h']['win']} vs B00 {win['gt_vs_other']['B00']['win']}); Track A: A03 - A01 L2 "
                                 f"{TA['primary']['A03-vs-A01']['dL2']['diff']} (positive trend, not established), F-Qwen - F-T02 "
                                 f"{TA['primary']['F-Qwen-vs-F-T02']['dL2']['diff']}; reference gate passed; step 3 A04 - A03 "
                                 f"{(TA.get('step3') or {}).get('comparisons', {}).get('A04-vs-A03', {}).get('dL2', {}).get('diff')} (A04 L2 "
                                 f"{TA['methods'].get('A04', {}).get('L2_acc')})"),
                     "decision": "Track B: no extra discrimination shown (descriptive) -> stop knowledge-guided part localization and local token selection; Track A: positive trend for Qwen whole-instrument grounding (query +3.2 pp, query + reference +7.3 pp over query only; not established), no gain for the F-T02 integration (P4); next: pre-register RRF(A04, T02) / A04 Top-10 re-ranking on independent data",
                     "kept": "whole-ROI evidence; Qwen query-grounding visual branch (exploratory)", "dropped": "working-end token selection (descriptive)"},
           "records": recs}
    p = Path(__file__).resolve().parents[2] / "reports" / "phase10b6_registry_summary.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(p, len(recs), "records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
