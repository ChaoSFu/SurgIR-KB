#!/usr/bin/env python3
"""Phase 10B.4 step-1 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b4_registry_summary.json.

  python scripts/phase10b4_registry.py --results-commit <sha>
Smoke tests are ENGINEERING_TEST records; grounding runs are DIAGNOSTIC records. extra_metrics hold the GT-free statistics
(coverage, failures, formats, cost) and the localization metrics of eval_phase10b4_grounding.py against the owner-reviewed AI
pre-annotation (annotation-provenance deviation, report section 7); the recognition accuracy fields stay null (no recognition).
Step 2 is one GATE_NOT_PASSED record.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, resolve_path, sha256_file  # noqa: E402

WT = "wt:phase10b4-vlm-grounding:SurgIR_Bench/"
D = "retrieval/phase10b4_dev_v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-commit", required=True)
    a = ap.parse_args()
    S = read_json(resolve_path("reports/phase10b4_pilot_stats.json"))
    stats_sha = sha256_file(resolve_path("reports/phase10b4_pilot_stats.json"))
    E = read_json(resolve_path("reports/phase10b4_grounding_eval.json"))
    eval_sha = sha256_file(resolve_path("reports/phase10b4_grounding_eval.json"))
    X = read_json(resolve_path("reports/phase10b4_eval_sensitivity.json"))
    if X["annotation_sha256"] != E["annotation_sha256"]:
        raise SystemExit("sensitivity and evaluation were made from different annotation files")
    ann = (f"against the owner-reviewed AI pre-annotation (annotation sha256 {E['annotation_sha256'][:12]}, {E['n_primary']} images, "
           "0 revealed; instrument / fixture boxes kept from the draft; annotation-provenance deviation, report section 7)")
    loc_protocol = "localization IoU / success (IoU >= 0.5) / confusion / fixture mislocalization / completeness (protocol section 4) " + ann
    loc_sources = [WT + "reports/phase10b4_pilot_stats.json", WT + "reports/phase10b4_grounding_eval.json", WT + "reports/phase10b4_eval_sensitivity.json"]
    loc = lambda parser, kind, m: {f"loc_{k}": v for k, v in E["results"][parser][kind][m].items()}  # noqa: E731
    ck = S["model"]["checkpoint"]
    base = {"status": "COMPLETED", "run_date": "2026-12-11", "git_branch": "research/phase10b4-vlm-grounding", "git_commit": a.results_commit,
            "training_free": True, "uses_task_labels": False, "uses_llm": False, "uses_external_kb": False, "kb_version": "none",
            "metric_unit": "fraction (0-1)", "metric_type_basis": "NONE", "is_oracle": False, "leaderboard_eligible": False,
            "protocol_file": "SurgIR_Bench/docs/phase10b4_protocol.md", "report_file": "reports/phase10b4_grounding_pilot.md",
            "evaluation_file": WT + "reports/phase10b4_pilot_stats.json", "source_file": WT + "reports/phase10b4_pilot_stats.json",
            "source_sha256": stats_sha, "verification_status": "VERIFIED_ARTIFACT"}
    qwen = {"uses_vlm": True, "training_regime": "ZERO_SHOT", "model_frozen": True, "vlm_model": "Qwen3.5-9B (local snapshot)",
            "vlm_revision": f"config sha256 {ck['config_sha256'][:12]}, weights index sha256 {ck['weights_index_sha256'][:12]}",
            "decoding_configuration": "greedy, max_new_tokens 512, batch 1, bf16", "thinking_enabled": False, "hardware": "NVIDIA A100 (GPU server)"}
    hist = {"uses_vlm": False, "training_regime": "TRAINING_FREE", "image_encoder": "google/siglip2-base-patch16-384",
            "image_encoder_revision": "f775b65a79762255128c981547af89addcfe0f88", "hardware": "Mac MPS"}
    recs = []
    for key, rid, desc, note in (
            ("smoke_original", "SMOKE-ORIG", "coordinate smoke test, original resolution, relative 0-1000 vs absolute resized pixels",
             "pre-registered gate failed (median IoU >= 0.8 and >= 7/8 valid): coordinate conventions mixed on non-square images"),
            ("smoke_a1", "SMOKE-A1", "coordinate smoke test after amendment 1 (letterbox to 1000x1000)", "pre-registered gate passed")):
        sm = S[key]
        recs.append({**base, **qwen, "original_method_id": rid, "canonical_method_name": f"Qwen3.5-9B grounding {rid}",
                     "method_family": "zero-shot VLM grounding", "method_description": desc, "experiment_role": "ENGINEERING_TEST",
                     "dataset": "synthetic (8 red-rectangle images)", "dataset_group": "phase10b4_smoke", "split": "external",
                     "n_records": 8, "n_unique_images": 8, "input_view": "NOT_APPLICABLE", "is_strict_single_view": True, "n_input_images": 1,
                     "input_resolution": "original" if key == "smoke_original" else "letterbox + resize to 1000x1000 (model input 992x992)",
                     "metric_level": "UNIQUE_IMAGE", "evaluation_protocol": "IoU of the converted box with the known rectangle (phase10b4 protocol 1.2 / 9)",
                     "llm_api_calls": sm["qwen_calls"], "vlm_latency_ms_per_call": sm["latency_ms_median_new_calls"], "peak_gpu_memory_mb": sm["gpu_peak_mb"],
                     "extra_metrics": {"median_iou_relative_1000": sm["summary"]["relative_1000"]["median_iou"],
                                       "valid_relative_1000": sm["summary"]["relative_1000"]["valid"],
                                       "median_iou_absolute_resized": sm["summary"]["absolute_resized"]["median_iou"],
                                       "valid_absolute_resized": sm["summary"]["absolute_resized"]["valid"],
                                       "gate_pass": sm["summary"]["relative_1000"]["pass"], "cache_hits": sm["cache_hits"]},
                     "prediction_file": WT + (f"{D}/grounding/smoke.json" if key == "smoke_original" else f"{D}/grounding_a1/smoke.json"),
                     "prediction_sha256": sm["file_sha256"], "source_line_or_json_key": f"{key}.summary",
                     "leaderboard_exclusion_reason": "engineering smoke test on synthetic images", "notes": note})
    o = S["pilot_original_deviation"]["summary"]
    recs.append({**base, **qwen, "original_method_id": "G02G03-ORIG@pilot60", "canonical_method_name": "Qwen3.5-9B generic grounding (original resolution)",
                 "method_family": "zero-shot VLM grounding", "method_description": "one generic grounding call per image at original resolution",
                 "experiment_role": "DIAGNOSTIC", "dataset": "UFG-SIC dev_v2 TopCam + FineG KB v1 references", "dataset_group": "phase10b4_pilot60",
                 "split": "dev", "split_version": "v2_seed42", "n_records": 60, "n_unique_images": 60, "input_view": "MIXED_VIEW",
                 "is_strict_single_view": False, "n_input_images": 1, "input_resolution": "original", "metric_level": "UNIQUE_IMAGE",
                 "evaluation_protocol": "GT-free automatic statistics only", "llm_api_calls": o["qwen_calls"], "vlm_latency_ms_per_call": o["latency_ms_median"],
                 "peak_gpu_memory_mb": o["gpu_peak_mb"], "input_tokens": o["input_tokens"], "output_tokens": o["output_tokens"],
                 "extra_metrics": {k: o[k] for k in ("parse_failures", "coordinate_failures", "inference_errors", "truncated", "wall_s")},
                 "prediction_file": WT + f"{D}/grounding/pilot.json", "prediction_sha256": S["inputs"]["pilot_original_sha256"],
                 "source_line_or_json_key": "pilot_original_deviation.summary",
                 "leaderboard_exclusion_reason": "protocol deviation: run after the failed smoke gate; not evaluated",
                 "notes": "run after the failed smoke gate because the original runner did not enforce it (protocol section 9); kept, never evaluated"})
    for kind, ds, view, n in (("query", "UFG-SIC", "TOPCAM_ONLY", 30), ("reference", "SurgIR-KB (FineG KB v1 reference images)", "SINGLE_IMAGE", 30)):
        sub = S["subsets"][kind]
        common = {"dataset": ds, "dataset_group": "dev_v2" if kind == "query" else "fineg_kb_v1_references",
                  "split": "dev" if kind == "query" else "external", "split_version": "v2_seed42" if kind == "query" else None,
                  "subset_name": f"phase10b4 pilot {kind} sample (30, numpy default_rng(0))", "sample_manifest": f"{D}/pilot/manifest.json (local)",
                  "sample_manifest_hash": S["inputs"]["manifest_sha256"], "n_records": n, "n_unique_images": n, "input_view": view,
                  "is_strict_single_view": True, "n_input_images": 1, "metric_level": "UNIQUE_IMAGE",
                  "evaluation_protocol": "GT-free automatic statistics (coverage, failures); localization IoU pending human annotation (protocol section 4)"}
        for parser in ("P0", "P2"):
            cv, pa = sub["coverage"][parser], sub["parsing"][parser]
            recs.append({**base, **qwen, **common, "original_method_id": f"G02G03-A1-{parser}@pilot-{kind}",
                         "canonical_method_name": f"Qwen3.5-9B generic grounding (amendment 1, parser {parser})", "method_family": "zero-shot VLM grounding",
                         "method_description": "one class-free grounding call per image: instrument (G02) and working end / handle / joint / fixture (G03); "
                                               + ("frozen parser P0" if parser == "P0" else "format-tolerant parser P2 of post-hoc amendment 2 (no reinference)"),
                         "experiment_role": "DIAGNOSTIC", "input_resolution": "letterbox + resize to 1000x1000 (model input 992x992)",
                         "inference_input_view": "TopCam" if kind == "query" else "single reference image",
                         "llm_api_calls": n, "vlm_latency_ms_per_call": sub["latency_ms_median_of_actual_calls"], "peak_gpu_memory_mb": S["pilot_a1"]["summary"]["gpu_peak_mb"],
                         "input_tokens": sub["input_tokens"], "output_tokens": sub["output_tokens"], "uses_precomputed_cache": kind == "query",
                         "timing_notes": ("calls made in the original run with byte-identical input (1000x1000), reused from the cache" if kind == "query"
                                          else "new calls in the amendment-1 run") + ("; P2 re-parses the saved responses" if parser == "P2" else ""),
                         "evaluation_protocol": f"parser {parser}: GT-free parse success / failures / coverage; " + loc_protocol,
                         "evaluation_file": WT + "reports/phase10b4_grounding_eval.json", "sources": loc_sources,
                         "extra_metrics": {"parse_success_rate": pa["parse_success_rate"], "parse_failures": pa["parse_failures"],
                                           "coordinate_failures": pa["coordinate_failures"], "label_failures": pa["label_failures"],
                                           "failures_per_image": pa["failures_per_image"], "coverage_G02_instrument": cv["G02"]["instrument"],
                                           **{f"coverage_G03_{p}": v for p, v in cv["G03"].items()},
                                           "labelled_box_list_responses": len(sub["labelled_box_list_ids"]),
                                           "g03_working_end_near_instrument": sub["g03_near_identical_boxes_iou95"][parser]["working_end=instrument"],
                                           "g03_working_end_near_handle": sub["g03_near_identical_boxes_iou95"][parser]["working_end=handle"],
                                           **{f"G02_{k}": v for k, v in loc(parser, kind, "G02").items()},
                                           **{f"G03_{k}": v for k, v in loc(parser, kind, "G03").items()},
                                           "loc_n_images": E["results"][parser][kind]["n"],
                                           **({"G03_working_end_success_iou50_wilson95": X["subsets"][kind]["g03_working_end_success_iou50"]["wilson95"]}
                                              if parser == "P2" else {})},
                         "prediction_file": WT + (f"{D}/grounding_a1/pilot.json" if parser == "P0" else f"{D}/grounding_a1/pilot_parsed_a2.json"),
                         "prediction_sha256": S["inputs"]["pilot_a1_sha256" if parser == "P0" else "pilot_parsed_a2_sha256"],
                         "source_line_or_json_key": f"subsets.{kind}.parsing.{parser} / subsets.{kind}.coverage.{parser}",
                         "leaderboard_exclusion_reason": "diagnostic localization pilot; no recognition metric",
                         "notes": "localization evaluated " + ann + ("; amendment 2 is post hoc (approved before any annotation); the step-2 gate is decided under P2"
                                                                    if parser == "P2" else "; reported alongside P2")})
        for g, roi in (("G00", "R03 gfg_v2 mask + PCA axial parts"), ("G01", "fgp_v2 mask + PCA axial parts")):
            cov = sub["coverage"][g]
            recs.append({**base, **hist, **common, "original_method_id": f"{g}@pilot-{kind}", "canonical_method_name": f"Historical part localization {g}",
                         "method_family": "mask + PCA part localization", "method_description": f"{roi}; working end / handle by two SigLIP2 templates (10B.3)",
                         "experiment_role": "DIAGNOSTIC", "query_roi_method": roi if kind == "query" else None,
                         "reference_roi_method": roi if kind == "reference" else None,
                         "evaluation_protocol": loc_protocol, "evaluation_file": WT + "reports/phase10b4_grounding_eval.json", "sources": loc_sources,
                         "extra_metrics": {**{f"coverage_{p}": v for p, v in cov.items() if p != "fixture"}, **loc("P2", kind, g),
                                           **{f"role_{k}": v for k, v in sub["historical_role_status"][g].items()},
                                           **{f"axis_{k}": v for k, v in sub["historical_axis_status"][g].items()}},
                         "prediction_file": WT + f"{D}/pilot/historical.json", "prediction_sha256": S["inputs"]["historical_sha256"],
                         "source_line_or_json_key": f"subsets.{kind}.coverage.{g}",
                         "leaderboard_exclusion_reason": "diagnostic localization pilot; no recognition metric",
                         "notes": "localization evaluated " + ann})
    g2 = E["entry_gate"]["P2"]
    recs.append({**base, **qwen, "original_method_id": "STEP2-STAGE3-4", "canonical_method_name": "Qwen3.5-9B knowledge-guided grounding and visual evidence (step 2)",
                 "method_family": "zero-shot VLM grounding", "experiment_role": "DIAGNOSTIC", "status": "GATE_NOT_PASSED", "verification_status": "GATE_NOT_PASSED",
                 "method_description": "grounding of 94 dev_v2 TopCam queries and 373 references, Stage 3 knowledge-guided regions and Stage 4 SigLIP2 evidence comparison",
                 "dataset": "UFG-SIC dev_v2 TopCam + FineG KB v1 references", "dataset_group": "dev_v2", "split": "dev", "split_version": "v2_seed42",
                 "input_view": "TOPCAM_ONLY", "is_strict_single_view": True, "n_records": None, "n_unique_images": None, "llm_api_calls": 0,
                 "evaluation_protocol": "step-2 entry gate, protocol section 7 (thresholds frozen before any grounding call), decided under parser P2",
                 "evaluation_file": WT + "reports/phase10b4_grounding_eval.json", "source_file": WT + "reports/phase10b4_grounding_eval.json",
                 "source_sha256": eval_sha, "source_line_or_json_key": "entry_gate", "prediction_file": None, "prediction_sha256": None,
                 "extra_metrics": {**{f"gate_P2_{k}": v for k, v in g2.items()}, "gate_P0_pass": E["entry_gate"]["P0"]["pass"],
                                   "gate_pass_with_draft_as_gt": X["draft_as_gt"]["gate"]["pass"]},
                 "leaderboard_exclusion_reason": "not executed: the step-2 entry gate failed",
                 "notes": "not run: items 1-3 fail under P2 (query G03 working-end success 0.467 < 0.60, confusion 0.20 > 0.10, reference 0.567 < 0.60), "
                          "all four under P0; STOP also with the unreviewed AI draft as GT"})
    out = {"schema": "surgir-experiment-result/v1",
           "phase": {"code": "P10B4", "order": 37, "label": "Phase 10B.4 VLM-assisted semantic grounding and visual evidence diagnosis (step 1; step 2 not run)",
                     "branch": "research/phase10b4-vlm-grounding", "results_commit": a.results_commit, "date": "2026-12-13",
                     "protocol": "SurgIR_Bench/docs/phase10b4_protocol.md", "report": "reports/phase10b4_grounding_pilot.md", "config": None,
                     "hypothesis": "a frozen VLM locates the instrument and its working end more reliably than R03 / fgp_v2 + PCA (Qwen locates, SigLIP2 compares)",
                     "modules": "class-free Qwen3.5-9B grounding prompt; coordinate smoke test; 1000x1000 letterbox (amendment 1); review / annotation page; evaluator",
                     "outcome": "original smoke failed, amendment-1 smoke passed (median IoU 0.9486); pilot 60/60 inferred; frozen parser P0: 21 four-null "
                                "boxes and 3 labelled-box lists count as failures (35% per image, gate item 4 cannot pass); post-hoc parser P2 "
                                "(amendment 2, before any annotation): 0 failures, parse success 100%; against the owner-reviewed AI pre-annotation "
                                "(deviation): query G03 working-end success 46.7% (G00 / G01 0%), working-end / handle confusion 20% (all on "
                                "instruments without a joint), reference 56.7%",
                     "decision": "STOP: step-2 entry gate not passed under P2 (items 1-3) and P0 (all items); step 2 not run",
                     "kept": "grounding adapter, 1000x1000 normalisation, enforced smoke gate, parser P2, prediction-blind annotation page, evaluator",
                     "dropped": "original-resolution Qwen grounding (coordinate conventions inconsistent); step 2 (Stage 3 / 4) of this phase"},
           "records": recs}
    p = Path(__file__).resolve().parents[2] / "reports" / "phase10b4_registry_summary.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(p, len(recs), "records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
