#!/usr/bin/env python3
"""Phase 10B.7 summary for the SurgIR Experiment Registry (surgir-experiment-result/v1) -> reports/phase10b7_registry_summary.json.

  python scripts/phase10b7_registry.py --results-commit <sha>
C00-C11 on UFG-SIC test_v2 TopCam-only (516 records / 382 unique TopCam images, 94 candidate types), one Stage-0 audit record and one
test-grounding record. test_v2 was used before (10k / 10r / 10t / 10w): records are not leaderboard-eligible.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, resolve_path, sha256_file  # noqa: E402

WT = "wt:phase10b7-grounded-multimodal-retrieval:SurgIR_Bench/"
DESC = {"C00": ("SigLIP2 name-only zero-shot (K00)", "BASELINE", False, None), "C01": ("T02 name + alias I2T", "BASELINE", False, None),
        "C02": ("A00 raw query x raw references, pooled (R12b)", "BASELINE", False, "raw"), "C03": ("A01 R03 query x raw references, pooled", "ABLATION", False, "R03 ROI"),
        "C04": ("A03 Qwen query box x raw references, pooled", "ABLATION", True, "Qwen instrument box"),
        "C05": ("A04 Qwen query box x Qwen reference boxes, pooled", "ABLATION", True, "Qwen instrument box"),
        "C06": ("R14 SurgIR-R TopCam (RRF of R12b and R13)", "BASELINE", False, "raw"), "C07": ("F-T02 = RRF(A00, T02), k = 60", "BASELINE", False, "raw"),
        "C08": ("F-Qwen = RRF(A03, T02), k = 60", "ABLATION", True, "Qwen instrument box"),
        "C09": ("T10-Qwen = rrf_topk(F-T02 Top-10, A03 scores)", "ABLATION", True, "Qwen instrument box"),
        "C10": ("F-Qwen-QR = RRF(A04, T02), k = 60 (new)", "MAIN_METHOD", True, "Qwen instrument box"),
        "C11": ("T10-Qwen-QR = rrf_topk(F-T02 Top-10, A04 scores) (new)", "MAIN_METHOD", True, "Qwen instrument box")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-commit", required=True)
    a = ap.parse_args()
    cfg = load_yaml(resolve_path("configs/phase10b7.yaml"))
    fe, fa = resolve_path("reports/phase10b7_test_eval.json"), resolve_path("reports/phase10b7_integrity_audit.json")
    E, AU = read_json(fe), read_json(fa)
    out = resolve_path(cfg["out_dir"]) / "test"
    fm = read_json(out / "features_manifest.json")
    base = {"status": "COMPLETED", "run_date": "2026-12-14", "git_branch": "research/phase10b7-grounded-multimodal-retrieval", "git_commit": a.results_commit,
            "training_free": True, "model_frozen": True, "uses_task_labels": False, "uses_llm": False, "uses_external_kb": True,
            "kb_version": "KB v1 + FineG KB v1", "kb_fingerprint": "7ffc2306…", "dataset": "UFG-SIC", "dataset_group": "test_v2", "split": "test",
            "split_version": "v2_seed42", "sample_manifest": cfg["splits"]["test"]["path"], "sample_manifest_hash": cfg["splits"]["test"]["sha256"],
            "subset_name": "all", "n_records": E["n_records"], "n_unique_images": E["n_unique_topcam_images"], "n_unique_image_pairs": E["n_duplicate_groups"],
            "input_view": "TOPCAM_ONLY", "is_strict_single_view": True, "n_input_images": 1, "inference_input_view": "TopCam",
            "candidate_space": "KB94", "n_candidate_types": 94, "n_reference_images": 373, "evaluation_taxonomy_version": "bp1_taxonomy_v1",
            "metric_unit": "fraction (0-1)", "metric_level": "RECORD", "metric_type_basis": "EVAL_TYPE", "is_oracle": False,
            "image_encoder": "google/siglip2-base-patch16-384", "image_encoder_revision": "f775b65a79762255128c981547af89addcfe0f88",
            "reference_rotation": "0 / 90 / 180 / 270, max", "reference_aggregation": "max over the type's references x angles",
            "protocol_file": "SurgIR_Bench/docs/phase10b7_protocol.md", "config_file": "SurgIR_Bench/configs/phase10b7.yaml",
            "report_file": "reports/phase10b7_test_results.md", "evaluation_protocol": "Phase 8 / 10B.0 unified evaluator; cluster bootstrap over unique TopCam images (10,000, seed 0)",
            "evaluation_file": WT + "reports/phase10b7_test_eval.json", "source_file": WT + "reports/phase10b7_test_eval.json", "source_sha256": sha256_file(fe),
            "verification_status": "VERIFIED_ARTIFACT", "leaderboard_eligible": False,
            "leaderboard_exclusion_reason": "test_v2 was used before (10k / 10r / 10t / 10w); Phase 10B.7 diagnostic evaluation of frozen methods",
            "hardware": "Mac MPS (+ A100 for Qwen grounding)", "llm_api_calls": 0}
    recs = []
    comps = {**E["primary"], **E["secondary"]}
    for n, (desc, role, qwen, roi) in DESC.items():
        m = E["methods"][n]
        rec = {**base, "original_method_id": f"{n}@test_v2-topcam", "canonical_method_name": f"Phase 10B.7 {n}", "method_description": desc, "experiment_role": role,
               "method_family": "zero-shot I2T" if n in ("C00", "C01") else ("multimodal fusion" if n in ("C06", "C07", "C08", "C10") else
                                                                              ("Top-10 re-ranking" if n in ("C09", "C11") else "global visual retrieval")),
               "training_regime": "ZERO_SHOT" if (qwen or n in ("C00", "C01")) else "TRAINING_FREE", "uses_vlm": qwen,
               "vlm_model": "Qwen3.5-9B (local snapshot)" if qwen else None, "query_roi_method": roi,
               "reference_roi_method": "Qwen instrument box (10B.6)" if n in ("C05", "C10", "C11") else ("raw" if roi else None),
               "text_knowledge_type": "names" if n == "C00" else ("names+aliases" if n in ("C01", "C07", "C08", "C09", "C10", "C11") else ("names" if n == "C06" else None)),
               "fusion_method": "RRF k = 60" if n in ("C06", "C07", "C08", "C10") else ("rrf_topk (Top-10, c = 60)" if n in ("C09", "C11") else None),
               "l1_accuracy": m["L1_acc"], "l2_accuracy": m["L2_acc"], "l2_macro_f1": m["L2_macro_f1"], "macro_recall": m["macro_recall"], "mrr": m["MRR"],
               "recall_at_1": m["R@1"], "recall_at_3": m["R@3"], "recall_at_5": m["R@5"], "recall_at_10": m["R@10"], "recall_at_20": m["R@20"],
               "unique_image_l2_accuracy": m["unique_image_L2_acc"], "unique_pair_l2_accuracy": m.get("unique_pair_L2_acc"),
               "uses_precomputed_cache": True,
               "timing_notes": (f"online Qwen grounding {E['latency']['online_qwen_ms_median']} ms per query (A100) + Mac encode {E['latency']['online_mac_encode_ms_median']} ms"
                                if qwen else "frozen historical features"),
               "prediction_file": WT + f"retrieval/phase10b7_test_v2/test/rankings/{n}.jsonl",
               "prediction_sha256": sha256_file(out / "rankings" / f"{n}.jsonl"), "source_line_or_json_key": f"methods.{n}",
               "extra_metrics": ({"grounding_coverage": E["grounding"]["coverage"], "fallback_rate": E["grounding"]["qwen_fallback_rate"]} if qwen else {}),
               "notes": "frozen before the test run; test_v2 not a blind set"}
        for c, v in comps.items():
            if c.startswith(n + "-vs-"):
                hp = v.get("holm_p", v.get("holm_p_over_5"))
                if n in ("C10", "C11"):
                    rec.update({"comparison_baseline_id": c.split("-vs-")[1], "corrected": v["records"]["corrected"], "corrupted": v["records"]["corrupted"],
                                "net_correction": v["records"]["corrected"] - v["records"]["corrupted"], "l2_ci_low": v["dL2"]["ci95"][0],
                                "l2_ci_high": v["dL2"]["ci95"][1], "p_value": v["dL2"]["p"], "adjusted_p_value": hp})
                rec["extra_metrics"].update({f"{c}_dL2": v["dL2"]["diff"], f"{c}_ci95": v["dL2"]["ci95"], f"{c}_holm_p": hp, f"{c}_verdict": v["verdict"]})
        recs.append(rec)
    g = AU["test_grounding"]
    recs.append({**base, "original_method_id": "STAGE0-INTEGRITY-AUDIT", "canonical_method_name": "Phase 10B.7 Stage-0 integrity audit", "experiment_role": "ENGINEERING_TEST",
                 "method_family": "integrity audit", "method_description": "test list hash, dev / test leakage, reference grounding cache, test grounding manifest",
                 "evaluation_protocol": "GT-free audit (protocol section 1)", "evaluation_file": WT + "reports/phase10b7_integrity_audit.json",
                 "source_file": WT + "reports/phase10b7_integrity_audit.json", "source_sha256": sha256_file(fa), "source_line_or_json_key": "lists / leakage / test_grounding",
                 "extra_metrics": {"shared_topcam_images_with_dev": AU["leakage"]["shared_topcam_sha256"], "test_near_duplicate_groups": AU["test_near_duplicate_groups"]["groups"],
                                   "test_list_equals_10B0": AU["lists"]["equals_phase10b0_registration"], "new_qwen_calls_estimated": g["new_qwen_calls"]},
                 "notes": "amendment A1 (exclusion sensitivity for the 4 shared-image records) registered before any test output",
                 "leaderboard_exclusion_reason": "audit record"})
    recs.append({**base, "original_method_id": "STAGE2-TEST-GROUNDING", "canonical_method_name": "Phase 10B.7 test_v2 query grounding (Qwen3.5-9B)",
                 "experiment_role": "ENGINEERING_TEST", "method_family": "zero-shot VLM grounding", "uses_vlm": True, "training_regime": "ZERO_SHOT",
                 "vlm_model": "Qwen3.5-9B (local snapshot)", "hardware": "NVIDIA A100 (GPU server)", "llm_api_calls": len([x for x in fm["rows"] if not x["qwen_cache_hit"]]),
                 "vlm_latency_ms_per_call": E["latency"]["online_qwen_ms_median"], "decoding_configuration": "greedy, max_new_tokens 512, batch 1, bf16", "thinking_enabled": False,
                 "evaluation_protocol": "grounding run record (frozen prompt, A1 letterbox, P2 parser, full-image fallback)",
                 "evaluation_file": WT + "retrieval/phase10b7_test_v2/test/features_manifest.json", "source_file": WT + "retrieval/phase10b7_test_v2/test/features_manifest.json",
                 "source_sha256": sha256_file(out / "features_manifest.json"), "source_line_or_json_key": "rows / qwen_fallback",
                 "extra_metrics": {"unique_images": len(fm["rows"]), "cache_hits": sum(x["qwen_cache_hit"] for x in fm["rows"]), "fallback": fm["qwen_fallback"]},
                 "notes": "0 inference errors, 0 truncations, 0 parse failures", "leaderboard_exclusion_reason": "grounding run record"})
    p1, p2 = E["primary"]["C10-vs-C07"], E["primary"]["C11-vs-C07"]
    out_ = {"schema": "surgir-experiment-result/v1",
            "phase": {"code": "P10B7", "order": 40, "label": "Phase 10B.7 semantic grounding-enhanced multimodal retrieval (frozen test_v2 TopCam-only evaluation)",
                      "branch": "research/phase10b7-grounded-multimodal-retrieval", "results_commit": a.results_commit, "date": "2026-12-14",
                      "protocol": "SurgIR_Bench/docs/phase10b7_protocol.md", "report": "reports/phase10b7_final_summary.md", "config": "SurgIR_Bench/configs/phase10b7.yaml",
                      "hypothesis": "the Qwen-grounded visual branch (A04) replaces the I2I branch of F-T02 (C10) or re-ranks its Top-10 (C11) and raises L2 beyond dev",
                      "modules": "C00-C11 on test_v2 TopCam-only; integrity audit; complementarity and per-class diagnostics",
                      "outcome": (f"C10 - C07 {p1['dL2']['diff']} [{p1['dL2']['ci95'][0]}, {p1['dL2']['ci95'][1]}] (no improvement, decline); C11 - C07 {p2['dL2']['diff']} "
                                  f"(no improvement); A04 vs raw I2I +{E['secondary']['C05-vs-C02']['dL2']['diff']} (established)"),
                      "decision": "do not adopt C10 / C11; F-T02 stays the TopCam-only L2 reference; no HOSPI run (rule: neither primary established)",
                      "kept": "A04 as a candidate-recall / family-level component (diagnostic)", "dropped": "C10 direct fusion; C11 Top-10 re-ranking as final methods"},
            "records": recs}
    p = Path(__file__).resolve().parents[2] / "reports" / "phase10b7_registry_summary.json"
    p.write_text(json.dumps(out_, ensure_ascii=False, indent=1) + "\n")
    print(p, len(recs), "records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
