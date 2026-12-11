#!/usr/bin/env python3
"""Write the HOSPI G3 (Phase 9B) summary for the SurgIR Experiment Registry (schema surgir-experiment-result/v1).

  python scripts/hospi_g3_registry_summary.py --results-commit <sha of the G3 results commit>

Reads only the evaluator output SurgIR_Bench/reports/hospi_g3_eval.json (scripts/eval_hospi_g3_benchmark.py) and writes
../reports/hospi_g3_registry_summary.json: 22 methods x 5 populations (protocol A), protocol B for B05 / B06, the
B13 + B14 oracle, table C fields for B11 / B16 / B17 and the pre-registered comparisons. Every number is copied from the
evaluation JSON; nothing is recomputed or estimated. Paths are repository-relative (logical wt:<worktree>: / main:).
The Mac retrieval records keep the field values the registry adapter used for them (same record ids).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH / "src"))

from surgir_bench.common import read_json, sha256_file  # noqa: E402

SCHEMA = "surgir-experiment-result/v1"
POPS = ("G3-All", "G3-Covered", "Uncovered", "General Surgery", "Orthopaedics")
EVAL_PROTOCOL = "hospi_g3 evaluator (G3 eval types)"           # = the registry adapter's string (record ids unchanged)
PROTO_B = EVAL_PROTOCOL + ", protocol B (112 indexed types)"
MAC_COMMIT = "5a74555"                                          # results commit of the Mac retrieval methods
SIGLIP2 = dict(image_encoder="google/siglip2-base-patch16-384", image_encoder_revision="f775b65a79762255128c981547af89addcfe0f88")
SIGLIP2_T = dict(**SIGLIP2, text_encoder="google/siglip2-base-patch16-384 (text tower)")
CLIP = dict(image_encoder="openai/clip-vit-base-patch16", text_encoder="openai/clip-vit-base-patch16 (text tower)")
DINO = dict(image_encoder="facebook/dinov2-base", image_encoder_revision="f9e44c81…", input_resolution="448 (pad to square, border median)")
QWEN = dict(vlm_model="Qwen3.5-9B (local, bf16)", vlm_revision="local snapshot (hashes in run metadata)", decoding_configuration="greedy, max_new_tokens 512",
            thinking_enabled=False)
LLM_CLEAN = dict(kb_extension="g3_llm_clean_v1", kb_fingerprint="e0fb066e… (g3_llm_clean_v1; KB v1 7ffc2306… unchanged)")
RULES_CLEAN = dict(kb_extension="g3_rules_clean_v1", kb_fingerprint="4ef103e2… (g3_rules_clean_v1; KB v1 7ffc2306… unchanged)")
FREE = dict(training_regime="TRAINING_FREE", training_free=True, task_training_samples=0, model_frozen=True, linear_probe=False, fine_tuning=False,
            uses_task_labels=False, supervised_view_regime="NOT_SUPERVISED")
ZERO = {**FREE, "training_regime": "ZERO_SHOT"}

# ---- Mac retrieval arms: canonical parent, description, components, KB version label, LLM knowledge (as in the registry adapter)
MAC = {"B12": ("DINOv2 direct retrieval (R2)", "R2, 373 + 57 references, 112 types", ("i2i",), "KB v1 + G3 extension (references)", False),
       "B13": ("SigLIP2 I2I + rotation (R12b)", "R12b with the extended references, 112 types", ("i2i",), "KB v1 + G3 extension (references)", False),
       "B14": ("SigLIP2 I2T KB v1 texts (R13)", "R13: frozen texts for base types, LLM Clean texts for G3 types", ("i2t",), "KB v1 + G3 extension (g3_llm_clean_v1 texts)", True),
       "B15": ("SurgIR-R (R14)", "R14 = RRF(B13, B14), G3 types with LLM Clean texts", ("i2i", "i2t"), "KB v1 + G3 extension (g3_llm_clean_v1 texts)", True),
       "B18": ("Name + Alias Global RRF (F-T02)", "Phase 8 F-T02: RRF(B13, names + verified aliases)", ("i2i", "i2t"), "KB v1 + G3 extension (names / aliases)", False),
       "B19": (None, "Phase 8 A07: names + discriminative attributes, top-3 similarity mean (I2T)", ("i2t",), "KB v1 + G3 extension (g3_llm_clean_v1 attributes)", True),
       "B20": ("Discriminative-attribute Global RRF (F-A07)", "Phase 8 F-A07: RRF(B13, B19)", ("i2i", "i2t"), "KB v1 + G3 extension (g3_llm_clean_v1 attributes)", True),
       "B21": ("SurgIR-R (R14)", "R14, G3 types with Rules Clean texts", ("i2i", "i2t"), "KB v1 + G3 extension (g3_rules_clean_v1 texts)", False),
       "B22": ("SigLIP2 I2T KB v1 texts (R13)", "R13, G3 types with Rules Clean texts", ("i2t",), "KB v1 + G3 extension (g3_rules_clean_v1 texts)", False)}

SUP_PARAMS = {"B01": (63848424, 61464), "B02": (63848424, 63848424), "B03": (86877952, 18456), "B04": (86877952, 86877952)}   # = phase-3 checkpoints
SUP_NAME = {"B01": ("EfficientNet-B7 Linear Probe", "LINEAR_PROBE", "torchvision efficientnet_b7 (lukemelas)"),
            "B02": ("EfficientNet-B7 Fine-tuning", "FULL_FINE_TUNING", "torchvision efficientnet_b7 (lukemelas)"),
            "B03": ("ViT-B/16 Linear Probe", "LINEAR_PROBE", "torchvision vit_b_16"),
            "B04": ("ViT-B/16 Fine-tuning", "FULL_FINE_TUNING", "torchvision vit_b_16")}


def view(comps: tuple[str, ...]) -> dict:
    out = dict(input_view="SINGLE_IMAGE", is_strict_single_view=True, n_input_images=1, inference_input_view="single image",
               view_aggregation_method="none (one view)")
    for c, f in (("i2i", "global_i2i_view"), ("i2t", "global_i2t_view"), ("cand", "candidate_generation_view")):
        if c in comps:
            out[f] = "single image"
    return out


def describe(b: str) -> dict:
    """Method / training / view / KB / candidate / component fields of one arm (no metrics)."""
    if b in MAC:
        parent, desc, comps, kbv, llm = MAC[b]
        kbx = RULES_CLEAN if b in ("B21", "B22") else (dict(kb_extension="g3_llm_clean_v1 (57 shared references)",
                                                            kb_fingerprint="e0fb066e… (57 references shared by all G3 versions)")
                                                       if b in ("B12", "B13") else LLM_CLEAN)
        return dict(canonical_method_name=f"{parent or 'SigLIP2 I2T discriminative attributes (A07)'} + G3 extension [{kbv.split('(')[-1].rstrip(')')}]",
                    parent_method=parent, method_family="global retrieval", method_description=desc, uses_llm=llm, uses_vlm=False,
                    experiment_role="MAIN_METHOD" if b in ("B15", "B18") else ("ABLATION" if b in ("B19", "B20", "B21", "B22") else "BASELINE"),
                    **FREE, **view(comps), uses_external_kb=True, kb_version=kbv, **kbx, n_kb_types=112,
                    candidate_space="G3_112", n_candidate_types=112, output_constraint="CLOSED_SET",
                    evaluation_taxonomy_version="G3 extended taxonomy (94 + 18 indexed types; G3 eval types)",
                    candidate_mapping_version="hospi g3 mapping", **(SIGLIP2 if b != "B12" else DINO),
                    **(dict(fusion_method="RRF", rrf_k=60) if "i2i" in comps and "i2t" in comps else {}))
    if b in SUP_NAME:
        name, regime, enc = SUP_NAME[b]
        lp = regime == "LINEAR_PROBE"
        return dict(canonical_method_name=f"{name} (TopCam-trained)", method_family="supervised",
                    method_description=f"{name}: phase-3 checkpoints trained on the 94 dev_v2 TopCam images (3 seeds), single-image prediction on G3 "
                                       "(24-class head, no G3 type: L2 structurally 0, L1 only)",
                    experiment_role="BASELINE", training_regime=regime, training_free=False, task_training_samples=94, training_split="dev_v2",
                    model_frozen=lp, linear_probe=lp, fine_tuning=not lp, uses_task_labels=True, training_seeds=[42, 123, 2026],
                    supervised_view_regime="TOPCAM_TRAIN_TOPCAM_TEST", training_input_view="TopCam", uses_llm=False, uses_vlm=False,
                    **view(()), uses_external_kb=False, kb_version="none", candidate_space="SUP24", n_candidate_types=24,
                    output_constraint="CLOSED_SET (24-class supervised head)", evaluation_taxonomy_version="bp1_taxonomy_v1",
                    image_encoder=enc, input_resolution="384", model_parameters=SUP_PARAMS[b][0], trainable_parameters=SUP_PARAMS[b][1],
                    leaderboard_eligible=False, leaderboard_exclusion_reason="L2 structurally 0: the 24-class head contains no G3 type (L1 only)")
    names = dict(uses_external_kb=False, kb_version="none (type names only)", n_kb_types=125, text_knowledge_type="canonical names (94 + 31 G3)")
    if b in ("B05", "B06"):
        return dict(canonical_method_name="CLIP Zero-shot" if b == "B05" else "SigLIP2 Zero-shot", method_family="zero-shot encoder",
                    method_description=f"{'CLIP ViT-B/16' if b == 'B05' else 'SigLIP2'} zero-shot, template 'a photo of a surgical instrument called {{name}}.' "
                                       "over 125 names (94 base + 31 G3)", experiment_role="BASELINE", **ZERO, uses_llm=False, uses_vlm=False,
                    **view(("i2t",)), **names, candidate_space="G3_125", n_candidate_types=125, output_constraint="CLOSED_SET",
                    evaluation_taxonomy_version="G3 extended taxonomy (G3 eval types)", **(CLIP if b == "B05" else SIGLIP2_T),
                    global_i2t="SigLIP2 name prompts" if b == "B06" else "CLIP name prompts", text_representation="canonical names",
                    model_parameters=149620737 if b == "B05" else 375479810, trainable_parameters=0)
    gen = dict(candidate_space="OPEN_GENERATIVE", output_constraint="OPEN_TEXT_MAPPED",
               evaluation_taxonomy_version="bp1_taxonomy_v1 unified_type_v1 answer mapping + 31 G3 canonical names / verified aliases",
               method_version="single-image prompt (HOSPI phase 3)", trainable_parameters=0)
    if b == "B07":
        return dict(canonical_method_name="Qwen3.5-9B Zero-shot", method_family="zero-shot VLM", experiment_role="BASELINE",
                    method_description="Qwen3.5-9B zero-shot naming (phase-3 single-image prompt), greedy decoding", **ZERO, uses_llm=False,
                    uses_vlm=True, **view(()), uses_external_kb=False, kb_version="none", **gen, **QWEN)
    if b == "B08":
        return dict(canonical_method_name="qwen4-max Zero-shot (controlled)", method_family="zero-shot VLM", experiment_role="BASELINE",
                    method_description="qwen4-max API zero-shot, controlled decoding (temperature 0, 512 tokens), phase-3 single-image prompt",
                    **ZERO, uses_llm=False, uses_vlm=True, **view(()), uses_external_kb=False, kb_version="none", **gen,
                    vlm_model="qwen4-max (API)", vlm_revision="not returned by the provider", decoding_configuration="temperature 0, max 512",
                    thinking_enabled=False)
    if b == "B09":
        return dict(canonical_method_name="Text RAG (E2) + G3 extension [Text KB 1.0 + G3 documents]", parent_method="Text RAG (E2)",
                    method_family="RAG VLM", experiment_role="BASELINE",
                    method_description="Qwen3.5-9B describe call -> BM25 top 5 over Text KB 1.0 + G3 documents -> answer call", **FREE,
                    uses_llm=True, uses_vlm=True, **view(()), uses_external_kb=True, kb_version="Text KB 1.0 + G3 documents",
                    text_kb_version="text_kb-1.0+g3_llm_clean_v1", text_kb_fingerprint="text_kb-1.0+17ac6e2f6202 rows unchanged + G3 rows",
                    **gen, **QWEN, global_i2t="VLM description -> BM25 text KB retrieval")
    if b == "B10":
        return dict(canonical_method_name="FineG-RAG (adapted, E3 01500004) + G3 extension [57 G3 references]",
                    parent_method="FineG-RAG (adapted, E3 01500004)", method_family="RAG VLM", experiment_role="BASELINE",
                    method_description="DINOv2 FineG KB (373 + 57 G3 references, 112 types) top-1 group + Qwen3.5-9B", **FREE, uses_llm=True,
                    uses_vlm=True, **view(("i2i",)), uses_external_kb=True, kb_version="FineG KB v1 + G3 references",
                    kb_fingerprint="a78dea87… (fineg_kb_v1_g3; FineG KB v1 51316b15… unchanged)", visual_kb_version="fineg_kb_v1_g3",
                    n_kb_types=112, n_reference_images=430, **gen, **DINO, vlm_model=QWEN["vlm_model"], vlm_revision=QWEN["vlm_revision"],
                    decoding_configuration="greedy", global_i2i="DINOv2 FineG KB mean vectors")
    if b == "B11":
        return dict(canonical_method_name="SurgIR-V + G3 extension [g3_llm_clean_v1]", parent_method="SurgIR-V", method_family="candidate-assisted VLM",
                    experiment_role="MAIN_METHOD",
                    method_description="B15 (R14, LLM Clean) top-5 candidate names + verified aliases + Qwen3.5-9B, single image", **FREE,
                    uses_llm=True, uses_vlm=True, **view(("i2i", "i2t", "cand")), uses_external_kb=True, kb_version="KB v1 + G3 extension (g3_llm_clean_v1)",
                    **LLM_CLEAN, n_kb_types=112, candidate_space="TOPK_CANDIDATES", candidate_top_k=5, candidate_generator="B15 SurgIR-R (R14, LLM Clean)",
                    output_constraint="OPEN_TEXT_WITH_CANDIDATES",
                    evaluation_taxonomy_version=gen["evaluation_taxonomy_version"], method_version=gen["method_version"], trainable_parameters=0,
                    **SIGLIP2_T, **QWEN, fusion_method="RRF(R12b, R13)", rrf_k=60)
    if b == "B16":
        return dict(canonical_method_name="RAR (CLIP) + G3 extension [57 G3 references]", parent_method="RAR (CLIP)", method_family="RAG VLM",
                    experiment_role="BASELINE", method_description="RAR re-implementation: CLIP kNN over 430 references (112 types), Qwen3.5-9B ranks the top 5",
                    **FREE, uses_llm=False, uses_vlm=True, **view(("i2i", "cand")), uses_external_kb=True, kb_version="FineG KB v1 + G3 references (CLIP memory)",
                    kb_fingerprint="a78dea87… (fineg_kb_v1_g3)", n_kb_types=112, n_reference_images=430, candidate_space="G3_112", n_candidate_types=112,
                    candidate_top_k=5, candidate_generator="CLIP kNN", output_constraint="TOPK_CLOSED",
                    evaluation_taxonomy_version="G3 extended taxonomy (G3 eval types)", method_version=gen["method_version"], **CLIP,
                    vlm_model=QWEN["vlm_model"], vlm_revision=QWEN["vlm_revision"], trainable_parameters=0)
    if b == "B17":
        return dict(canonical_method_name="G2D (CLIP)", method_family="RAG VLM", experiment_role="BASELINE",
                    method_description="G2D re-implementation: CLIP over 125 names, adaptive-K shortlist, Qwen3.5-9B verifier (route B)", **FREE,
                    uses_llm=False, uses_vlm=True, **view(("i2t", "cand")), **names, candidate_space="G3_125", n_candidate_types=125,
                    candidate_generator="CLIP name ranking (adaptive K)", output_constraint="TOPK_CLOSED",
                    evaluation_taxonomy_version="G3 extended taxonomy (G3 eval types)", method_version=gen["method_version"], **CLIP,
                    vlm_model=QWEN["vlm_model"], vlm_revision=QWEN["vlm_revision"], trainable_parameters=0)
    raise KeyError(b)


def metrics(p: dict) -> dict:
    out = dict(l1_accuracy=p.get("L1_acc"), l2_accuracy=p.get("L2_acc"), l1_macro_f1=p.get("L1_macro_f1"), l2_macro_f1=p.get("L2_macro_f1"),
               macro_recall=p.get("macro_recall"))
    for k, f in (("R@1", "recall_at_1"), ("R@3", "recall_at_3"), ("R@5", "recall_at_5"), ("R@10", "recall_at_10"), ("R@20", "recall_at_20"),
                 ("MRR", "mrr"), ("candidate_coverage", "candidate_gt_coverage")):
        if p.get(k) is not None:
            out[f] = p[k]
    extra = {k: p[k] for k in ("folder_macro_L2_acc", "n_folders", "map_status") if p.get(k) is not None}
    if p.get("seeds"):
        out.update(seed_mean=p["L2_acc"], seed_std=(p.get("sd") or {}).get("L2_acc"), seed_metrics=p["seeds"])
        extra["seed_sd"] = p.get("sd")
    out["extra_metrics"] = extra
    return {k: v for k, v in out.items() if v is not None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-commit", required=True, help="commit that froze the G3 results (reports + evaluator)")
    ap.add_argument("--date", default="2026-12-11")
    a = ap.parse_args()
    wt = f"wt:{ROOT.name}:" if ROOT.parent.name == "worktrees" else "main:"
    ev_path = BENCH / "reports" / "hospi_g3_eval.json"
    ev = read_json(ev_path)
    if ev.get("version") != "hospi_g3_eval_v2" or any(s != "complete" for s in ev["status"].values()):
        raise SystemExit("hospi_g3_eval.json is not the final hospi_g3_eval_v2 output with all 22 methods")
    sample_sha = sha256_file(BENCH / "data" / "hospi" / "g3" / "hospi_g3.json")
    n_types = {pop: len(ev["methods"]["B15"][pop]["per_class"]) for pop in POPS}
    stats = ev["statistics"]
    eff = ev["efficiency"]
    rr = ev["rr"]
    records = []

    def base(b: str, pop: str) -> dict:
        n = ev["populations"][pop]
        d = dict(original_method_id=b, status="COMPLETED", run_date=a.date, git_branch="research/hospi-g3-benchmark",
                 git_commit=MAC_COMMIT if b in MAC else a.results_commit, dataset="HOSPI-Tools", dataset_group="G3", split="external",
                 split_version="G3 single-instrument amendment (5,531 frames)", sample_manifest="SurgIR_Bench/data/hospi/g3/hospi_g3.json (local)",
                 sample_manifest_hash=sample_sha, subset_name=pop, n_records=n, n_unique_images=n, n_evaluation_types=n_types[pop],
                 metric_level="RECORD", metric_type_basis="G3_TYPE", evaluation_protocol=EVAL_PROTOCOL, evaluation_mode="UNIFIED",
                 evaluator_version=ev["version"], evaluation_file=f"{wt}SurgIR_Bench/reports/hospi_g3_eval.json",
                 protocol_file="SurgIR_Bench/docs/hospi_g3_benchmark_protocol.md", report_file="reports/hospi_g3_benchmark_results.md",
                 config_file="SurgIR_Bench/configs/hospi_external/benchmark_g3/g3.yaml")
        files = ev["runs"].get(b) or []
        if files:
            d["prediction_file"] = f"{wt}SurgIR_Bench/{files[0]['path']}"
            d["prediction_sha256"] = files[0]["sha256"]
        return d

    for b in [f"B{i:02d}" for i in range(1, 23)]:
        blk = ev["methods"][b]
        for pop in POPS:
            r = {**base(b, pop), **describe(b), **metrics(blk[pop])}
            r["extra_metrics"] = dict(r.get("extra_metrics") or {})
            notes = [f"population {pop}"]
            if pop == "G3-All":
                r["extra_metrics"].update(knowledge_coverage=blk["knowledge_coverage"], uncovered_error_rate=blk["uncovered_error_rate"])
                e = eff.get(b) or {}
                if e.get("online_latency_ms") is not None:
                    r["online_inference_ms_per_record"] = float(e["online_latency_ms"])
                if e.get("hardware"):
                    r["hardware"] = str(e["hardware"])
                if e.get("vlm_calls"):
                    r["llm_api_calls"] = int(e["vlm_calls"])
                if e.get("note"):
                    r["timing_notes"] = e["note"]
                if b == "B08":
                    scored = next(x for x in e["api_runs"] if x["rows"] == 5531)
                    r.update(api_cost_usd=e["api_cost_usd_all_runs"], llm_api_calls=e["api_billed_requests_all_runs"],
                             input_tokens=scored["input_tokens"], output_tokens=scored["output_tokens"],
                             timing_notes=f"cost of all billed requests (scored run + 3-image pilot + an aborted first attempt); scored run "
                                          f"US${e['api_cost_usd_scored_run']}, tokens of the scored run; {e['price_note']}")
                if b in ev["generative_mapping"]:
                    g = ev["generative_mapping"][b]
                    r["extra_metrics"]["generative_mapping"] = {k: g[k] for k in ("map_status", "predicted_g3_type", "predicted_base_type")}
                if b in ("B11", "B16", "B17"):
                    t = rr["table_c"][b]
                    c = rr["correction"][b]
                    r.update(candidate_gt_coverage=t["coverage"], corrected=t["corrected"], corrupted=t["corrupted"], net_correction=t["net"],
                             corruption_rate=t["corruption_rate"], conditional_correction_rate=t["correction_rate"])
                    r["extra_metrics"]["table_c"] = {k: t[k] for k in ("direct_L2", "n_in", "n_out", "in_candidate_acc", "out_of_candidate_acc", "candidates")}
                    if b == "B11":
                        r["extra_metrics"]["chosen_candidate_rank"] = c["chosen_candidate_rank"]
                        r["comparison_baseline_id"] = "G3:B15"
                    else:
                        r["comparison_baseline_id"] = f"candidate generator top-1 ({t['candidates']})"
                        r["extra_metrics"]["retrieval_stage"] = rr["retrieval_stage"][b]
                if b in ("B09", "B10"):
                    r["candidate_gt_coverage"] = rr["coverage_other"][b]["coverage"]
                    r["extra_metrics"]["candidates_given_to_the_vlm"] = {k: rr["coverage_other"][b][k] for k in
                                                                         ("candidates", "n_in", "n_out", "in_candidate_acc", "out_of_candidate_acc")}
            if pop in ("G3-All", "G3-Covered"):
                pre = {}
                for fam, f in stats[pop].items():
                    for k, v in f["comparisons"].items():
                        if k.split(" - ")[0] == b:
                            pre[k] = {"family": fam, "diff": v["diff"], "ci_folder": v["ci_folder"], "ci_near_duplicate_group": v["ci_near_duplicate_group"],
                                      "ci_class": v["ci_class"], "p_sign_flip": v["p_sign_flip"], "p_holm": v["p_holm"], "gained": v.get("gained"),
                                      "lost": v.get("lost")}
                if pre:
                    r["extra_metrics"]["preregistered_comparisons"] = pre
                if b == "B11":
                    v = stats[pop]["vlm"]["comparisons"]["B11 - B15"]
                    r.update(comparison_baseline_id="G3:B15", l2_ci_low=v["ci_folder"][0], l2_ci_high=v["ci_folder"][1], p_value=v["p_sign_flip"],
                             adjusted_p_value=v["p_holm"])
                    notes.append("l2_ci_low / high, p: B11 - B15 (folder-cluster bootstrap, sign-flip, Holm in the VLM family)")
            if b in SUP_NAME:
                notes.append("mean of 3 seeds")
            if b in ("B07", "B08", "B09", "B10", "B11"):
                notes.append("open answers mapped by exact frozen aliases (no fuzzy matching, no added aliases)")
            r["notes"] = "; ".join(notes)
            records.append(r)
        if "protocol_B" in blk and b in ("B05", "B06"):
            for pop, p in blk["protocol_B"].items():
                r = {**base(b, pop), **describe(b), **metrics(p)}
                r.update(experiment_role="SENSITIVITY", evaluation_protocol=PROTO_B, candidate_space="G3_112", n_candidate_types=112,
                         notes=f"protocol B: the stored 125-name ranking restricted to the 112 indexed types; population {pop}")
                records.append(r)
    for pop, val in ev["oracle_B13_B14"].items():
        n = ev["populations"][pop]
        records.append(dict(original_method_id="ORACLE-B13+B14", canonical_method_name="G3 oracle: best of SigLIP2 I2I / I2T", method_family="oracle",
                            experiment_role="ORACLE", is_oracle=True, status="COMPLETED", run_date=a.date, git_branch="research/hospi-g3-benchmark",
                            git_commit=MAC_COMMIT, dataset="HOSPI-Tools", dataset_group="G3", split="external",
                            split_version="G3 single-instrument amendment (5,531 frames)", sample_manifest="SurgIR_Bench/data/hospi/g3/hospi_g3.json (local)",
                            sample_manifest_hash=sample_sha, subset_name=pop, n_records=n, n_unique_images=n, **FREE, **view(("i2i", "i2t")),
                            uses_external_kb=True, kb_version="KB v1 + G3 extension", candidate_space="G3_112", n_candidate_types=112,
                            output_constraint="CLOSED_SET", l2_accuracy=val, metric_level="RECORD", metric_type_basis="G3_TYPE",
                            evaluation_protocol=EVAL_PROTOCOL, evaluation_mode="UNIFIED", evaluator_version=ev["version"],
                            evaluation_file=f"{wt}SurgIR_Bench/reports/hospi_g3_eval.json", leaderboard_eligible=False, leaderboard_exclusion_reason="ORACLE",
                            notes="share of images where B13 or B14 top 1 is correct (upper bound, not a method)"))
    phase = dict(code="G3", order=30, label="HOSPI G3 benchmark (Phase 9B): 22 methods on 5,531 single-instrument frames",
                 branch="research/hospi-g3-benchmark", results_commit=a.results_commit, date=a.date,
                 protocol="SurgIR_Bench/docs/hospi_g3_benchmark_protocol.md", report="reports/hospi_g3_benchmark_results.md",
                 config="SurgIR_Bench/configs/hospi_external/benchmark_g3/g3.yaml",
                 hypothesis="Extending the frozen KB with G3 knowledge (no retraining) lets training-free methods recognise 31 new instrument types.",
                 modules="B01-B22: supervised (L1 only), zero-shot encoders / VLMs, RAG VLMs, SurgIR-R / SurgIR-V with the G3 extension, Phase 8 arms, "
                         "LLM vs rules knowledge",
                 outcome="SigLIP2 zero-shot over 125 names best on G3-All (41.5%); best knowledge method B14 I2T 39.7% (48.0% covered); SurgIR-R 35.3%; "
                         "SurgIR-V 32.2% (VLM refinement -3.1 pp, n.s.); LLM = rules knowledge; supervised L2 structurally 0",
                 decision="external validation: knowledge extension recognises new types without retraining, but does not beat names-only zero-shot",
                 kept="B14 / B15 as G3 knowledge baselines; names-only SigLIP2 as the reference to beat",
                 dropped="VLM refinement as default on new types (net negative)")
    out = {"schema": SCHEMA, "phase": phase, "records": records}
    dst = ROOT / "reports" / "hospi_g3_registry_summary.json"
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(records)} records -> {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
