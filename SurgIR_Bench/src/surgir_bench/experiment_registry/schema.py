"""The registry record schema: one record = one method configuration x one dataset / subset x one input view x one
evaluation definition (protocol, metric level, candidate space). Every field is nullable; a missing value is None (JSON
null), never 0. Field order here is the column order of the CSV and of the JSON schema.
"""
from __future__ import annotations

from typing import Any

# --------------------------------------------------------------------------------------------------------- enums
EXPERIMENT_ROLES = ("BASELINE", "MAIN_METHOD", "ABLATION", "DIAGNOSTIC", "ORACLE", "SENSITIVITY", "NEGATIVE_RESULT",
                    "ENGINEERING_TEST")
STATUSES = ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "NOT_EXECUTED", "RUNNING", "BLOCKED", "GATE_NOT_PASSED",
            "SERVER_RESULT_NOT_SYNCED")
VERIFICATION = ("VERIFIED_ARTIFACT", "VERIFIED_REPORT", "PARTIALLY_VERIFIED", "UNVERIFIED", "CONFLICT", "NOT_AVAILABLE",
                "RUNNING", "FAILED", "BLOCKED", "GATE_NOT_PASSED")
VIEWS = ("TOPCAM_ONLY", "SIDEVIEW_ONLY", "DUAL_VIEW", "SINGLE_IMAGE", "MULTI_VIEW", "MIXED_VIEW", "UNKNOWN",
         "NOT_APPLICABLE")
TRAINING_REGIMES = ("TRAINING_FREE", "ZERO_SHOT", "LINEAR_PROBE", "FULL_FINE_TUNING", "OTHER_SUPERVISED", "UNKNOWN")
METRIC_LEVELS = ("RECORD", "UNIQUE_PAIR", "UNIQUE_IMAGE", "QUERY_GROUP")
TYPE_BASES = ("EVAL_TYPE", "KB_TYPE", "CLASS_LABEL", "STRICT_ANSWER", "UNIFIED_ANSWER", "FAMILY", "G3_TYPE", "NONE")
SUPERVISED_VIEW_REGIMES = ("TOPCAM_TRAIN_TOPCAM_TEST", "DUAL_TRAIN_TOPCAM_TEST", "DUAL_TRAIN_DUAL_TEST",
                           "NOT_SUPERVISED")

# ------------------------------------------------------------------------------------------------------- fields
# (name, json type, group, description)
FIELDS: list[tuple[str, str, str, str]] = [
    # identity
    ("record_id", "string", "identity", "unique id of this evaluation record (phase:arm|dataset:split:subset|view|protocol:level:space)"),
    ("experiment_id", "string", "identity", "phase-namespaced method arm id as in the source, e.g. P10B1:G2-R03@top"),
    ("run_id", "string", "identity", "id of the produced predictions (experiment_id + dataset/split/subset); several evaluations may share one run"),
    ("evaluation_id", "string", "identity", "run_id + evaluation protocol + metric level + candidate space"),
    ("run_identity_key", "string", "identity", "hash of dataset manifest, method config, view, KB, candidate vocabulary and evaluation definition; equal keys and equal metrics = the same run reported by several sources"),
    ("duplicate_group_id", "string", "identity", "records that are the same run (same identity key, same metrics) share this id"),
    ("is_primary_in_duplicate_group", "boolean", "identity", "the one record of a duplicate group that enters leaderboards"),
    ("phase", "string", "identity", "phase code, e.g. P10B1"),
    ("phase_label", "string", "identity", "human-readable phase name"),
    ("phase_order", "integer", "identity", "chronological order of the phase"),
    ("original_method_id", "string", "identity", "arm id exactly as written in the source (may repeat across phases)"),
    ("canonical_method_name", "string", "identity", "registry canonical method name (method_registry.yaml)"),
    ("method_family", "string", "identity", "method family for filtering (e.g. supervised, zero-shot VLM, global retrieval, local matching)"),
    ("method_version", "string", "identity", "version tag of the method configuration"),
    ("method_aliases", "array", "identity", "other names of the same configuration"),
    ("parent_method", "string", "identity", "the method this arm modifies or ablates"),
    ("method_description", "string", "identity", "one-line description of the arm"),
    ("method_config_hash", "string", "identity", "sha256 (16 hex) of the canonical component configuration"),
    ("experiment_role", "string", "identity", "|".join(EXPERIMENT_ROLES)),
    ("status", "string", "identity", "|".join(STATUSES)),
    ("run_date", "string", "identity", "date of the run or evaluation (YYYY-MM-DD)"),
    ("git_branch", "string", "identity", "branch holding the phase's code / results"),
    ("git_commit", "string", "identity", "results commit of the phase (or the run's recorded code commit)"),
    # dataset
    ("dataset", "string", "dataset", "UFG-SIC | HOSPI-Tools | SurgIR-KB (KB-only)"),
    ("dataset_group", "string", "dataset", "e.g. dev_v2, test_v2, full_1130, G1, G1+G2, G3, matched_ufg_topcam"),
    ("split", "string", "dataset", "dev | test | full | external"),
    ("split_version", "string", "dataset", "e.g. v2_seed42"),
    ("sample_manifest", "string", "dataset", "repo-relative path of the sample list / manifest"),
    ("sample_manifest_hash", "string", "dataset", "sha256 of the sample manifest when recorded"),
    ("subset_name", "string", "dataset", "subset inside the dataset group (all, GS, Ortho, Covered, ...)"),
    ("n_records", "integer", "dataset", "number of evaluated records"),
    ("n_unique_images", "integer", "dataset", "number of unique query images"),
    ("n_unique_image_pairs", "integer", "dataset", "number of unique image pairs (UFG-SIC dual view)"),
    ("n_evaluation_types", "integer", "dataset", "number of ground-truth evaluation types present"),
    ("n_evaluation_families", "integer", "dataset", "number of ground-truth families present"),
    # view
    ("input_view", "string", "view", "|".join(VIEWS)),
    ("is_strict_single_view", "boolean", "view", "true only if no stage (query image, global features, text retrieval, candidates, local matching, rerank, VLM prompt) uses another view"),
    ("n_input_images", "integer", "view", "images per record at inference"),
    ("global_i2i_view", "string", "view", "view(s) used by global image-to-image retrieval"),
    ("global_i2t_view", "string", "view", "view(s) used by image-to-text retrieval"),
    ("local_matching_view", "string", "view", "view(s) used by local patch matching"),
    ("candidate_generation_view", "string", "view", "view(s) used to build the candidate set"),
    ("training_input_view", "string", "view", "view(s) used in task training (supervised only)"),
    ("inference_input_view", "string", "view", "view(s) given to the model at inference"),
    ("view_aggregation_method", "string", "view", "how views are combined"),
    ("supervised_view_regime", "string", "view", "|".join(SUPERVISED_VIEW_REGIMES)),
    # training
    ("training_regime", "string", "training", "|".join(TRAINING_REGIMES)),
    ("training_free", "boolean", "training", "no task training (independent of external knowledge use)"),
    ("task_training_samples", "integer", "training", "task-labelled training units"),
    ("training_split", "string", "training", "split used for training"),
    ("training_manifest_hash", "string", "training", "sha256 of the training manifest / GT file"),
    ("model_frozen", "boolean", "training", "backbone frozen"),
    ("linear_probe", "boolean", "training", ""),
    ("fine_tuning", "boolean", "training", ""),
    ("uses_task_labels", "boolean", "training", "uses UFG-SIC / HOSPI task labels for training or selection"),
    ("uses_llm", "boolean", "training", "an LLM is used (e.g. for knowledge extraction)"),
    ("uses_vlm", "boolean", "training", "a VLM is called at inference"),
    ("training_seeds", "array", "training", "seeds of the supervised runs"),
    # KB
    ("uses_external_kb", "boolean", "kb", "uses SurgIR-KB or other external knowledge"),
    ("kb_version", "string", "kb", "KB v1 | FineG KB v1 | KB v1+KB v2 | KB v1+KB v3 ... | Text KB 1.0 | KB v1 + G3 extension | none"),
    ("kb_fingerprint", "string", "kb", "fingerprint / hash recorded for the KB"),
    ("visual_kb_version", "string", "kb", ""),
    ("visual_kb_fingerprint", "string", "kb", ""),
    ("text_kb_version", "string", "kb", ""),
    ("text_kb_fingerprint", "string", "kb", ""),
    ("kb_extension", "string", "kb", "extension overlay, e.g. kb_v1_extended_g3"),
    ("n_kb_types", "integer", "kb", "types indexed by the KB"),
    ("n_reference_images", "integer", "kb", "reference images used"),
    ("n_reference_photos", "integer", "kb", ""),
    ("n_reference_illustrations", "integer", "kb", ""),
    ("text_knowledge_type", "string", "kb", "names | names+aliases | morphology | discriminative | ..."),
    # candidate space
    ("candidate_space", "string", "candidates", "KB94 | KB94_DEV_SEEN24 | SUP24 | G3_112 | G3_125 | HOSPI_SHARED10 | OPEN_GENERATIVE | TOPK_CANDIDATES | GT_RESTRICTED | KB_ONLY_POOL"),
    ("candidate_vocab_hash", "string", "candidates", "sha256 of the candidate vocabulary / taxonomy when recorded"),
    ("n_candidate_types", "integer", "candidates", "size of the label space the method ranks or chooses from"),
    ("n_supported_types", "integer", "candidates", "types the method can output that occur in the evaluation"),
    ("n_covered_test_records", "integer", "candidates", "records whose GT type is in the candidate space"),
    ("candidate_top_k", "integer", "candidates", "size of the candidate list passed to a re-ranker / VLM"),
    ("candidate_generator", "string", "candidates", "retriever that builds the candidate list"),
    ("candidate_mapping_version", "string", "candidates", "label mapping version (e.g. HOSPI mapping)"),
    ("evaluation_taxonomy_version", "string", "candidates", "e.g. bp1_taxonomy_v1 (93 eval types), kb_type, hospi_mapping_v1"),
    ("output_constraint", "string", "candidates", "CLOSED_SET | TOPK_CLOSED | OPEN_TEXT_MAPPED | OPEN_TEXT_WITH_CANDIDATES"),
    # components
    ("image_encoder", "string", "components", ""),
    ("image_encoder_revision", "string", "components", ""),
    ("text_encoder", "string", "components", ""),
    ("vlm_model", "string", "components", ""),
    ("vlm_revision", "string", "components", ""),
    ("decoding_configuration", "string", "components", ""),
    ("thinking_enabled", "boolean", "components", ""),
    ("input_resolution", "string", "components", ""),
    ("global_i2i", "string", "components", ""),
    ("global_i2t", "string", "components", ""),
    ("text_representation", "string", "components", ""),
    ("text_aggregation", "string", "components", ""),
    ("reference_rotation", "string", "components", ""),
    ("query_roi_method", "string", "components", ""),
    ("reference_roi_method", "string", "components", ""),
    ("local_feature_layer", "string", "components", ""),
    ("local_patch_matching", "string", "components", ""),
    ("reference_aggregation", "string", "components", ""),
    ("reference_discriminability_correction", "string", "components", ""),
    ("fusion_method", "string", "components", ""),
    ("rrf_k", "integer", "components", ""),
    ("fusion_weights", "string", "components", ""),
    ("reranking_method", "string", "components", ""),
    # metrics (fractions in [0, 1]; counts are integers)
    ("l1_accuracy", "number", "metrics", ""),
    ("l2_accuracy", "number", "metrics", "type-level accuracy (the main metric)"),
    ("l3_accuracy", "number", "metrics", "strict L3 (variant) accuracy"),
    ("l1_macro_f1", "number", "metrics", ""),
    ("l2_macro_f1", "number", "metrics", ""),
    ("l3_macro_f1", "number", "metrics", ""),
    ("macro_precision", "number", "metrics", ""),
    ("macro_recall", "number", "metrics", ""),
    ("mrr", "number", "metrics", ""),
    ("recall_at_1", "number", "metrics", ""),
    ("recall_at_3", "number", "metrics", ""),
    ("recall_at_5", "number", "metrics", ""),
    ("recall_at_10", "number", "metrics", ""),
    ("recall_at_20", "number", "metrics", ""),
    ("unique_image_l2_accuracy", "number", "metrics", ""),
    ("unique_pair_l2_accuracy", "number", "metrics", ""),
    ("corrected", "integer", "metrics", "records corrected vs comparison_baseline_id"),
    ("corrupted", "integer", "metrics", "records corrupted vs comparison_baseline_id"),
    ("net_correction", "integer", "metrics", ""),
    ("corruption_rate", "number", "metrics", ""),
    ("conditional_correction_rate", "number", "metrics", ""),
    ("candidate_gt_coverage", "number", "metrics", "share of records whose GT is in the candidate list"),
    ("l2_ci_low", "number", "metrics", "95% CI of L2 (or of the L2 difference when comparison_baseline_id is set)"),
    ("l2_ci_high", "number", "metrics", ""),
    ("p_value", "number", "metrics", ""),
    ("adjusted_p_value", "number", "metrics", ""),
    ("comparison_baseline_id", "string", "metrics", "record / arm the correction counts and p values refer to"),
    ("metric_unit", "string", "metrics", "fraction (0-1) for rates"),
    ("metric_level", "string", "metrics", "|".join(METRIC_LEVELS)),
    ("metric_type_basis", "string", "metrics", "|".join(TYPE_BASES)),
    ("evaluation_protocol", "string", "metrics", "evaluator / scoring definition"),
    ("evaluation_mode", "string", "metrics", "STRICT | UNIFIED | RANKING | CLASSIFICATION"),
    ("evaluator_version", "string", "metrics", ""),
    ("seed_metrics", "object", "metrics", "per-seed main metrics"),
    ("seed_mean", "number", "metrics", "mean L2 over seeds"),
    ("seed_std", "number", "metrics", "sd of L2 over seeds"),
    ("is_oracle", "boolean", "metrics", "oracle / upper bound (never in real-method leaderboards)"),
    ("extra_metrics", "object", "metrics", "other recorded metrics (named as in the source)"),
    # efficiency
    ("hardware", "string", "efficiency", ""),
    ("model_parameters", "integer", "efficiency", ""),
    ("trainable_parameters", "integer", "efficiency", ""),
    ("training_time_s", "number", "efficiency", ""),
    ("offline_index_time_s", "number", "efficiency", ""),
    ("online_inference_ms_per_record", "number", "efficiency", "full online latency per record"),
    ("encoding_ms_per_record", "number", "efficiency", ""),
    ("retrieval_ms_per_record", "number", "efficiency", "ranking only (often with cached features)"),
    ("local_matching_ms_per_record", "number", "efficiency", ""),
    ("vlm_latency_ms_per_call", "number", "efficiency", ""),
    ("peak_gpu_memory_mb", "number", "efficiency", ""),
    ("peak_system_memory_mb", "number", "efficiency", ""),
    ("llm_api_calls", "integer", "efficiency", "VLM / LLM calls"),
    ("input_tokens", "integer", "efficiency", ""),
    ("output_tokens", "integer", "efficiency", ""),
    ("api_cost_usd", "number", "efficiency", "recorded cost (unverified price)"),
    ("cache_storage_gb", "number", "efficiency", ""),
    ("uses_precomputed_cache", "boolean", "efficiency", "timing measured with cached features (not full online inference)"),
    ("timing_notes", "string", "efficiency", ""),
    # provenance
    ("source_file", "string", "provenance", "logical path of the primary source (main:, wt:<worktree>:, git:<commit>:)"),
    ("source_line_or_json_key", "string", "provenance", "JSON key path or Markdown table row of the value"),
    ("source_commit", "string", "provenance", "commit that last changed a tracked source; null for git-ignored artifacts"),
    ("source_sha256", "string", "provenance", "sha256 of the source file at registry build time"),
    ("sources", "array", "provenance", "every source reference that reports this record"),
    ("prediction_file", "string", "provenance", "logical path of the raw predictions / rankings"),
    ("prediction_sha256", "string", "provenance", "sha256 of the predictions (or of the per-sample prediction block)"),
    ("evaluation_file", "string", "provenance", "logical path of the evaluation output"),
    ("config_file", "string", "provenance", "repo-relative config"),
    ("protocol_file", "string", "provenance", "repo-relative protocol document"),
    ("report_file", "string", "provenance", "repo-relative formal report"),
    ("verification_status", "string", "provenance", "|".join(VERIFICATION)),
    ("conflict_ids", "array", "provenance", "ids in result_conflicts.md"),
    ("leaderboard_eligible", "boolean", "provenance", "may enter a comparable leaderboard"),
    ("leaderboard_exclusion_reason", "string", "provenance", ""),
    ("condition_key", "string", "provenance", "comparable-condition signature used by the leaderboards"),
    ("notes", "string", "provenance", ""),
]

FIELD_NAMES = [f[0] for f in FIELDS]
FIELD_TYPES = {f[0]: f[1] for f in FIELDS}
METRIC_FIELDS = [f[0] for f in FIELDS if f[2] == "metrics" and f[1] in ("number", "integer")]
MAIN_METRICS = ["l1_accuracy", "l2_accuracy", "l2_macro_f1", "mrr", "recall_at_1", "recall_at_5", "recall_at_10",
                "recall_at_20", "unique_pair_l2_accuracy", "unique_image_l2_accuracy"]


def empty_record() -> dict[str, Any]:
    return {name: None for name in FIELD_NAMES}


def json_schema() -> dict[str, Any]:
    props = {}
    for name, typ, group, desc in FIELDS:
        t = [typ, "null"]
        entry: dict[str, Any] = {"type": t, "description": desc, "x-group": group}
        if name == "experiment_role":
            entry["enum"] = list(EXPERIMENT_ROLES) + [None]
        elif name == "status":
            entry["enum"] = list(STATUSES) + [None]
        elif name == "verification_status":
            entry["enum"] = list(VERIFICATION) + [None]
        elif name == "input_view":
            entry["enum"] = list(VIEWS) + [None]
        elif name == "training_regime":
            entry["enum"] = list(TRAINING_REGIMES) + [None]
        elif name == "metric_level":
            entry["enum"] = list(METRIC_LEVELS) + [None]
        elif name == "supervised_view_regime":
            entry["enum"] = list(SUPERVISED_VIEW_REGIMES) + [None]
        if typ == "array":
            entry["items"] = {}
        props[name] = entry
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "surgir-experiment-registry/record/v1",
        "title": "SurgIR Experiment Registry evaluation record",
        "type": "object",
        "required": ["record_id", "experiment_id", "phase", "status", "verification_status"],
        "additionalProperties": False,
        "properties": props,
    }


def validate_record(rec: dict[str, Any]) -> list[str]:
    """Light validation (no jsonschema dependency): unknown keys, types, enums, rates in [0, 1]."""
    errs = []
    for k in rec:
        if k not in FIELD_TYPES:
            errs.append(f"unknown field {k}")
    for name, typ in FIELD_TYPES.items():
        v = rec.get(name)
        if v is None:
            continue
        ok = {"string": isinstance(v, str), "number": isinstance(v, (int, float)) and not isinstance(v, bool),
              "integer": isinstance(v, int) and not isinstance(v, bool), "boolean": isinstance(v, bool),
              "array": isinstance(v, list), "object": isinstance(v, dict)}[typ]
        if not ok:
            errs.append(f"{name}: expected {typ}, got {type(v).__name__}")
    for name, allowed in (("experiment_role", EXPERIMENT_ROLES), ("status", STATUSES),
                          ("verification_status", VERIFICATION), ("input_view", VIEWS),
                          ("training_regime", TRAINING_REGIMES), ("metric_level", METRIC_LEVELS),
                          ("supervised_view_regime", SUPERVISED_VIEW_REGIMES)):
        v = rec.get(name)
        if v is not None and v not in allowed:
            errs.append(f"{name}: {v!r} not in enum")
    for name in METRIC_FIELDS:
        v = rec.get(name)
        if v is None or FIELD_TYPES[name] != "number" or name in ("p_value", "adjusted_p_value", "l2_ci_low", "l2_ci_high"):
            continue
        if name.startswith(("l1_", "l2_", "l3_", "macro_", "recall_", "unique_", "candidate_", "corruption", "conditional")):
            if not (-1e-9 <= v <= 1 + 1e-9):
                errs.append(f"{name}: {v} outside [0, 1]")
    if rec.get("input_view") == "TOPCAM_ONLY" and rec.get("is_strict_single_view") is not True:
        errs.append("TOPCAM_ONLY requires is_strict_single_view = true (use MIXED_VIEW otherwise)")
    return errs
