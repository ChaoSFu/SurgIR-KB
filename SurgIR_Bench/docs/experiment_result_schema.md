# Experiment result schema (`surgir-experiment-result/v1`)

This document is the contract between research phases and the **SurgIR Experiment Registry**
(`SurgIR_Bench/src/surgir_bench/experiment_registry/`, outputs in `reports/experiment_registry/`).
From Phase 10B.3 on, every phase writes one standardized summary JSON next to its own evaluation output; the registry
build discovers and imports it automatically. Older phases are imported by read-only adapters (`adapters/*.py`); their
code and results are never changed.

## 1. Principles

1. **One record = one method configuration × one dataset / subset × one input view × one evaluation definition**
   (evaluation protocol, type basis, record / unique level, candidate space). Different datasets, views, candidate
   spaces or KB versions are different records; never average them into one accuracy.
2. **Missing is `null`, never 0.** A 0 is written only when the evaluator computed 0.
3. **Strict single view.** `input_view = TOPCAM_ONLY` (or `SIDEVIEW_ONLY`) and `is_strict_single_view = true` only if
   no stage uses the other view: query image, global I2I features, I2T retrieval, candidate generation, local matching,
   final re-ranking and the VLM prompt. Local evidence on TopCam with candidates from a dual-view retriever is
   `MIXED_VIEW`. Single-image external datasets (HOSPI) use `SINGLE_IMAGE`.
4. **Supervised view regime** is explicit: `TOPCAM_TRAIN_TOPCAM_TEST`, `DUAL_TRAIN_TOPCAM_TEST`, `DUAL_TRAIN_DUAL_TEST`.
   `training_free` (no task training) and `uses_external_kb` (knowledge) are separate fields.
5. **Phase-namespaced ids.** `original_method_id` is the arm id of the phase (B01, T02, R03, A05 repeat across phases);
   the registry builds `experiment_id = <phase>:<arm>`. Same id ≠ same method; equal accuracy ≠ same experiment.
6. **Oracle / upper bounds** set `experiment_role = ORACLE` and `is_oracle = true`; they never enter method rankings.
7. **Running phases** write `status = RUNNING`; only results frozen by a results commit are `COMPLETED`.
8. **Provenance.** Every number names its evaluation file and key; give the prediction / ranking file and its sha256
   when it exists. Use repository-relative paths only (no `/Users/...`, `/home/...`).

## 2. File format

Write `<checkout>/SurgIR_Bench/reports/<phase>_registry_summary.json` (any file name under `SurgIR_Bench/reports/` or
the repo-root `reports/` works; the builder recognises the schema string):

```json
{
  "schema": "surgir-experiment-result/v1",
  "phase": {
    "code": "P10B3", "order": 36, "label": "Phase 10B.3 ...",
    "branch": "research/phase10b3-...", "results_commit": "<sha of the results commit>", "date": "2026-12-12",
    "protocol": "SurgIR_Bench/docs/phase10b3_protocol.md", "report": "reports/phase10b3_final_summary.md",
    "config": "SurgIR_Bench/configs/phase10b3.yaml",
    "hypothesis": "...", "modules": "...", "outcome": "...", "decision": "GO / NO-GO / CONDITIONAL GO", "kept": "...", "dropped": "..."
  },
  "records": [
    {
      "original_method_id": "X01@top",
      "canonical_method_name": "SurgIR-MG-v1",
      "method_family": "global-local fusion",
      "method_description": "F-T02 top 10 + P02 uniform local, nested RRF",
      "experiment_role": "MAIN_METHOD", "status": "COMPLETED",
      "dataset": "UFG-SIC", "dataset_group": "dev_v2", "split": "dev", "split_version": "v2_seed42",
      "sample_manifest": "SurgIR_Bench/benchmark/splits/dev_v2_seed42.json",
      "sample_manifest_hash": "f0d98ddbd224ae58b3c3a879e03a576b0b610ab71454559dd8129e86ecbe6349",
      "subset_name": "all", "n_records": 124, "n_unique_images": 94,
      "input_view": "TOPCAM_ONLY", "is_strict_single_view": true, "n_input_images": 1,
      "global_i2i_view": "TopCam", "global_i2t_view": "TopCam", "local_matching_view": "TopCam",
      "candidate_generation_view": "TopCam", "inference_input_view": "TopCam",
      "training_regime": "TRAINING_FREE", "training_free": true, "uses_task_labels": false, "uses_vlm": false, "uses_llm": false,
      "uses_external_kb": true, "kb_version": "KB v1", "kb_fingerprint": "7ffc2306… (133 files)",
      "candidate_space": "KB94", "n_candidate_types": 94, "candidate_top_k": 10, "candidate_generator": "F-T02 (TopCam)",
      "evaluation_taxonomy_version": "bp1_taxonomy_v1 (94 KB types -> 93 evaluation types)",
      "image_encoder": "google/siglip2-base-patch16-384", "image_encoder_revision": "f775b65a79762255128c981547af89addcfe0f88",
      "fusion_method": "top-10 RRF", "rrf_k": 60,
      "l1_accuracy": 0.879, "l2_accuracy": 0.419, "l2_macro_f1": 0.27, "mrr": 0.578, "recall_at_5": null,
      "metric_level": "RECORD", "metric_type_basis": "EVAL_TYPE",
      "evaluation_protocol": "unified_type_v1 (eval types, bp1_taxonomy_v1)", "evaluation_mode": "UNIFIED",
      "corrected": 4, "corrupted": 4, "comparison_baseline_id": "P10B3:F00@top",
      "prediction_file": "wt:<worktree>:SurgIR_Bench/retrieval/<phase>/rankings/X01__top.jsonl",
      "prediction_sha256": "<sha256>",
      "verification_status": "VERIFIED_ARTIFACT"
    }
  ]
}
```

Rules for the file:

- Only fields of the table below; unknown fields are rejected. Rates are fractions in [0, 1] (`metric_unit` defaults
  to `fraction (0-1)`); confidence intervals of a **difference** go to `l2_ci_low` / `l2_ci_high` with
  `comparison_baseline_id` set.
- Report the record level (`metric_level = RECORD`) and, when the evaluator computes it, `unique_pair_l2_accuracy` /
  `unique_image_l2_accuracy` in the same record. A full metric block at the unique level is a second record with
  `metric_level = UNIQUE_PAIR` or `UNIQUE_IMAGE`.
- Seeds: one record with the mean (`seed_mean`, `seed_std`, `seed_metrics` per seed), not one record per seed.
- Not-run, gate-stopped or not-synced experiments are records too (`status` = `NOT_EXECUTED`, `GATE_NOT_PASSED`,
  `SERVER_RESULT_NOT_SYNCED`, `BLOCKED`) with all metrics `null`.
- Use the existing canonical names when the configuration is the same (see `reports/experiment_registry/method_registry.yaml`);
  the registry checks the claim: same evaluation identity with different values becomes a conflict.

## 3. Enumerations

| Field | Values |
|---|---|
| `experiment_role` | BASELINE, MAIN_METHOD, ABLATION, DIAGNOSTIC, ORACLE, SENSITIVITY, NEGATIVE_RESULT, ENGINEERING_TEST |
| `status` | COMPLETED, PARTIALLY_COMPLETED, FAILED, NOT_EXECUTED, RUNNING, BLOCKED, GATE_NOT_PASSED, SERVER_RESULT_NOT_SYNCED |
| `verification_status` | VERIFIED_ARTIFACT, VERIFIED_REPORT, PARTIALLY_VERIFIED, UNVERIFIED, CONFLICT, NOT_AVAILABLE, RUNNING, FAILED, BLOCKED, GATE_NOT_PASSED |
| `input_view` | TOPCAM_ONLY, SIDEVIEW_ONLY, DUAL_VIEW, SINGLE_IMAGE, MULTI_VIEW, MIXED_VIEW, UNKNOWN, NOT_APPLICABLE |
| `training_regime` | TRAINING_FREE, ZERO_SHOT, LINEAR_PROBE, FULL_FINE_TUNING, OTHER_SUPERVISED, UNKNOWN |
| `supervised_view_regime` | TOPCAM_TRAIN_TOPCAM_TEST, DUAL_TRAIN_TOPCAM_TEST, DUAL_TRAIN_DUAL_TEST, NOT_SUPERVISED |
| `metric_level` | RECORD, UNIQUE_PAIR, UNIQUE_IMAGE, QUERY_GROUP |
| `metric_type_basis` | EVAL_TYPE, KB_TYPE, CLASS_LABEL, STRICT_ANSWER, UNIFIED_ANSWER, FAMILY, G3_TYPE, NONE |
| `candidate_space` | KB94 (94 KB types), KB94_DEV_SEEN24 (24 dev-seen types, sensitivity), SUP24 (supervised 24-class head), G3_112 / G3_125 (HOSPI G3 spaces), OPEN_GENERATIVE (free text mapped by aliases; not a closed set), TOPK_CANDIDATES (VLM shown a top-k list, answer still mapped), GT_RESTRICTED (sensitivity only), KB_ONLY_POOL |

## 4. Fields

### identity

| Field | Type | Meaning |
|---|---|---|
| `record_id` | string | unique id of this evaluation record (phase:arm / dataset:split:subset / view / protocol:level:space) |
| `experiment_id` | string | phase-namespaced method arm id as in the source, e.g. P10B1:G2-R03@top |
| `run_id` | string | id of the produced predictions (experiment_id + dataset/split/subset); several evaluations may share one run |
| `evaluation_id` | string | run_id + evaluation protocol + metric level + candidate space |
| `run_identity_key` | string | hash of dataset manifest, method config, view, KB, candidate vocabulary and evaluation definition; equal keys and equal metrics = the same run reported by several sources |
| `duplicate_group_id` | string | records that are the same run (same identity key, same metrics) share this id |
| `is_primary_in_duplicate_group` | boolean | the one record of a duplicate group that enters leaderboards |
| `phase` | string | phase code, e.g. P10B1 |
| `phase_label` | string | human-readable phase name |
| `phase_order` | integer | chronological order of the phase |
| `original_method_id` | string | arm id exactly as written in the source (may repeat across phases) |
| `canonical_method_name` | string | registry canonical method name (method_registry.yaml) |
| `method_family` | string | method family for filtering (e.g. supervised, zero-shot VLM, global retrieval, local matching) |
| `method_version` | string | version tag of the method configuration |
| `method_aliases` | array | other names of the same configuration |
| `parent_method` | string | the method this arm modifies or ablates |
| `method_description` | string | one-line description of the arm |
| `method_config_hash` | string | sha256 (16 hex) of the canonical component configuration |
| `experiment_role` | string | BASELINE / MAIN_METHOD / ABLATION / DIAGNOSTIC / ORACLE / SENSITIVITY / NEGATIVE_RESULT / ENGINEERING_TEST |
| `status` | string | COMPLETED / PARTIALLY_COMPLETED / FAILED / NOT_EXECUTED / RUNNING / BLOCKED / GATE_NOT_PASSED / SERVER_RESULT_NOT_SYNCED |
| `run_date` | string | date of the run or evaluation (YYYY-MM-DD) |
| `git_branch` | string | branch holding the phase's code / results |
| `git_commit` | string | results commit of the phase (or the run's recorded code commit) |

### dataset

| Field | Type | Meaning |
|---|---|---|
| `dataset` | string | UFG-SIC  /  HOSPI-Tools  /  SurgIR-KB (KB-only) |
| `dataset_group` | string | e.g. dev_v2, test_v2, full_1130, G1, G1+G2, G3, matched_ufg_topcam |
| `split` | string | dev  /  test  /  full  /  external |
| `split_version` | string | e.g. v2_seed42 |
| `sample_manifest` | string | repo-relative path of the sample list / manifest |
| `sample_manifest_hash` | string | sha256 of the sample manifest when recorded |
| `subset_name` | string | subset inside the dataset group (all, GS, Ortho, Covered, ...) |
| `n_records` | integer | number of evaluated records |
| `n_unique_images` | integer | number of unique query images |
| `n_unique_image_pairs` | integer | number of unique image pairs (UFG-SIC dual view) |
| `n_evaluation_types` | integer | number of ground-truth evaluation types present |
| `n_evaluation_families` | integer | number of ground-truth families present |

### view

| Field | Type | Meaning |
|---|---|---|
| `input_view` | string | TOPCAM_ONLY / SIDEVIEW_ONLY / DUAL_VIEW / SINGLE_IMAGE / MULTI_VIEW / MIXED_VIEW / UNKNOWN / NOT_APPLICABLE |
| `is_strict_single_view` | boolean | true only if no stage (query image, global features, text retrieval, candidates, local matching, rerank, VLM prompt) uses another view |
| `n_input_images` | integer | images per record at inference |
| `global_i2i_view` | string | view(s) used by global image-to-image retrieval |
| `global_i2t_view` | string | view(s) used by image-to-text retrieval |
| `local_matching_view` | string | view(s) used by local patch matching |
| `candidate_generation_view` | string | view(s) used to build the candidate set |
| `training_input_view` | string | view(s) used in task training (supervised only) |
| `inference_input_view` | string | view(s) given to the model at inference |
| `view_aggregation_method` | string | how views are combined |
| `supervised_view_regime` | string | TOPCAM_TRAIN_TOPCAM_TEST / DUAL_TRAIN_TOPCAM_TEST / DUAL_TRAIN_DUAL_TEST / NOT_SUPERVISED |

### training

| Field | Type | Meaning |
|---|---|---|
| `training_regime` | string | TRAINING_FREE / ZERO_SHOT / LINEAR_PROBE / FULL_FINE_TUNING / OTHER_SUPERVISED / UNKNOWN |
| `training_free` | boolean | no task training (independent of external knowledge use) |
| `task_training_samples` | integer | task-labelled training units |
| `training_split` | string | split used for training |
| `training_manifest_hash` | string | sha256 of the training manifest / GT file |
| `model_frozen` | boolean | backbone frozen |
| `linear_probe` | boolean |  |
| `fine_tuning` | boolean |  |
| `uses_task_labels` | boolean | uses UFG-SIC / HOSPI task labels for training or selection |
| `uses_llm` | boolean | an LLM is used (e.g. for knowledge extraction) |
| `uses_vlm` | boolean | a VLM is called at inference |
| `training_seeds` | array | seeds of the supervised runs |

### kb

| Field | Type | Meaning |
|---|---|---|
| `uses_external_kb` | boolean | uses SurgIR-KB or other external knowledge |
| `kb_version` | string | KB v1  /  FineG KB v1  /  KB v1+KB v2  /  KB v1+KB v3 ...  /  Text KB 1.0  /  KB v1 + G3 extension  /  none |
| `kb_fingerprint` | string | fingerprint / hash recorded for the KB |
| `visual_kb_version` | string |  |
| `visual_kb_fingerprint` | string |  |
| `text_kb_version` | string |  |
| `text_kb_fingerprint` | string |  |
| `kb_extension` | string | extension overlay, e.g. kb_v1_extended_g3 |
| `n_kb_types` | integer | types indexed by the KB |
| `n_reference_images` | integer | reference images used |
| `n_reference_photos` | integer |  |
| `n_reference_illustrations` | integer |  |
| `text_knowledge_type` | string | names  /  names+aliases  /  morphology  /  discriminative  /  ... |

### candidates

| Field | Type | Meaning |
|---|---|---|
| `candidate_space` | string | KB94  /  KB94_DEV_SEEN24  /  SUP24  /  G3_112  /  G3_125  /  HOSPI_SHARED10  /  OPEN_GENERATIVE  /  TOPK_CANDIDATES  /  GT_RESTRICTED  /  KB_ONLY_POOL |
| `candidate_vocab_hash` | string | sha256 of the candidate vocabulary / taxonomy when recorded |
| `n_candidate_types` | integer | size of the label space the method ranks or chooses from |
| `n_supported_types` | integer | types the method can output that occur in the evaluation |
| `n_covered_test_records` | integer | records whose GT type is in the candidate space |
| `candidate_top_k` | integer | size of the candidate list passed to a re-ranker / VLM |
| `candidate_generator` | string | retriever that builds the candidate list |
| `candidate_mapping_version` | string | label mapping version (e.g. HOSPI mapping) |
| `evaluation_taxonomy_version` | string | e.g. bp1_taxonomy_v1 (93 eval types), kb_type, hospi_mapping_v1 |
| `output_constraint` | string | CLOSED_SET  /  TOPK_CLOSED  /  OPEN_TEXT_MAPPED  /  OPEN_TEXT_WITH_CANDIDATES |

### components

| Field | Type | Meaning |
|---|---|---|
| `image_encoder` | string |  |
| `image_encoder_revision` | string |  |
| `text_encoder` | string |  |
| `vlm_model` | string |  |
| `vlm_revision` | string |  |
| `decoding_configuration` | string |  |
| `thinking_enabled` | boolean |  |
| `input_resolution` | string |  |
| `global_i2i` | string |  |
| `global_i2t` | string |  |
| `text_representation` | string |  |
| `text_aggregation` | string |  |
| `reference_rotation` | string |  |
| `query_roi_method` | string |  |
| `reference_roi_method` | string |  |
| `local_feature_layer` | string |  |
| `local_patch_matching` | string |  |
| `reference_aggregation` | string |  |
| `reference_discriminability_correction` | string |  |
| `fusion_method` | string |  |
| `rrf_k` | integer |  |
| `fusion_weights` | string |  |
| `reranking_method` | string |  |

### metrics

| Field | Type | Meaning |
|---|---|---|
| `l1_accuracy` | number |  |
| `l2_accuracy` | number | type-level accuracy (the main metric) |
| `l3_accuracy` | number | strict L3 (variant) accuracy |
| `l1_macro_f1` | number |  |
| `l2_macro_f1` | number |  |
| `l3_macro_f1` | number |  |
| `macro_precision` | number |  |
| `macro_recall` | number |  |
| `mrr` | number |  |
| `recall_at_1` | number |  |
| `recall_at_3` | number |  |
| `recall_at_5` | number |  |
| `recall_at_10` | number |  |
| `recall_at_20` | number |  |
| `unique_image_l2_accuracy` | number |  |
| `unique_pair_l2_accuracy` | number |  |
| `corrected` | integer | records corrected vs comparison_baseline_id |
| `corrupted` | integer | records corrupted vs comparison_baseline_id |
| `net_correction` | integer |  |
| `corruption_rate` | number |  |
| `conditional_correction_rate` | number |  |
| `candidate_gt_coverage` | number | share of records whose GT is in the candidate list |
| `l2_ci_low` | number | 95% CI of L2 (or of the L2 difference when comparison_baseline_id is set) |
| `l2_ci_high` | number |  |
| `p_value` | number |  |
| `adjusted_p_value` | number |  |
| `comparison_baseline_id` | string | record / arm the correction counts and p values refer to |
| `metric_unit` | string | fraction (0-1) for rates |
| `metric_level` | string | RECORD / UNIQUE_PAIR / UNIQUE_IMAGE / QUERY_GROUP |
| `metric_type_basis` | string | EVAL_TYPE / KB_TYPE / CLASS_LABEL / STRICT_ANSWER / UNIFIED_ANSWER / FAMILY / G3_TYPE / NONE |
| `evaluation_protocol` | string | evaluator / scoring definition |
| `evaluation_mode` | string | STRICT  /  UNIFIED  /  RANKING  /  CLASSIFICATION |
| `evaluator_version` | string |  |
| `seed_metrics` | object | per-seed main metrics |
| `seed_mean` | number | mean L2 over seeds |
| `seed_std` | number | sd of L2 over seeds |
| `is_oracle` | boolean | oracle / upper bound (never in real-method leaderboards) |
| `extra_metrics` | object | other recorded metrics (named as in the source) |

### efficiency

| Field | Type | Meaning |
|---|---|---|
| `hardware` | string |  |
| `model_parameters` | integer |  |
| `trainable_parameters` | integer |  |
| `training_time_s` | number |  |
| `offline_index_time_s` | number |  |
| `online_inference_ms_per_record` | number | full online latency per record |
| `encoding_ms_per_record` | number |  |
| `retrieval_ms_per_record` | number | ranking only (often with cached features) |
| `local_matching_ms_per_record` | number |  |
| `vlm_latency_ms_per_call` | number |  |
| `peak_gpu_memory_mb` | number |  |
| `peak_system_memory_mb` | number |  |
| `llm_api_calls` | integer | VLM / LLM calls |
| `input_tokens` | integer |  |
| `output_tokens` | integer |  |
| `api_cost_usd` | number | recorded cost (unverified price) |
| `cache_storage_gb` | number |  |
| `uses_precomputed_cache` | boolean | timing measured with cached features (not full online inference) |
| `timing_notes` | string |  |

### provenance

| Field | Type | Meaning |
|---|---|---|
| `source_file` | string | logical path of the primary source (main:, wt:<worktree>:, git:<commit>:) |
| `source_line_or_json_key` | string | JSON key path or Markdown table row of the value |
| `source_commit` | string | commit that last changed a tracked source; null for git-ignored artifacts |
| `source_sha256` | string | sha256 of the source file at registry build time |
| `sources` | array | every source reference that reports this record |
| `prediction_file` | string | logical path of the raw predictions / rankings |
| `prediction_sha256` | string | sha256 of the predictions (or of the per-sample prediction block) |
| `evaluation_file` | string | logical path of the evaluation output |
| `config_file` | string | repo-relative config |
| `protocol_file` | string | repo-relative protocol document |
| `report_file` | string | repo-relative formal report |
| `verification_status` | string | VERIFIED_ARTIFACT / VERIFIED_REPORT / PARTIALLY_VERIFIED / UNVERIFIED / CONFLICT / NOT_AVAILABLE / RUNNING / FAILED / BLOCKED / GATE_NOT_PASSED |
| `conflict_ids` | array | ids in result_conflicts.md |
| `leaderboard_eligible` | boolean | may enter a comparable leaderboard |
| `leaderboard_exclusion_reason` | string |  |
| `condition_key` | string | comparable-condition signature used by the leaderboards |
| `notes` | string |  |

## 5. How the registry uses the file

1. `python SurgIR_Bench/scripts/build_experiment_registry.py` scans every checkout (`git worktree list`), imports the
   adapters and every file carrying `"schema": "surgir-experiment-result/v1"`, hashes each source, and registers the
   phase if it is new. A summary for a phase that is already catalogued replaces that phase's catalogue facts (label,
   branch, results commit, outcome, decision ...), and an adapter that imported the phase earlier yields to the
   summary (example: the HOSPI G3 adapter adds nothing once `reports/hospi_g3_registry_summary.json` exists). When
   several checkouts hold a summary with the same `phase.code` (a branch cut from another phase's branch inherits its
   file), only the copy on the phase's own branch is imported. Placeholders (not executed, not synced) that no adapter
   emits any more are treated as resolved and are not carried over from the previous build.
2. It computes `record_id`, `experiment_id`, `run_id`, `method_config_hash` (sha256 of the component fields),
   `run_identity_key` and `condition_key`; finds duplicates (same evaluation identity and equal metrics → one
   duplicate group, one primary) and conflicts (same identity, different values; same metrics but different
   prediction hashes; label mismatches; n mismatches).
3. `python SurgIR_Bench/scripts/validate_experiment_registry.py` checks the schema, the TopCam rules, missing ≠ 0,
   oracle / running rules, CSV = JSON, unchanged source hashes and the self-contained HTML.
