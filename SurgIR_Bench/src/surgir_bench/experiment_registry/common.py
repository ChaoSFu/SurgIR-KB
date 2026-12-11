"""Shared presets and the record factory used by every phase adapter.

Presets only hold facts that are recorded in the repository (configs, protocols, evaluation JSON). Anything not
recorded stays None.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .schema import empty_record, FIELD_NAMES

# ------------------------------------------------------------------------------------------------ sample manifests
DEV_V2_SHA = "f0d98ddbd224ae58b3c3a879e03a576b0b610ab71454559dd8129e86ecbe6349"
TEST_V2_SHA = "177712d3478b53079eaf93405dfe54ff49e19faf4f18ce422a3449ee24db7c7f"
QUESTIONS_SHA = "d4f08145ead6f3e2475b8eb0ae82ac980362ee4034c6b39b46a6549d664"  # prefix as recorded in metrics.json
BP1_TAXONOMY_SHA = "6880812cd9f8bebef81b79e3c8062489080fe816490cbc07c03343b12f3f19a8"


def ds(name: str, **over: Any) -> dict[str, Any]:
    """Dataset presets."""
    base: dict[str, Any]
    if name == "dev_v2":
        base = dict(dataset="UFG-SIC", dataset_group="dev_v2", split="dev", split_version="v2_seed42",
                    sample_manifest="SurgIR_Bench/benchmark/splits/dev_v2_seed42.json", sample_manifest_hash=DEV_V2_SHA,
                    subset_name="all", n_records=124, n_unique_image_pairs=94, n_evaluation_types=24,
                    n_evaluation_families=6)
    elif name == "test_v2":
        base = dict(dataset="UFG-SIC", dataset_group="test_v2", split="test", split_version="v2_seed42",
                    sample_manifest="SurgIR_Bench/benchmark/splits/test_v2_seed42.json", sample_manifest_hash=TEST_V2_SHA,
                    subset_name="all", n_records=516, n_unique_image_pairs=394, n_evaluation_types=23,
                    n_evaluation_families=6)
    elif name == "full_1130":
        base = dict(dataset="UFG-SIC", dataset_group="full_1130", split="full (pre-split benchmark)",
                    split_version="ufg_sic_dual_view_qa v1.0",
                    sample_manifest="SurgIR_Bench/benchmark/questions.jsonl", sample_manifest_hash=None,
                    subset_name="all", n_records=1130, n_unique_image_pairs=None, n_evaluation_types=None,
                    n_evaluation_families=None)
    elif name == "dev30":
        base = dict(dataset="UFG-SIC", dataset_group="small_30", split="full (seeded 30-sample check)",
                    split_version="ufg_sic_dual_view_qa v1.0, --limit 30 --seed 42", sample_manifest=None,
                    subset_name="all", n_records=30)
    elif name == "ufg_matched_topcam":
        base = dict(dataset="UFG-SIC", dataset_group="test_v2_hospi_matched", split="test",
                    split_version="v2_seed42 ∩ HOSPI G1 shared types",
                    sample_manifest="SurgIR_Bench/data/hospi/phase3/ufg_test_shared_topcam.json (local)",
                    subset_name="T_shared (10 shared types, TopCam)", n_records=288, n_evaluation_types=10)
    elif name == "hospi_g1":
        base = dict(dataset="HOSPI-Tools", dataset_group="G1", split="external", split_version="hospi_mapping_v1 + amendment 1",
                    sample_manifest="SurgIR_Bench/data/hospi/phase3/hospi_g1.json (local)", subset_name="all",
                    n_records=1010, n_unique_images=1010, n_evaluation_types=10)
    elif name == "hospi_p2":
        base = dict(dataset="HOSPI-Tools", dataset_group=None, split="external", split_version="hospi_mapping_v1",
                    sample_manifest=None, subset_name="all")
    elif name == "hospi_g3":
        base = dict(dataset="HOSPI-Tools", dataset_group="G3", split="external",
                    split_version="G3 single-instrument amendment (5,531 frames)",
                    sample_manifest="SurgIR_Bench/data/hospi/g3 (local, rebuilt)", subset_name="G3-All", n_records=5531,
                    n_unique_images=5531)
    elif name == "kb_only":
        base = dict(dataset="SurgIR-KB v1 (KB-only)", dataset_group="kb_query_groups", split="kb-internal",
                    split_version="NG2 pools", sample_manifest=None, subset_name="all")
    else:
        raise KeyError(name)
    base.update(over)
    return base


# ------------------------------------------------------------------------------------------------------- views
def view(kind: str, comps: tuple[str, ...] = (), **over: Any) -> dict[str, Any]:
    """kind: dual | top | side | single | mixed | na. comps: components that see images (i2i, i2t, local, cand, vlm)."""
    label = {"dual": "TopCam+SideView", "top": "TopCam", "side": "SideView", "single": "single image",
             "na": None, "mixed": None}[kind]
    out: dict[str, Any] = dict(
        input_view={"dual": "DUAL_VIEW", "top": "TOPCAM_ONLY", "side": "SIDEVIEW_ONLY", "single": "SINGLE_IMAGE",
                    "mixed": "MIXED_VIEW", "na": "NOT_APPLICABLE"}[kind],
        is_strict_single_view={"dual": False, "top": True, "side": True, "single": True, "mixed": False, "na": None}[kind],
        n_input_images={"dual": 2, "top": 1, "side": 1, "single": 1, "mixed": None, "na": None}[kind],
        inference_input_view=label,
        view_aggregation_method="mean of the two views' type scores" if kind == "dual" else (
            None if kind in ("na", "mixed") else "none (one view)"),
    )
    for c, f in (("i2i", "global_i2i_view"), ("i2t", "global_i2t_view"), ("local", "local_matching_view"),
                 ("cand", "candidate_generation_view")):
        if c in comps:
            out[f] = label
    out.update(over)
    return out


# --------------------------------------------------------------------------------------------------------- KB
KB_V1_FP = "7ffc2306… (133 files; SurgIR-KB v1 content hash)"
FINEG_FP = "51316b15… (FineG KB v1)"


def kb(name: str, **over: Any) -> dict[str, Any]:
    if name == "none":
        base = dict(uses_external_kb=False, kb_version="none")
    elif name == "names":   # zero-shot name vocabulary only (no KB content)
        base = dict(uses_external_kb=False, kb_version="none (type names only)", n_kb_types=94,
                    text_knowledge_type="canonical names")
    elif name == "v1":
        base = dict(uses_external_kb=True, kb_version="KB v1", kb_fingerprint=KB_V1_FP, n_kb_types=94,
                    visual_kb_version="KB v1 reference images", text_kb_version="KB v1 type texts")
    elif name == "v1_visual":
        base = dict(uses_external_kb=True, kb_version="KB v1", kb_fingerprint=KB_V1_FP, n_kb_types=94,
                    visual_kb_version="KB v1 reference images (373 representative images)", n_reference_images=373)
    elif name == "v1_text":
        base = dict(uses_external_kb=True, kb_version="KB v1", kb_fingerprint=KB_V1_FP, n_kb_types=94,
                    text_kb_version="KB v1 type texts (R13, 474 texts)")
    elif name == "v1_r14":
        base = dict(uses_external_kb=True, kb_version="KB v1", kb_fingerprint=KB_V1_FP, n_kb_types=94,
                    visual_kb_version="KB v1 reference images (373)", n_reference_images=373,
                    text_kb_version="KB v1 type texts (R13, 474 texts)", text_knowledge_type="names + morphology attributes (R13 texts)")
    elif name == "fineg":
        base = dict(uses_external_kb=True, kb_version="FineG KB v1", kb_fingerprint=FINEG_FP, n_kb_types=94,
                    visual_kb_version="FineG KB v1 (DINOv2 mean vectors)")
    elif name == "textkb":
        base = dict(uses_external_kb=True, kb_version="Text KB 1.0", text_kb_version="Text KB 1.0",
                    text_kb_fingerprint="text_kb-1.0+17ac6e2f6202")
    elif name == "g3ext":
        base = dict(uses_external_kb=True, kb_version="KB v1 + HOSPI G3 extension", kb_extension="kb_v1_extended_g3",
                    kb_fingerprint="kb_v1_extended_g3 (append-only overlay on KB v1, ab091b0)")
    else:
        raise KeyError(name)
    base.update(over)
    return base


# --------------------------------------------------------------------------------------------------- encoders
SIGLIP2 = dict(image_encoder="google/siglip2-base-patch16-384", image_encoder_revision="f775b65a79762255128c981547af89addcfe0f88")
SIGLIP2_TEXT = dict(text_encoder="google/siglip2-base-patch16-384 (text tower)")
DINOV2 = dict(image_encoder="facebook/dinov2-base", image_encoder_revision="f9e44c81…", input_resolution="448 (pad to square, border median)")
DINOV3 = dict(image_encoder="facebook/dinov3-vitb16-pretrain-lvd1689m", image_encoder_revision="local snapshot (weights sha256 recorded)")
CLIP = dict(image_encoder="openai/clip-vit-base-patch16", text_encoder="openai/clip-vit-base-patch16 (text tower)")
QWEN35 = dict(vlm_model="Qwen3.5-9B (local, bf16)", vlm_revision="local snapshot (hashes in run metadata)")
QWEN4MAX = dict(vlm_model="qwen4-max (API)", vlm_revision="not returned by the provider")


# --------------------------------------------------------------------------------------------------- training
def train(kind: str, **over: Any) -> dict[str, Any]:
    if kind == "free":
        base = dict(training_regime="TRAINING_FREE", training_free=True, task_training_samples=0, model_frozen=True,
                    linear_probe=False, fine_tuning=False, uses_task_labels=False, supervised_view_regime="NOT_SUPERVISED")
    elif kind == "zero":
        base = dict(training_regime="ZERO_SHOT", training_free=True, task_training_samples=0, model_frozen=True,
                    linear_probe=False, fine_tuning=False, uses_task_labels=False, supervised_view_regime="NOT_SUPERVISED")
    elif kind == "lp":
        base = dict(training_regime="LINEAR_PROBE", training_free=False, model_frozen=True, linear_probe=True,
                    fine_tuning=False, uses_task_labels=True, training_split="dev_v2", task_training_samples=94,
                    training_seeds=[42, 123, 2026])
    elif kind == "ft":
        base = dict(training_regime="FULL_FINE_TUNING", training_free=False, model_frozen=False, linear_probe=False,
                    fine_tuning=True, uses_task_labels=True, training_split="dev_v2", task_training_samples=94,
                    training_seeds=[42, 123, 2026])
    else:
        raise KeyError(kind)
    base.update(over)
    return base


# ---------------------------------------------------------------------------------------------- candidate spaces
def cand(name: str, **over: Any) -> dict[str, Any]:
    if name == "kb94_eval":
        base = dict(candidate_space="KB94", n_candidate_types=94, evaluation_taxonomy_version="bp1_taxonomy_v1 (94 KB types -> 93 evaluation types)",
                    candidate_vocab_hash=BP1_TAXONOMY_SHA, output_constraint="CLOSED_SET")
    elif name == "kb94_kbtype":
        base = dict(candidate_space="KB94", n_candidate_types=94, evaluation_taxonomy_version="kb_type (GT KB type rank)",
                    output_constraint="CLOSED_SET")
    elif name == "dev24":
        base = dict(candidate_space="KB94_DEV_SEEN24", n_candidate_types=24,
                    evaluation_taxonomy_version="bp1_taxonomy_v1, ranking filtered to the 24 dev_v2-seen types (sensitivity)",
                    output_constraint="CLOSED_SET")
    elif name == "sup24":
        base = dict(candidate_space="SUP24", n_candidate_types=24, evaluation_taxonomy_version="bp1_taxonomy_v1",
                    output_constraint="CLOSED_SET (24-class supervised head)")
    elif name == "open":
        base = dict(candidate_space="OPEN_GENERATIVE", n_candidate_types=None, output_constraint="OPEN_TEXT_MAPPED",
                    evaluation_taxonomy_version="answer aliases (aliases_v2) mapped to types")
    elif name == "open_unified":
        base = dict(candidate_space="OPEN_GENERATIVE", n_candidate_types=None, output_constraint="OPEN_TEXT_MAPPED",
                    evaluation_taxonomy_version="bp1_taxonomy_v1 (unified_type_v1 answer mapping)", candidate_vocab_hash=BP1_TAXONOMY_SHA)
    elif name == "topk":
        base = dict(candidate_space="TOPK_CANDIDATES", output_constraint="OPEN_TEXT_WITH_CANDIDATES",
                    evaluation_taxonomy_version="answer aliases (aliases_v2) mapped to types")
    elif name == "topk_rerank":
        base = dict(candidate_space="KB94", n_candidate_types=94, output_constraint="TOPK_CLOSED",
                    evaluation_taxonomy_version="bp1_taxonomy_v1 (94 KB types -> 93 evaluation types)", candidate_vocab_hash=BP1_TAXONOMY_SHA)
    else:
        raise KeyError(name)
    base.update(over)
    return base


# ------------------------------------------------------------------------------------------------------ factory
def short_hash(obj: Any, n: int = 16) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:n]


CONFIG_FIELDS = ("canonical_method_name", "method_version", "training_regime", "kb_version", "kb_extension",
                 "candidate_space", "candidate_top_k", "candidate_generator", "image_encoder", "text_encoder",
                 "vlm_model", "decoding_configuration", "thinking_enabled", "input_resolution", "global_i2i",
                 "global_i2t", "text_representation", "text_aggregation", "reference_rotation", "query_roi_method",
                 "reference_roi_method", "local_feature_layer", "local_patch_matching", "reference_aggregation",
                 "reference_discriminability_correction", "fusion_method", "rrf_k", "fusion_weights", "reranking_method",
                 "output_constraint")


def _run_dir(pred: str | None) -> str | None:
    """A VLM / supervised run folder identifies a distinct run (re-runs differ); recomputed rankings do not."""
    if not pred or "/results/" not in pred:
        return None
    parts = pred.split("/")
    return "/".join(parts[:-1]) if "." in parts[-1] else pred


def make_record(*parts: dict[str, Any], **fields: Any) -> dict[str, Any]:
    rec = empty_record()
    for p in parts:
        for k, v in p.items():
            if k not in rec:
                raise KeyError(f"unknown registry field {k}")
            rec[k] = v
    for k, v in fields.items():
        if k not in rec:
            raise KeyError(f"unknown registry field {k}")
        rec[k] = v
    return rec


def finalize_ids(rec: dict[str, Any]) -> None:
    rec["experiment_id"] = f"{rec['phase']}:{rec['original_method_id']}"
    ds_part = f"{rec.get('dataset') or '?'}:{rec.get('dataset_group') or '?'}:{rec.get('subset_name') or 'all'}"
    rec["run_id"] = f"{rec['experiment_id']}|{ds_part}|{rec.get('input_view') or '?'}"
    ev = f"{rec.get('evaluation_protocol') or '?'}:{rec.get('metric_level') or '?'}:{rec.get('candidate_space') or '?'}"
    rec["evaluation_id"] = f"{rec['run_id']}|{ev}"
    rec["record_id"] = rec["evaluation_id"]
    cfg = {k: rec.get(k) for k in CONFIG_FIELDS}
    rec["method_config_hash"] = short_hash(cfg)
    ident = {
        "dataset": rec.get("dataset"), "group": rec.get("dataset_group"), "subset": rec.get("subset_name"),
        "manifest": rec.get("sample_manifest_hash") or rec.get("sample_manifest"), "config": rec["method_config_hash"],
        "view": rec.get("input_view"), "kb": rec.get("kb_version"), "space": rec.get("candidate_space"),
        "vocab": rec.get("candidate_vocab_hash"), "n": rec.get("n_records"),
        "run_dir": _run_dir(rec.get("prediction_file")),
    }
    rec["run_identity_key"] = short_hash(ident, 20)
    cond = {
        "dataset": rec.get("dataset"), "group": rec.get("dataset_group"), "subset": rec.get("subset_name"),
        "manifest": rec.get("sample_manifest_hash") or rec.get("sample_manifest"), "n": rec.get("n_records"),
        "view": rec.get("input_view"), "strict": rec.get("is_strict_single_view"),
        "training": rec.get("training_regime") if rec.get("training_regime") in ("LINEAR_PROBE", "FULL_FINE_TUNING", "OTHER_SUPERVISED") else "NO_TASK_TRAINING",
        "space": rec.get("candidate_space"), "protocol": rec.get("evaluation_protocol"),
        "basis": rec.get("metric_type_basis"), "level": rec.get("metric_level"),
    }
    rec["condition_key"] = short_hash(cond, 12)


def check_fields(rec: dict[str, Any]) -> None:
    assert list(rec.keys()) == FIELD_NAMES or set(rec) == set(FIELD_NAMES)


def evaluation_identity(rec: dict[str, Any]) -> str:
    """run identity + evaluation definition: equal keys must report equal metrics (else: conflict)."""
    return short_hash({"run": rec.get("run_identity_key"), "protocol": rec.get("evaluation_protocol"),
                       "basis": rec.get("metric_type_basis"), "level": rec.get("metric_level"),
                       "oracle": bool(rec.get("is_oracle"))}, 20)
