"""Canonical methods: configurations that recur across phases under different local ids. An arm is mapped to a
canonical method only when the configuration is the same (and, where both exist, the frozen checks of the later phase
confirm identical rankings or metrics: Phase 10B.0 / 10B.1 / 10B.2 stage-0 checks, BP1 amendment 1 regression gates,
HOSPI phase-3 reuse hashes). Arms that only appear once get a phase-local canonical name from their adapter.

Every canonical entry fixes the component fields, so all aliases of one method get the same method_config_hash.
"""
from __future__ import annotations

from typing import Any

from .common import CLIP, DINOV2, QWEN35, QWEN4MAX, SIGLIP2, SIGLIP2_TEXT, cand, kb, train

R12B_COMP = dict(global_i2i="SigLIP2 pooled cosine, reference rotation max (0/90/180/270), max per type",
                 reference_rotation="0/90/180/270 deg (TopCam); 0 deg (SideView)", reference_aggregation="max per type")
R13_COMP = dict(global_i2t="SigLIP2 image-to-text over KB v1 type texts (lowercased)",
                text_representation="KB v1 type texts (names + morphology attributes, 474)",
                text_aggregation="L2-normalised mean of the type's text embeddings")
T02_COMP = dict(global_i2t="SigLIP2 image-to-text, canonical names + verified aliases (Phase 8 T02)",
                text_representation="names + aliases", text_aggregation="mean of name / alias embeddings")


def _m(family, desc, comps=None, kbp="none", tr="free", cd="kb94_eval", vlm=False, llm=False, **extra):
    return dict(family=family, description=desc, components=dict(comps or {}), kb=kbp, train=tr, cand=cd,
                uses_vlm=vlm, uses_llm=llm, extra=extra)


CANON: dict[str, dict[str, Any]] = {
    # ---------------------------------------------------------------- supervised (BP1, dual-view pair training)
    "EfficientNet-B7 Linear Probe": _m("supervised", "EfficientNet-B7 (ImageNet) frozen, linear head on the summed pair features; 24 dev_v2 classes",
                                       dict(image_encoder="torchvision efficientnet_b7 (lukemelas)", input_resolution="384"), tr="lp", cd="sup24"),
    "EfficientNet-B7 Fine-tuning": _m("supervised", "EfficientNet-B7 fine-tuned on dev_v2 pairs; 24 classes",
                                      dict(image_encoder="torchvision efficientnet_b7 (lukemelas)", input_resolution="384"), tr="ft", cd="sup24"),
    "ViT-B/16 Linear Probe": _m("supervised", "ViT-B/16 frozen, linear head; 24 classes",
                                dict(image_encoder="torchvision vit_b_16", input_resolution="384"), tr="lp", cd="sup24"),
    "ViT-B/16 Fine-tuning": _m("supervised", "ViT-B/16 fine-tuned on dev_v2 pairs; 24 classes",
                               dict(image_encoder="torchvision vit_b_16", input_resolution="384"), tr="ft", cd="sup24"),
    # ---------------------------------------------------------------- zero-shot encoders
    "CLIP Zero-shot": _m("zero-shot encoder", "CLIP ViT-B/16 zero-shot, template 'a photo of a surgical instrument called {name}.' over 94 names",
                         dict(CLIP, global_i2t="CLIP name prompts"), kbp="names", tr="zero"),
    "SigLIP2 Zero-shot": _m("zero-shot encoder", "SigLIP2 zero-shot over the 94 canonical names (B06 template); = Phase 8 K00",
                            dict(SIGLIP2, **SIGLIP2_TEXT, global_i2t="SigLIP2 name prompts", text_representation="canonical names"), kbp="names", tr="zero"),
    # ---------------------------------------------------------------- generative VLMs
    "Qwen3.5-9B Zero-shot": _m("zero-shot VLM", "Qwen3.5-9B zero-shot naming (zero_shot_v1 prompt), greedy decoding",
                               dict(QWEN35, decoding_configuration="greedy, max_new_tokens 512", thinking_enabled=False),
                               tr="zero", cd="open", vlm=True),
    "qwen4-max Zero-shot (provider default)": _m("zero-shot VLM", "qwen4-max API zero-shot, provider-default decoding (thinking on by default)",
                                                 dict(QWEN4MAX, decoding_configuration="provider default", thinking_enabled=True),
                                                 tr="zero", cd="open", vlm=True),
    "qwen4-max Zero-shot (controlled)": _m("zero-shot VLM", "qwen4-max API zero-shot, controlled decoding (temperature 0, 512 tokens, enable_thinking false)",
                                           dict(QWEN4MAX, decoding_configuration="temperature 0, max 512, enable_thinking false", thinking_enabled=False),
                                           tr="zero", cd="open", vlm=True),
    "Text RAG (E2)": _m("RAG VLM", "Qwen3.5-9B describe call -> Text KB 1.0 retrieval -> answer call",
                        dict(QWEN35, decoding_configuration="greedy", thinking_enabled=False, global_i2t="VLM description -> text KB retrieval"),
                        kbp="textkb", cd="open", vlm=True),
    "FineG-RAG (adapted, E3 01500004)": _m("RAG VLM", "DINOv2 FineG KB image retrieval -> retrieved references + Qwen3.5-9B (E3 configuration 01500004, the BP1 B10 run)",
                                           dict(**QWEN35, **DINOV2, decoding_configuration="greedy", global_i2i="DINOv2 FineG KB mean vectors"),
                                           kbp="fineg", cd="open", vlm=True),
    "FineG-RAG (E3 47f53c7e)": _m("RAG VLM", "E3 FineG-RAG first configuration (47f53c7e)",
                                  dict(**QWEN35, **DINOV2, decoding_configuration="greedy", global_i2i="DINOv2 FineG KB mean vectors"),
                                  kbp="fineg", cd="open", vlm=True),
    "SurgIR-V": _m("candidate-assisted VLM", "R14 top-5 candidate names (verified aliases, family) + Qwen3.5-9B, one image pair; = TV2 A, P3 A, BP1 B11",
                   dict(**QWEN35, **SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **R13_COMP, fusion_method="RRF(R12b, R13)", rrf_k=60,
                        decoding_configuration="greedy, max_new_tokens 512", thinking_enabled=False),
                   kbp="v1_r14", cd="topk", vlm=True, candidate_top_k=5, candidate_generator="R14 (SurgIR-R)"),
    # ---------------------------------------------------------------- RAR / G2D (amendment 2 / 3)
    "RAR (CLIP)": _m("RAG VLM", "RAR re-implementation: CLIP kNN over the KB, VLM ranks the top 5", dict(**CLIP, **QWEN35),
                     kbp="v1_visual", cd="topk_rerank", vlm=True, candidate_top_k=5, candidate_generator="CLIP kNN"),
    "G2D (CLIP)": _m("RAG VLM", "G2D re-implementation with CLIP", dict(**CLIP, **QWEN35), kbp="v1_visual", cd="topk_rerank", vlm=True,
                     candidate_top_k=5, candidate_generator="CLIP kNN"),
    "RAR-SigLIP2": _m("RAG VLM", "RAR with SigLIP2 instead of CLIP (amendment 3, exploratory)", dict(**SIGLIP2, **QWEN35),
                      kbp="v1_visual", cd="topk_rerank", vlm=True, candidate_top_k=5, candidate_generator="SigLIP2 kNN"),
    "G2D-SigLIP2": _m("RAG VLM", "G2D with SigLIP2 (amendment 3, exploratory)", dict(**SIGLIP2, **QWEN35), kbp="v1_visual",
                      cd="topk_rerank", vlm=True, candidate_top_k=5, candidate_generator="SigLIP2 kNN"),
    # ---------------------------------------------------------------- global retrieval
    "DINOv2 direct retrieval (R2)": _m("global retrieval", "DINOv2-base KB reference retrieval, per-view max per type then the mean of the views (stage-1 R2)",
                                       dict(DINOV2, global_i2i="DINOv2 CLS+mean patch cosine, max per type", reference_aggregation="max per type"),
                                       kbp="fineg"),
    "SigLIP2 I2I + rotation (R12b)": _m("global retrieval", "SigLIP2 image-to-image over 373 KB v1 references with rotation max",
                                        dict(SIGLIP2, **R12B_COMP), kbp="v1_visual"),
    "SigLIP2 I2T KB v1 texts (R13)": _m("global retrieval", "SigLIP2 image-to-text over the KB v1 type texts",
                                        dict(SIGLIP2, **SIGLIP2_TEXT, **R13_COMP), kbp="v1_text"),
    "SurgIR-R (R14)": _m("global retrieval", "RRF (k = 60) of R12b I2I and R13 I2T rankings; the frozen SurgIR retriever",
                         dict(SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **R13_COMP, fusion_method="RRF(R12b, R13)", rrf_k=60),
                         kbp="v1_r14"),
    "Name + Alias I2T (T02)": _m("global retrieval", "SigLIP2 image-to-text over canonical names + aliases only (Phase 8 T02)",
                                 dict(SIGLIP2, **SIGLIP2_TEXT, **T02_COMP), kbp="v1_text", text_knowledge_type="names + aliases"),
    "Name + Alias Global RRF (F-T02)": _m("global retrieval", "RRF (k = 60) of R12b I2I and the T02 names + aliases I2T (Phase 8 F-T02)",
                                          dict(SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **T02_COMP, fusion_method="RRF(R12b, T02)", rrf_k=60),
                                          kbp="v1_r14", text_knowledge_type="names + aliases"),
    "Discriminative-attribute Global RRF (F-A07)": _m("global retrieval", "RRF of R12b and A07 (names, aliases + discriminative attributes, top-3 similarity mean)",
                                                      dict(SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, global_i2t="SigLIP2 I2T, discriminative attribute texts",
                                                           text_representation="names + aliases + discriminative attributes", text_aggregation="top-3 similarity mean",
                                                           fusion_method="RRF(R12b, A07)", rrf_k=60), kbp="v1_r14"),
    # ---------------------------------------------------------------- local matching
    "P02 Uniform Local Direct": _m("local matching", "SigLIP2 last-layer patch tokens on the P02 safe foreground crop, symmetric NN (S00) over all 576 tokens, direct 94-type ranking",
                                   dict(SIGLIP2, input_resolution="384", query_roi_method="P02 safe foreground crop (safe_roi_v2)",
                                        reference_roi_method="P02 safe foreground crop", local_feature_layer="last_hidden_state (layer 12)",
                                        local_patch_matching="symmetric NN, uniform (S00)", reference_aggregation="rotation max, max per type"),
                                   kbp="v1_visual"),
    "SurgIR-MG-v1": _m("global-local fusion", "F-T02 top 10 + P02 uniform local (S00), nested top-10 RRF (k = 60); = Phase 10A+ A05-FT02",
                       dict(SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **T02_COMP, input_resolution="384",
                            query_roi_method="P02 safe foreground crop (safe_roi_v2)", reference_roi_method="P02 safe foreground crop",
                            local_feature_layer="last_hidden_state (layer 12)", local_patch_matching="symmetric NN, uniform (S00)",
                            fusion_method="RRF(R12b, T02) -> top-10 RRF with local rank", rrf_k=60, reranking_method="RRF inside F-T02 top 10"),
                       kbp="v1_r14", candidate_top_k=10, candidate_generator="F-T02"),
    "F-T02 + P00 Uniform Local RRF": _m("global-local fusion", "F-T02 top 10 + uniform local on the unprocessed image (P00), top-10 RRF; = 10A+ C01-U = 10B.0 T08",
                                        dict(SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **T02_COMP, input_resolution="384", query_roi_method="none (P00)",
                                             local_feature_layer="last_hidden_state (layer 12)", local_patch_matching="symmetric NN, uniform (S00)",
                                             fusion_method="top-10 RRF", rrf_k=60, reranking_method="RRF inside F-T02 top 10"),
                                        kbp="v1_r14", candidate_top_k=10, candidate_generator="F-T02"),
    "F-T02 + P02 Global RRF": _m("global-local fusion", "F-T02 top 10 + SigLIP2 global embedding of the P02 crop, top-10 RRF; = 10B.0 T09 = 10B.1 B-FT02+P02G",
                                 dict(SIGLIP2, **SIGLIP2_TEXT, **R12B_COMP, **T02_COMP, query_roi_method="P02 safe foreground crop",
                                      fusion_method="top-10 RRF", rrf_k=60, reranking_method="RRF inside F-T02 top 10"),
                                 kbp="v1_r14", candidate_top_k=10, candidate_generator="F-T02"),
}


def canon_parts(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (record fields from the canonical definition, metadata) for a canonical method."""
    c = CANON[name]
    fields: dict[str, Any] = dict(canonical_method_name=name, method_family=c["family"], method_description=c["description"],
                                  uses_vlm=c["uses_vlm"], uses_llm=c["uses_llm"])
    fields.update(c["components"])
    fields.update(kb(c["kb"]) if isinstance(c["kb"], str) else c["kb"])
    fields.update(train(c["train"]) if isinstance(c["train"], str) else c["train"])
    fields.update(cand(c["cand"]) if isinstance(c["cand"], str) else c["cand"])
    for k, v in c["extra"].items():
        fields[k] = v
    return fields, c
