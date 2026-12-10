"""Phase 10A: SigLIP2 local patch matching feasibility study (docs/phase10a_siglip2_local_feasibility_protocol.md).

Frozen SigLIP2 (configs/retrieval_stage3.yaml), no training, no LLM / VLM, dev_v2 only. The global R12b / R13 / R14
pipeline is not modified: patch tokens come from the same vision forward pass whose pooled output is the frozen global
embedding, and the frozen global caches stay read-only.
"""
VERSION = "lvm_v1"
