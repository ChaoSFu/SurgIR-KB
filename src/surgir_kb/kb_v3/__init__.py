"""SurgIR-KB v3: unified multimodal knowledge expansion, append-only on top of KB v1 and KB v2.

This package only orchestrates the existing KB v2 modules for the new material:
  sources    unified registry (S01-S15, local documents T01-T10, KB v1 manufacturers M01-M03), web audit and fetch
  documents  local PDF registration, section selection, page-aware segments, catalog product rows and images
  fusion     KB v3 fusion (kb_v2.build.build + cross-source fact identity, corroboration, products, images) and release
  metrics    coverage / discrimination metrics on the fixed 94 types and 313 same-family pairs
Extraction itself is kb_v2.llm_extract (same four stages, schema-validated, permission-gated).
"""
