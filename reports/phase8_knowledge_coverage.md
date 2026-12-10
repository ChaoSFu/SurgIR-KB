# Phase 8: knowledge coverage of the arms

Generated 2026-12-10T01:52:05+00:00 by `SurgIR_Bench/scripts/phase8_eval.py` from `retrieval/phase8_dev_v2` (dev_v2, 124 records). L2 = evaluation-type accuracy (= R@1), F1 = L2 macro-F1; % values except MRR.

| Arm | Source | Selected | Dropped (already in K1) | Types with additions | Added texts | Texts total | Mean texts / type | Max tokens |
|---|---|---|---|---|---|---|---|---|
| K02 | KB v2 release (education, directly supported) | 35 | 11 | 15 | 22 | 496 | 5.277 | 34 |
| K03 | KB v3 pre_llm | 40 | 13 | 16 | 23 | 497 | 5.287 | 34 |
| K04 | KB v3 rules_baseline | 48 | 18 | 17 | 24 | 498 | 5.298 | 34 |
| K05 | KB v3 qwen4max (= K2) | 126 | 29 | 31 | 80 | 554 | 5.894 | 34 |
| K06 | text KB 1.0 (qwen4-max round 1) | 50 | 136 | 31 | 50 | 524 | 5.574 | 46 |

- K06 support of its additions: {'llm_only': 42, 'llm_and_rule': 8}; type-level 7, variant-level candidate sets 43; dropped: non-visual 327, single-product / conflicting 9.
- K02 KB v2 values: {'values': 2608, 'education': 91, 'not_directly_supported': 26}.
- Control B (matched): 16 types and 23 attribute fields covered by both K04 and K05; one text per field in each.
- 8B / 8C pool (KB v3 qwen4max; tiers kb_v1 / source_supported / llm_verified): {'kept_material_specification': 2098, 'kept_global_morphology': 287, 'excluded_scope_product_specific': 140, 'excluded_scope_sku_specific': 165, 'kept_local_morphology': 146, 'excluded_tier_pending': 392, 'excluded_unclassified_granularity': 8, 'not_gallery_type': 78, 'kept_function': 77}.
- Discriminative attributes: {'types_with_discriminative': 44, 'discriminative_attributes': 91}; compact description: {'compact_attributes_cut': 21, 'compact_attributes_kept': 265}.

## Text statistics of every arm

| Arm | Aggregation | Texts | Distinct | Mean / type | Max / type | Max tokens |
|---|---|---|---|---|---|---|
| K00 | single | 94 | 94 | 1.0 | 1 | 28 |
| K01 | mean_embedding | 474 | 474 | 5.043 | 14 | 34 |
| K02 | mean_embedding | 496 | 496 | 5.277 | 15 | 34 |
| CA-K02 | mean_embedding | 496 | 474 | 5.277 | 15 | 34 |
| K03 | mean_embedding | 497 | 497 | 5.287 | 15 | 34 |
| CA-K03 | mean_embedding | 497 | 474 | 5.287 | 15 | 34 |
| K04 | mean_embedding | 498 | 498 | 5.298 | 15 | 34 |
| CA-K04 | mean_embedding | 498 | 474 | 5.298 | 15 | 34 |
| K05 | mean_embedding | 554 | 554 | 5.894 | 20 | 34 |
| CA-K05 | mean_embedding | 554 | 474 | 5.894 | 20 | 34 |
| K06 | mean_embedding | 524 | 524 | 5.574 | 15 | 46 |
| CA-K06 | mean_embedding | 524 | 474 | 5.574 | 15 | 34 |
| K04m | mean_embedding | 497 | 497 | 5.287 | 15 | 34 |
| K05m | mean_embedding | 497 | 497 | 5.287 | 15 | 34 |
| T01 | mean_embedding | 94 | 94 | 1.0 | 1 | 29 |
| T02 | mean_embedding | 173 | 173 | 1.84 | 5 | 29 |
| T03 | mean_embedding | 459 | 459 | 4.883 | 17 | 34 |
| T04 | mean_embedding | 204 | 204 | 2.17 | 6 | 64 |
| T05 | mean_embedding | 490 | 490 | 5.213 | 18 | 64 |
| T06 | mean_embedding | 264 | 264 | 2.809 | 9 | 31 |
| T07 | mean_embedding | 533 | 533 | 5.67 | 18 | 37 |
| M1 | mean_embedding | 362 | 362 | 3.851 | 13 | 34 |
| M2 | mean_embedding | 270 | 270 | 2.872 | 9 | 31 |
| A01 | single | 94 | 94 | 1.0 | 1 | 64 |
| A02 | mean_embedding | 459 | 459 | 4.883 | 17 | 34 |
| A03 | sim_mean | 459 | 459 | 4.883 | 17 | 34 |
| A04 | sim_max | 459 | 459 | 4.883 | 17 | 34 |
| A05 | sim_top3 | 459 | 459 | 4.883 | 17 | 34 |
| A06 | sim_mean | 264 | 264 | 2.809 | 9 | 31 |
| A07 | sim_top3 | 264 | 264 | 2.809 | 9 | 31 |
| NP | name_preserving | 380 | 380 | 4.043 | 14 | 34 |
