# Phase 12.1 V2K failure analysis (aggregates)

Phase 12.1 failure analysis of V2K on existing caches: stage A = 28 exposed items (historical diagnostic); stage B = dev_v2. No new Qwen call, no rule or weight selected; GT used for evaluation and diagnosis only.

## 0. Program error found and fixed

Bug: eval_phase12v2k (commit 1bc5b90) passed evaluation-type rankings to the bp1 evaluator, whose top-1 mapping (classifier_prediction) rejects the merged evaluation id 'merged:standard_dressing_forceps+standard_tissue_forceps_toothed'; a correct merged top-1 was scored wrong (L1 / L2 / Macro-F1; ranks and MRR were right).
Fix: eval_phase12v2k.kb_view: merged evaluation id -> its first member KB type before scoring (round trip checked on every ranking).
Pre-fix results kept: ['reports/phase12v2k_results_prefix.json', 'reports/phase12v2k_results_prefix.md']. Method runs whose L2 changed: 30.

| run | method | L2 correct before | after | Macro-F1 before | after |
|---|---|---|---|---|---|
| bge/V01/B | M05 | 15 | 19 | 0.1018 | 0.1138 |
| bge/V01/B | M06 | 45 | 46 | 0.2094 | 0.2268 |
| bge/V01/B | M07 | 24 | 27 | 0.1068 | 0.1329 |
| bge/V01/B | M08 | 34 | 38 | 0.2173 | 0.2324 |
| bge/V01/B | M09 | 36 | 40 | 0.2424 | 0.2607 |
| bge/V02/B | M05 | 17 | 21 | 0.1044 | 0.1156 |
| bge/V02/B | M07 | 22 | 26 | 0.0916 | 0.1164 |
| bge/V02/B | M08 | 40 | 42 | 0.2443 | 0.254 |
| bge/V02/B | M09 | 38 | 40 | 0.2451 | 0.2567 |
| bge/V03/B | M04 | 10 | 11 | 0.0438 | 0.0582 |
| bge/V03/B | M05 | 17 | 20 | 0.1124 | 0.1189 |
| bge/V03/B | M07 | 21 | 22 | 0.116 | 0.1284 |
| siglip2/V01/B | M04 | 12 | 13 | 0.0474 | 0.0648 |
| siglip2/V01/B | M05 | 17 | 21 | 0.1173 | 0.1293 |
| siglip2/V01/B | K00 | 7 | 11 | 0.0283 | 0.0346 |
| siglip2/V01/B | K01 | 21 | 23 | 0.0849 | 0.0922 |
| siglip2/V01/B | M07 | 23 | 27 | 0.1169 | 0.1459 |
| siglip2/V01/B | M08 | 34 | 38 | 0.2113 | 0.2271 |
| siglip2/V01/B | M09 | 37 | 41 | 0.2468 | 0.2661 |
| siglip2/V02/B | M05 | 20 | 24 | 0.1167 | 0.1279 |
| siglip2/V02/B | K00 | 7 | 11 | 0.0283 | 0.0346 |
| siglip2/V02/B | K01 | 26 | 29 | 0.1306 | 0.142 |
| siglip2/V02/B | M07 | 24 | 27 | 0.1369 | 0.1569 |
| siglip2/V02/B | M08 | 39 | 41 | 0.2452 | 0.2554 |
| siglip2/V02/B | M09 | 42 | 44 | 0.26 | 0.2725 |
| siglip2/V03/B | M04 | 9 | 10 | 0.0455 | 0.0579 |
| siglip2/V03/B | M05 | 18 | 21 | 0.1203 | 0.1268 |
| siglip2/V03/B | K00 | 6 | 10 | 0.0271 | 0.0322 |
| siglip2/V03/B | K01 | 23 | 25 | 0.1228 | 0.1315 |
| siglip2/V03/B | M07 | 29 | 31 | 0.1939 | 0.2132 |

## 1. Baseline consistency

Candidate sources unchanged since prepare: True; rebuilt from source: {'top_checked': 140, 'top_differs': 0, 'dual_checked': 140, 'dual_differs': 0}; pairing: {'records': 140, 'topcam_sideview_pair_differs_from_questions': 0, 'stage_A_11B_manifest_pair_differs': 0, 'stage_A_with_sideview': 28}; join / mapping: {'gt_type_outside_taxonomy': 0, 'trace_ids_without_gt': {'bge/V01': 0, 'bge/V02': 0, 'bge/V03': 0, 'siglip2/V01': 0, 'siglip2/V02': 0, 'siglip2/V03': 0}, 'trace_candidates_differ_from_frozen_top10': {'bge/V01': 0, 'bge/V02': 0, 'bge/V03': 0, 'siglip2/V01': 0, 'siglip2/V02': 0, 'siglip2/V03': 0}}.
Reported dev_v2 first-stage L2 re-derived: {'dual/F-T02': {'recomputed_L2': 0.3871, 'reported_L2': 0.387, 'match': True}, 'top/F-T02': {'recomputed_L2': 0.4194, 'reported_L2': 0.419, 'match': True}}.
TopCam ranking file vs 10B.0 T05__top (top 10 identical): {'compared': 140, 'top10_identical': 140}.

| stage / setting | n | top-1 correct | GT in top 10 | mean GT rank | top-1 concentration | most frequent top-1 |
|---|---|---|---|---|---|---|
| A/top | 28 | 17 | 28 | 2.0 | 0.5 | [['Allis Tissue Forceps', 14], ['Babcock Tissue Forceps', 5], ['Kelly Hemostatic Forceps', 4]] |
| A/dual | 28 | 5 | 28 | 3.25 | 0.6429 | [['Towel Clamp (perforating / non-perforating)', 18], ['Crile Hemostatic Forceps', 4], ['DeBakey Atraumatic Tissue Forceps', 2]] |
| B/top | 124 | 52 | 113 | 3.75 | 0.1855 | [['Allis Tissue Forceps', 23], ['DeBakey Atraumatic Tissue Forceps', 19], ['Mayo-Hegar Needle Holder', 15]] |
| B/dual | 124 | 48 | 108 | 5.0 | 0.25 | [['DeBakey Atraumatic Tissue Forceps', 31], ['Towel Clamp (perforating / non-perforating)', 23], ['Mayo Dissecting Scissors', 14]] |

Agreement of the two first stages: A {'top_wrong__dual_wrong': 7, 'top_ok__dual_wrong': 16, 'top_ok__dual_ok': 1, 'top_wrong__dual_ok': 4}; B {'top_wrong__dual_wrong': 56, 'top_ok__dual_ok': 32, 'top_ok__dual_wrong': 20, 'top_wrong__dual_ok': 16}.

2 x 2 (descriptions x candidates), L2 correct (corrected / broken vs M00):

| encoder / mode | stage | n | M00 | M03 | M04 | M05 | M06 | M07 | M08 | M09 |
|---|---|---|---|---|---|---|---|---|---|---|
| bge/V01 | A | 28 | 17 | 8 (+2/-11) | 0 (+0/-17) | 3 (+1/-15) | 13 (+0/-4) | 1 (+0/-16) | 14 (+2/-5) | 16 (+1/-2) |
| bge/V01 | B | 124 | 52 | 11 (+8/-49) | 8 (+2/-46) | 19 (+12/-45) | 46 (+10/-16) | 27 (+10/-35) | 38 (+14/-28) | 40 (+6/-18) |
| bge/V03 | A | 28 | 5 | 10 (+10/-5) | 0 (+0/-5) | 8 (+6/-3) | 8 (+5/-2) | 1 (+0/-4) | 12 (+9/-2) | 6 (+1/-0) |
| bge/V03 | B | 124 | 48 | 13 (+8/-43) | 11 (+1/-38) | 20 (+6/-34) | 42 (+6/-12) | 22 (+3/-29) | 37 (+5/-16) | 42 (+1/-7) |
| bge/V03F | A | 28 | 17 | 9 (+2/-10) | 0 (+0/-17) | 11 (+2/-8) | 13 (+1/-5) | 4 (+0/-13) | 15 (+3/-5) | 17 (+2/-2) |
| bge/V03F | B | 124 | 52 | 9 (+6/-49) | 10 (+4/-46) | 22 (+15/-45) | 44 (+10/-18) | 26 (+11/-37) | 42 (+15/-25) | 43 (+7/-16) |
| bge/V01D | A | 28 | 5 | 8 (+8/-5) | 0 (+0/-5) | 3 (+1/-3) | 10 (+7/-2) | 1 (+0/-4) | 6 (+2/-1) | 4 (+0/-1) |
| bge/V01D | B | 124 | 48 | 14 (+9/-43) | 6 (+0/-42) | 14 (+4/-38) | 44 (+8/-12) | 22 (+2/-28) | 27 (+0/-21) | 37 (+0/-11) |
| siglip2/V01 | A | 28 | 17 | 6 (+3/-14) | 0 (+0/-17) | 3 (+1/-15) | 14 (+2/-5) | 3 (+1/-15) | 14 (+2/-5) | 16 (+1/-2) |
| siglip2/V01 | B | 124 | 52 | 5 (+1/-48) | 13 (+6/-45) | 21 (+13/-44) | 40 (+8/-20) | 27 (+8/-33) | 38 (+13/-27) | 41 (+6/-17) |
| siglip2/V03 | A | 28 | 5 | 0 (+0/-5) | 0 (+0/-5) | 9 (+6/-2) | 2 (+1/-4) | 1 (+0/-4) | 11 (+8/-2) | 6 (+1/-0) |
| siglip2/V03 | B | 124 | 48 | 1 (+1/-48) | 10 (+3/-41) | 21 (+6/-33) | 29 (+9/-28) | 31 (+6/-23) | 39 (+4/-13) | 44 (+1/-5) |
| siglip2/V03F | A | 28 | 17 | 5 (+2/-14) | 0 (+0/-17) | 11 (+2/-8) | 15 (+3/-5) | 6 (+0/-11) | 17 (+3/-3) | 18 (+2/-1) |
| siglip2/V03F | B | 124 | 52 | 6 (+2/-48) | 9 (+5/-48) | 23 (+14/-43) | 40 (+11/-23) | 30 (+7/-29) | 42 (+15/-25) | 44 (+6/-14) |
| siglip2/V01D | A | 28 | 5 | 1 (+1/-5) | 0 (+0/-5) | 3 (+1/-3) | 2 (+1/-4) | 1 (+0/-4) | 6 (+2/-1) | 4 (+0/-1) |
| siglip2/V01D | B | 124 | 48 | 4 (+3/-47) | 18 (+5/-35) | 14 (+4/-38) | 29 (+7/-26) | 37 (+8/-19) | 27 (+0/-21) | 37 (+0/-11) |

## 2. Text matching engineering

Encoder: {'model': 'BAAI/bge-base-en-v1.5', 'revision': 'a5beb1e3', 'model_card_pooling_cls': True, 'code_pooling': 'CLS (last_hidden_state[:, 0])', 'l2_norm_min_max': [1.0, 1.0], 'query_prefix_on_queries_only': True, 'similarity': 'dot product of L2-normalised vectors (cosine)', 'phase12_cache_vs_fresh_encoding': {'compared': 124, 'max_abs_difference': 0.0}}.
Order checks: {'M02_order_not_score_descending': 0, 'ties_at_trace_rounding': 2, 'M03_order_not_score_descending': 0, 'K00_order_not_score_descending': 0, 'K01_order_not_score_descending': 0, 'K02_order_not_score_descending': 0, 'M04_order_not_score_descending': 0, 'M05_top1_not_max_S03': 0, 'records_checked': 560}; member mapping errors 0.
Text: {'query_tokens_bge': {'mean': 268.0968, 'max': 403, 'over_512': 0}, 'query_tokens_siglip2': {'mean': 248.7823, 'max': 381, 'over_64': 124, 'mean_share_seen': 0.2598}, 'knowledge_K02_tokens_bge': {'docs': 63, 'mean': 78.9524, 'max': 271, 'over_512': 0}, 'knowledge_K02_tokens_siglip2': {'mean': 74.5079, 'max': 257, 'over_64': 29}, 'query_free_text_share_of_characters': 0.5853, 'knowledge_free_text_share': 0.0, 'queries_with_unknown_phrase': 0, 'descriptions_mentioning_background': 124, 'records': 124, 'format_note': 'query = lower-cased free-text part descriptions + template attribute phrases; knowledge = template phrases only'}.
Score scale: {'M02': {'records_with_signal': 124, 'mean_within_record_range': 0.0885, 'mean_within_record_std': 0.027}, 'M03': {'records_with_signal': 124, 'mean_within_record_range': 0.1033, 'mean_within_record_std': 0.0316}, 'M04': {'records_with_signal': 124, 'mean_within_record_range': 0.1692, 'mean_within_record_std': 0.0543}, 'M05': {'records_with_signal': 124, 'mean_within_record_range': 0.9653, 'mean_within_record_std': 0.3119}, 'K00': {'records_with_signal': 124, 'mean_within_record_range': 0.0996, 'mean_within_record_std': 0.0293}, 'K01': {'records_with_signal': 124, 'mean_within_record_range': 0.1122, 'mean_within_record_std': 0.0316}, 'K02': {'records_with_signal': 124, 'mean_within_record_range': 0.1033, 'mean_within_record_std': 0.0316}}.
corr(score, candidate fact count): {'M02': 0.0704, 'M03': 0.5848, 'M04': -0.1502, 'M05': 0.4472, 'K00': -0.0667, 'K01': -0.0983, 'K02': 0.5848}.
Semantic top-1 hubs: {'M02': {'n': 124, 'distinct': 19, 'top_share': 0.4274, 'top3_share': 0.6371, 'most_frequent': [['Towel Clamp (perforating / non-perforating)', 53, 14], ['Standard Surgical (Operating) Scissors', 19, 10], ['Babcock Tissue Forceps', 7, 25]]}, 'M03': {'n': 124, 'distinct': 14, 'top_share': 0.2742, 'top3_share': 0.6613, 'most_frequent': [['Allis Tissue Forceps', 34, 26], ['Mayo-Hegar Needle Holder', 24, 13], ['Towel Clamp (perforating / non-perforating)', 24, 14]]}, 'M04': {'n': 124, 'distinct': 17, 'top_share': 0.3871, 'top3_share': 0.5565, 'most_frequent': [['Mayo-Hegar Needle Holder', 48, 13], ['Hohmann Retractor', 11, 5], ['Potts (Potts-Smith) Scissors', 10, 4]]}, 'M05': {'n': 124, 'distinct': 19, 'top_share': 0.2016, 'top3_share': 0.5161, 'most_frequent': [['Standard Dressing (Anatomical) Forceps / Standard Surgical (Tissue) Forceps, toothed', 25, 15], ['Towel Clamp (perforating / non-perforating)', 23, 14], ['Mayo Dissecting Scissors', 16, 20]]}, 'K00': {'n': 124, 'distinct': 17, 'top_share': 0.2742, 'top3_share': 0.5645, 'most_frequent': [['Mixter / Right-Angle Dissecting & Ligature Forceps', 34, 14], ['Standard Surgical (Operating) Scissors', 20, 10], ['Standard Dressing (Anatomical) Forceps / Standard Surgical (Tissue) Forceps, toothed', 16, 15]]}, 'K01': {'n': 124, 'distinct': 20, 'top_share': 0.3952, 'top3_share': 0.5403, 'most_frequent': [['Mayo-Hegar Needle Holder', 49, 13], ['Bone Lever', 9, 3], ['Ferris Smith Tissue Forceps', 9, 5]]}, 'K02': {'n': 124, 'distinct': 14, 'top_share': 0.2742, 'top3_share': 0.6613, 'most_frequent': [['Allis Tissue Forceps', 34, 26], ['Mayo-Hegar Needle Holder', 24, 13], ['Towel Clamp (perforating / non-perforating)', 24, 14]]}}.
S02: {'mean_share_of_candidates_median_filled': 0.0492, 'mean_cosine_per_part': {'overall': 0.5004, 'working_end': 0.8249, 'shank': 0.6704, 'handle': 0.6883}, 'winner_scored_on_parts': {'working_end,handle': 73, 'working_end': 51}}.
Fusion rank change: {'M06': {'top1_changed': 0.4032, 'mean_position_change': 1.5274}, 'M07': {'top1_changed': 0.6532, 'mean_position_change': 1.7468}, 'M08': {'top1_changed': 0.621, 'mean_position_change': 1.6226}, 'M09': {'top1_changed': 0.2984, 'mean_position_change': 0.8581}, 'selective_applied': 0.5323}.
Self-retrieval (sanity only): {'bge': {'types_with_text': 78, 'identical_texts_shared_by_types': 4, 'own_text_top1': 0.9744, 'phrase_only_query': {'types': 68, 'top1': 0.2647, 'mean_rank': 10.1324, 'types_with_a_unique_phrase_set': 45, 'unique_top1': 0.2667, 'unique_mean_rank': 11.2444}, 'within_top10_own_text_top1': 0.9822, 'note': 'engineering sanity only, not a recognition result'}, 'siglip2': {'types_with_text': 78, 'identical_texts_shared_by_types': 4, 'own_text_top1': 0.9744, 'phrase_only_query': {'types': 68, 'top1': 0.1618, 'mean_rank': 22.2206, 'types_with_a_unique_phrase_set': 45, 'unique_top1': 0.1333, 'unique_mean_rank': 26.5333}, 'within_top10_own_text_top1': 0.9822, 'note': 'engineering sanity only, not a recognition result'}}.
Attribute contrast: {'bge': {'value_swapped_phrase_cosine': {'pairs': 66, 'mean': 0.8387, 'min': 0.6827, 'max': 0.9481, 'key_attributes': {'working_end.type: jaws vs blades': 0.7652, 'working_end.type: jaws vs prongs': 0.7278, 'working_end.type: jaws vs single_blade': 0.7261, 'working_end.type: jaws vs loop_or_ring': 0.6855, 'working_end.type: jaws vs hook': 0.7198, 'working_end.type: jaws vs other': 0.736, 'working_end.type: blades vs prongs': 0.7866, 'working_end.type: blades vs single_blade': 0.8859, 'working_end.type: blades vs loop_or_ring': 0.6899, 'working_end.type: blades vs hook': 0.6954, 'working_end.type: blades vs other': 0.767, 'working_end.type: prongs vs single_blade': 0.7422, 'working_end.type: prongs vs loop_or_ring': 0.7807, 'working_end.type: prongs vs hook': 0.7951, 'working_end.type: prongs vs other': 0.8311, 'working_end.type: single_blade vs loop_or_ring': 0.6827, 'working_end.type: single_blade vs hook': 0.6955, 'working_end.type: single_blade vs other': 0.7386, 'working_end.type: loop_or_ring vs hook': 0.803, 'working_end.type: loop_or_ring vs other': 0.7884, 'working_end.type: hook vs other': 0.819, 'working_end.curvature: straight vs curved': 0.9232, 'working_end.curvature: straight vs angled': 0.9169, 'working_end.curvature: curved vs angled': 0.9337, 'working_end.jaw_surface: serrated vs smooth': 0.8483, 'working_end.jaw_surface: serrated vs fine_longitudinal_grooves': 0.8576, 'working_end.jaw_surface: serrated vs teeth': 0.8542, 'working_end.jaw_surface: serrated vs other': 0.8595, 'working_end.jaw_surface: smooth vs fine_longitudinal_grooves': 0.8886, 'working_end.jaw_surface: smooth vs teeth': 0.8956, 'working_end.jaw_surface: smooth vs other': 0.893, 'working_end.jaw_surface: fine_longitudinal_grooves vs teeth': 0.889, 'working_end.jaw_surface: fine_longitudinal_grooves vs other': 0.8713, 'working_end.jaw_surface: teeth vs other': 0.9347, 'working_end.serration_extent: full_length vs partial': 0.9161, 'working_end.serration_extent: full_length vs none': 0.874, 'working_end.serration_extent: partial vs none': 0.8776, 'working_end.tip_teeth: present vs absent': 0.8911, 'working_end.fenestration: present vs absent': 0.8756}}, 'in_context_pairs': 4250, 'single_phrase_query_prefers_supporting_candidate': 0.6412, 'real_query_prefers_supporting_candidate': 0.4475}, 'siglip2': {'value_swapped_phrase_cosine': {'pairs': 66, 'mean': 0.9371, 'min': 0.8554, 'max': 0.9836, 'key_attributes': {'working_end.type: jaws vs blades': 0.9029, 'working_end.type: jaws vs prongs': 0.8951, 'working_end.type: jaws vs single_blade': 0.8937, 'working_end.type: jaws vs loop_or_ring': 0.8554, 'working_end.type: jaws vs hook': 0.8845, 'working_end.type: jaws vs other': 0.8979, 'working_end.type: blades vs prongs': 0.8994, 'working_end.type: blades vs single_blade': 0.9756, 'working_end.type: blades vs loop_or_ring': 0.8848, 'working_end.type: blades vs hook': 0.901, 'working_end.type: blades vs other': 0.9149, 'working_end.type: prongs vs single_blade': 0.8954, 'working_end.type: prongs vs loop_or_ring': 0.8947, 'working_end.type: prongs vs hook': 0.9087, 'working_end.type: prongs vs other': 0.9358, 'working_end.type: single_blade vs loop_or_ring': 0.882, 'working_end.type: single_blade vs hook': 0.9002, 'working_end.type: single_blade vs other': 0.9249, 'working_end.type: loop_or_ring vs hook': 0.9415, 'working_end.type: loop_or_ring vs other': 0.9056, 'working_end.type: hook vs other': 0.9285, 'working_end.curvature: straight vs curved': 0.9656, 'working_end.curvature: straight vs angled': 0.9717, 'working_end.curvature: curved vs angled': 0.9752, 'working_end.jaw_surface: serrated vs smooth': 0.9621, 'working_end.jaw_surface: serrated vs fine_longitudinal_grooves': 0.9537, 'working_end.jaw_surface: serrated vs teeth': 0.9461, 'working_end.jaw_surface: serrated vs other': 0.9663, 'working_end.jaw_surface: smooth vs fine_longitudinal_grooves': 0.9603, 'working_end.jaw_surface: smooth vs teeth': 0.9443, 'working_end.jaw_surface: smooth vs other': 0.978, 'working_end.jaw_surface: fine_longitudinal_grooves vs teeth': 0.9205, 'working_end.jaw_surface: fine_longitudinal_grooves vs other': 0.951, 'working_end.jaw_surface: teeth vs other': 0.9538, 'working_end.serration_extent: full_length vs partial': 0.9668, 'working_end.serration_extent: full_length vs none': 0.974, 'working_end.serration_extent: partial vs none': 0.9836, 'working_end.tip_teeth: present vs absent': 0.9754, 'working_end.fenestration: present vs absent': 0.9715}}, 'in_context_pairs': 4250, 'single_phrase_query_prefers_supporting_candidate': 0.5751, 'real_query_prefers_supporting_candidate': 0.4896}}.

## 3. VLM description discriminability (dev_v2 unique TopCam images)

Images 94, classes 23; 1-NN chance class 0.0548, family 0.2558.

| text | same instrument | same class, other instrument | same family, other class | other family | 1-NN class | 1-NN family |
|---|---|---|---|---|---|---|
| full | 0.9443 | 0.9409 | 0.9445 | 0.9202 | 0.2234 | 0.617 |
| description_only | 0.9233 | 0.9175 | 0.9218 | 0.8941 | 0.234 | 0.5851 |
| phrases_only | 0.9914 | 0.9933 | 0.9895 | 0.9826 | 0.234 | 0.5745 |
| working_end_only | 0.9411 | 0.9367 | 0.9351 | 0.9119 | 0.2872 | 0.6702 |

General attributes (majority value >= 80 %): ['handle.ratchet', 'handle.ring_handle', 'handle.spring', 'joint.present', 'overall.jaw_state', 'overall.overall_curvature', 'shank.curvature', 'shank.thickness', 'working_end.fenestration', 'working_end.jaw_surface', 'working_end.serration_extent', 'working_end.tip_teeth']; share of definitive observations on them 0.6677.
Highest NMI with class: [['working_end.type', 0.4743], ['joint.type', 0.3538], ['overall.jaw_state', 0.326], ['working_end.tip_shape', 0.3136], ['working_end.jaw_surface', 0.3006], ['handle.ring_handle', 0.2767]].
Records with a discriminative observation 1.0; mean discriminative / definitive observations 4.2581 / 17.8871.
UNKNOWN rate by call: {'top': 0.002, 'crop': 0.0052, 'side': 0.0, 'blank': 1.0, 'patch_shuffled': 0.2667}; controls: {'blank': {'n': 20, 'mean_definitive': 0.0, 'mean_definitive_real': 18.0, 'mean_same_value_as_real': 0.0}, 'patch_shuffled': {'n': 20, 'mean_definitive': 13.2, 'mean_definitive_real': 18.0, 'mean_same_value_as_real': 9.9}}; same-instrument agreement 0.8427.
Faithfulness vs the AI-assisted human review (stage A): {'E01': {'both_definitive': 3, 'agree': 0, 'false_negation': 3, 'model_definitive_human_unknown': 41}, 'E02': {'model_definitive_human_unknown': 35, 'both_definitive': 9, 'agree': 4, 'false_negation': 3}, 'E03': {'both_definitive': 33, 'agree': 26, 'false_negation': 3, 'model_definitive_human_unknown': 11}, 'E04': {'model_unknown_human_definitive': 23, 'both_unknown': 1, 'both_definitive': 18, 'agree': 13, 'false_negation': 4, 'model_definitive_human_unknown': 2}}.

## 4. Knowledge discriminability (frozen TopCam top 10, dev_v2)

Per record (mean): {'candidates': 10.0, 'with_matchable': 9.5081, 'with_vocab': 9.4677, 'keys_documented': 8.0484, 'keys_common': 1.5, 'keys_differ': 5.6532, 'observed': 17.8871, 'observed_documented_1': 8.0484, 'observed_documented_2': 7.1532, 'observed_discriminative': 5.6532}.
S03 support by level: {'variant': 582, 'type': 894}; facts by level (candidate types): {'non_visual': 1039, 'type_consensus': 95, 'manufacturer': 173, 'variant': 195, 'type': 237, 'product': 82}.
S03 top-1 is the candidate with most documented attributes: 0.3952.
GT-based: {'gt_fact_count_rank_in_top10_mean': 3.646, 'wrong_s03_winner_documents_more_attributes_than_gt': 0.5638, 'discriminative_observations_gt_undocumented': 0.3354}.
Probe, type-level knowledge only (L2): {'M00': 0.4194, 'M03': 0.1935, 'M04': 0.1129, 'M05': 0.129, 'M06': 0.4194, 'M07': 0.3629, 'M08': 0.3065, 'M09': 0.3226}.

## 5. Human-observation oracle (stage A, fixed TopCam top 10)

AI-assisted human review; items already exposed (11A / 11B); diagnostic only, never a performance claim

| condition | query | items (with a mapped human value) | M00 | M03 | M05 | M06 | M08 | M09 |
|---|---|---|---|---|---|---|---|---|
| E01 | human | 28 (3) | 17 (+0/-0) | 16 (+1/-2) | 17 (+1/-1) | 18 (+1/-0) | 18 (+1/-0) | 18 (+1/-0) |
| E01 | qwen_same_attributes | 28 (3) | 17 (+0/-0) | 15 (+0/-2) | 16 (+0/-1) | 17 (+0/-0) | 16 (+0/-1) | 17 (+0/-0) |
| E01 | qwen_phrases | 28 (3) | 17 (+0/-0) | 13 (+7/-11) | 3 (+1/-15) | 16 (+5/-6) | 14 (+2/-5) | 16 (+1/-2) |
| E01 | qwen_full | 28 (3) | 17 (+0/-0) | 8 (+2/-11) | 3 (+1/-15) | 13 (+0/-4) | 14 (+2/-5) | 16 (+1/-2) |
| E02 | human | 28 (9) | 17 (+0/-0) | 10 (+0/-7) | 11 (+0/-6) | 16 (+0/-1) | 13 (+0/-4) | 17 (+0/-0) |
| E02 | qwen_same_attributes | 28 (9) | 17 (+0/-0) | 14 (+0/-3) | 15 (+0/-2) | 17 (+0/-0) | 16 (+0/-1) | 17 (+0/-0) |
| E02 | qwen_phrases | 28 (9) | 17 (+0/-0) | 12 (+8/-13) | 6 (+2/-13) | 17 (+5/-5) | 11 (+1/-7) | 16 (+0/-1) |
| E02 | qwen_full | 28 (9) | 17 (+0/-0) | 8 (+1/-10) | 7 (+2/-12) | 13 (+0/-4) | 11 (+1/-7) | 16 (+0/-1) |
| E03 | human | 28 (20) | 17 (+0/-0) | 13 (+3/-7) | 19 (+3/-1) | 16 (+0/-1) | 21 (+4/-0) | 19 (+2/-0) |
| E03 | qwen_same_attributes | 28 (20) | 17 (+0/-0) | 12 (+3/-8) | 18 (+3/-2) | 16 (+0/-1) | 19 (+3/-1) | 18 (+2/-1) |
| E03 | qwen_phrases | 28 (20) | 17 (+0/-0) | 3 (+3/-17) | 11 (+5/-11) | 8 (+2/-11) | 19 (+5/-3) | 18 (+4/-3) |
| E03 | qwen_full | 28 (20) | 17 (+0/-0) | 4 (+3/-16) | 10 (+4/-11) | 11 (+1/-7) | 18 (+4/-3) | 18 (+4/-3) |
| E04 | human | 28 (27) | 17 (+0/-0) | 9 (+3/-11) | 16 (+3/-4) | 15 (+0/-2) | 18 (+4/-3) | 19 (+2/-0) |
| E04 | qwen_same_attributes | 28 (27) | 17 (+0/-0) | 6 (+0/-11) | 15 (+0/-2) | 16 (+0/-1) | 18 (+1/-0) | 17 (+0/-0) |
| E04 | qwen_phrases | 28 (27) | 17 (+0/-0) | 7 (+4/-14) | 10 (+2/-9) | 18 (+3/-2) | 15 (+3/-5) | 17 (+2/-2) |
| E04 | qwen_full | 28 (27) | 17 (+0/-0) | 9 (+2/-10) | 11 (+2/-8) | 13 (+1/-5) | 15 (+3/-5) | 17 (+2/-2) |

## 6. Candidate scores and corrections (dev_v2)

**bge/V01**: n 124, GT in top 10 113, random-order top-1 0.0911, M00 top-1 0.4194.

| method | records | GT mean semantic rank | random mean rank | GT semantic top-1 | mean gap GT - best wrong | gap > 0 |
|---|---|---|---|---|---|---|
| M02 | 113 | 4.8407 | 5.5 | 0.0177 | -0.0411 | 0.0177 |
| M03 | 113 | 4.2478 | 5.5 | 0.0973 | -0.0278 | 0.0973 |
| M04 | 113 | 5.8407 | 5.5 | 0.0708 | -0.0893 | 0.0708 |
| M05 | 113 | 4.292 | 5.5 | 0.1681 | -0.5388 | 0.1593 |
| K00 | 113 | 5.0973 | 5.5 | 0.0796 | -0.0526 | 0.0796 |
| K01 | 113 | 4.7522 | 5.5 | 0.0973 | -0.0483 | 0.0973 |
| K02 | 113 | 4.2478 | 5.5 | 0.0973 | -0.0278 | 0.0973 |
S02 per part (GT - mean wrong, GT highest): {'overall': {'records': 68, 'gt_minus_mean_wrong': 0.0348, 'gt_highest': 0.1471}, 'working_end': {'records': 113, 'gt_minus_mean_wrong': 0.0081, 'gt_highest': 0.115}, 'joint': {'records': 0, 'gt_minus_mean_wrong': None, 'gt_highest': None}, 'shank': {'records': 16, 'gt_minus_mean_wrong': -0.0046, 'gt_highest': 0.5625}, 'handle': {'records': 89, 'gt_minus_mean_wrong': 0.0026, 'gt_highest': 0.4494}}.

**bge/V02**: n 124, GT in top 10 113, random-order top-1 0.0911, M00 top-1 0.4194.

| method | records | GT mean semantic rank | random mean rank | GT semantic top-1 | mean gap GT - best wrong | gap > 0 |
|---|---|---|---|---|---|---|
| M02 | 113 | 4.8407 | 5.5 | 0.0177 | -0.0411 | 0.0177 |
| M03 | 113 | 4.1858 | 5.5 | 0.1239 | -0.0283 | 0.1239 |
| M04 | 113 | 5.9292 | 5.5 | 0.0708 | -0.0751 | 0.0708 |
| M05 | 109 | 3.633 | 5.5 | 0.1651 | -0.366 | 0.1101 |
| K00 | 113 | 5.0708 | 5.5 | 0.0973 | -0.0521 | 0.0973 |
| K01 | 113 | 4.8584 | 5.5 | 0.0708 | -0.0479 | 0.0708 |
| K02 | 113 | 4.1858 | 5.5 | 0.1239 | -0.0283 | 0.1239 |
S02 per part (GT - mean wrong, GT highest): {'overall': {'records': 68, 'gt_minus_mean_wrong': 0.0348, 'gt_highest': 0.1471}, 'working_end': {'records': 113, 'gt_minus_mean_wrong': 0.0025, 'gt_highest': 0.0265}, 'joint': {'records': 0, 'gt_minus_mean_wrong': None, 'gt_highest': None}, 'shank': {'records': 16, 'gt_minus_mean_wrong': -0.0046, 'gt_highest': 0.5625}, 'handle': {'records': 89, 'gt_minus_mean_wrong': 0.0026, 'gt_highest': 0.4494}}.

**bge/V03F**: n 124, GT in top 10 113, random-order top-1 0.0911, M00 top-1 0.4194.

| method | records | GT mean semantic rank | random mean rank | GT semantic top-1 | mean gap GT - best wrong | gap > 0 |
|---|---|---|---|---|---|---|
| M02 | 113 | 4.8407 | 5.5 | 0.0177 | -0.0411 | 0.0177 |
| M03 | 113 | 4.2035 | 5.5 | 0.0796 | -0.0274 | 0.0796 |
| M04 | 113 | 5.7434 | 5.5 | 0.0885 | -0.0718 | 0.0885 |
| M05 | 108 | 3.4167 | 5.5 | 0.1852 | -0.3447 | 0.1111 |
| K00 | 113 | 5.3009 | 5.5 | 0.0885 | -0.0529 | 0.0885 |
| K01 | 113 | 4.823 | 5.5 | 0.0973 | -0.0492 | 0.0973 |
| K02 | 113 | 4.2035 | 5.5 | 0.0796 | -0.0274 | 0.0796 |
S02 per part (GT - mean wrong, GT highest): {'overall': {'records': 68, 'gt_minus_mean_wrong': 0.0348, 'gt_highest': 0.1471}, 'working_end': {'records': 113, 'gt_minus_mean_wrong': 0.008, 'gt_highest': 0.1593}, 'joint': {'records': 0, 'gt_minus_mean_wrong': None, 'gt_highest': None}, 'shank': {'records': 16, 'gt_minus_mean_wrong': -0.0046, 'gt_highest': 0.5625}, 'handle': {'records': 89, 'gt_minus_mean_wrong': 0.0026, 'gt_highest': 0.4494}}.

**siglip2/V01**: n 124, GT in top 10 113, random-order top-1 0.0911, M00 top-1 0.4194.

| method | records | GT mean semantic rank | random mean rank | GT semantic top-1 | mean gap GT - best wrong | gap > 0 |
|---|---|---|---|---|---|---|
| M02 | 113 | 5.6991 | 5.5 | 0.0531 | -0.047 | 0.0531 |
| M03 | 113 | 5.1947 | 5.5 | 0.0442 | -0.0434 | 0.0442 |
| M04 | 113 | 4.8673 | 5.5 | 0.115 | -0.0468 | 0.115 |
| M05 | 113 | 4.292 | 5.5 | 0.1858 | -0.5388 | 0.1593 |
| K00 | 113 | 5.1504 | 5.5 | 0.0973 | -0.0496 | 0.0973 |
| K01 | 113 | 3.9115 | 5.5 | 0.2035 | -0.0287 | 0.2035 |
| K02 | 113 | 5.1947 | 5.5 | 0.0442 | -0.0434 | 0.0442 |
S02 per part (GT - mean wrong, GT highest): {'overall': {'records': 68, 'gt_minus_mean_wrong': 0.02, 'gt_highest': 0.25}, 'working_end': {'records': 113, 'gt_minus_mean_wrong': 0.0089, 'gt_highest': 0.1504}, 'joint': {'records': 0, 'gt_minus_mean_wrong': None, 'gt_highest': None}, 'shank': {'records': 16, 'gt_minus_mean_wrong': 0.0012, 'gt_highest': 0.75}, 'handle': {'records': 89, 'gt_minus_mean_wrong': 0.0019, 'gt_highest': 0.3933}}.

Fused corrections (bge V01): {'M06': {'corrected': 10, 'broken': 16, 'broken_rate_among_M00_correct': {'gt_facts_gt_median': {'broken': 5, 'n': 18, 'rate': 0.2778}, 'gt_facts_le_median': {'broken': 11, 'n': 34, 'rate': 0.3235}, 'gt_with_working_end_knowledge': {'broken': 16, 'n': 52, 'rate': 0.3077}, 'with_discriminative_observation': {'broken': 16, 'n': 52, 'rate': 0.3077}}}, 'M07': {'corrected': 10, 'broken': 35, 'broken_rate_among_M00_correct': {'gt_facts_gt_median': {'broken': 15, 'n': 18, 'rate': 0.8333}, 'gt_facts_le_median': {'broken': 20, 'n': 34, 'rate': 0.5882}, 'gt_with_working_end_knowledge': {'broken': 35, 'n': 52, 'rate': 0.6731}, 'with_discriminative_observation': {'broken': 35, 'n': 52, 'rate': 0.6731}}}, 'M08': {'corrected': 14, 'broken': 28, 'broken_rate_among_M00_correct': {'gt_facts_gt_median': {'broken': 6, 'n': 18, 'rate': 0.3333}, 'gt_facts_le_median': {'broken': 22, 'n': 34, 'rate': 0.6471}, 'gt_with_working_end_knowledge': {'broken': 28, 'n': 52, 'rate': 0.5385}, 'with_discriminative_observation': {'broken': 28, 'n': 52, 'rate': 0.5385}}}, 'M09': {'corrected': 6, 'broken': 18, 'broken_rate_among_M00_correct': {'gt_facts_gt_median': {'broken': 1, 'n': 18, 'rate': 0.0556}, 'gt_facts_le_median': {'broken': 17, 'n': 34, 'rate': 0.5}, 'gt_with_working_end_knowledge': {'broken': 18, 'n': 52, 'rate': 0.3462}, 'with_discriminative_observation': {'broken': 18, 'n': 52, 'rate': 0.3462}}}}.

## 7. Probes (query variants, bge V01, dev_v2 L2; diagnostic only)

{'phrases_only': {'M00': 0.4194, 'M03': 0.1532, 'M04': 0.0645, 'M05': 0.1532, 'M06': 0.4516, 'M07': 0.1855, 'M08': 0.2984, 'M09': 0.3226}, 'description_only': {'M00': 0.4194, 'M03': 0.0645, 'M04': 0.0484, 'M05': 0.4194, 'M06': 0.2984, 'M07': 0.2339, 'M08': 0.4194, 'M09': 0.4194}, 'as_run': {'M00': 0.4194, 'M03': 0.0887, 'M04': 0.0645, 'M05': 0.1532, 'M06': 0.371, 'M07': 0.2177, 'M08': 0.3065, 'M09': 0.3226}}.
