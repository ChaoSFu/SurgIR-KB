# Phase 13 (CCEM) results

stage A = exploratory mechanism pilot on 28 exposed items; stage B = dev_v2 development; no test_v2 / HOSPI

## V01 / stage A

| method | n | L1 | L2 | Macro-F1 | MRR | correct | corrected / broken vs M00 (folders) | p exact |
|---|---|---|---|---|---|---|---|---|
| M00 | 28 | 0.857 | 0.607 | 0.596 | 0.733 | 17 | - | - |
| M01 | 28 | 0.893 | 0.571 | 0.602 | 0.715 | 16 | 1 / 2 (1 / 2) | 1.0 |
| M02 | 28 | 0.750 | 0.179 | 0.146 | 0.487 | 5 | 0 / 12 (0 / 5) | 0.000488 |
| M03 | 28 | 0.857 | 0.536 | 0.500 | 0.635 | 15 | 1 / 3 (1 / 3) | 0.625 |
| M04 | 28 | 0.857 | 0.607 | 0.604 | 0.756 | 17 | 0 / 0 (0 / 0) | 1.0 |
| M05 | 28 | 0.857 | 0.643 | 0.636 | 0.751 | 18 | 1 / 0 (1 / 0) | 1.0 |
| M06 | 28 | 0.857 | 0.607 | 0.596 | 0.733 | 17 | 0 / 0 (0 / 0) | 1.0 |
| M07 | 28 | 0.857 | 0.607 | 0.596 | 0.733 | 17 | 0 / 0 (0 / 0) | 1.0 |
| A01 | 28 | 0.857 | 0.607 | 0.596 | 0.733 | 17 | 0 / 0 (0 / 0) | 1.0 |
| A02 | 28 | 0.857 | 0.607 | 0.596 | 0.733 | 17 | 0 / 0 (0 / 0) | 1.0 |
| A03 | 28 | 0.857 | 0.607 | 0.604 | 0.756 | 17 | 0 / 0 (0 / 0) | 1.0 |

| comparison (a vs b) | n | only a correct | only b correct | p exact |
|---|---|---|---|---|
| M04 vs M03 (primary) | 28 | 3 (M04) | 1 (M03) | 0.625 |
| M06 vs M05 (primary) | 28 | 0 (M06) | 1 (M05) | 1.0 |
| M02 vs M01 (secondary) | 28 | 1 (M02) | 12 (M01) | 0.003418 |
| M03 vs M02 (secondary) | 28 | 11 (M03) | 1 (M02) | 0.006348 |
| M05 vs M00 (secondary) | 28 | 1 (M05) | 0 (M00) | 1.0 |
| M07 vs M06 (secondary) | 28 | 0 (M07) | 0 (M06) | 1.0 |
| M06 vs M00 (secondary) | 28 | 0 (M06) | 0 (M00) | 1.0 |
| M07 vs M00 (secondary) | 28 | 0 (M07) | 0 (M00) | 1.0 |

Subsets: {'M02': {'knowledge_covered': {'n': 28, 'correct': 5, 'M00': 17}, 'comparable': {'n': 28, 'correct': 5, 'M00': 17}}, 'M03': {'knowledge_covered': {'n': 28, 'correct': 15, 'M00': 17}, 'comparable': {'n': 28, 'correct': 15, 'M00': 17}}, 'M04': {'knowledge_covered': {'n': 28, 'correct': 17, 'M00': 17}, 'comparable': {'n': 26, 'correct': 16, 'M00': 16}}, 'M05': {'knowledge_covered': {'n': 28, 'correct': 18, 'M00': 17}, 'comparable': {'n': 28, 'correct': 18, 'M00': 17}}, 'M06': {'knowledge_covered': {'n': 28, 'correct': 17, 'M00': 17}, 'comparable': {'n': 26, 'correct': 16, 'M00': 16}}, 'M07': {'knowledge_covered': {'n': 28, 'correct': 17, 'M00': 17}, 'comparable': {'n': 26, 'correct': 16, 'M00': 16}}, 'A01': {'knowledge_covered': {'n': 28, 'correct': 17, 'M00': 17}, 'comparable': {'n': 28, 'correct': 17, 'M00': 17}}, 'A02': {'knowledge_covered': {'n': 28, 'correct': 17, 'M00': 17}, 'comparable': {'n': 28, 'correct': 17, 'M00': 17}}, 'A03': {'knowledge_covered': {'n': 28, 'correct': 17, 'M00': 17}, 'comparable': {'n': 26, 'correct': 16, 'M00': 16}}}

## V01 / stage B: 17 of 124 records have calls; not evaluated

Mechanism (V01): {"C01": {"calls": 277, "new_calls": 274, "cache_hits": 3, "parse_ok": 277, "truncated": 0, "mean_latency_s": 20.9927, "mean_output_tokens": 542.1241, "relation_used_share": {"unknown": 0.8058, "match": 0.134, "different": 0.0602}, "void_flags": {"none": 5334, "query_outlier": 106, "query_conflict": 410}, "mean_effective_attributes_per_candidate": 3.4424, "mean_attributes_with_evidence_per_record": 6.697, "cross_candidate_conflict_rate": 0.1448, "fallback": {"S01:below_margin": 21, "S02:below_margin": 22, "S01:top1_already_best": 12, "S02:top1_already_best": 11}, "model_vs_deterministic_relation": {"same": 2304, "differs": 2682}}, "C02": {"calls": 280, "new_calls": 279, "cache_hits": 1, "parse_ok": 280, "truncated": 1, "mean_latency_s": 30.8317, "mean_output_tokens": 798.8244, "relation_used_share": {"match": 0.7606, "unknown": 0.1948, "different": 0.0446}, "void_flags": {"none": 4802, "query_conflict": 956, "query_outlier": 160, "inconsistent": 22}, "mean_effective_attributes_per_candidate": 14.4939, "mean_attributes_with_evidence_per_record": 15.0303, "cross_candidate_conflict_rate": 0.165, "fallback": {"S01:top1_already_best": 28, "S02:top1_already_best": 28, "S01:below_margin": 4, "S02:below_margin": 5, "S01:switched": 1}}, "C03": {"calls": 280, "new_calls": 279, "cache_hits": 1, "parse_ok": 280, "truncated": 1, "mean_latency_s": 25.5461, "mean_output_tokens": 658.4158, "relation_used_share": {"match": 0.7332, "unknown": 0.2313, "different": 0.0295, "not_applicable": 0.0061}, "void_flags": {"none": 4593, "query_conflict": 1108, "query_outlier": 193, "inconsistent": 46}, "mean_effective_attributes_per_candidate": 13.7273, "mean_attributes_with_evidence_per_record": 14.5455, "cross_candidate_conflict_rate": 0.1919, "fallback": {"S01:top1_already_best": 29, "S02:top1_already_best": 29, "S01:below_margin": 2, "S02:below_margin": 2, "S01:only_common_attributes": 2, "S02:only_common_attributes": 2}}, "induction": {"C01_minus_C02": {"share_q_in_candidate_knowledge": {"C01": 0.6964, "C02": 0.6664}, "difference": 0.03, "n": [1413, 1400]}, "C03_minus_C02": {"share_q_in_candidate_knowledge": {"C03": 0.7699, "C02": 0.6664}, "difference": 0.1035, "n": [1408, 1400]}}}

Faithfulness (V01): {"condition": "E01", "label": "AI-assisted human review (11A.1 / 11A.2), exposed items, diagnostic only", "by_mode_attribute": {"C01:working_end.fenestration": {"both_definitive": 10, "agree": 1, "false_negation": 9, "model_definitive_human_unknown": 150}, "C01:working_end.serration_extent": {"model_definitive_human_unknown": 113, "both_unknown": 4}, "C01:working_end.tip_teeth": {"model_definitive_human_unknown": 140, "both_definitive": 20, "agree": 3, "false_negation": 17}, "C02:working_end.fenestration": {"both_definitive": 10, "agree": 0, "false_negation": 10, "model_definitive_human_unknown": 150}, "C02:working_end.serration_extent": {"model_definitive_human_unknown": 119, "both_unknown": 1}, "C02:working_end.tip_teeth": {"model_definitive_human_unknown": 140, "both_definitive": 20, "agree": 5, "false_negation": 15}, "C03:working_end.fenestration": {"both_definitive": 10, "agree": 1, "false_negation": 9, "model_definitive_human_unknown": 150}, "C03:working_end.serration_extent": {"model_definitive_human_unknown": 119, "both_unknown": 1}, "C03:working_end.tip_teeth": {"model_definitive_human_unknown": 139, "both_unknown": 1, "both_definitive": 20, "agree": 5, "false_negation": 15}}}

## Controls (stage A, fixed 4 items x 10 candidates; diagnostic only)

{"blank_query_C02": {"definitive_q": 0.0, "match_or_different": 0.0, "definitive_q_real": 17.825, "same_q_as_real": 0.0, "calls": 40}, "blank_query_C03": {"definitive_q": 5.15, "match_or_different": 5.25, "definitive_q_real": 17.85, "same_q_as_real": 4.125, "calls": 40}, "shuffled_query_C03": {"definitive_q": 17.675, "match_or_different": 17.675, "definitive_q_real": 17.85, "same_q_as_real": 14.15, "calls": 40}, "swapped_reference_C03": {"definitive_q": 17.825, "match_or_different": 18.0, "definitive_q_real": 17.85, "same_q_as_real": 15.45, "calls": 40}, "shuffled_knowledge_C03": {"definitive_q": 17.875, "match_or_different": 18.0, "definitive_q_real": 17.85, "same_q_as_real": 15.6, "q_follows_injected_knowledge": 0.3636, "calls": 40}}

