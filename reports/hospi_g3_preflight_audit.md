# HOSPI G3 preflight 审计

生成于 2026-12-10T05:26:19+00:00；协议 `SurgIR_Bench/docs/hospi_g3_benchmark_protocol.md`。没有任何模型对 G3 测试图片运行。

| 检查 | 结果 | 说明 |
|---|---|---|
| kb_v1_hash | 通过 | {"n_files": 133, "sha256": "7ffc2306b2d328a30b3b55e8762a4669c428a6091d9171e64542018b1ecad190"} |
| fineg_kb_v1_hash | 通过 | {"content_hash": "51316b15d85cf5d2b49c16f15a1e11832bfec28e503a7d38f9cb561e645b49c6", "types": 94, "refs": 373} |
| kb_v1_extended_g3_hash | 通过 | {"content_hash": "29bc3a32163b66f051ee5bb9e29df6663d41c1988462d823fde3884ab1e03824", "status": "built_pending_owner_review"} |
| g3_rules_clean_v1_hash | 通过 | {"content_hash": "4ef103e25e9741470151e10e01d88682d86be4add6e3d9133c8d3bfef427bb65", "status": "auto_quality_controlled_ai_assisted_review"} |
| g3_llm_clean_v1_hash | 通过 | {"content_hash": "e0fb066e8d594be851ad99095a5141f2cc7f534721eb22ea51d350e350e62109", "status": "auto_quality_controlled_ai_assisted_review"} |
| g3_rules_clean_v1_review_flags | 通过 | {"human_verified": false, "expert_verified": false, "owner_authorized_for_experimental_use": true, "basis": "AI-assisted pre-review (ChatGPT, textual) + automated quality control; no human or expert review"} |
| g3_llm_clean_v1_review_flags | 通过 | {"human_verified": false, "expert_verified": false, "owner_authorized_for_experimental_use": true, "basis": "AI-assisted pre-review (ChatGPT, textual) + automated quality control; no human or expert review"} |
| shared_references | 通过 | {"kb_v1_extended_g3": 57, "g3_rules_clean_v1": 57, "g3_llm_clean_v1": 57} |
| reference_identity_licence | 通过 | {"n": 57, "type_match_licence_unconfirmed": {"('yes', 'allowed_local_research', False)": 57}, "sources": {"G3-S01": 13, "G3-S02": 8, "G3-S03": 36}, "modality": {"photo": 14, "illustration": 43}} |
| identity_unclear_types_not_indexed | 通过 | [] |
| test_set_frozen | 通过 | {"kept": 5531, "excluded": 1284} |
| leakage_exact | 通过 | [] |
| leakage_phash | 通过 | {"candidates": 1, "reviewed_not_leakage": 1, "unreviewed_or_confirmed": []} |
| vocabulary | 通过 | {"zero_shot_names": 125, "indexed_types": 112, "name_collisions": []} |
| loader_compatibility | 通过 | {"kb_v1_extended_g3": {"ok": true, "type_space": 112, "refs": 430}, "g3_rules_clean_v1": {"ok": true, "type_space": 112, "refs": 430}, "g3_llm_clean_v1": {"ok": true, "type_space": 112, "refs": 430}} |

**结论：全部通过，可以进入下一步。**

