# SurgIR-KB quality report

Generated 2026-11-26T07:24:06+00:00 by `surgir-kb report` (all numbers computed from the data on disk).

## Scale

Products: **1982** - {'Aesculap': 254, 'KLS Martin': 1463, 'Sklar': 265}

## Field completeness (fraction of products)

| group | n_products | product_name | sku | category | description | overall_length | curvature | any_visual_attribute | global_image | part_image | canonical_type | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Aesculap [web] | 254 | 1.0 | 1.0 | 0.996 | 1.0 | 0.972 | 0.748 | 0.874 | 0.988 | 0.705 | 0.878 | 0.87 |
| KLS Martin [pdf_catalog] | 1274 | 1.0 | 1.0 | 1.0 | 0.0 | 0.775 | 0.001 | 0.009 | 0.819 | 0.27 | 0.996 | 0.768 |
| KLS Martin [web] | 65 | 1.0 | 1.0 | 1.0 | 0.0 | 0.754 | 0.292 | 0.446 | 0.877 | 0.523 | 0.769 | 0.646 |
| KLS Martin [web+pdf_catalog] | 124 | 1.0 | 1.0 | 1.0 | 0.0 | 0.976 | 0.379 | 0.573 | 0.96 | 0.823 | 0.992 | 0.96 |
| Sklar [web] | 265 | 1.0 | 1.0 | 0.283 | 1.0 | 0.668 | 0.604 | 0.626 | 0.683 | 0.004 | 0.838 | 0.664 |


## Images

```json
{
 "n_images": 1719,
 "by_source_type": {
  "official_web_image": 445,
  "official_pdf_embedded": 696,
  "official_web_rendition": 538,
  "official_pdf_render_crop": 40
 },
 "by_role": {
  "global_illustration": 704,
  "part_photo": 122,
  "global_photo": 282,
  "part_illustration": 567,
  "unrelated": 14,
  "technical_drawing": 21,
  "dimension_diagram": 7,
  "unknown": 2
 },
 "by_quality": {
  "ok": 1612,
  "low_resolution": 107
 },
 "by_role_review": {
  "assistant_spot_checked": 598,
  "auto_heuristic_unreviewed": 1121
 },
 "shared_by_multiple_skus": 314,
 "with_near_duplicates": 253,
 "median_width": 337,
 "download_status": {
  "downloaded": 1051,
  "cached": 94,
  "blocked": 1
 }
}
```

## Knowledge

```json
{
 "facts": 11360,
 "facts_by_evidence_status": {
  "explicitly_documented": 11353,
  "conflicting": 7
 },
 "facts_by_scope": {
  "sku": 11282,
  "type": 78
 },
 "top_attributes": {
  "overall_length": 1849,
  "eponym": 1569,
  "manufacturer_category": 1510,
  "curvature": 758,
  "sterility": 707,
  "reusability": 654,
  "nominal_length_in": 652,
  "nominal_length": 579,
  "manufacturer_specialties": 396,
  "manufacturer_type": 321,
  "manufacturer_line": 293,
  "jaw_surface": 240,
  "material": 209,
  "weight": 189,
  "tungsten_carbide_inserts": 174,
  "jaw_or_blade_width": 139,
  "tip_profile": 103,
  "handle_design": 98,
  "locking_mechanism": 93,
  "pattern_weight": 86,
  "toothed": 86,
  "working_end_shape": 83,
  "teeth_pattern": 78,
  "jaw_or_blade_depth": 67,
  "design": 56
 },
 "canonical_types_with_products": 97,
 "types_multi_manufacturer": 62,
 "type_mapping_confidence": {
  "medium": 757,
  "high": 368,
  "low": 794,
  "null": 63
 },
 "part_visual_cards": 769,
 "part_cards_by_method": {
  "official_detail_image:visually_reviewed_detail_image": 244,
  "official_detail_image:pdf_1to1_drawing": 390,
  "official_detail_image:kls_web_working_end_drawing": 129,
  "official_detail_image:heuristic": 6
 },
 "discriminative_cards": 1046,
 "discriminative_cards_by_level": {
  "type_vs_type": 485,
  "variant_vs_variant": 561
 },
 "discriminative_cards_with_documented_difference": 706,
 "discriminative_attributes_by_name": {
  "overall_length": 528,
  "curvature": 91,
  "jaw_surface": 32,
  "jaw_or_blade_width": 30,
  "tip_profile": 20,
  "teeth_pattern": 14,
  "jaw_or_blade_depth": 11,
  "pattern_weight": 7,
  "working_end_type": 7,
  "tip_width": 7,
  "locking_mechanism": 7,
  "serration_pattern": 6,
  "tungsten_carbide_inserts": 4,
  "prong_pattern": 3,
  "serration_extent": 2,
  "prong_count": 1,
  "prong_tip": 1,
  "jaw_to_shank_length_ratio": 1,
  "handle_number": 1,
  "gauge": 1
 }
}
```

## Acquisition log

```json
{
 "stats": {
  "fetch_log": 1827,
  "latest": 1827,
  "deferred": 0,
  "blocked": 1
 },
 "requests_by_source_kind": {
  "aesculap/html": 254,
  "aesculap/image": 545,
  "aesculap/sitemap": 2,
  "kls_martin/html": 189,
  "kls_martin/image": 269,
  "kls_martin/listing": 62,
  "kls_martin/pdf": 1,
  "sklar/html": 266,
  "sklar/image": 237,
  "sklar/sitemap": 2
 },
 "non_2xx": 0,
 "blocked": [
  {
   "url_key": "cf1e5fdb85b99a3cfd157170",
   "url": "/images/no-image.png",
   "source": "sklar",
   "kind": "image",
   "reason": "non-https url refused: /images/no-image.png",
   "at": "2026-11-26T03:38:22+00:00"
  }
 ],
 "deferred_pending": 0
}
```

## Validation

```json
{
 "n_errors": 0,
 "n_warnings": 126,
 "by_check": {
  "conflicts:warning": 7,
  "image_sku_association:warning": 12,
  "images:warning": 107
 },
 "schema_product_cards": {
  "n": 1982,
  "invalid": 0
 },
 "schema_instrument_type_cards": {
  "n": 97,
  "invalid": 0
 },
 "schema_part_visual_cards": {
  "n": 769,
  "invalid": 0
 },
 "schema_discriminative_cards": {
  "n": 1046,
  "invalid": 0
 },
 "facts": 11360,
 "facts_traced_to_snapshot": 11360,
 "facts_raw_text_found": 11360,
 "images": 1719,
 "images_shared_across_differing_specs": 12,
 "discriminative_attributes_checked": 774,
 "vision_global_views": 986,
 "vision_part_views": 689,
 "visual_confusable_pairs": 206,
 "conflicting_facts": 7,
 "generated_at": "2026-11-26T07:24:05+00:00"
}
```

## Coverage audit (exact metrics; approximate matches not counted)

```json
{
 "ufg_sic": {
  "n_labels": 95,
  "n_in_scope": 95,
  "status_counts": {
   "UNVERIFIED": 5,
   "APPROXIMATE": 46,
   "FULL": 21,
   "PARTIAL": 22,
   "MISSING": 1
  },
  "instrument_type_coverage": 0.7474,
  "specification_coverage": 0.4526,
  "global_visual_coverage": 0.4421,
  "global_photo_coverage": 0.2632,
  "part_level_visual_coverage": 0.2632,
  "discriminative_knowledge_coverage": 0.4421,
  "note": "denominator = in-scope labels (all but OUT_OF_SCOPE); APPROXIMATE matches are not counted except in instrument_type_coverage when the exact canonical type (not only the family) exists in the KB",
  "by_subset": {
   "eye_tray": {
    "n_labels": 41,
    "n_in_scope": 41,
    "status_counts": {
     "UNVERIFIED": 5,
     "PARTIAL": 10,
     "APPROXIMATE": 21,
     "MISSING": 1,
     "FULL": 4
    },
    "instrument_type_coverage": 0.5366,
    "specification_coverage": 0.3415,
    "global_visual_coverage": 0.3171,
    "global_photo_coverage": 0.1463,
    "part_level_visual_coverage": 0.1463,
    "discriminative_knowledge_coverage": 0.3171
   },
   "major_tray": {
    "n_labels": 34,
    "n_in_scope": 34,
    "status_counts": {
     "APPROXIMATE": 12,
     "FULL": 11,
     "PARTIAL": 11
    },
    "instrument_type_coverage": 1.0,
    "specification_coverage": 0.6471,
    "global_visual_coverage": 0.6471,
    "global_photo_coverage": 0.4412,
    "part_level_visual_coverage": 0.3824,
    "discriminative_knowledge_coverage": 0.6471
   },
   "minor_tray": {
    "n_labels": 38,
    "n_in_scope": 38,
    "status_counts": {
     "FULL": 15,
     "APPROXIMATE": 17,
     "PARTIAL": 6
    },
    "instrument_type_coverage": 0.8684,
    "specification_coverage": 0.5526,
    "global_visual_coverage": 0.5526,
    "global_photo_coverage": 0.3947,
    "part_level_visual_coverage": 0.4211,
    "discriminative_knowledge_coverage": 0.5526
   }
  }
 },
 "hospi_tools": {
  "n_labels": 406,
  "n_in_scope": 383,
  "status_counts": {
   "APPROXIMATE": 29,
   "PARTIAL": 20,
   "FULL": 18,
   "OUT_OF_SCOPE": 23,
   "UNVERIFIED": 43,
   "MISSING": 273
  },
  "instrument_type_coverage": 0.1123,
  "specification_coverage": 0.0992,
  "global_visual_coverage": 0.0914,
  "global_photo_coverage": 0.0653,
  "part_level_visual_coverage": 0.0731,
  "discriminative_knowledge_coverage": 0.0992,
  "note": "denominator = in-scope labels (all but OUT_OF_SCOPE); APPROXIMATE matches are not counted except in instrument_type_coverage when the exact canonical type (not only the family) exists in the KB",
  "by_subset": {
   "General_Surgery": {
    "n_labels": 38,
    "n_in_scope": 37,
    "status_counts": {
     "APPROXIMATE": 13,
     "PARTIAL": 12,
     "FULL": 11,
     "OUT_OF_SCOPE": 1,
     "UNVERIFIED": 1
    },
    "instrument_type_coverage": 0.7568,
    "specification_coverage": 0.6216,
    "global_visual_coverage": 0.5405,
    "global_photo_coverage": 0.3243,
    "part_level_visual_coverage": 0.3514,
    "discriminative_knowledge_coverage": 0.6216
   },
   "Orthopaedics": {
    "n_labels": 368,
    "n_in_scope": 346,
    "status_counts": {
     "MISSING": 273,
     "OUT_OF_SCOPE": 22,
     "UNVERIFIED": 42,
     "FULL": 7,
     "APPROXIMATE": 16,
     "PARTIAL": 8
    },
    "instrument_type_coverage": 0.0434,
    "specification_coverage": 0.0434,
    "global_visual_coverage": 0.0434,
    "global_photo_coverage": 0.0376,
    "part_level_visual_coverage": 0.0434,
    "discriminative_knowledge_coverage": 0.0434
   }
  }
 }
}
```

## Frozen visual encoder / FAISS

```json
{
 "encoder": "facebook/dinov2-base@f9e44c81",
 "feature": "cls+meanpatch",
 "image_size": 448,
 "sets": {
  "global": {
   "views": 986,
   "newly_embedded": 0,
   "dim": 1536
  },
  "part": {
   "views": 689,
   "newly_embedded": 0,
   "dim": 1536
  }
 },
 "visual_confusable_pairs": 206,
 "pairs_by_modality": {
  "illustration": 129,
  "photo": 77
 },
 "discriminative_cards_with_visual_reason": 206
}
```

## LLM / VLM

```json
{
 "cached_requests": 11,
 "sent_requests": 0,
 "ledger_rows": 0
}
```
