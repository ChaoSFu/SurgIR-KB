# Schema notes (V1.0)

The Pydantic models are in `src/surgir_kb/schemas/models.py` (`schema_version = "1.0"`). The four
card types follow the draft in the task description. The changes below were made after looking at
real data.

| entity | change | reason |
|---|---|---|
| Image metadata | `product_ids` (list) + `source_urls` alongside `product_id` / `source_url` | Real catalogues reuse one image file for several SKUs (KLS PDF range drawings, e.g. one 1:2 drawing for 11-252-14-07…11-259-14-07). The image ID is derived from SHA-256, so a shared image is **one** record linked to several products, never several independent pieces of evidence. |
| Image metadata | `heuristic_role`, `role_method`, `role_confidence`, `role_review_status`, `role_note`, `source_bbox_xyxy`, `rendition_note`, `rights_status`, `near_duplicate_of`, `download_status` | Roles are predicted by transparent heuristics and can be overridden by a recorded review. Aesculap images are site renditions. PDF images keep page + bbox. |
| Fact (new entity, embedded in cards) | `evidence_status`, `scope` (`sku`/`type`), `source_ref_id`, `locator`, `raw_label`, `raw_value`, `evidence_text`, `extraction_method`, `conversion`, `conflicts_with` | Every statement must trace back to a raw snapshot, and manufacturer statements about a *type* (e.g. Sklar: "The jaws of Kelly Forceps are 1/3 the length of the shanks") must not be confused with SKU facts. |
| Product card | `normalized_name`, `type_mapping` (method / confidence / status), `family`, `specialties`, `product_url`, `other_images`, `rights_status` | Taxonomy mapping is rule-based and needs its confidence recorded. |
| Instrument type card | `observed_names`, `family_name`, `manufacturers`, `manufacturer_specific_attributes`, `taxonomy_source`; `common_attributes` entries carry `support` | Consistency across KB products is an observation with counts, not a universal claim. |
| Part visual card | `crop_path`, `visibility`, `localization_method`, `localization_confidence`, `source_ref_ids`, `review_status`; `bbox_xyxy = null` means the whole official detail image shows the part | Official detail images need no crop. VLM boxes stay candidates until reviewed. |
| Discriminative card | `level` (type/variant), `candidate_product_ids`, `generation_reasons`, `unknown_attributes`, `intra_class_variation`; per attribute `comparison`, `measurement_caveat` | The task requires separating same / different / unknown / intra-class variation, and flagging size-only distinctions. |
