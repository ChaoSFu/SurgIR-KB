# SurgIR-KB Text Knowledge Base - build report

knowledge version: `text_kb-1.0+85b1b2d43b46` (released)

## Source audit

| manufacturer | products | SKUs | knowledge fields | description completeness | structured spec completeness | with images | typed |
|---|---|---|---|---|---|---|---|
| Aesculap | 254 | 254 | 3173 | 0.0 | 0.9961 | 253 | 223 |
| KLS Martin | 1463 | 1463 | 5713 | 0.0 | 1.0 | 1275 | 1442 |
| Sklar | 265 | 265 | 2655 | 0.4604 | 0.834 | 182 | 222 |

Known issues:

* 2106 source_refs store absolute raw_path values of the acquisition machine; resolved relative to the project (data/raw/...)
* KLS Martin web pages have no product description; 'Article text' repeats the product name
* Aesculap 'description' is a dump of the specification table (kept, not sent twice to the LLM)
* Sklar: part of the descriptions are placeholders ('Surgical Instrument <NAME> - SKU: ...'); the others are short prose
* KLS Martin PDF catalogue rows carry section, eponym group, length and notes only (no prose); page numbers are kept
* official text rarely states visual appearance or clinical function explicitly - most visual knowledge comes from names and spec tables
* 95 products have no canonical instrument type (taxonomy rules); they get product cards only

## Knowledge base

* facts: {"total": 11088, "by_method": {"rule": 11088}, "llm_rejected": 0}
* LLM extraction: {"products_extracted": 0, "by_status": {}, "models": [], "status": "not_run"}
* cards: {"family": 13, "instrument_type": 97, "instrument_variant": 928, "product": 1982}
* corpus documents: 3020, image-text links: 2642
* unresolved conflicts: 19, review queue: 202
* review status: unreviewed (automatic checks only)

## Validation: PASSED

| check | severity | status | violations |
|---|---|---|---|
| schema_validity | error | pass | 0 |
| product_id_unique | error | pass | 0 |
| card_id_unique | error | pass | 0 |
| fact_id_unique | error | pass | 0 |
| document_id_unique | error | pass | 0 |
| referenced_fact_ids_exist | error | pass | 0 |
| facts_have_source_field | error | pass | 0 |
| supporting_text_in_source | error | pass | 0 |
| source_location_complete | error | pass | 0 |
| unit_conversion_correct | error | pass | 0 |
| no_mock_extractions | error | pass | 0 |
| name_normalisation_consistent | error | pass | 0 |
| alias_unique_across_types | warning | pass | 0 |
| no_type_level_overgeneralisation | error | pass | 0 |
| hierarchy_links_complete | error | pass | 0 |
| type_cards_without_attributes | warning | warn | 1 |
| product_cards_without_facts | warning | warn | 36 |
| duplicate_type_retrieval_text | warning | pass | 0 |
| retrieval_text_present | error | pass | 0 |
| no_marketing_or_price_text | warning | pass | 0 |
| image_text_links_complete | error | pass | 0 |
| unresolved_conflicts | warning | warn | 19 |

Automatic validation proves internal consistency and source traceability only; it is not an expert review.
Manual review samples: 60 rows (reports/text_kb/manual_review_samples.csv, local only).
