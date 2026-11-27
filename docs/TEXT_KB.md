# SurgIR-KB Text Knowledge Base (text_kb, schema 1.0)

The text knowledge base gives experiments E2 (VLM + Text RAG), E3 (FineG-RAG) and E4 (Adaptive Discriminative Retrieval)
one shared body of external text knowledge. It covers the three recognition levels:

* L1: instrument family;
* L2: instrument type;
* L3: variant (shape, structure, size).

It is built **only from the acquired official Aesculap, Sklar and KLS Martin material** that SurgIR-KB already holds. Nothing is
re-crawled and no other website is used. Model memory is not a source, and nothing is inferred from images.

The evaluation datasets (UFG-SIC, HOSPI-Tools) are not read by any `text_kb` module. Their class names are used only by the separate
coverage audit, `surgir_kb/audit`.

Code: `src/surgir_kb/text_kb/`. Configuration: `configs/text_kb.example.yaml` and `configs/text_kb/attributes.yaml`.
Prompt: `prompts/text_knowledge_extraction_v1.txt`. CLI: `scripts/build_text_kb.py` and `scripts/search_text_kb.py`.

## 1. Source audit (real data, `reports/text_kb/source_audit.json`)

| manufacturer | products (= SKUs) | records | knowledge-relevant source fields | prose descriptions | structured specs | with images | typed |
|---|---|---|---|---|---|---|---|
| Aesculap | 254 | 254 web | 3,173 | 0 (description = dump of the spec table) | 99.6% | 253 (558 images) | 223 |
| KLS Martin | 1,463 | 189 web + 1,398 PDF rows (124 in both) | 5,713 (6,071 PDF fields, all with file + page) | 0 (no descriptions) | 100% | 1,275 (1,902) | 1,442 |
| Sklar | 265 | 265 web | 2,655 | 122 (46%); 90 placeholder + name, 53 placeholder only | 83.4% | 182 (182) | 222 |
| **total** | **1,982** | | **11,541** of 17,514 fields | | | | **1,887** |

Raw snapshots on disk:

* Aesculap: 1,602 files, 126 MB.
* Sklar: 1,010 files, 237 MB.
* KLS Martin: 1,042 files, 89 MB, including the 872-page General Surgery PDF.

The existing rule-based facts number 11,360.

**Known issues:**

* `source_refs.raw_path` holds absolute paths from the acquisition machine. They are resolved relative to `data/raw/`.
* The official texts rarely describe appearance or clinical function. Most visual knowledge sits in product names and spec tables
  (curvature, tip profile, jaw surface, teeth, ratchet, ring handle, prongs, lengths).
* 95 products have no canonical type: 63 unmapped, 32 family-only. They get product cards only.

## 2. Pipeline

```
audit -> prepare -> extract (LLM, optional) -> aggregate -> validate -> index
```

**Stages and their outputs:**

| stage | output |
|---|---|
| audit | `reports/text_kb/source_audit.json` |
| prepare | `staging/source_documents.jsonl`, `sources.jsonl`, `facts_rule.jsonl`, `rejected_facts_rule.jsonl` |
| extract | `staging/extractions.jsonl` (one record per product); cache `llm/cache.sqlite`; ledger `llm/usage_ledger.jsonl` |
| aggregate | `staging/{source_facts,product_cards,variant_cards,type_cards,family_cards,retrieval_corpus,image_text_links,unresolved_conflicts,review_queue,name_dictionary,rejected_facts}.jsonl`, `build_manifest.json` |
| validate | `reports/text_kb/validation_report.json`, `manual_review_samples.csv`, `staging/validation_status.json` |
| index | release `data/text_knowledge/*` + `releases/<version>/`, `indexes/text/bm25/` (+ `dense/`) |

**Rules of the pipeline:**

* Every stage can be run on its own, and valid intermediate results are reused.
* Only `index` publishes. It publishes only a staging build that passed validation and whose files have not changed since.
* The release is copied into `data/text_knowledge/` with `knowledge_manifest.json` written last. The previous release stays in
  `releases/`.
* Indexes are built in a temporary directory and then swapped in.

A failed or partial build can therefore never overwrite the published knowledge base.

`knowledge_version = text_kb-1.0+<hash>`. The hash covers the fact IDs, the source hashes, the vocabulary version and the retrieval texts.

## 3. Sources and facts

**`SourceField`** is one piece of verbatim official text. Its ID `field_id` is stable: a hash of product, source reference, locator,
label and text. It records:

* `label`, the original field name;
* `locator`: a JSON-LD path, an HTML element, or `pdf:<file>#page=N;bbox=...`;
* the source URL, or the PDF file name and page;
* `content_sha256` and `raw_sha256`, the hashes of the text and of its snapshot;
* `knowledge_relevant`. This is false for administrative fields (sterility, UDI, latex, units of measure, weight), duplicated name
  fields, Sklar placeholder text and the Aesculap spec-table dump.

**`TextFact`** is one statement. Its `fact_id` is stable: a hash of product, attribute, part, value, polarity, source field and method kind.
It records:

* `attribute` and `part`, from the part-specific vocabulary (§5);
* `category`: identity, category, visual_appearance, structure, part_attribute, dimension, material or clinical_function;
* `value` and `polarity`: `present`, or `absent` when the source explicitly says so;
* `original_value`, `original_unit`, `normalized_value` in mm, `measurement_type` (nominal), and an optional `nominal_pair`;
* `scope`: `product`, or `type_statement` when the source itself speaks about the type;
* the evidence fields: `supporting_text`, `source_field_id`, `source_ref_id`, `source_url` or `pdf_filename` + `page`, `field_label`,
  `locator`, `source_content_hash`;
* `extraction_method`: `rule:...` or `llm:<provider>/<model>:<prompt_version>`;
* `verification`: whether the supporting text was found and whether the value appears in it;
* `review_status`: always `pending` after an automatic build.

"Not described" is never stored. It is simply the absence of a fact, so unknown is never treated as false.

**Deterministic facts** come from the existing SurgIR-KB rule facts. These come from label parsers and free-text parsers over the official
pages and PDF rows. They are remapped onto the text-KB vocabulary and verified again: the evidence must occur in the cited field, and
numbers must occur in the evidence.

On the real data this gives **11,088 rule facts**, with 1 rejected because its number is not in the text. The breakdown:

* 5,185 facts are visual;
* 137 state an explicit absence (131 without tungsten-carbide inserts, 6 non-locking);
* 3,557 come from PDF rows, with file and page;
* 240 are manufacturer mm↔inch nominal pairs.

## 4. LLM extraction (independent client; not yet run on real data)

**Client** (`text_kb/llm.py`):

* It uses an OpenAI-compatible `chat/completions` API. The response format is set in the config: `json_schema` (strict), `json_object`
  or `none`.
* Retries happen only on transport errors and HTTP 408/409/425/429/5xx. There is a client-side rate limit and a timeout.
* The API key is read only from `TEXT_KB_API_KEY`, or the variable named in `api_key_env`. It is never written to records, the cache, the
  ledger or reports; a test checks every output file for it.
* The model is never switched automatically.
* Other providers plug into `PROVIDERS`. The `mock` provider is for tests only, and validation refuses to publish anything it produced.

**Cache key:** a hash of the source text, the prompt, the response schema and every output-affecting parameter (provider, model,
temperature, maximum tokens, response format, extra request fields). If the model, prompt or source changes, the product is extracted
again. Resume skips products that already have a successful record under the same key.

**Cost and budget controls:**

* Token usage and cost are recorded. Cost is `null` unless `llm.pricing` is configured or the provider reports it.
* Before any call the run prints its plan.
* With `max_budget_usd` set and no possible cost estimate, it stops.
* If the estimate exceeds the budget, it stops.
* Above `confirm_threshold` products it needs `--yes`.
* During the run, it stops when the actual spend exceeds the budget. Finished products are kept.

**Prompt** (`prompts/text_knowledge_extraction_v1.txt`). It contains all the principles of the task. The attribute vocabulary is injected
into it. The product record is sent as JSON inside `<source_document>` tags and is declared to be data, not instructions. Only
knowledge-relevant fields are sent.

**Output** is validated against `LLMProductExtraction`, which uses strict Pydantic plus a strict JSON schema. A fact is accepted only if:

* its `field_id` belongs to this product;
* its `supporting_text` occurs verbatim in that field (whitespace, quotes and case are normalised);
* for numbers, the number occurs in the supporting text.

Rejected facts are kept with the reason. Lengths are converted to mm by the pipeline, not by the LLM; a mismatch with the LLM's own value
is recorded. Attributes outside the vocabulary become `other:<name>` and go to the review queue.

**Accepted LLM facts still need sampled human review.** A matching quote proves traceability, not that the interpretation is correct.

## 5. Normalisation

**Names.** Canonical types, families and verified aliases come from the version-managed taxonomy, `configs/taxonomy.yaml` 1.0. It holds
names, aliases and match/require/exclude rules built from manufacturer naming. `name_dictionary.jsonl` records, per type:

* the canonical name;
* the verified aliases;
* the observed manufacturer names;
* the rule;
* `normalization_status = rule_matched_unreviewed`.

Two kinds of names stay `proposed_unverified` and go to the review queue:

* aliases found in the sources that the taxonomy does not have (28 on the real data);
* LLM type names that disagree with the taxonomy.

String similarity never merges types.

**Attributes.** The vocabulary is `configs/text_kb/attributes.yaml` 1.0: 60 attributes plus maps from the old rule attributes.

* Attributes are part-specific. For example, `working_end_curvature` is separate from `blade_curvature` and `shaft_curvature`, and
  `tip_shape` is separate from `tooth_presence` and `tooth_pattern`.
* The catalogue word "curved" in a product name is stored as `working_end_curvature`.
* Enumerations carry their synonyms, for example `ring handle` becomes `ring_handle`.
* Negative values such as `non_toothed`, `non_locking` and `without_tc_inserts` carry `polarity=absent`.
* Multi-valued attributes (specialty, category, eponym, alias) are never conflicts.

**Specifications.** Lengths are stored in mm, keeping the original value and unit (mm, cm or inch, including fractions and decimal commas).
When one field states both mm and inches, for example `180 mm (7")`, the two facts are linked as a manufacturer **nominal pair**, with
the difference recorded (here 2.2 mm). This is not a strict conversion. Lengths that are close but differ between products are never merged.

## 6. Three-level cards and cross-brand aggregation

**Product card** (1,982). It holds:

* SKU and original name;
* family, type and variant IDs;
* variant attributes, visual features, part attributes, dimensions and aliases;
* clinical function, when stated;
* source facts and source references (URL or PDF + page);
* reference image IDs and the retrieval text.

**Variant card** (928; L3). A variant is the type plus the complete signature of its variant-defining attributes. Each attribute has an
explicit value, or is unknown. Products merge only if every variant attribute is identical, and unknown matches only unknown. Lengths are
compared on each manufacturer's own nominal statement, so 180 mm and 7 in are not merged.

On the real data:

* 251 variants have more than one product;
* 9 variants span more than one brand.

**Type card** (97; L2). It holds the canonical name, aliases, observed names and the normalization rule. Each attribute is summarised with
its value counts, the number of products that document it, support for its majority value, the number of dissenting products, its
manufacturers and the supporting fact IDs:

* `type_common`: at least 2 manufacturers agree and no product dissents. There are 44 such summaries, on 28 types.
* `manufacturer_specific` / `single_product`: documented by one manufacturer only. These are never generalised to the type (296).
* `variable`: values differ for a variant attribute, i.e. variation within the type (286).
* `conflicting`: a non-variant attribute differs. It goes to `unresolved_conflicts.jsonl` with all its facts.

Type cards also carry type statements (only from `scope=type_statement` facts) and clinical functions, with their product and fact IDs.

**Family card** (13; L1). Families are taxonomy groups with their sub-families. A family's common attributes need ≥2 manufacturers *and*
≥2 types.

**Conflicts.** Disagreements between official sources are kept, never resolved by a model; there are 19 on the real data. For example, a KLS
Martin product name says 160 mm while its spec table and the PDF say 165 mm. Conflicting values appear as `__conflict__` in variant
signatures, so such products never merge silently.

## 7. Retrieval text, corpus and image links

**Retrieval text** is a deterministic template over the verified facts of each card. No LLM is called, so no new facts can appear.

* Visual attributes come first.
* The text includes the canonical name and the verified aliases.
* Type cards state only `type_common` facts as typical. Manufacturer-specific and variable attributes are labelled as such.
* There are no prices, SKUs or marketing text.
* The text is kept concise. Median length: family 24 words, type 58, variant 27.

**Corpus.** `retrieval_corpus.jsonl` has 3,020 documents: 13 family, 97 type, 928 variant and 1,982 product. Each document records:

* `document_id` and `card_id`;
* `card_type`, `family_id`, `instrument_type_id`, `variant_id`;
* `manufacturers`;
* `text`;
* `product_ids`, `reference_image_ids` and `source_fact_ids`;
* `review_status` and `knowledge_version`.

**Image–text links.** `image_text_links.jsonl` has 2,642 links. Each one chains a `reference_image_id` to its `product_id`, then to the
variant, type and family, and lists the text card IDs. It is the cross-modal bridge for E2 to E4.

**Retrieval interface** (`text_kb/retrieval.py`).
`TextRetriever.search(query, top_k=5, filters=None)` returns:

* document ID and card ID;
* score;
* text;
* product IDs;
* source references (URL or PDF + page);
* family, type and variant IDs.

How search behaves:

* BM25 (Okapi, light plural folding) is always available.
* The dense backend is optional. Its `EmbeddingClient` is either a local model (`local_files_only`, never downloaded) or an
  OpenAI-compatible `/embeddings` endpoint. It uses a FAISS inner-product index, or exact NumPy search.
* `hybrid` fuses BM25 and dense by reciprocal rank.
* Filters: `family_id`, `instrument_type_id`, `variant_id`, `manufacturer`, `card_type`, `review_status`. At inference time, filters
  must come from model predictions or retrieval results, never from ground truth.
* By default, only family, type and variant cards are searched (product cards are for provenance), with one result per instrument type.
  This stops near-identical SKUs from filling the top-k.

## 8. Validation (`reports/text_kb/validation_report.json`)

**Blocking errors:**

* schema validity of every row;
* unique product, card, fact and document IDs;
* every referenced fact exists;
* every fact has a source field and its supporting text occurs in that field;
* location complete (URL; or PDF file + page);
* mm conversions recomputed;
* no mock-LLM facts;
* product names consistent with their type card;
* no over-generalisation at type level (`type_common` needs ≥2 manufacturers and no dissent; type statements only from
  `type_statement` facts);
* family → type → variant → product links complete;
* non-empty retrieval text;
* image–text links complete.

**Warnings:**

* alias collisions;
* types without attributes;
* products without facts;
* duplicate type texts;
* marketing or price words;
* unresolved conflicts.

**Manual review.** `manual_review_samples.csv` is a seeded export (seed 42, 60 rows). It is stratified over high-frequency types,
visually confusable types (from the KB's DINOv2 confusables), numeric specs, cross-brand type facts, conflicts, LLM facts and
rule facts that need semantic interpretation. It has empty `reviewer_verdict` and `reviewer_note` columns. **Passing the automatic
validation is not an expert review**: every card stays `pending`.

Current real build `text_kb-1.0+85b1b2d43b46`:

* all blocking checks pass;
* warnings: 19 conflicts, 36 products without facts, 1 type without attributes;
* review queue: 202 items.

## 9. Commands

```bash
python scripts/build_text_kb.py --config configs/text_kb.example.yaml --stage audit
python scripts/build_text_kb.py --config configs/text_kb.example.yaml --stage prepare
cp configs/text_kb.example.yaml configs/text_kb.local.yaml       # set llm.base_url, llm.model_name, llm.pricing (git-ignored)
export TEXT_KB_API_KEY="..."
python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage extract --limit 10      # first 10 products; review them
python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage extract --resume --yes  # full run, only after approval
python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage aggregate
python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage validate
python scripts/build_text_kb.py --config configs/text_kb.local.yaml --stage index
python scripts/search_text_kb.py --query "Ring handles, long slender shanks and short curved blades" --top-k 5
python scripts/search_text_kb.py --query "curved 180 mm" --card-type instrument_variant --type type.metzenbaum_scissors
```

The `extract` stage needs the KB data (`data/processed`, `data/manifests`) on the machine that runs it.

## 10. Status

* **Done and run on the real data:** all stages. Current release `text_kb-1.0+17ac6e2f6202` (2026-11-27), validation passed.
* **LLM extraction:** run with `qwen4-max` (DashScope international, OpenAI-compatible) and prompt `v2`, on all 1,982 products. All
  1,982 succeeded, after two trials of 10 products (`--sample stratified`) and one repair run (see below). Total spend USD 33.79.
  * Facts: 26,499 in total, 11,088 rule-based and 15,411 LLM-extracted, all source-verified. 5,238 of the LLM facts are visual,
    509 are type statements and 352 are clinical functions.
  * Cards: 13 family, 97 type, 1,010 variant, 1,982 product. 50 `type_common` summaries on 31 types.
  * 67 unresolved conflicts. 2,121 review-queue items. 56 manual review samples.
* **Fixes made during the run:**
  * The cache key now includes `product_id`. Before this fix, identical KLS PDF texts shared one cached response, which carried the
    other product's field ids. Those facts were all rejected by source verification, never misattributed. The 713 affected products
    were re-extracted.
  * Mixed inch fractions are parsed (`5 3/4"`).
  * Count attributes accept integers only.
  * `unknown_attributes` is capped at 10, and `max_output_tokens` is 8,192.
  * Statements made on a product's own page in `type_statement` scope also count as evidence for that product.
  * Value comparison is normalised, so spelling variants such as `No. 3` and `2x3 teeth` are not conflicts.
  * Only enum, number and count attributes can conflict.
* **Prompt files:** `prompts/text_knowledge_extraction_v1.txt` was edited in place (the `unknown_attributes` cap) between the two
  trials. Production uses `v2`.
* **Dense retrieval:** implemented, disabled by default (no local embedding model configured).
* **Next:**
  1. Review `reports/text_kb/manual_review_samples.csv` and the review queue.
  2. Adjudicate the 67 conflicts.
