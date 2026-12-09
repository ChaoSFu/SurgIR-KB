# SurgIR-KB — multimodal visual knowledge base of surgical instruments

SurgIR-KB builds a **training-free, traceable** external knowledge base for fine-grained surgical
instrument recognition (research context: *Training-Free Adaptive Discriminative Visual Retrieval
for Fine-Grained Surgical Instrument Recognition*, MICCAI 2027 target). It only covers knowledge
construction. The AD-VRAG inference algorithm is out of scope.

**Sources (V1.0):** only official material from **Aesculap (B. Braun)**, **Sklar** and **KLS Martin**:
web catalogues plus the official KLS Martin *General Surgery* PDF catalogue (90-100-48-07).
Evaluation data (UFG-SIC, HOSPI-Tools) is **only** used by the separate coverage audit, through
its class-name lists.

Current scale, quality numbers and known issues: **[PROGRESS.md](PROGRESS.md)** and
**[reports/quality_report.md](reports/quality_report.md)**.

Benchmarks and experiments (E1 VLM zero-shot on UFG-SIC, GPU-server deployment) live in
**[SurgIR_Bench/](SurgIR_Bench/README.md)**; they never write into the knowledge base.

---

## 1. Install

```bash
uv venv --python python3.13 .venv            # Python >= 3.10
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python -e ".[llm]"   # optional: frozen LLM/VLM stage (anthropic SDK)
```

Playwright is **not** required: all three sites server-render the data used here
(schema.org JSON-LD, Nuxt payload, TYPO3 HTML). It is kept as an optional extra (`.[render]`).

## 2. Pipeline (every stage is an independent CLI command)

```
discover -> acquire -> pdf -> images -> normalize -> parts -> [llm] -> discriminate -> cards -> validate -> audit -> report
```

| stage | command | what it does | output |
|---|---|---|---|
| Catalogue discovery | `surgir-kb discover --source all --targets milestone1` | sitemaps (Aesculap, Sklar), category listings (KLS Martin); target-set selection | `data/manifests/discovered_*.jsonl`, `selected_*.jsonl` |
| Raw acquisition | `surgir-kb acquire --source all --targets milestone1` | polite fetch of product pages, immutable raw snapshots, structured extraction | `data/raw/**`, `data/processed/products/*.jsonl` |
| Offline re-extraction | `surgir-kb reparse --source all` | re-run parsers on stored snapshots (no network) | same |
| Explicit URL lists | `surgir-kb discover --urls configs/seeds/v01_verified_product_urls.txt --targets v01_seed` | add known official product URLs to the selection (target-set membership is kept as a list) | `selected_*.jsonl` |
| PDF catalogue | `surgir-kb pdf --download` | PyMuPDF: SKU spans, lengths, per-SKU notes, drawings + geometric SKU↔image association | `products/kls_martin_pdf.jsonl`, `manifests/pdf_images.jsonl`, `pdf_associations.jsonl` |
| Images | `surgir-kb images all --source all` | download referenced official images, SHA-256 / pHash, QC, role classification | `data/images/**`, `manifests/images.jsonl` |
| Normalisation | `surgir-kb normalize` | names, taxonomy, unit conversion, facts with provenance, variants, conflicts | `processed/facts.jsonl`, `normalized_products.jsonl` |
| Part knowledge | `surgir-kb parts` | official detail images become part records, with attribute→part mapping and observability rules | `processed/parts.jsonl` |
| Frozen LLM/VLM | `surgir-kb llm --task attributes\|parts\|roles [--execute] --limit N` | **dry-run by default**; schema-validated JSON, cache, cost ledger; outputs are candidates (`pending_review`) | `processed/llm/**` |
| Frozen visual encoder | `surgir-kb vision all` | DINOv2-B (pinned revision, Apache-2.0) embeddings of whole-instrument and part views; FAISS indices; visual confusable-type candidates | `processed/vision/**` |
| Visual search | `surgir-kb vsearch --image-id ID \| --image PATH [--index global\|part]` | nearest official reference views (utility; queries are never added to the KB) | stdout |
| Discriminative mining | `surgir-kb discriminate` | candidate generation + fact-backed attribute comparison | `processed/discriminative.jsonl` |
| Cards | `surgir-kb cards` | Product / Instrument-Type / Part-Visual / Discriminative cards (Pydantic-validated) | `data/knowledge_cards/*.jsonl` |
| Validation | `surgir-kb validate [--strict]` | schema, provenance (fact → snapshot → SHA-256 → text), hashes, cross-refs, duplicates, conflicts, isolation | `reports/validation_report.json` |
| Coverage audit | `surgir-kb audit` | UFG-SIC / HOSPI-Tools label-level coverage (FULL/PARTIAL/APPROXIMATE/MISSING/OUT_OF_SCOPE/UNVERIFIED) | `reports/audit/*.{json,csv,md}` |
| Report | `surgir-kb report` | scale, completeness, image QC, knowledge stats, crawl log, audit | `reports/quality_report.{md,json}` |
| Offline rebuild | `surgir-kb pipeline [--vision]` | normalize → parts → [vision] → discriminate → cards → validate → audit → report | |

Use `python -m surgir_kb <command>` if the console script is not on PATH. Global options:
`--config extra.yaml` (deep-merged over `configs/default.yaml`), `--log-level`.

### Reproduce the current knowledge base

```bash
surgir-kb discover --source all --targets milestone1 && surgir-kb acquire --source all --targets milestone1
surgir-kb discover --source all --targets general_core && surgir-kb acquire --source all --targets general_core
surgir-kb discover --urls configs/seeds/v01_verified_product_urls.txt --targets v01_seed && surgir-kb acquire --source all --targets v01_seed
surgir-kb pdf --download
surgir-kb images download --source sklar,kls_martin
surgir-kb images download --source aesculap      # only works 04:00-08:45 UTC (see 3.); re-run to resume
surgir-kb images qc
surgir-kb pipeline --vision        # first run downloads facebook/dinov2-base (~346 MB) to the HF cache
pytest -q -m "not network"
```

Re-running a command never duplicates records. Raw snapshots are content-addressed, and cards and
facts have stable IDs and are upserted. Fetches younger than `http.refresh_days` come from the
local snapshot (incremental mode), and `acquire --refresh` forces new snapshots. Deferred and
failed downloads are retried on the next run.

## 3. Access policy (enforced in code, `common/fetcher.py`, `common/robots.py`)

* Only allow-listed official hosts. Every hop of a redirect is checked.
* robots.txt is followed per RFC 9309, including `*`/`$` wildcards: 4xx = allow, 5xx/unreachable =
  disallow. `Crawl-delay`, `Request-rate` and the non-standard `Visit-time` are honoured. The
  robots files that were obeyed are snapshotted under `data/raw/_robots/`.
* At least 3 s between requests to one host, retries with backoff and `Retry-After`, a request cap per run.
* 401/403/451 and bot-protection challenges (KLS Martin uses Cloudflare) are **never** retried or
  bypassed. The run stops for that host.
* **Aesculap images.** The image origin `ecatalog.bbraun.com` allows robots only between 04:00 and 08:45 UTC,
  one request per 10 s. Its eDoc URLs redirect to `ws.hybris.bbraun.com`, whose robots.txt answers
  HTTP 500, which RFC 9309 treats as disallowed. SurgIR-KB therefore downloads the image
  rendition the official product page itself embeds (`/_next/image?...&w=3840&q=75` on the allowed
  catalogue host) and applies ecatalog's window and delay to those requests too. Outside the
  window requests are *deferred*, not sent. These images are marked `official_web_rendition`
  (re-encoded by the site's image optimiser).
* Terms: B. Braun states its content is copyright-protected and not for commercial use without
  approval; KLS Martin and Sklar content is copyrighted. All raw data and images are stored
  **locally for non-commercial research only** (`rights_status` on every record). Do not
  redistribute `data/raw` or `data/images`; they are excluded by `.gitignore`.

## 4. Knowledge model

Hierarchy `Specialty → Instrument Family → Canonical Instrument Type → Variant → Manufacturer SKU`
(`configs/taxonomy.yaml`, 118 types / 21 families).

* **Facts** (`processed/facts.jsonl`) each carry `evidence_status`
  (`explicitly_documented | visually_observed | derived | unknown | conflicting`), `scope` (`sku`, or
  `type` for manufacturer statements about the instrument type), `source_ref_id`, `locator` (where on
  the page or PDF page/bbox), the raw label/value, the evidence text, the extraction method, and any unit
  conversion (`inch*25.4`, `cm*10`).
* **Variants** are defined only by documented specification attributes (`normalization/pipeline.py:VARIANT_KEYS`),
  never by name similarity.
* **Type cards** separate attributes that are consistent across KB products (with support counts),
  variable attributes, manufacturer-specific attributes, and manufacturer statements about the type.
* **Part cards** come from official detail images (KLS web `_n_` working-end drawings, KLS PDF 1:1
  drawings) or from VLM localisation candidates (`pending_review`, crop coordinates and the parent
  image ID kept). Crops are pure crops: no resampling and no generated detail.
* **Observability** (`configs/observability.yaml`) is a *research-derived* condition per attribute,
  stored apart from facts (`derived_research_hypothesis`). Size-only differences carry the caveat that
  they cannot be decided from an unscaled image.
* **Discriminative cards** compare candidates (same family, morphology seeds, neighbouring variants)
  using explicitly documented facts only, classed as `different / same / intra_class_variation / unknown /
  conflicting`. One-sided knowledge is never reported as a difference. An image shared by, or
  near-duplicating, the other candidate is never used as evidence.

Schema: `src/surgir_kb/schemas/models.py` (changes against the initial draft are documented in [docs/SCHEMA.md](docs/SCHEMA.md)).

### Frozen visual encoder + FAISS (`configs/vision.yaml`)

* Install the extras: `uv pip install --python .venv/bin/python -e ".[vision]"` (torch, torchvision, faiss-cpu, transformers).
* Model `facebook/dinov2-base` with a pinned revision. It is downloaded to `~/.cache/huggingface` on first use; set `local_path` to load a
  local copy offline. Runs on Apple-silicon MPS or CPU (about 2 minutes for ~1,700 views on an M2 Max). No training.
* Preprocessing pads each image to a square with its border background colour, never centre-cropping, so thin instruments keep both
  ends, and uses 448 px input. Feature = concat(L2(CLS), L2(mean patch)), L2-normalised. FAISS `IndexFlatIP` gives exact cosine search.
* Two indices: **global** (whole-instrument photos and illustrations) and **part** (part-card views: official detail images or crops).
* Visual confusables: per modality (photo / illustration), type centroids; for each type, the top-3 most similar types with z ≥ 1 and
  cosine ≥ 0.80. They become *candidate* pairs for discriminative mining (`visual_similarity:dinov2(...)`). Differences still need
  official facts.
* Visual sanity sheets: `scripts/neighbour_sheet.py out.png global|part <view_id> ...`.

### Human / visual review

`data/manifests/image_role_reviews.jsonl` holds reviewed image roles, which override the heuristic while `heuristic_role` is kept for
measuring accuracy (`scripts/role_spot_check_report.py` writes `reports/image_role_spot_check.md`). Review sheets are rendered with
`scripts/contact_sheet.py`, and PDF associations can be checked visually with `scripts/pdf_assoc_overlay.py`. Product lists per target set come from
`scripts/milestone_products_report.py <target_set>`.

## 5. Frozen LLM / VLM (optional, budget-guarded)

`configs/llm.yaml` sets the provider (`anthropic`, official SDK), the model (default `claude-opus-5-5`),
the key variable (`ANTHROPIC_API_KEY`) and the endpoint variable (`SURGIR_LLM_BASE_URL`; otherwise the
official endpoint, so an unrelated `ANTHROPIC_BASE_URL` is not inherited). It also holds effort,
pricing, the budget and request caps, and a server-side refusal fallback (`fallbacks: default`, beta,
on by default; set `refusal_fallbacks: null` to disable). Prompts are versioned in `prompts/`.
Requests are cached by content hash, the outputs are Pydantic-validated, attribute quotes must
occur verbatim in the input, and spend is written to `processed/llm/usage_ledger.jsonl`.
**Nothing is sent without `--execute`.**

## 6. Evaluation isolation

* Evaluation images are never read. `data/audit_inputs/` holds only the two directory-structure text files.
* Only `src/surgir_kb/audit/` reads them (enforced by `validate` and by `tests/test_isolation_and_integrity.py`).
* Label-interpretation rules live in `configs/audit/label_rules.yaml` and are not used to build the KB.
  Acquisition targets (`configs/targets.yaml`) come from the task's instrument list and general nomenclature.

## 7. Text Knowledge Base (for E2 / E3 / E4)

A hierarchical **text** knowledge base built from the same acquired official texts. It has:

* 1,982 product cards, 928 variant cards (L3), 97 type cards (L2) and 13 family cards (L1);
* verified, traceable facts;
* a retrieval corpus, BM25 search (dense search optional), and image ↔ text links.

LLM extraction is OpenAI-compatible and configurable: every fact must quote its official source field verbatim. It is budget-guarded and
has **not yet been run on real data**; the current release holds rule-based facts only.

Details: [docs/TEXT_KB.md](docs/TEXT_KB.md).

```bash
python scripts/build_text_kb.py --stage audit         # then: prepare, extract (API), aggregate, validate, index
python scripts/search_text_kb.py --query "Ring handles, long slender shanks and short curved blades" --top-k 5
```

## 7b. KB v2: educational and discriminative layer (append-only)

KB v2 is KB v1, unchanged and referenced by its content hash, plus knowledge from six fixed educational sources
(`configs/educational_sources_v2.yaml`): ACS, CyberPatient, two Geeky Medics pages, WPI and AORN. The fetcher's
allow-list holds only these hosts. Each source's licence is recorded from its own terms:

* AORN's terms forbid data extraction and AI prompting, so it is not processed.
* No source allows sending its text to a third-party LLM, so extraction is deterministic and local
  (`configs/kb_v2/lexicon.yaml`). Every fact keeps its sentence and locator and is pending review.

The output has type-attribute records with scope and visual granularity, direct and derived contrasts, observation
guidance (source-stated vs derived), an image manifest (nothing activated), conflicts, a review queue and an
ADR-compatible export (not activated). Everything lives in `data/kb_v2/` and `reports/kb_v2/`, both git-ignored.
Results: [docs/KB_V2.md](docs/KB_V2.md).

```bash
python scripts/build_kb_v2.py --stage all      # acquire -> parse -> extract -> build -> compare -> review (each stage alone too)
pytest -q tests/test_kb_v2.py
```

### 7c. KB v2 phase 2: LLM extraction, new sources, Commons images, review

**What phase 2 adds:**

* An audit of candidate sources S07–S14 (`configs/educational_sources_v2_phase2.yaml`).
* LLM extraction through the existing OpenAI-compatible client, in four stages: facts, morphological profile, contrasts,
  then evidence verification. Every fact needs a verbatim quote.
* Open-licence Wikimedia Commons images. All are pending and none is activated.
* A licensed local-textbook entry.
* A version comparison and a review page with an append-only decision log.

**Permission gate (`kb_v2/permissions.py`):** model-use authorisation and content licence are kept apart.

* The endpoint class comes from `base_url`, not from the config's declaration.
* A self-hosted endpoint counts as local processing.
* A third-party API receives a source only if its licence allows it, or if `configs/kb_v2/source_permissions.local.yaml`
  records a confirmed basis.
* AORN is never sent.

**Runs and versions:**

* `llm-extract` is a dry run unless `--execute` is given.
* Each run writes to `data/kb_v2/llm/<version>/` and never overwrites a finished version.
* A release is built with `--stage release --name N --from llm:V`.

Report and GPU-server guide (Chinese): [docs/KB_V2_PHASE2.md](docs/KB_V2_PHASE2.md).

```bash
cp configs/kb_v2/llm_extraction.example.yaml configs/kb_v2/llm_extraction.local.yaml   # set base_url / model_name
python scripts/build_kb_v2.py --stage llm-extract --llm-config configs/kb_v2/llm_extraction.local.yaml          # dry run
python scripts/build_kb_v2.py --stage llm-extract --llm-config configs/kb_v2/llm_extraction.local.yaml --execute --output-version llm_v1_old --sources S01,S02,S03,S04,S05
python scripts/build_kb_v2.py --stage release --name llm_old --from llm:llm_v1_old
python scripts/build_kb_v2.py --stage compare-versions && python scripts/build_kb_v2.py --stage review-queue --release llm_old
pytest -q tests/test_kb_v2_llm.py
```

### 7d. KB v3: unified multimodal knowledge expansion (append-only)

**What KB v3 brings together** (KB v1 is unchanged and KB v2 releases are kept):

* KB v1 (the manufacturer base layer).
* The KB v2 web sources.
* S08 / S09 chapters that were missing.
* EyeRounds instrument trays (S15), audited first; images recorded as metadata only.
* Nine local PDFs: textbooks and two manufacturer catalogs. They are registered with SHA-256, selected by
  table of contents, headings or page ranges with a structural check, and split into page-aware segments.
  Catalog SKU rows are parsed from the page layout.
* A unified registry: `configs/kb_v3/sources_v3.yaml` records six permissions per source.

**Extraction and fusion:**

* Extraction is the same four-stage `kb_v2/llm_extract.py`, with prompt v2 and schema v2 (backward compatible).
  It runs per source group: existing_web, additional_web, textbook, manufacturer_catalog, ophthalmic_education.
* Fusion (`src/surgir_kb/kb_v3/fusion.py`):
  * one claim per equivalent value, with independent support counted;
  * veterinary and commercial-aggregator facts need corroboration;
  * catalog values stay SKU or variant scope;
  * conflicts are kept;
  * free-text values never decide a difference between types.

**Outputs:**

* Releases go to `data/kb_v3/releases/<name>/`.
* `kb_v3/metrics.py` computes the 15 coverage / discrimination metrics on the fixed 94 types and 313 same-family
  pairs, plus each source group's contribution.

Report and GPU-server guide (Chinese): [docs/KB_V3.md](docs/KB_V3.md).

```bash
python scripts/build_kb_v3.py --stage registry && python scripts/build_kb_v3.py --stage parse-docs && python scripts/build_kb_v3.py --stage qa
python scripts/build_kb_v3.py --stage llm-extract --group textbook --llm-config configs/kb_v2/llm_extraction.local.yaml   # dry run
python scripts/build_kb_v3.py --stage release --name kb_v3 --llm v3_existing_web,v3_textbook   # after the server runs
python scripts/build_kb_v3.py --stage compare && python scripts/build_kb_v3.py --stage review-queue --name kb_v3
pytest -q tests/test_kb_v3.py
```

### 7e. G3 knowledge-base extension: `kb_v1_extended_g3` (append-only overlay)

The KB is extended to HOSPI types that neither UFG-SIC nor the 94 KB v1 retrieval types cover (G3). There is no
training and no change to R12b / R13 / R14. KB v1 and the 373 FineG KB v1 representatives are referenced by hash
and never rewritten.

* **Targets:** 31 L2 types of the approved HOSPI G3 pool, re-checked at canonical type level against UFG-SIC and
  KB v1 (`reports/g3_knowledge_gap_audit.md`).
* **Sources:** `configs/kb_extension_g3/source_registry.yaml` records five permissions per source.
  * Only the three KB v1 manufacturers are processed.
  * DePuy Synthes (whose terms prohibit automated access), TriMed, Medtronic, Stryker and the AO / Elsevier books
    are registered as pending, not allowed or not accessible.
* **Knowledge:**
  * official product pages through the KB v1 fetcher and parsers, stored in `data/kb_extension_g3/`;
  * a visual review of every image, keeping whole-instrument images only;
  * the FineG representative rule;
  * the frozen DINOv2 / SigLIP2 encoders and R13 templates.
* **Output:** `SurgIR_Bench/knowledge/kb_v1_extended_g3/`, loaded with
  `surgir_bench.retrieval.kb_extension.load_assets_extended` on top of the unchanged `frozen_r14.load_assets`.

Protocol, taxonomy and results (Chinese): [docs/g3_kb_extension_protocol.md](docs/g3_kb_extension_protocol.md),
[docs/g3_taxonomy_extension.md](docs/g3_taxonomy_extension.md), [reports/g3_kb_extension_final.md](reports/g3_kb_extension_final.md).

```bash
python scripts/audit_g3_knowledge_gap.py
python scripts/collect_g3_sources.py check && python scripts/collect_g3_sources.py discover && python scripts/collect_g3_sources.py acquire
python scripts/extract_g3_semantic_knowledge.py && python scripts/extract_g3_visual_knowledge.py   # then review data/kb_extension_g3/review/
python scripts/build_g3_extension.py leakage && python scripts/build_g3_extension.py build && python scripts/build_g3_extension.py smoke
python scripts/audit_g3_kb.py
pytest -q tests/test_kb_extension_g3.py
```

## 8. Layout

```
configs/            default.yaml, targets.yaml, taxonomy.yaml, attribute_map.yaml, observability.yaml,
                    discrimination_seeds.yaml, llm.yaml, audit/label_rules.yaml,
                    text_kb.example.yaml, text_kb/attributes.yaml (text KB vocabulary)
src/surgir_kb/      collectors/{aesculap,sklar,kls_martin}, parsers/, normalization/, image_processing/,
                    knowledge_extraction/, discriminative_mining/, schemas/, validation/, audit/, common/, cli.py,
                    text_kb/ (text knowledge base: sources, facts, LLM extraction, cards, corpus, retrieval, validation)
prompts/            versioned LLM/VLM prompts
data/raw            immutable snapshots (HTML, sitemaps, PDF, images) + robots snapshots
data/processed      products, facts, normalized products, parts, discriminative, llm/
data/images         original image bytes (content-addressed)      data/parts   VLM crops (if run)
data/knowledge_cards  product / type / part / discriminative cards (JSONL)
data/manifests      fetch_log.sqlite, discovery/selection, image manifest + links, PDF associations, logs/
data/audit_inputs   evaluation class-name lists (audit only)
data/text_knowledge text KB release (+ staging/, releases/, llm cache)     indexes/text   BM25 / dense indexes
reports/            quality_report, validation_report, audit/, image_role_spot_check.md, text_kb/
legacy/v0.1         the earlier prototype (reference only)
```

The package uses the standard `src/` layout (`src/surgir_kb/...`). The sub-package names follow the
suggested structure.
