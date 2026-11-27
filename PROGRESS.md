# SurgIR-KB — PROGRESS

_Last updated: 2026-11-27 (text KB added; earlier sections 2026-11-26 ~07:30 UTC). Every number below comes from `reports/progress_tables.md`, which
`scripts/progress_tables.py` generates from `reports/quality_report.json`, `reports/validation_report.json` and
`reports/audit/summary.json`. Rebuild with `surgir-kb pipeline && python scripts/progress_tables.py`._

## 1. Completed work

| area | status | notes |
|---|---|---|
| Repo / environment check | done | The repo was empty. The v0.1 prototype (`~/Downloads/SurgIR-KB`) was read, its 4 tests ran (pass) and it was copied to `legacy/v0.1`. Reused: the unit-conversion approach, SKU URL patterns, the rule never to guess unit-less numbers, and the 9 verified seed URLs (`configs/seeds/`). All 9 seeds were re-acquired with snapshots, and the overlapping facts agree. Not reused: `urllib.robotparser` (no `*` wildcards, no Visit-time) and the Playwright-first fetching. |
| Site probing (real access) | done | **Aesculap:** sitemap (6,533 products), JSON-LD + `<dl>` specs. **Sklar:** sitemap (25,799), JSON-LD + Nuxt payload. **KLS Martin:** no sitemap; category listings + TYPO3 spec tables + variant links + `_h_`/`_n_` images + PDF catalogue. |
| Phase 1: adapters, raw acquisition | done | 3 adapters; RFC 9309 robots (wildcards, Crawl-delay, Request-rate, Visit-time); immutable content-addressed snapshots; SQLite fetch log; resume / incremental / retries / dedup; `discover --urls`. |
| Milestone 1 (10–20 products per site) | done | 55 products → `reports/milestone1_products.md` |
| Milestone 2 (bounded scale-up) | done | `general_core` (450 products, general surgery) → `reports/general_core_products.md`; `specialty_expansion` (233 new products: ophthalmology, microsurgery, general orthopaedics) → `reports/specialty_expansion_products.md` |
| PDF catalogue (PyMuPDF) | done | KLS 90-100-48-07 (872 pages). Geometric SKU↔drawing association: scale markers 1:1 / 1:2 (lower-left convention) with row propagation, SKU tables to the right, and matrix layouts (tip drawing ↔ table row with the same length label; drawing ↔ table column). Ambiguous items are flagged, not linked. |
| Phase 2: images + QC | done | 1,719 images. SHA-256 content addressing (a shared file = one record); pHash near-duplicates; long/short-side resolution check; placeholder/banner filter; heuristic roles v3; **all 538 Aesculap images plus a 60-image Sklar/KLS sample visually reviewed** (598 reviews). |
| Phase 3: normalisation | done | 118-type taxonomy (21 families); name rewrites; unit conversion with provenance; nominal vs measured length; tip vs jaw width; double-ended instruments; compatible values (ratchet ≈ lock); conflict detection; variants defined by specs. |
| Phase 4: multimodal knowledge | done (rule-based); LLM/VLM **dry-run only** | Facts with evidence status; 78 manufacturer *type statements* (e.g. Kelly ½-jaw vs Crile full-jaw serration, Mayo bevelled blade); 769 part cards from official detail images; observability rules. LLM attribute / VLM part / VLM role tasks implemented and tested in dry-run. |
| Phase 5: discriminative knowledge | done | Same-family type pairs, morphology seed pairs, one-attribute variant pairs. Fact-backed comparison (different / same / intra / unknown / conflicting). Evidence excludes shared and near-duplicate images. |
| Frozen visual encoder + FAISS | done | DINOv2-B (`facebook/dinov2-base`, pinned revision f9e44c81, Apache-2.0) on Apple MPS. 986 whole-instrument views + 689 part views → 1,536-d vectors (CLS + mean patch, 448 px, pad-to-square). FAISS exact-cosine `global` / `part` indices. 206 visual confusable-type candidate pairs (per modality, top-3, z ≥ 1, cos ≥ 0.80) feed discriminative mining. |
| Cards + validation | done | 4 card types, Pydantic-validated. Validation covers schema (including image records), provenance, hashes, cross-references, duplicates, conflicts, image↔SKU association and evaluation isolation. |
| Coverage audit | done | UFG-SIC (95 labels) and HOSPI-Tools (406 leaf labels): JSON / CSV / MD per label and per subset. |
| Tests | done | 27 offline tests + 1 network test, all passing. |
| Text Knowledge Base (2026-11-27) | done (rule-based); LLM extraction **implemented, not run** | Official-text facts with stable IDs and source verification; part-specific vocabulary; mm normalisation with original units and manufacturer nominal pairs; product / variant / type / family cards with cross-brand statistics and conflict retention; deterministic retrieval text; corpus; BM25 (+ optional dense); image↔text links; validation; manual review export. See §8 and `docs/TEXT_KB.md`. |

## 2. Current real data scale

* **Products: 1,982.** Aesculap 254 (web), Sklar 265 (web), KLS Martin 1,463 (65 web-only, 124 web+PDF, 1,274 PDF-catalogue-only).
  Web product pages fetched: 709 (Aesculap 254 / Sklar 266 / KLS 189), with **0 non-2xx responses and 0 bot challenges**.
* **Canonical instrument types with products: 97** (62 documented by ≥2 manufacturers). Typed products: 1,887 / 1,982
  (32 family-only, 63 unmapped, mostly out-of-scope items picked up by broad discovery patterns, e.g. sponge bowls, EKG calipers).
* **Facts: 11,360.** 11,353 explicitly documented, **7 conflicting** (genuine disagreements between official sources, kept and
  flagged). 78 of them are manufacturer statements about an instrument *type*.
* **Images: 1,719.** Web: 445 original files + 538 Aesculap page renditions. PDF: 696 embedded rasters + 40 region renders.
  * By role: 704 global illustrations, 567 part illustrations, 282 global photos, 122 part photos, 21 technical drawings,
    7 dimension diagrams, 14 unrelated (banners, placeholders, use-scene drawings), 2 unknown.
  * 314 images are shared by several SKUs (one record each, never counted as independent evidence); 107 are low-resolution.
* **Part visual cards: 769.** 390 from PDF 1:1 drawings, 244 from visually reviewed Aesculap/Sklar/KLS detail images,
  129 from KLS web working-end drawings, 6 from heuristic roles.
* **Discriminative cards: 1,046** (485 type-vs-type, 561 variant-vs-variant). 706 contain at least one documented difference.
  206 type pairs were proposed or confirmed by visual similarity (129 new cross-family pairs, 43 of them with a documented difference).
  Most variant differences are size-only (`overall_length` 513) and carry the "not decidable without metric scale" caveat.
  Visual differences: curvature 82, jaw/blade width 23, jaw surface 21, tip profile 18, teeth pattern 12 and others.

### Field completeness (fraction of products)

| group | n | type | length | curvature | visual attr. | global img | part img |
|---|---|---|---|---|---|---|---|
| Aesculap [web] | 254 | 0.88 | 0.97 | 0.75 | 0.87 | 0.99 | 0.70 |
| Sklar [web] | 265 | 0.84 | 0.67 | 0.60 | 0.63 | 0.68 | 0.00 |
| KLS Martin [web] | 65 | 0.77 | 0.75 | 0.29 | 0.45 | 0.88 | 0.52 |
| KLS Martin [web+pdf] | 124 | 0.99 | 0.98 | 0.38 | 0.57 | 0.96 | 0.82 |
| KLS Martin [pdf only] | 1,274 | 1.00 | 0.78 | 0.00 | 0.01 | 0.82 | 0.27 |

### Coverage audit (exact; approximate matches not counted)

| dataset / subset | in scope | FULL | PARTIAL | APPROX. | MISSING | UNVERIF. | OOS | type cov. | spec cov. | global img | global photo | part img | discrim. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **UFG-SIC** (all) | 95 | 21 | 22 | 46 | 1 | 5 | 0 | 0.75 | 0.45 | 0.44 | 0.26 | 0.26 | 0.44 |
| — eye tray | 41 | 4 | 10 | 21 | 1 | 5 | 0 | 0.54 | 0.34 | 0.32 | 0.15 | 0.15 | 0.32 |
| — major tray | 34 | 11 | 11 | 12 | 0 | 0 | 0 | 1.00 | 0.65 | 0.65 | 0.44 | 0.38 | 0.65 |
| — minor tray | 38 | 15 | 6 | 17 | 0 | 0 | 0 | 0.87 | 0.55 | 0.55 | 0.39 | 0.42 | 0.55 |
| **HOSPI-Tools** (all) | 383 | 18 | 20 | 29 | 273 | 43 | 23 | 0.11 | 0.10 | 0.09 | 0.07 | 0.07 | 0.10 |
| — General Surgery | 37 | 11 | 12 | 13 | 0 | 1 | 1 | 0.76 | 0.62 | 0.54 | 0.32 | 0.35 | 0.62 |
| — Orthopaedics | 346 | 7 | 8 | 16 | 273 | 42 | 22 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 |

UFG-SIC tray rows overlap because a label can occur in several trays. Every label, with its missing information, is in `reports/audit/`.
HOSPI orthopaedics consists mostly of proprietary implants and system components from manufacturers outside the V1.0 sources.

## 3. Test results

* 2026-11-27: `pytest -q -m "not network"`: **50 passed** (19 new text-KB tests on a synthetic KB tree). SurgIR_Bench: 91 passed.
* Earlier: `pytest -q -m "not network"`: **30 passed** (including 3 vision tests: pad-to-square, unit-norm features, FAISS search + confusable logic). Covered: robots semantics, spec parsing (including tip-width vs jaw-width), taxonomy, devalue,
  adapters on synthetic markup fixtures, PDF association rules, image roles, audit label parsing, evaluation isolation,
  validation with no errors on the real KB, and idempotent re-normalisation. `pytest -m network`: 1 passed.
* `surgir-kb validate`: **0 errors**. Warnings: 7 conflicting official values, 107 low-resolution images, 12 images shared by SKUs with
  different documented specs. All 11,360 facts trace to a raw snapshot with a matching SHA-256, and the raw text was found in it.
* Image-role heuristic vs visual review (`reports/image_role_spot_check.md`): random 90-image sample 0.80 exact (KLS 0.90, Sklar 0.90,
  Aesculap 0.60). Full Aesculap pass (538 images): heuristic 0.55, which is why **every Aesculap image now carries a reviewed role**.
* Crawl: 1,827 logged requests, 0 non-2xx, 0 deferred pending, 1 locally refused URL (a relative Sklar placeholder path).

## 4. Data sources and licensing constraints

* Sources: only the three official websites and the official KLS Martin General Surgery PDF. robots.txt snapshots are in `data/raw/_robots/`.
* **B. Braun / Aesculap:** content is copyright-protected and not for commercial reproduction without written approval. The image host
  `ecatalog.bbraun.com` restricts robots to 04:00–08:45 UTC at one request per 10 s. Its redirect target `ws.hybris.bbraun.com` answers
  robots.txt with HTTP 500 (RFC 9309: treat as disallowed), so the product page's own `/_next/image` rendition is used, under ecatalog's
  window and delay. **Please confirm this is acceptable for your use.**
* **Sklar:** copyright © Sklar; the terms page is client-rendered and could not be read with plain HTTP.
* **KLS Martin:** copyright © KLS Martin Group; robots.txt is 404; Cloudflare bot management is present (never challenged).
* Every record carries `rights_status = copyright_manufacturer_local_research_use_only_no_redistribution`. `data/raw`, `data/images`
  and `data/audit_inputs` are git-ignored. **Do not publish the images or snapshots without permission from the manufacturers.**

## 5. Known issues

1. **Reviewed roles are visual inspections by the assistant** (`assistant_spot_checked`), not expert annotations. 385 web images
   (Sklar/KLS outside the 60-image sample) keep heuristic roles (about 0.9 accuracy on those sources).
2. **PDF associations:** 2,126 automatic (1,936 direct, 130 matrix row, 60 matrix column). 670 are flagged ambiguous and 2,285 drawings
   without a scale marker are left unassociated (`data/manifests/pdf_associations.jsonl`).
3. **PDF-only KLS products** have length and group name but almost never curvature, teeth etc. Their type mapping comes from section
   heading plus eponym, so confidence is capped at medium/low (794 products at low confidence).
4. **Sklar images** are global views, often with a small tip inset. No Sklar part cards exist yet, because the inset needs a bbox
   (VLM localisation pending).
5. **Selection precision:** broad discovery patterns also picked some out-of-scope items (sponge bowls, EKG calipers, circumcision clamps,
   ear curettes). They stay unmapped or out of the instrument types and do not enter type, part or discriminative cards.
6. **Nominal vs measured length:** title sizes ("length 16 cm") are kept as `nominal_length`; only deviations above 10% are flagged.
7. **The coverage audit's label interpretation is rule-based and unreviewed.** Tray numbers are assumed to be inches ("5 12" = 5½",
   "95" = 9.5"); HOSPI "38_Deaver" is read as a 38 mm blade. Assumptions are listed per label.
8. **pHash** on thin line drawings still gives some false near-duplicates (threshold ≤4). They are only used to exclude evidence.
9. **Global DINOv2 similarity is dominated by overall shape and rendering style.** Kelly's nearest whole-instrument neighbours are
   Kocher, Mixter, Mosquito and Webster needle holders (cos ≥ 0.98). Part views separate better: Kelly partially-serrated jaws vs Crile
   fully-serrated jaws. Visual pairs are candidates only.
10. **Mayo vs Metzenbaum** (and similar pairs) are "not separable with current facts": no structured official field documents their
   blade/handle proportions. Sklar's Mayo "bevelled blade" statement is one-sided (unknown for Metzenbaum).

## 6. Not yet implemented / not run

* **LLM/VLM execution.** No `ANTHROPIC_API_KEY` is configured and API spend was not authorised. Attribute extraction, VLM part
  localisation (needed for Sklar insets and Aesculap global photos) and VLM roles are implemented and validated in dry-run
  (about $0.014–0.016 per request on `claude-opus-5-5`).
* Other official PDFs (KLS Cardio/Neuro/Plastic/OMF catalogues are linked from the shop; Sklar catalogue pages not yet checked).
  No full-catalogue crawl: it needs explicit authorisation.
* A human review UI (reviews are JSONL with frozen review sheets in `reports/review_samples/`).

## 7. Next tasks

1. With an approved budget: `surgir-kb llm --task parts --execute` (Sklar insets, Aesculap/Sklar global photos), then review the candidates.
2. Expert review of the key discriminative cards (Kelly/Crile, Mayo/Metzenbaum, McPherson straight/angled, Castroviejo tip sizes)
   and of a sample of assistant-reviewed image roles. Promote them to `expert_verified`.
3. Resolve the remaining PDF matrix and table layouts, and parse the other KLS catalogues.
4. Evaluate global vs part retrieval separability on *reference* data only (e.g. leave-one-SKU-out type retrieval within the KB);
   try DINOv2-L / registers variants; keep evaluation images out of the KB.
5. Further bounded acquisition by manufacturer category (eye specula, ophthalmic hooks, Army-Navy / Senn retractors, Ferris Smith),
   driven by the taxonomy, not by evaluation labels.

## 8. Text Knowledge Base (2026-11-27)

The release is `data/text_knowledge/` (version `text_kb-1.0+85b1b2d43b46`); the method is in `docs/TEXT_KB.md`.

**Built from:**

* 1,982 products and 11,541 knowledge-relevant official source fields;
* 6,071 KLS Martin PDF fields, each with file and page.

**Source audit:**

* prose descriptions: Aesculap 0% (the description repeats the spec table), KLS Martin 0% (no descriptions), Sklar 46%;
* structured specs: 99.6%, 100% and 83.4% respectively.

**Facts:**

* 11,088 rule-based facts, all source-verified; 1 rejected because its number was not found in the text;
* 5,185 visual facts, 137 explicit absences, 240 manufacturer mm↔inch nominal pairs.

**LLM extraction (update 2026-11-27):** run with `qwen4-max` and prompt `v2` on all 1,982 products (USD 33.79 in total, trials included).
The release is now `text_kb-1.0+17ac6e2f6202`, with 26,499 facts (11,088 rule + 15,411 LLM), 1,010 variants, 67 conflicts and 2,121
review items. The numbers below describe the earlier rule-only build. Current details: `docs/TEXT_KB.md` §10.

**Cards:**

* 13 family, 97 type, 928 variant and 1,982 product cards;
* 44 `type_common` attribute summaries, on 28 types, each with ≥2 manufacturers and no dissent;
* 296 manufacturer-specific or single-product summaries, never generalised to the type;
* 286 variable summaries.

**Corpus and links:** 3,020 retrieval documents; 2,642 image↔text links.

**Validation:** all blocking checks pass.

* Warnings: 19 unresolved conflicts between official sources (all facts kept), 36 products without facts, 1 type without attributes.
* Review queue: 202 items.
* Manual review export: 60 seeded samples.

**Limitations:**

* The official texts rarely describe appearance. Free-text queries such as "long slender shanks" find little; names, aliases and spec
  terms work well.
* Most types have few cross-brand `type_common` facts, because only one manufacturer documents most attributes.

**Next:**

1. Configure `configs/text_kb.local.yaml` and `TEXT_KB_API_KEY`.
2. Run `--stage extract --limit 10` and review the facts and the cost estimate.
3. Approve the full run.
4. Review `reports/text_kb/manual_review_samples.csv`.
