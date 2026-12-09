# HOSPI external validation, phase 3: full cross-domain benchmark on HOSPI G1 - protocol

状态：**已批准**（2026-12-09，依据项目负责人下达的 Phase 3 任务说明"SurgIR — HOSPI External Validation Phase 3: Full Cross-domain Benchmark"：先提交协议及代码，再运行正式实验）。本文件提交后的提交号和 SHA-256 就是唯一有效的方案版本；任何更改都作为修订记录在第 14 节，并在正式运行前重新提交。

Status (2026-12-09): protocol and code committed before any phase-3 model call (smoke or formal). No phase-3 result exists.

> **HOSPI is partially unblinded.** The phase-2 retrieval results (B12-B15 on G1 + G2) and the amendment-1 single-instrument selection were seen before this phase. Phase 3 is a supplementary external comparison of frozen methods. It is not a fully blinded confirmatory study, and no part of the HOSPI work may be described as one.

Configuration: `configs/hospi_external/benchmark_phase3/phase3.yaml` (method registry, reuse map, statistics families, Protocol B, hard types), the overlays `b07_*.yaml` - `b11_*.yaml` and the prompts in `prompts/hospi_phase3/` of the commit that adds this file. Code: `scripts/hospi_phase3_prepare.py`, `scripts/run_hospi_g1_benchmark.py`, `scripts/train_ufg_single_view_supervised.py`, `scripts/eval_hospi_g1_benchmark.py`, `src/surgir_bench/hospi/`. Tests: `tests/test_hospi_phase3.py`.

## 1. Purpose and research questions

Complete the 17-method benchmark (B01-B17, UFG-SIC numbering) on HOSPI G1 and compare it with UFG-SIC on the shared types. The aim is cross-domain generalisation of frozen methods, not method development on HOSPI. No hypothesis is assumed to hold.

- RQ1: do the UFG-SIC-trained EfficientNet-B7 / ViT-B/16 models transfer to HOSPI imaging?
- RQ2: without HOSPI labels or KB updates, is SurgIR still better than the zero-shot and retrieval-augmented methods?
- RQ3: is SurgIR-R's image-text retrieval advantage on HOSPI statistically reliable (B15 - B14 was +3.3 pp on G1 in phase 2)?
- RQ4: does the generative VLM add a reliable gain over R14's 55.1% direct retrieval accuracy?
- RQ5: does the UFG-SIC retrieval-recognition gap reappear on HOSPI?

Scope: HOSPI G1 only; L1 family and L2 type only (no L3). G2 keeps its four phase-2 retrieval results; no new G2 run. No G3 KB-extension experiment.

## 2. Frozen inputs

Nothing below may change in this phase.

| Input | Identity |
|---|---|
| HOSPI G1 manifest `data/manifests/hospi_g1.jsonl` | sha256 a53817122944aed5007e39876daf7478c98260aaf83461bc2e3599a5b5807e2c (1,654 images) |
| HOSPI freeze `data/manifests/hospi_freeze.json` (approved mapping) | sha256 5f940041b60e85bb6ff53ebd2d9994b71895954897c0f329d87acdcb709e3c3f |
| Amendment 1, single-instrument frames (primary set) | `configs/hospi_external/amendment_1_single_instrument.json` sha256 0633e08a633262fa0a5b5e32dad676a6ce973c748649268f948722e3380f6e8f |
| Mapping table | `configs/hospi_external/label_mapping.yaml` sha256 8fa346ae9dbd790d086d672d1395af2eea03c825189c0bf0ec9a05b66c2402c6 |
| Taxonomy (94 KB types, 24 dev_v2-seen) | `benchmark/phase1_taxonomy_v1.json` sha256 6880812cd9f8bebef81b79e3c8062489080fe816490cbc07c03343b12f3f19a8 |
| FineG KB v1 (373 references, 94 types) | content hash 51316b15d85cf5d2b49c16f15a1e11832bfec28e503a7d38f9cb561e645b49c6 |
| Candidate knowledge package (SurgIR Condition A) | `knowledge/candidate_kb_v1` content hash 2886862f6acca08d27fe04387e18c352b951241d6ead3ed8becbc9e285d0b04e |
| Text KB (B09) | `../data/text_knowledge/retrieval_corpus.jsonl` sha256 3bba5e8c00901718e5b96147086cb01b34d5f54a1af96e9ce95d59f4ce99c352 |
| BP1 protocol / amendment 2 (B16, B17) | `configs/benchmark_phase1/protocol.yaml` 0e20bdfa..., `amendment_2_rar_g2d.yaml` 1a89c5ef..., `rar.yaml` 33b96ea0..., `g2d.yaml` 597f2022... |
| Answer aliases | `configs/answer_aliases.json` sha256 df20c583062d2bec4b14edf6c7985c6be18def44ac578dbccc49358d135a7fea |
| UFG-SIC splits | dev_v2 f0d98ddb..., test_v2 177712d3..., dev-only GT 0f25a8a1... |
| HOSPI frozen rankings H01-H04 (B12-B15) | `retrieval/hospi_frozen_kb_g12/manifest.json`; H04 sha256 f1c492a1764319e1d9e6b44c7c59f4064adebb003c1b5624f9bbc1c93731b6f9 |
| UFG TopCam frozen rankings D01 / V01 / V04 / V07 | `retrieval/view_ablation_test_v2/manifest.json`; V07 sha256 fc345109628651cb4721e05344c7ac4c0b9593e180cb1ad03b11fdbce85f89bd |
| UFG DINOv2 query vectors (B10 UFG TopCam) | `retrieval/fineg_kb_v1__mean/query_vectors.npz` sha256 b1d8fc0de4f9a7a049938225c405d676cdf60ec509d61a97872e131779d6470a |
| R14 rule | RRF k = 60 of SigLIP2 I2I (rotated references) and I2T; single-view protocol of phase 1/2 |

Prohibited in this phase:
- training or fine-tuning any model on HOSPI images;
- selecting hyper-parameters with HOSPI labels;
- choosing models, prompts, candidate numbers or routing thresholds from HOSPI results;
- changing the KB for HOSPI, or adding HOSPI images to the reference set;
- removing hard samples by model performance;
- changing ground truth from predictions;
- re-developing R14, ADR, H4 or any other algorithm;
- running the G3 KB-extension experiment.

## 3. Sample sets

- **HOSPI G1 (primary):** the G1 manifest minus the amendment-1 exclusions = **1,010 single-instrument images**.
  - 10 L2 types; 15 capture folders; 0 exact duplicates; 98 near-duplicate groups covering 613 images; no instrument-entity id.
  - All 10 types are dev_v2-seen and in KB v1, so the training-seen subset equals G1 (no separate G1_train_seen set).
  - General Surgery 988 images; Orthopaedics 22 (one type, Backhaus towel clamp).
- **T_shared:** HOSPI G1 types ∩ UFG-SIC test_v2 types = the same 10 types.
- **UFG-SIC matched source subset:** the **288** test_v2 records of T_shared, TopCam image only. The supervised baselines are also reported on all 516 test_v2 records (TopCam only).
- Frozen lists (built by `scripts/hospi_phase3_prepare.py build`, hashes in `data/hospi/phase3/phase3_inputs.json`):
  - `hospi_g1.json`, `ufg_test_shared_topcam.json`;
  - smoke lists: the first 4 HOSPI ids and the first 3 UFG ids of these lists.

## 4. Method matrix

New HOSPI run ids (`HOSPI3_Bxx`, UFG TopCam `UFGTOP3_Bxx`) never overwrite UFG-SIC results.

| ID | Method | Phase-3 execution | The only adaptation |
|---|---|---|---|
| B01-B04 | EfficientNet-B7 / ViT-B/16, LP / FT | new: TopCam-only source training on the 94 unique dev_v2 pairs (3 seeds), evaluated on UFG test_v2 TopCam and HOSPI G1 | single image instead of the summed pair; everything else as BP1 (§5.1) |
| B05 / B06 | CLIP / SigLIP2 zero-shot | new | one image (the BP1 rule averages over the given views; one view = its own cosine); 94 names, same template |
| B07 | Qwen3.5-9B zero-shot | new | single-view prompt; one image |
| B08 | qwen4-max zero-shot (API) | **pending: the user runs it** (§11) | as B07, historical controlled API settings |
| B09 | Text RAG | new | single-view describe and answer prompts; one image; frozen BM25 top 5, query description + candidates |
| B10 | FineG-RAG (Adapted) | new | single-view query (DINOv2 top-1 reference group from the frozen H01 query features, fusion `top_only`); the reference image keeps its own label, never called a second view |
| B11 | SurgIR-V | new | single-view prompt; candidates = the frozen R14 KB-level top 5 (H04 on HOSPI, V07 on UFG TopCam) in unchanged order; Condition A (names, verified aliases, family) |
| B12-B15 | DINOv2, SigLIP2 I2I, SigLIP2 I2T, SurgIR-R | reuse (H01-H04; UFG TopCam D01, V01, V04, V07), hashes verified | none |
| B16 | RAR (Adapted) | new | the image's CLIP feature replaces both views (exact single-view kNN), prompt "the input image" (the paper's wording) |
| B17 | G2D (Adapted) | new | single-image CLIP logits (exact); verifier text = the official single-image code text; full-distribution entropy, θ 0.70, K 3-10 unchanged |

Models, checkpoints and generation are the historical BP1 settings: Qwen3.5-9B BF16, thinking off, greedy, 512 new tokens, batch 1, original resolution; B17 verifier 30 tokens.

### 5.1 B01-B04 TopCam-only source training

The settings come from `configs/benchmark_phase1/protocol.yaml` and are not changed:
- image 384, letterbox;
- augmentation (fine-tuning only): rotation 10°, translation 5%, brightness / contrast 0.1;
- AdamW; learning rates per backbone (LP head 1e-3; FT backbone 1e-4 EfficientNet / 1e-5 ViT, head 1e-3); weight decay 1e-4;
- batch 8; warmup 5 epochs; cosine schedule; bf16;
- torchvision ImageNet-1k weights (`efficientnet_b7_lukemelas-c5b4e57e.pth`, `vit_b_16-c867db91.pth`).

Epoch selection uses the same 2-fold grouped validation inside dev_v2 over {10, 20, 30, 50}: best mean held-out accuracy over folds and seeds, ties go to fewer epochs. The class space is the 24 dev_v2-seen types.

All three seeds (42, 123, 2026) are reported; none is selected. Inference runs in eval mode only: no TTA, BatchNorm adaptation, pseudo-labels or target calibration. No HOSPI image or statistic enters training or selection.

Optional legacy control: the frozen BP1 dual-view checkpoints applied to one image through the existing `DualViewClassifier.forward_single` = head(2·f). This doubled feature matches the scale of the summed pair feature; the rule was fixed in the BP1 code before HOSPI and is not chosen on HOSPI performance. It is never a primary result.

## 6. Ground-truth isolation

- The HOSPI question set holds only the label-free sample id and an alias path `<sample_id>.jpg`.
  - Alias links are checked by sha256 when made. The original paths, which contain class names, never reach a prompt, model input, cache key or log.
  - Groups, folders and ground truth are read only by the evaluation side and by the builder of the frozen sample lists.
- The inference scripts never read ground truth (tested).
- Caches are keyed by the actual model input (model fingerprint, output-relevant generation, image pixels, prompt).
  - Identical images are sent once (input-hash cache for B08 / B11 / B16 / B17).
  - B07 / B09 / B10 keep their historical no-cache setting.

## 7. Vocabulary protocols

- **Protocol A (primary):** each method's original class space (supervised: dev_v2 types; zero-shot, retrieval and RAG: the 94 KB types; open VLM: open output). Not a controlled class space.
- **Protocol B (sensitivity, six methods: B05, B06, B12-B15):** the 24 dev_v2-seen KB types (from the source domain, never from HOSPI labels).
  - The restriction happens at ranking time: B05 / B06 use their restricted argmax.
  - Single-branch rankings are re-ranked over the restricted space.
  - R14 restricts both branch rankings, re-ranks them, then applies RRF k = 60.
  - Final predictions are never just filtered.
  - Generative methods are not re-run.

## 8. Matched cross-domain comparison

On T_shared, UFG-SIC TopCam (288 records) is compared with HOSPI (1,010 images), using the same weights, vocabulary and scorer. The supervised models use the TopCam-trained models on both sides.

Reported per method:
- source and target accuracy;
- Domain Change = HOSPI - UFG, with an independent cluster-bootstrap CI (UFG TopCam image; HOSPI capture folder);
- Retention = HOSPI / UFG (undefined when UFG = 0; auxiliary only);
- macro recall on both domains and its change (the primary cross-domain quantity);
- per-class change.

UFG TopCam inference is added only where no compatible single-view result exists:
- needed: B01-B11 and B16 / B17;
- reused: B12-B15 (phase-1 TopCam rankings).

These runs select nothing.

## 9. Evaluation

The scorer is the frozen HOSPI evaluator (hospi_eval_v1 / unified_type_v1):
- the predicted KB type is read as its evaluation type;
- L1 is the HOSPI evaluator L1 of that type, with the same rule on both domains;
- generative answers go through the frozen parser and alias map, with no per-method alias and no correction from GT;
- Unknown / Unmapped / Invalid count as wrong and are never removed;
- the model's own L1 answer is not mixed with the derived L1.

Metrics:
- Main: L2 accuracy, L2 macro-F1, L1 accuracy, L1 macro-F1.
- Auxiliary: macro recall, per-class and per-family accuracy, confusion.
- Images vs unique images vs capture-folder macro.

Retrieval-based methods get:
- R@1/3/5/10/20 and MRR at evaluation-type and KB-type level;
- actual candidate coverage (what the VLM saw);
- in- and out-of-candidate accuracy with denominators.

Correction / corruption:
- B11 against B15; RAR and G2D against their own direct top 1.
- Net gain = (corrected - corrupted) / N, checked to equal final - direct.
- Breakdowns:
  - GT rank 1 / 2-5 / outside top 5;
  - L1 family;
  - General Surgery / Orthopaedics;
  - historically difficult types. Primary definition: the BP1 protocol's `hard_type_family` hemostatic_forceps (Crile in G1). Secondary: shared types with UFG-SIC test_v2 recall below 50% for the frozen dual-view R14 (V09). Both are fixed in `phase3.yaml` from UFG-SIC results only.
- Conditional in-candidate accuracies are not evidence of a stronger VLM mechanism.

## 10. Statistics (fixed before any phase-3 result)

Primary outcome: L2 accuracy on HOSPI G1, paired per image.

Families (Holm within each):
- retrieval contribution: B15 - B12, B15 - B13, B15 - B14;
- knowledge vs existing methods: B15 - B05, B15 - B06, B11 - B07, B11 - B09, B11 - B10, B11 - B16, B11 - B17;
- VLM contribution: B11 - B15 (mechanism analysis, its own family);
- supervised: B15 - B01..B04, B11 - B01..B04 (different training resources stated).

Method:
- 95% CI from a capture-folder cluster bootstrap (10,000 resamples, seed 0).
- Sensitivity: class (canonical L2) and near-duplicate-group cluster bootstraps.
- Test: two-sided folder-level sign-flip test (exact for ≤ 20 folders); Holm-adjusted p.
- Supervised models: per-image correctness averaged over the 3 seeds (one value per image, never three samples); per-seed accuracies and differences are reported.

With 15 capture folders and no entity id, the folder is the resampling unit and image-level results are interpreted with caution.

B08 is not in a formal family: it is pending and descriptive. Non-significance is not equivalence. p-values never change a model.

## 11. B08 (qwen4-max API)

Claude does not call the paid API, upload HOSPI images, or start API inference with an existing key. `scripts/run_hospi_g1_benchmark.py b08-plan` writes `reports/hospi_phase3_b08_api_plan.json` with:
- the request list;
- deduplicated calls;
- an upper-bound token / cost estimate from the historical BP1 B08 token counts and the configured pricing;
- the commands and cache directory.

Before running, the user checks the HOSPI data licence (Zenodo 5895068), the call volume, the cost and the returned model version. Until the user runs it, B08 is reported as pending and every other evaluation proceeds.

## 12. Execution order and stop condition

1. Mac: audit (`reports/hospi_phase3_preflight_audit.md`), single-view adaptation, unified evaluator, mock pipeline dry run and unit tests.
2. Commit this protocol and the code. Then `hospi_phase3_prepare.py build` (it verifies this committed protocol and records it in the candidate and retrieval manifests).
3. Server smoke tests (engineering only; no tuning on accuracy): B01-B04 smoke, then each new method on the fixed smoke ids.
4. Formal runs, in this order:
   - B01-B04 (select, then final, 3 seeds);
   - B05 / B06;
   - B07;
   - B11;
   - B09 / B10;
   - B16 / B17;
   - the UFG TopCam matched runs.
5. B08 by the user.
6. Unified evaluation (`scripts/eval_hospi_g1_benchmark.py`).

Stop after the HOSPI G1 benchmark. Not done in this phase: HOSPI training, new retrievers, prompt optimisation, G2D threshold search.

## 13. Outputs

All outputs stay local:
- reports in `reports/`: preflight audit, `hospi_g1_benchmark_results.{md,json,csv}`, cross-domain analysis, retrieval-recognition analysis, `hospi_g1_cases.html`;
- run outputs in `results/HOSPI3_*`, `results/UFGTOP3_*` and `results/HOSPI3_supervised/`.

Never committed:
- HOSPI images or labels, weights, keys, caches;
- the case page, which embeds images.

Summary tables may be added to the documentation after the runs.

## 14. Amendment log

None.
