# HOSPI-Tools external validation, phases 0-2: protocol

Status (2026-12-09):
- **Phase 0:** done. The project owner approved the mapping table (all 19 review items as proposed) on 2026-12-09, before any HOSPI retrieval result. The frame-level review was not done, so the formal run uses folder labels (`--folder-labels-only`); this is recorded as a limitation.
- **Phase 1:** done.
- **Phase 2:** done. One formal run on G1 + G2 after the approval commit (Mac MPS). Primary result: single-instrument frames (amendment 1, §8a). Sensitivity analysis: folder labels. Results: `docs/hospi_external_validation_results.md`.

Results: `docs/hospi_external_validation_results.md`. Mapping rules: `docs/hospi_taxonomy_mapping_rules.md`.

## 1. Purpose and scope

The phase checks four things on the public HOSPI-Tools DSLR dataset:
- whether the frozen SurgIR-KB v1 and the frozen R14 retrieval transfer to another dataset;
- whether they still work on single images;
- whether image-text complementarity holds there;
- whether types never used in UFG-SIC development can be recognised.

Only Phases 0-2 are in scope. Out of scope:
- the 17-method benchmark;
- generative VLMs (no Qwen, no API);
- training or fine-tuning;
- new retrieval algorithms or HOSPI parameter search;
- knowledge-base extension;
- the G3 recognition run.

Only L1 (family) and L2 (type) are evaluated; L3 variants are not.

## 2. Frozen elements (not changed by this phase)

**Knowledge base and references**
- SurgIR-KB v1: KB v1 hash `7ffc2306…`, checked by the Phase 1 gate.
- The 94 KB retrieval types.
- The 373 FineG KB v1 representatives (`fineg_kb_v1`, content hash `51316b15…`).

**Encoders and features**
- SigLIP2 `google/siglip2-base-patch16-384` at revision `f775b65a…`, with its processor; type texts are lowercased.
- DINOv2 `facebook/dinov2-base` at revision `f9e44c81…`: padding to square with the border median, 448 px, CLS + mean patch.
- The frozen feature caches, read and never rebuilt: rotated references (`siglip2_refs_9b91aa0b6a74e160`) and R13 type texts (`siglip2_texts_bde838c081be7d99`).

**Retrieval rules**
- R13 type texts and their aggregation into one mean vector per type.
- R12b per-type maximum, with reference rotations 0/90/180/270 for the top view.
- RRF with k = 60, type-id tie-break.

**Benchmark side**
- The UFG-SIC taxonomy `bp1_taxonomy_v1` (sha256 `6880812c…`) and the frozen L2 normaliser and name index.
- UFG-SIC data, predictions and results.

Prohibited:
- tuning on HOSPI accuracy;
- choosing an encoder by HOSPI results;
- editing the KB, or adding HOSPI images to it;
- editing ground truth from predictions;
- filtering classes by model performance.

## 3. Data

The dataset is *HOSPI-Tools Dataset - DSLR*:
- Source: Zenodo record 5895068, v1 (Rodrigues, University of Waikato), licence CC BY 4.0.
- Folder hierarchy: speciality / pack / [set /] tool.
- Local copy: `Hospitools_Dataset_DSLR/` (git-ignored); override with `--dataset-root` or `SURGIR_HOSPI_ROOT`.

The record does not state the camera, the resolution, or the number of physical instruments per class. The files are 600×400 or 600×900 JPEGs. Some images carry EXIF rotation tags: 2,723 with orientation 6 and 2,923 with orientation 8.

Git holds only:
- code, configs and tests;
- the mapping rules (folder names are public under CC BY 4.0);
- this protocol and aggregate results.

Images, manifests, review pages, feature caches and rankings stay local.

## 4. Phase 0: audit, mapping, leakage, groups

### 4.1 Audit (`scripts/audit_hospi_dataset.py`)

Every file of the tree is scanned. Folder names are never taken as verified labels. For each image:
- relative path, parsed into speciality, pack, set, folder and file sequence number;
- sha256, size, format, mode and resolution;
- EXIF orientation;
- a full decode check;
- 64-bit pHash and dHash, taken on the EXIF-oriented RGB image.

For each directory: its direct images, sub-folders, other files, and whether it is empty.

The sample id is a hash of the relative path (`hospi-` + 16 hex characters), so it carries no class name.

Duplicates:
- **Exact:** sha256 groups. A byte-identical image in folders with different labels is a label conflict.
- **Near:** pHash Hamming distance ≤ 4, the same threshold as the KB image QC. Near pairs are candidates only (§4.4).

### 4.2 Leakage audit

HOSPI images were compared by sha256 and by pHash (≤ 4) against:
- the KB v1 image store (`../data/images`);
- every other image under the KB data folder (KB v2/v3 sources, parts, raw snapshots);
- the 373 FineG references;
- all 2,683 UFG-SIC images.

The audit also covers:
- the earlier HOSPI retrieval pilot (`../experiments/hospi_retrieval_pilot`, 2026-11-26): all of its query images;
- a text search for HOSPI folder or file names in the KB data, KB reports, experiments, and the SurgIR_Bench results, retrieval, knowledge, logs, benchmark, annotations and reports folders. This study's own outputs are skipped.

Rules:
- Pilot query images (and byte-identical copies) are `previously_exposed` and excluded.
- Near-duplicate candidates are reviewed by eye, never accepted automatically.

### 4.3 Mapping (`configs/hospi_external/label_mapping.yaml`, `scripts/build_hospi_taxonomy.py`)

Mapping chain: raw folder → object kind → canonical L2 → L1. See `docs/hospi_taxonomy_mapping_rules.md`.

Each folder is resolved by its explicit entry, or else by the first matching ordered rule. A folder without either is an error.

Only `exact_match` and `verified_alias` enter the main L2 evaluation. Folders are never mapped to the most similar KB type by force.

**HOSPI evaluator L1 (`hospi_eval_v1`):**
- A KB type keeps its frozen benchmark L1.
- The 11 KB types whose benchmark L1 is None get a pre-declared extension L1, e.g. Elevators, or Holding & Reduction Forceps.
- New types get an L1 from the same declared list.
- KB-internal families are never used as L1.

### 4.4 Groups and units

| Group | Definition | Phase 2 |
|---|---|---|
| G1 | main status, KB v1 retrieval type, type seen in UFG-SIC dev_v2 (`dev_seen_types`) | run |
| G2 | main status, KB v1 retrieval type, not a dev_v2 type | run |
| G3 pool | `novel_type`: a reliable L2 that the 94 KB retrieval types do not cover. This includes types that the 118-type KB taxonomy defines but that have no references there. | not run |
| G4 | `family_only`: L1 reliable, L2 not reliably one KB type | not run |
| Excluded | implants, fixation components, attachments, sets, trays, documents, ambiguous folders | - |

Image-level overrides move an image to Excluded when it is:
- invalid;
- `previously_exposed`;
- a cross-label byte-identical duplicate;
- excluded by the image-level review (§6).

Recorded flags per type and image: `in_kb_v1`, `in_kb_v1_taxonomy`, `in_ufg_dev`, `in_all_ufg`, `type_in_hospi_pilot`, `previously_used_in_method_development`.

**Statistical unit: the capture folder** (one tool folder, `collection_group_id`). Physical instrument identity is not recorded (`entity_id` = null), so a folder may hold one or several instruments. pHash near-duplicate groups are not used as units:
- pHash ≤ 4 links 23,466 pairs from different labels, e.g. needle holders with bone plates. A flat single-colour background with one thin object dominates the hash.
- Six HOSPI-KB pHash candidates were reviewed by eye. All are different objects.

### 4.5 Manifests (`data/manifests/`, local)

- `hospi_inventory.jsonl`: every image with every protocol field.
- `hospi_label_mapping.jsonl`
- `hospi_g1.jsonl`, `hospi_g2.jsonl`, `hospi_g3_pool.jsonl`, `hospi_family_only.jsonl`, `hospi_excluded.jsonl`
- `hospi_inference_g12.jsonl` and `hospi_inference_smoke.jsonl`: label-free; only sample id, image path, view count, size and sha256.
- `hospi_freeze.json`: hashes of all inputs and outputs, mapping status, image-review state.

The image path contains the class name. The runner opens the file and never parses the path (a test enforces this).

## 5. Phase 1: any-view retrieval and the UFG-SIC view ablation

### 5.1 Interface (`src/surgir_bench/retrieval/views.py`)

A query is a set of M views, Q = {I_1, …, I_M}. Per-view type scores are summed in view order and divided by M. For M = 2 this is exactly the frozen expression `(a + b) / 2.0`.

| Retriever | Per-view score |
|---|---|
| R12b | `rotated_refs` (best of 4 reference rotations, then best reference per type) or `upright_refs` (0° references) |
| R13 | cosine to the mean type-text vector |
| R2 | best DINOv2 reference per type |
| R14 | RRF k = 60 of the R12b and R13 rankings |

View protocols:
- UFG topCam uses `rotated_refs`; UFG sideView uses `upright_refs`, as in the frozen code.
- **A HOSPI single image uses `rotated_refs`** (the topCam protocol), because its in-plane orientation is unknown. This was fixed before any HOSPI or single-view result.
- Images are decoded as stored (PIL, RGB, no EXIF transpose), like the frozen UFG loaders.

### 5.2 Regression gates (`scripts/run_view_ablation.py rank`)

All must hold before anything is written:
- Recomputed dual-view R12b, R13 and R14 rankings and stored scores are identical to the frozen confirmation rankings and to B13, B14 and B15 for all 516 records.
- Dual-view DINOv2 equals B12.
- Single-view R13 equals the stored top_text and side_text channels.
- The B12-B15 ranking files, the KB v1 hash and the FineG content hash are unchanged.

All 15 gates passed.

### 5.3 Conditions and evaluation

Conditions:
- V01-V09: {SigLIP2 I2I, SigLIP2 I2T, R14} × {TopCam, SideView, Dual}.
- D01-D03: DINOv2 R2 (supplementary).

Query features are the cached per-view test_v2 features; there is no re-encoding.

Metrics, reported for all 516 records and for the 394 unique pairs:
- L1 accuracy, L2 accuracy and L2 macro-F1;
- R@1, R@3, R@5, R@10, R@20 and MRR, at evaluation-type level (R@1 = L2 accuracy) and KB-type level;
- per-family accuracy.

Paired comparisons:
- dual vs each single view, per retriever;
- R14 vs I2I and vs I2T, per view.

Each comparison gets a duplicate-group and a class bootstrap (10,000 resamples, seed 0), an exact McNemar test on unique pairs, and Holm correction over all 12 comparisons.

This phase is exploratory: test_v2 is unblinded. Its results do not change the HOSPI rule.

## 6. Review gate (before formal HOSPI retrieval)

Formal Phase 2 retrieval runs only when both of these hold:
1. The user has reviewed the mapping, `label_mapping.yaml` says `status: approved`, the build was re-run, and `hospi_freeze.json` says `approved: true`.
2. One of the following:
   - The image-level review of the G1 + G2 frames is done: `reports/hospi_image_review.html` exports `configs/hospi_external/image_exclusions.json`. Frames that show an instrument of another type are excluded; several instruments of the folder's own type stay in.
   - The run is explicitly made on folder labels with `--folder-labels-only`. That choice is recorded in the run manifest.

A fixed-seed sample of 148 G1 + G2 frames was checked by eye (assistant, not an expert):

| Frame | Share |
|---|---|
| One instrument | 73.6% |
| Several instruments of the labelled type | 14.9% |
| Another instrument type visible | 11.5% |

The runner refuses an unapproved freeze, a changed manifest, or a changed mapping. `smoke` (8 label-free sample ids, the first by sample id) only checks loading, encoding, ranking and format. No accuracy is computed on it.

## 7. Phase 2: frozen-KB single-view retrieval

### 7.1 Methods (`scripts/run_hospi_retrieval.py`)

| ID | Method | Configuration |
|---|---|---|
| H01 | DINOv2 direct retrieval | frozen R2, single view |
| H02 | SigLIP2 I2I | frozen R12b, single view, `rotated_refs` |
| H03 | SigLIP2 I2T | frozen R13 type texts, single view |
| H04 | SurgIR-R | frozen R14 = RRF of H02 and H03, k = 60 |

All four methods use:
- the same images, the label-free manifest and a sha256 check of every file;
- the full 94-type space, with no G1/G2 or family information;
- frozen reference and text caches.

Query features are cached under keys that include every (sample id, sha256), the encoder configuration and the loader version. There are no VLM calls.

Device: Mac MPS or a server GPU (`--device`). Both models are on the Mac, and G1 + G2 are 3,324 images.

### 7.2 Evaluation (`scripts/eval_hospi_retrieval.py`, `src/surgir_bench/evaluation/hospi_eval.py`)

**Labels**
- L2: the top-1 KB type, scored as its bp1 evaluation type.
- L1: the HOSPI evaluator L1 of the predicted type.

**Metrics**
- R@1, R@3, R@5, R@10, R@20 and MRR. Evaluation-type level is main: a ranking is read as its evaluation types, with duplicates removed before counting. KB-type level is also reported.
- L1 and L2 accuracy, L1 and L2 macro-F1 (over the labels with support).

**Units:** all valid images; exact-deduplicated images; capture-folder macro average.

**Statistics**
- Primary comparisons on G1 + G2, L2 accuracy: H04 − H02, H04 − H03, H04 − H01.
- For each: capture-folder cluster bootstrap and class (canonical L2) cluster bootstrap (10,000 resamples, seed 0).
- Test: a two-sided sign-flip permutation test on the per-folder accuracy differences (exact for ≤ 20 folders, otherwise 100,000 Monte Carlo flips, seed 0). Holm over the three comparisons.
- The same comparisons within G1 and within G2 are secondary.
- G2 has 13 types in 22 folders and is read mainly descriptively. It is also split by previous pilot exposure of the type.
- R@5, R@20, MRR and macro-F1 differences are descriptive.

**Tables and pages**
- B (G1), C (G2), D (domains), E (KB coverage, Phase 0).
- Accuracy is on KB-covered images only; uncovered types are not scored in this phase, and their share is stated.
- Case categories:
  - I2I right / I2T wrong, and the reverse;
  - both channels wrong but R14 right;
  - a channel right but R14 wrong;
  - GT outside the R14 top 20;
  - same-L1 confusions.
- Counts go in the report. Examples go to a local page with HOSPI and manufacturer images. Failure explanations are hypotheses.

### 7.3 Stop conditions

Stop after Phase 2. A poor R14 result is reported as it is. Classes are not removed, HOSPI references are not added, and parameters are not changed.

## 8. Deviations from the task specification and why

1. **Module path.** The HOSPI adapter is in `src/surgir_bench/dataset/` (the repository's package) instead of `datasets/`.
2. **Type-level exposure.** The KB was not blind to HOSPI vocabulary:
   - KB v1's coverage audit read the HOSPI class-name list.
   - The KB taxonomy carries HOSPI spellings: `olliers`, `bonneys`, `BP handles`.
   - The 2026-11 pilot used one or two images of every answerable General Surgery class.

   "Novel" in G2 therefore means unseen in UFG-SIC, not unseen by the KB construction. Only the five orthopaedic G2 types were never used before (reported separately).
3. **Entity independence.** Only image-level independence can be shown. The capture folder is the statistical unit.
4. **Multi-instrument frames.** These are identified by folder and by the image-level review (pending), not by an automatic detector, because no model may define the ground truth.
5. **EXIF.** EXIF orientation is not applied, so the frozen loaders are kept. Under `rotated_refs`, I2I is invariant to 90° steps. DINOv2 and I2T see the stored orientation.

## 8a. Amendment 1: single-instrument frames only (post hoc, 2026-12-09)

**Decision and timing.** The project owner decided to exclude every G1 / G2 image that contains more than one instrument. The decision was made after the first formal run had been evaluated on folder labels (commit ebeb6bc). The original specification had already said "多器械混合图片暂不纳入". The first run used folder labels only because the frame-level review was not done.

**Criterion.** A frame is excluded if it shows more than one instrument, whole or partial, of any type. This includes several instruments of the folder's own type, so it is stricter than §6, which kept same-type frames. The ruler, background, hands, and the instrument's own cable or parts do not count.

**Procedure.**
- All 3,324 G1 + G2 frames were shuffled (`random.Random(20261209)`).
- They were shown on 111 sheets of 30 thumbnails (200 px). Each sheet carried only frame indices: no labels, folders or predictions.
- Reviewer: the assistant, not an expert.
- Intra-rater check: the earlier 148-frame sample agrees on all 148 frames (κ = 1.0).

**Result.** 1,139 frames excluded (34.3%), 2,185 kept. The list holds sample ids only: `configs/hospi_external/amendment_1_single_instrument.json`. It was committed before the subset was scored.

**Analysis.**
- The frozen rankings of the same run are re-scored without the excluded images (`eval_hospi_retrieval.py --exclude …`). There is no re-encoding and no change to any method. Every image is retrieved independently, so its ranking does not depend on the others.
- Same tables, statistics and units as §7.2.
- Both analyses are reported. On 2026-12-09, after both had been seen, the project owner designated the single-instrument analysis as the **primary** result. The pre-registered folder-label analysis is reported as a sensitivity analysis. All primary comparisons agree in direction and Holm significance between the two.
- The amendment is post hoc. It is defined by image content, not by retrieval outcome or class difficulty.

## 9. Commands (Mac, from `SurgIR_Bench/`)

Phase 0:

```bash
../.venv/bin/python scripts/audit_hospi_dataset.py
```

```bash
../.venv/bin/python scripts/build_hospi_taxonomy.py
```

```bash
../.venv/bin/python scripts/hospi_image_review_page.py
```

Phase 1:

```bash
../.venv/bin/python scripts/run_view_ablation.py rank
```

```bash
../.venv/bin/python scripts/run_view_ablation.py evaluate
```

Phase 2 smoke:

```bash
../.venv/bin/python scripts/run_hospi_retrieval.py smoke
```

Phase 2 formal run, after approval:

```bash
../.venv/bin/python scripts/run_hospi_retrieval.py run
```

```bash
../.venv/bin/python scripts/eval_hospi_retrieval.py
```

Primary result (amendment 1, single-instrument frames):

```bash
../.venv/bin/python scripts/eval_hospi_retrieval.py --exclude configs/hospi_external/amendment_1_single_instrument.json --report reports/hospi_frozen_kb_retrieval --cases reports/hospi_frozen_kb_cases.html
```

Sensitivity analysis (folder labels):

```bash
../.venv/bin/python scripts/eval_hospi_retrieval.py --report reports/hospi_frozen_kb_retrieval_folder_labels --cases reports/hospi_frozen_kb_cases_folder_labels.html
```
