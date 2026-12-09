# HOSPI-Tools external validation, phases 0-2: results

Protocol: `docs/hospi_external_validation_protocol.md`. Mapping rules and review decisions: `docs/hospi_taxonomy_mapping_rules.md`.

Full local reports (not in Git):
- `reports/hospi_phase0_*`
- `reports/ufgsic_single_view_ablation.{md,json}`
- `reports/hospi_frozen_kb_retrieval.{md,json,csv}` and `reports/hospi_frozen_kb_cases.html`: primary, single-instrument frames. The case page embeds HOSPI and manufacturer images.
- `reports/hospi_frozen_kb_retrieval_folder_labels.{md,json,csv}` and `reports/hospi_frozen_kb_cases_folder_labels.html`: sensitivity analysis.

**Status, 2026-12-09: phases 0-2 complete; the study stops here.**
- **Phase 0:** complete. The mapping was approved by the project owner (all 19 review items as proposed) and committed (5ffeff6) before any HOSPI retrieval call.
- **Phase 1:** complete.
- **Phase 2:** one formal run of H01-H04 on G1 + G2.
  - **Primary analysis:** single-instrument frames (2,185 images; amendment 1, designated primary by the project owner after both analyses had been seen).
  - **Sensitivity analysis:** the pre-registered folder-label analysis (3,324 images).

## Phase 0: data, taxonomy, leakage

### Files (complete scan)

| Domain | Directories | Raw label folders | Images | Valid | Unique |
|---|---|---|---|---|---|
| General Surgery | 40 | 39 | 3,939 | 3,939 | 3,939 |
| Orthopaedics | 397 | 364 | 20,985 | 20,985 | 20,928 |
| Total | 438 (incl. root) | 403 | 24,924 | 24,924 | 24,867 |

Notes on the files:
- **Tree:** 406 leaf folders; 4 empty leaf folders.
- **Untyped images:** 62 images sit above the tool level (`General_Major`); they are instrument bundles with no tool label.
- **Format and decoding:** all files are JPEG, 600×400 or 600×900; none is corrupt.
- **EXIF:** 5,646 images carry an EXIF rotation tag (6 or 8).
- **File names:** 685 are `IMG_<n>`; the rest are `<label><n>`.

### Canonical labels and groups

| Domain | L1 (G1-G3) | L2 (G1-G3) | Images (G1-G3) |
|---|---|---|---|
| General Surgery | 8 | 26 | 3,682 |
| Orthopaedics | 15 | 28 | 6,457 |

| Group | Folders | L1 | L2 | Images | Unique | General Surgery / Orthopaedics images |
|---|---|---|---|---|---|---|
| G1 shared types | 15 | 5 | 10 | 1,654 | 1,654 | 1,621 / 33 |
| G2 novel types (KB-covered, not in dev_v2) | 22 | 8 | 13 | 1,670 | 1,670 | 1,094 / 576 |
| G3 pool (no KB v1 retrieval type) | 118 | 15 | 31 | 6,815 | 6,815 | 967 / 5,848 |
| G4 family only | 9 | 4 | - | 585 | 585 | 131 / 454 |
| Excluded | 270 | - | - | 14,200 | 14,143 | 126 / 14,074 |

The capture folder is the statistical unit (§4.4 of the protocol). G1 + G2 hold 37 folders.

What Excluded contains:
- **Out of scope:** 13,790 images, i.e. 239 folders of implants, fixation components, attachments, sets, trays and a document folder.
- **Ambiguous:** 252 images.
- **Label conflicts:** 108 byte-identical images filed under two labels.
- **Previously exposed:** 50 pilot images.

The 9 G1 General Surgery types:
- Allis
- Babcock (2 sizes)
- Crile
- DeBakey dissector
- curved Mayo scissors
- Mayo needle holder (→ Mayo-Hegar)
- Metzenbaum (2 sizes)
- scalpel handle (No. 3 / 4 / 7)
- sponge forceps

G1 has one orthopaedic type: the Backhaus towel clip of the spinal set.

The 8 G2 General Surgery types:
- Balfour
- Bonney (toothed / non-toothed)
- DeBakey needle holder
- Deaver (3 sizes)
- Gillies
- Lahey
- Langenbeck
- microvascular needle holder

The 5 G2 orthopaedic types:
- Hohmann (3 folders)
- periosteal elevator (2)
- bone holding / reduction forceps (2)
- skin / sharp hook (2)
- wire cutter (1)

No single class or set dominates G1 + G2. The largest L2 is the microvascular needle holder (280 images, 8.4%). G1 + G2 is 82% General Surgery. Orthopaedics is dominated by implants.

### KB v1 coverage

Eligible = single instruments with a reliable L2.

| Domain | Eligible L2 types | KB-covered types | Type coverage | Image coverage |
|---|---|---|---|---|
| General Surgery | 26 | 17 | 65.4% | 73.7% |
| Orthopaedics | 28 | 6 | 21.4% | 9.4% |
| Total | 54 | 23 | 42.6% | 32.8% |

Excluded from the eligible count: 585 G4 images with an unresolved L2. Counting them in the denominator gives an image coverage of 31.0%.

Largest uncovered (G3) types:
- drill bit (1,182 images)
- drill guide / sleeve (1,171)
- screwdriver (727)
- depth gauge (499)
- wrench / spanner (314)
- impactor (253)
- plate bending iron (190)
- bone tap (184)
- cobra retractor (171)
- countersink (152)

Uncovered General Surgery types:
- Ollier (153)
- ball-and-socket towel clamp (151)
- Littlewood (145)
- Mayo artery forceps (142)
- Roberts artery forceps (136)
- Watson-Cheyne (93)
- Morris (88)
- St Mark's (38)
- electrosurgical pencil (21)

### Leakage and previous exposure

| Comparison | Images | Exact sha256 | pHash ≤ 4 candidates |
|---|---|---|---|
| KB v1 image store | 1,720 | 0 | 2 (reviewed: different objects) |
| Other KB data (v2/v3 sources, raw) | 1,615 | 0 | 4 (reviewed: different objects) |
| 373 FineG / R14 references | 373 | 0 | 0 |
| UFG-SIC | 2,683 | 0 | 0 |

**Image level.** No HOSPI image is in the KB, the references or UFG-SIC. The 2026-11-26 DINOv2 retrieval pilot used 50 General Surgery images from 30 folders as queries and looked at them by eye. They are excluded as `previously_exposed`.

**Type and vocabulary level.** The KB was not blind to HOSPI:
- KB v1's coverage audit read the HOSPI class-name list (`../data/audit_inputs/hospi_tools_structure.txt`, `../reports/audit/hospi_tools_coverage.*`).
- The KB taxonomy carries HOSPI-style spellings.
- Every General Surgery G1 and G2 type was exercised by the pilot. That is all 17 General Surgery KB-covered types.

So G2 is "unseen in UFG-SIC", not "never seen". The five orthopaedic G2 types (576 images) are the only KB-covered types never used before. Phase 2 reports them separately.

**Entity level.** Physical instrument identity is not recorded, so entity-level independence cannot be shown.

**Duplicates.**
- 57 exact-duplicate groups: 54 pairs across different orthopaedic labels, all label conflicts, and 3 within a folder.
- pHash ≤ 4 links 23,466 pairs across labels. The background dominates the hash, so these are not used as units.

### Frames with several instruments

Fixed-seed visual sample of 148 G1 + G2 frames (assistant check):

| Frame | Share |
|---|---|
| One instrument | 73.6% |
| Several instruments of the labelled type | 14.9% |
| Another instrument type visible | 11.5% |

Mixed frames by domain: 13 of 104 in General Surgery, 4 of 44 in Orthopaedics. The full review of all 3,324 G1 + G2 frames (amendment 1) later found 1,139 frames (34.3%) with more than one instrument. Those frames are excluded from the primary Phase 2 analysis.

## Phase 1: UFG-SIC view ablation (test_v2, 516 records; exploratory)

**Regression.** All 15 gates passed. The any-view interface reproduces the frozen dual-view rankings and stored scores exactly:

| Arm | R@1 | R@5 | R@20 | MRR |
|---|---|---|---|---|
| R12b | 19.0 | 51.2 | 91.5 | 0.343 |
| R13 | 18.2 | 57.8 | 82.4 | 0.363 |
| R14 | 30.8 | 68.4 | 97.5 | 0.476 |
| DINOv2 R2 | 8.7 | 39.0 | 82.0 | 0.237 |

The single-view R13 equals the stored per-view channels. The KB hash is unchanged.

| Method | View | L1 Acc | L2 Acc | L2 Macro-F1 | R@5 | R@20 | MRR |
|---|---|---|---|---|---|---|---|
| SigLIP2 I2I | TopCam | 65.7 | 20.5 | 14.3 | 62.2 | 94.4 | 0.388 |
| SigLIP2 I2I | SideView | 27.9 | 3.3 | 2.1 | 16.3 | 58.5 | 0.123 |
| SigLIP2 I2I | Dual | 61.8 | 19.0 | 11.5 | 51.2 | 91.5 | 0.343 |
| SigLIP2 I2T | TopCam | 85.5 | 21.5 | 22.4 | 62.4 | 88.6 | 0.397 |
| SigLIP2 I2T | SideView | 27.7 | 7.9 | 4.8 | 25.0 | 61.6 | 0.183 |
| SigLIP2 I2T | Dual | 71.3 | 18.2 | 15.9 | 57.8 | 82.4 | 0.363 |
| R14 | TopCam | 80.4 | 36.4 | 23.9 | 76.0 | 97.9 | 0.539 |
| R14 | SideView | 31.6 | 5.2 | 4.5 | 29.8 | 71.9 | 0.190 |
| R14 | Dual | 77.1 | 30.8 | 23.8 | 68.4 | 97.5 | 0.476 |

Paired L2 comparisons. Holm correction is over the 12 comparisons; CI = duplicate-group 95% interval.

| Comparison | Δ L2 | 95% CI | Holm p | Note |
|---|---|---|---|---|
| R14 dual − TopCam | −5.6 | [−10.9, −0.4] | 0.017 | class interval [−15.2, +3.1] |
| I2I dual − TopCam | −1.6 | | 0.31 | |
| I2T dual − TopCam | −3.3 | | 0.067 | |
| Dual − SideView: I2I | +15.7 | | < 1e-16 | |
| Dual − SideView: I2T | +10.3 | | < 1e-9 | |
| Dual − SideView: R14 | +25.6 | | < 1e-26 | |
| TopCam R14 − I2I | +15.9 | | 1e-14 | |
| TopCam R14 − I2T | +14.9 | | 5e-7 | |
| SideView R14 − I2I | +1.9 | | 0.21 | |
| SideView R14 − I2T | −2.7 | | 0.21 | |
| Dual R14 − I2I | +11.8 | | | historical B15 − B13 |
| Dual R14 − I2T | +12.6 | | | historical B15 − B14 |

Reading (exploratory; test_v2 is unblinded):
- **Single TopCam vs dual.** A single TopCam image loses nothing against the frozen dual-view query. It is numerically better: R14 +5.6 L2 and +7.6 R@5. Mean fusion with the SideView pulls the dual result down.
- **SideView alone.** It is far weaker for every retriever (R14 L2 5.2%).
- **Fusion gain.** The image-text gain of R14 holds for single TopCam queries (+15.9 over I2I, +14.9 over I2T). It disappears for SideView-only queries.
- **By family.** Needle holders depend on the dual query (R14: 79.2% dual vs 68.8% TopCam). Scissors, retractors and clamps are better with TopCam only.

The HOSPI single-view rule was fixed before these results and was not changed.

## Phase 2: frozen-KB single-view retrieval on HOSPI

### Analysis sets

**Primary analysis: single-instrument frames.** These are 2,185 G1 + G2 images: G1 1,010, G2 1,175; General Surgery 1,626, Orthopaedics 559. Every frame that shows more than one instrument is excluded: 1,139 of 3,324 (34.3%), found by a blind review (protocol §8a).
- **Labelled post hoc.** The project owner chose the exclusion after the folder-label analysis, and designated this set as primary on 2026-12-09 after both analyses had been seen.
- **Pre-committed list.** The exclusion list was committed (f026d9d) before this set was scored.
- **Criterion.** The criterion is image content, not retrieval outcome. The original specification already excluded mixed multi-instrument images.

**Sensitivity analysis: folder labels.** The pre-registered analysis of all 3,324 G1 + G2 images, summarised at the end of this section.

### The run

- **Scope:** one formal run of H01-H04 after the approved freeze (5ffeff6), all 94 KB types as candidates.
- **Hardware:** Apple MPS, 257 s of encoding.
- **Inputs:** a label-free manifest; every image checked against its sha256; no VLM.
- **Scoring:** both analysis sets are scored from the same frozen rankings. Each image is retrieved independently, so its ranking does not depend on which other images are kept.

Checks:
- An independent re-scoring from the raw rankings reproduces every top-1 accuracy.
- An independent RRF recomputation reproduces every H04 top 5.

Reading the tables:
- **L2 accuracy** = R@1 at evaluation-type level.
- **Macro-F1** is over the GT types with support.
- **Folder-macro** = mean accuracy over capture folders: 15 in G1, 22 in G2, 37 in G1 + G2.
- **Statistical unit:** the capture folder, because physical instrument identity is unknown.

### Table B: G1, shared types (10 types)

| Method | n | L1 Acc | L2 Acc | L2 Macro-F1 | R@5 | R@20 | MRR | Folder-macro L2 |
|---|---|---|---|---|---|---|---|---|
| DINOv2 | 1,010 | 43.4 | 9.6 | 13.1 | 43.3 | 92.9 | 0.262 | 9.4 |
| SigLIP2 I2I | 1,010 | 67.2 | 35.0 | 25.4 | 74.9 | 90.4 | 0.513 | 30.7 |
| SigLIP2 I2T | 1,010 | 95.2 | 51.8 | 44.9 | 85.1 | 98.0 | 0.665 | 51.3 |
| SurgIR-R (R14) | 1,010 | 85.8 | 55.1 | 48.8 | 83.5 | 98.5 | 0.684 | 50.8 |

### Table C: G2, novel types (13 types)

| Method | n | L1 Acc | L2 Acc | L2 Macro-F1 | R@5 | R@20 | MRR | Folder-macro L2 |
|---|---|---|---|---|---|---|---|---|
| DINOv2 | 1,175 | 38.6 | 11.2 | 13.0 | 32.3 | 70.8 | 0.232 | 13.2 |
| SigLIP2 I2I | 1,175 | 39.1 | 3.4 | 5.6 | 23.3 | 58.9 | 0.145 | 4.2 |
| SigLIP2 I2T | 1,175 | 59.9 | 18.8 | 28.0 | 57.3 | 90.3 | 0.359 | 19.7 |
| SurgIR-R (R14) | 1,175 | 58.2 | 9.9 | 13.0 | 42.6 | 86.7 | 0.278 | 11.3 |

The G2 types split by earlier exposure:

| G2 subset | SurgIR-R L2 | SigLIP2 I2T L2 | SurgIR-R R@20 |
|---|---|---|---|
| 8 General Surgery types, seen in the 2026-11 pilot | 8.2 | 19.6 | 83.9 |
| 5 orthopaedic types, never used before | 11.9 | 17.9 | 90.1 |

### G1 + G2 (primary population, 23 types)

| Method | n | L1 Acc | L2 Acc | L2 Macro-F1 | R@5 | R@20 | MRR | Folder-macro L2 |
|---|---|---|---|---|---|---|---|---|
| DINOv2 | 2,185 | 40.8 | 10.5 | 11.9 | 37.3 | 81.0 | 0.246 | 11.7 |
| SigLIP2 I2I | 2,185 | 52.1 | 18.0 | 11.7 | 47.1 | 73.5 | 0.315 | 14.9 |
| SigLIP2 I2T | 2,185 | 76.2 | 34.1 | 33.0 | 70.2 | 93.9 | 0.501 | 32.5 |
| SurgIR-R (R14) | 2,185 | 71.0 | 30.8 | 25.1 | 61.5 | 92.2 | 0.465 | 27.3 |

### Table D: by domain (G1 + G2)

| Method | General Surgery L2 | Orthopaedics L2 | General Surgery R@5 | Orthopaedics R@5 |
|---|---|---|---|---|
| DINOv2 | 12.5 | 4.5 | 37.5 | 37.0 |
| SigLIP2 I2I | 23.7 | 1.4 | 53.8 | 27.9 |
| SigLIP2 I2T | 39.9 | 17.2 | 74.2 | 58.3 |
| SurgIR-R (R14) | 37.5 | 11.4 | 66.2 | 47.8 |

General Surgery has 1,626 images and Orthopaedics 559.

### Table E: KB coverage of the dataset

| Domain | Eligible L2 types | KB-covered types | Type coverage | Image coverage |
|---|---|---|---|---|
| General Surgery | 26 | 17 | 65.4% | 73.7% |
| Orthopaedics | 28 | 6 | 21.4% | 9.4% |
| Total | 54 | 23 | 42.6% | 32.8% |

Coverage is counted on all valid single-instrument-folder images (G1-G3, Phase 0). The multi-instrument frame review covered G1 + G2 only, because the uncovered G3 pool was not scored.

The accuracies in Tables B-D cover only KB-covered types. 67.2% of the eligible images belong to G3 types that KB v1 does not cover, and they are not scored here.

### Paired comparisons (L2 accuracy, primary analysis)

Method:
- **Intervals:** capture-folder and class cluster bootstrap, 10,000 resamples, seed 0.
- **Test:** sign-flip test on the per-folder differences.
- **Correction:** Holm over the three comparisons of each population.

| Population | Comparison | Δ L2 | 95% CI folder | 95% CI class | Folders | Sign-flip p | Holm p | Δ R@5 | Δ R@20 | Δ MRR |
|---|---|---|---|---|---|---|---|---|---|---|
| G1+G2 (primary) | SurgIR-R − SigLIP2 I2I | +12.8 | [+2.5, +24.1] | [+1.2, +26.3] | 37 | 0.009 | 0.027 | +14.4 | +18.7 | +0.151 |
| G1+G2 (primary) | SurgIR-R − SigLIP2 I2T | -3.2 | [-14.5, +7.2] | [-17.2, +9.8] | 37 | 0.408 | 0.408 | -8.6 | -1.7 | -0.035 |
| G1+G2 (primary) | SurgIR-R − DINOv2 | +20.3 | [+7.6, +33.0] | [+5.1, +36.8] | 37 | 0.012 | 0.027 | +24.2 | +11.2 | +0.219 |
| G1 (secondary) | SurgIR-R − SigLIP2 I2I | +20.2 | [-0.2, +42.6] | [-3.5, +45.3] | 15 | 0.067 | 0.135 | +8.6 | +8.1 | +0.172 |
| G1 (secondary) | SurgIR-R − SigLIP2 I2T | +3.4 | [-18.1, +22.1] | [-24.3, +30.9] | 15 | 0.974 | 0.974 | -1.7 | +0.5 | +0.019 |
| G1 (secondary) | SurgIR-R − DINOv2 | +45.5 | [+27.0, +62.0] | [+24.0, +66.2] | 15 | 0.001 | 0.004 | +40.2 | +5.6 | +0.422 |
| G2 (secondary) | SurgIR-R − SigLIP2 I2I | +6.5 | [+0.9, +14.1] | [+0.1, +15.6] | 22 | 0.051 | 0.154 | +19.3 | +27.8 | +0.133 |
| G2 (secondary) | SurgIR-R − SigLIP2 I2T | -8.9 | [-19.8, +0.0] | [-21.8, -0.1] | 22 | 0.158 | 0.315 | -14.6 | -3.6 | -0.082 |
| G2 (secondary) | SurgIR-R − DINOv2 | -1.4 | [-10.6, +8.2] | [-13.1, +11.0] | 22 | 0.716 | 0.716 | +10.4 | +15.9 | +0.045 |

### Per type (primary analysis; L2 accuracy %)

| L2 type | Group | Domain | Images | DINOv2 | SigLIP2 I2I | SigLIP2 I2T | SurgIR-R | SurgIR-R R@5 |
|---|---|---|---|---|---|---|---|---|
| Metzenbaum Dissecting Scissors | G1 | GS | 167 | 6 | 1 | 56 | 26 | 99 |
| Babcock Tissue Forceps | G1 | GS | 160 | 6 | 82 | 69 | 89 | 100 |
| Mayo-Hegar Needle Holder | G1 | GS | 147 | 15 | 0 | 66 | 83 | 100 |
| Scalpel Handle | G1 | GS | 136 | 1 | 0 | 91 | 15 | 38 |
| Mayo Dissecting Scissors | G1 | GS | 101 | 9 | 99 | 58 | 82 | 100 |
| Sponge Holding Forceps | G1 | GS | 86 | 1 | 0 | 0 | 0 | 8 |
| Crile Hemostatic Forceps | G1 | GS | 78 | 33 | 100 | 1 | 55 | 100 |
| Allis Tissue Forceps | G1 | GS | 70 | 1 | 0 | 47 | 86 | 97 |
| DeBakey Atraumatic Tissue Forceps | G1 | GS | 43 | 40 | 98 | 12 | 100 | 100 |
| Backhaus Towel Clamp | G1 | Ortho | 22 | 0 | 0 | 0 | 0 | 100 |
| Hohmann Retractor | G2 | Ortho | 155 | 5 | 1 | 0 | 5 | 50 |
| Micro / Microvascular Needle Holder | G2 | GS | 143 | 0 | 0 | 5 | 0 | 1 |
| Periosteal Elevator / Raspatory | G2 | Ortho | 138 | 0 | 0 | 0 | 0 | 3 |
| Deaver Retractor | G2 | GS | 127 | 66 | 14 | 30 | 29 | 100 |
| Bone Holding / Reduction Forceps | G2 | Ortho | 116 | 1 | 0 | 54 | 45 | 95 |
| Bonney Tissue Forceps | G2 | GS | 94 | 15 | 0 | 0 | 0 | 65 |
| Skin / Sharp Hook | G2 | Ortho | 74 | 0 | 0 | 3 | 0 | 0 |
| Lahey Forceps | G2 | GS | 72 | 0 | 0 | 49 | 0 | 10 |
| DeBakey Needle Holder | G2 | GS | 62 | 0 | 0 | 6 | 0 | 0 |
| Gillies Tissue Forceps | G2 | GS | 59 | 0 | 0 | 0 | 0 | 0 |
| Wire Cutter / Pliers | G2 | Ortho | 54 | 31 | 11 | 57 | 9 | 100 |
| Balfour Abdominal Retractor | G2 | GS | 41 | 0 | 0 | 100 | 0 | 44 |
| Langenbeck Retractor | G2 | GS | 40 | 22 | 35 | 0 | 38 | 82 |

### Sensitivity analysis: folder labels (pre-registered, all 3,324 G1 + G2 images)

L2 accuracy and R@5, primary / folder labels:

| Method | G1 + G2: primary / folder labels | G1 | G2 | R@5 (G1 + G2) |
|---|---|---|---|---|
| DINOv2 | 10.5 / 10.0 | 9.6 / 10.5 | 11.2 / 9.5 | 37.3 / 34.5 |
| SigLIP2 I2I | 18.0 / 17.4 | 35.0 / 31.9 | 3.4 / 3.1 | 47.1 / 43.9 |
| SigLIP2 I2T | 34.1 / 30.1 | 51.8 / 45.0 | 18.8 / 15.3 | 70.2 / 67.1 |
| SurgIR-R (R14) | 30.8 / 27.2 | 55.1 / 46.7 | 9.9 / 7.8 | 61.5 / 56.9 |

| Comparison (G1 + G2) | Primary Δ (Holm p) | Folder labels Δ (Holm p) |
|---|---|---|
| SurgIR-R − SigLIP2 I2I | +12.8 (0.027) | +9.7 (0.048) |
| SurgIR-R − SigLIP2 I2T | -3.2 (0.408) | -2.9 (0.490) |
| SurgIR-R − DINOv2 | +20.3 (0.027) | +17.1 (0.048) |

Excluding multi-instrument frames raises every method by 0.5-4 points, the text channel and SurgIR-R most. No conclusion changes: the direction and Holm significance of all three primary comparisons are the same.

### Findings (RQ1-RQ3, primary analysis)

**RQ1: does the KB transfer to HOSPI single images?** Partly.
- On G1 (types used in UFG-SIC development), SurgIR-R reaches 55.1% L2 and 83.5% R@5. That is higher than on UFG-SIC test_v2 (30.8% dual view, 36.4% TopCam). The type mix differs, so this is not a like-for-like comparison.
- On G2 it reaches 9.9% L2. The correct type is in the top 20 for 86.7% of the images, but rarely first.
- On orthopaedics, L2 is 11.4%.

**RQ2: does image-text complementarity hold across datasets?** Only against image retrieval.
- SurgIR-R beats SigLIP2 I2I by +12.8 (Holm p 0.027; both intervals exclude 0) and DINOv2 by +20.3 (Holm p 0.027).
- It does not beat SigLIP2 I2T: −3.2 overall (Holm p 0.41) and −8.9 on G2 (Holm p 0.32). The text channel alone is the numerically best method on HOSPI (34.1% overall, 18.8% on G2).
- Fusion with the image channel rescues 119 images that both channels miss. It loses 406 images that one channel had right.
- Clear losses: scalpel handle (I2T 91% → SurgIR-R 15%), Balfour (100% → 0%), Lahey (49% → 0%).
- Clear gains: Mayo-Hegar (66% → 83%), Allis (47% → 86%), DeBakey forceps (12% → 100%).

On UFG-SIC, R14 beat both channels (Phase 1). On HOSPI that advantage holds against image retrieval only.

**RQ3: are types outside UFG-SIC development recognised?** Weakly.
- G2 SurgIR-R reaches 9.9% L2, I2T 18.8%.
- The 5 orthopaedic types that no earlier step had used reach 11.9% (I2T 17.9%, R@20 90.1%).
- Only 2 of the 13 G2 types exceed 30% top-1 with SurgIR-R: bone holding forceps 45% and Langenbeck 38%. Deaver is at 29%.
- SurgIR-R is at 0-5% on 9 of the 13 G2 types.
- Six G2 types stay at or below 6% for every method: microvascular needle holder, Gillies, periosteal elevator, sharp hook, DeBakey needle holder, Hohmann.

### Domain gap and class interference (descriptive; explanations are hypotheses)

**Image retrieval collapses onto a few reference types.**
- 74.7% of all SigLIP2 I2I top-1 predictions fall on 5 KB types. The Crile references alone take 32.8%.
- Its accuracy is high only where the hub type is the GT: Crile 100%, Mayo scissors 99%, DeBakey forceps 98%.
- Text retrieval spreads its top-1 over 53 types.
- Likely cause (hypothesis): HOSPI frames show a small instrument on cloth with a ruler, in a 600×400 photo. The references are tight crops or drawings on white.

**Same-family confusion dominates the errors.**
- 878 of the 1,512 SurgIR-R errors (58%) keep the correct L1.
- Largest confusions: Metzenbaum Dissecting Scissors → Mayo Dissecting Scissors (107); Periosteal Elevator / Raspatory → Graefe Strabismus (Muscle) Hook (96); Bonney Tissue Forceps → DeBakey Atraumatic Tissue Forceps (91); Hohmann Retractor → Bone Lever (76); Micro / Microvascular Needle Holder → Mayo-Hegar Needle Holder (75); Deaver Retractor → Hohmann Retractor (66).

**Design variation inside one KB type.** The KB periosteal-elevator references are broad raspatories, while the HOSPI elevators are narrow and curved (visual check).

**Per-type results are nearly all-or-nothing.** The effective sample is the 23 types and 37 folders, not 2,185 independent images. Hence the wide class intervals.

### Limitations

- **Post-hoc primary set.** The single-instrument set was designated primary after both analyses were known. The conclusions are the same in both. Its review was blind to labels and predictions, but it was done by the assistant, not an expert.
- **Type-level exposure.** The KB vocabulary was built with the HOSPI class list known. The pilot had seen every General Surgery G1 / G2 type.
- **Independence.** Physical instrument identity is unknown, so independence is shown only at image level and the folder is the unit.
- **One run, nothing tuned.** One frozen configuration was run once.
- **Partial coverage.** Accuracy covers KB-covered types only, 32.8% of the eligible images.
