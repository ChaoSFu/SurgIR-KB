# HOSPI-Tools external validation, phases 0-2: results

Protocol: `docs/hospi_external_validation_protocol.md`. Mapping rules and review decisions: `docs/hospi_taxonomy_mapping_rules.md`.

Full local reports (not in Git):
- `reports/hospi_phase0_*`
- `reports/ufgsic_single_view_ablation.{md,json}`
- `reports/hospi_frozen_kb_retrieval.{md,json,csv}`
- `reports/hospi_frozen_kb_cases.html` (embeds HOSPI and manufacturer images)
- `reports/hospi_frozen_kb_retrieval_single_instrument.{md,json,csv}` and `_cases.html` (amendment 1)

**Status, 2026-12-09: phases 0-2 complete; the study stops here.**
- **Phase 0:** complete. The mapping was approved by the project owner (all 19 review items as proposed) and committed (5ffeff6) before any HOSPI retrieval call.
- **Phase 1:** complete.
- **Phase 2:** one formal run of H01-H04 on G1 + G2, evaluated twice on the same frozen rankings:
  - on folder labels (pre-registered);
  - on single-instrument frames only (amendment 1, post hoc, owner's decision; 2,185 of 3,324 images).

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

Mixed frames by domain: 13 of 104 in General Surgery, 4 of 44 in Orthopaedics. The image-level review is part of the gate.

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

### The run

Run details:
- **Scope:** one formal run on the 3,324 G1 + G2 images, all 94 KB types as candidates.
- **Hardware:** Apple MPS, 257 s of encoding in total.
- **Inputs:** the run read only the label-free manifest. Every image was checked against its sha256. There were no VLM calls.
- **Labels:** folder labels (`--folder-labels-only`).

Checks:
- An independent re-scoring from the raw rankings and manifests reproduces every top-1 accuracy.
- An independent RRF recomputation reproduces every H04 top 5 (0 of 3,324 differ).
- Exact de-duplication changes nothing: G1 + G2 has no duplicate images.

Reading the tables:
- **L2 accuracy** = R@1 at evaluation-type level.
- **Macro-F1** is over the 10 G1, 13 G2 or 23 G1 + G2 types.
- **Folder-macro** = mean accuracy over capture folders (number of folders in brackets).

### Table B: G1, shared types (10 types, 1,654 images, 15 folders)

| Method | L1 Acc | L2 Acc | Macro-F1 | R@5 | R@20 | MRR | Folder-macro L2 |
|---|---|---|---|---|---|---|---|
| DINOv2 (H01) | 46.3 | 10.5 | 14.4 | 42.4 | 92.2 | 0.268 | 10.5 |
| SigLIP2 I2I (H02) | 66.9 | 31.9 | 21.4 | 70.1 | 86.6 | 0.473 | 30.1 |
| SigLIP2 I2T (H03) | 91.7 | 45.0 | 40.4 | 81.3 | 98.1 | 0.603 | 45.2 |
| SurgIR-R (H04) | 81.7 | 46.7 | 40.7 | 79.2 | 96.6 | 0.615 | 45.3 |

### Table C: G2, novel types (13 types, 1,670 images, 22 folders)

| Method | L1 Acc | L2 Acc | Macro-F1 | R@5 | R@20 | MRR | Folder-macro L2 |
|---|---|---|---|---|---|---|---|
| DINOv2 | 36.4 | 9.5 | 13.2 | 26.6 | 65.9 | 0.201 | 13.6 |
| SigLIP2 I2I | 44.3 | 3.1 | 6.2 | 17.8 | 53.4 | 0.124 | 5.0 |
| SigLIP2 I2T | 58.1 | 15.3 | 27.7 | 53.1 | 86.9 | 0.321 | 19.0 |
| SurgIR-R | 60.3 | 7.8 | 13.6 | 34.7 | 81.9 | 0.234 | 11.8 |

The G2 types split by earlier exposure:

| G2 subset | Images | Folders | SurgIR-R L2 | SigLIP2 I2T L2 | SurgIR-R R@20 |
|---|---|---|---|---|---|
| 8 General Surgery types (seen in the 2026-11 pilot) | 1,094 | 12 | 6.1 | 14.5 | 78.0 |
| 5 orthopaedic types (never used before) | 576 | 10 | 11.1 | 16.7 | 89.4 |

### G1 + G2 (primary population, 23 types)

| Method | L1 Acc | L2 Acc | Macro-F1 | R@5 | R@20 | MRR | Folder-macro L2 |
|---|---|---|---|---|---|---|---|
| DINOv2 | 41.3 | 10.0 | 12.5 | 34.5 | 79.0 | 0.234 | 12.4 |
| SigLIP2 I2I | 55.5 | 17.4 | 11.0 | 43.9 | 69.9 | 0.298 | 15.1 |
| SigLIP2 I2T | 74.8 | 30.1 | 30.9 | 67.1 | 92.5 | 0.461 | 29.6 |
| SurgIR-R | 70.9 | 27.2 | 22.4 | 56.9 | 89.2 | 0.424 | 25.4 |

### Table D: by domain (G1 + G2)

| Method | General Surgery L2 | Orthopaedics L2 | General Surgery R@5 | Orthopaedics R@5 |
|---|---|---|---|---|
| DINOv2 | 11.3 | 4.4 | 34.4 | 35.0 |
| SigLIP2 I2I | 21.0 | 1.3 | 48.0 | 25.6 |
| SigLIP2 I2T | 33.3 | 15.8 | 69.2 | 58.0 |
| SurgIR-R | 30.9 | 10.5 | 59.7 | 44.0 |

General Surgery has 2,715 images and Orthopaedics 609.

### Table E: KB coverage

| Domain | Eligible L2 types | KB-covered | Type coverage | Image coverage |
|---|---|---|---|---|
| General Surgery | 26 | 17 | 65.4% | 73.7% |
| Orthopaedics | 28 | 6 | 21.4% | 9.4% |
| Total | 54 | 23 | 42.6% | 32.8% |

All accuracies above are on the KB-covered images only. 67.2% of the eligible single-instrument images (the G3 pool) belong to types without KB v1 references and were not scored.

### Paired comparisons (L2 accuracy)

Method:
- **Intervals:** capture-folder and class cluster bootstrap, 10,000 resamples.
- **Test:** sign-flip test on the 37 (G1 + G2), 15 (G1) or 22 (G2) folder differences.
- **Correction:** Holm over the three comparisons of each population.

| Population | Comparison | Δ | 95% CI folder | 95% CI class | Holm p |
|---|---|---|---|---|---|
| G1 + G2 (primary) | SurgIR-R − I2I | +9.7 | [+0.3, +19.9] | [−1.2, +21.6] | 0.048 |
| G1 + G2 (primary) | SurgIR-R − I2T | −2.9 | [−14.2, +7.6] | [−18.0, +10.7] | 0.49 |
| G1 + G2 (primary) | SurgIR-R − DINOv2 | +17.1 | [+5.8, +28.8] | [+3.6, +31.9] | 0.048 |
| G1 | SurgIR-R − I2I | +14.8 | [−4.1, +34.5] | [−6.9, +37.3] | 0.21 |
| G1 | SurgIR-R − I2T | +1.7 | [−20.7, +20.6] | [−26.1, +29.2] | 1.0 |
| G1 | SurgIR-R − DINOv2 | +36.2 | [+18.7, +53.4] | [+15.7, +57.9] | 0.006 |
| G2 | SurgIR-R − I2I | +4.7 | [+0.7, +10.8] | [+0.1, +12.6] | 0.15 |
| G2 | SurgIR-R − I2T | −7.4 | [−17.7, +0.8] | [−19.3, +0.6] | 0.54 |
| G2 | SurgIR-R − DINOv2 | −1.7 | [−8.8, +5.3] | [−10.3, +7.8] | 0.73 |

### Per type (L2 accuracy %, all images)

| L2 | Group | Images | DINOv2 | I2I | I2T | SurgIR-R | SurgIR-R R@5 |
|---|---|---|---|---|---|---|---|
| Scalpel Handle | G1 | 268 | 1 | 0 | 79 | 9 | 26 |
| Metzenbaum Dissecting Scissors | G1 | 264 | 11 | 0 | 47 | 18 | 95 |
| Babcock Tissue Forceps | G1 | 235 | 4 | 77 | 67 | 87 | 100 |
| Mayo-Hegar Needle Holder | G1 | 217 | 13 | 0 | 47 | 78 | 97 |
| Mayo Dissecting Scissors | G1 | 164 | 28 | 99 | 59 | 85 | 100 |
| Sponge Holding Forceps | G1 | 152 | 1 | 0 | 0 | 0 | 25 |
| Crile Hemostatic Forceps | G1 | 137 | 20 | 93 | 1 | 44 | 99 |
| Allis Tissue Forceps | G1 | 129 | 1 | 0 | 33 | 57 | 98 |
| DeBakey Atraumatic Tissue Forceps | G1 | 55 | 47 | 98 | 16 | 98 | 100 |
| Backhaus Towel Clamp (Ortho) | G1 | 33 | 6 | 0 | 0 | 0 | 70 |
| Micro / Microvascular Needle Holder | G2 | 280 | 0 | 0 | 2 | 0 | 1 |
| Bonney Tissue Forceps | G2 | 185 | 14 | 0 | 0 | 0 | 50 |
| Hohmann Retractor (Ortho) | G2 | 155 | 5 | 1 | 0 | 5 | 50 |
| Deaver Retractor | G2 | 146 | 68 | 21 | 28 | 36 | 100 |
| Gillies Tissue Forceps | G2 | 145 | 0 | 0 | 0 | 0 | 0 |
| Periosteal Elevator / Raspatory (Ortho) | G2 | 138 | 0 | 0 | 0 | 0 | 3 |
| DeBakey Needle Holder | G2 | 129 | 0 | 0 | 5 | 0 | 7 |
| Lahey Forceps | G2 | 128 | 0 | 0 | 50 | 0 | 20 |
| Bone Holding / Reduction Forceps (Ortho) | G2 | 116 | 1 | 0 | 54 | 45 | 95 |
| Skin / Sharp Hook (Ortho) | G2 | 113 | 0 | 0 | 2 | 0 | 0 |
| Wire Cutter / Pliers (Ortho) | G2 | 54 | 31 | 11 | 57 | 9 | 100 |
| Balfour Abdominal Retractor | G2 | 41 | 0 | 0 | 100 | 0 | 44 |
| Langenbeck Retractor | G2 | 40 | 22 | 35 | 0 | 38 | 82 |

### Findings (RQ1-RQ3)

**RQ1: does the KB transfer to HOSPI single images?** Partly.
- On G1 (types used in UFG-SIC development), SurgIR-R reaches 46.7% L2 and 79.2% R@5. That is higher than on UFG-SIC test_v2 (30.8% dual, 36.4% TopCam). The type mix differs, so this is not a like-for-like comparison.
- On G2 it reaches 7.8% L2. The correct type is in the top 20 for 81.9% of the images, but rarely first.
- On orthopaedics, L2 is 10.5%.

**RQ2: does image-text complementarity hold across datasets?** Only against image retrieval.
- SurgIR-R beats SigLIP2 I2I by +9.7 (Holm p 0.048; the class interval crosses 0) and DINOv2 by +17.1 (Holm p 0.048).
- It does not beat SigLIP2 I2T: −2.9 overall, −7.4 on G2, not significant. The text channel alone is the numerically best method on HOSPI (30.1% overall, 15.3% on G2).
- Fusion with the image channel rescues 179 images that both channels miss. It loses 592 images that one channel had right.
- Clear losses: scalpel handle (I2T 79% → R14 9%), Balfour (100% → 0%), Lahey (50% → 0%).
- Clear gains: Mayo-Hegar (47% → 78%), Allis (33% → 57%), Babcock (67% → 87%).

On UFG-SIC, R14 beat both channels (Phase 1). On HOSPI that advantage holds against image retrieval only.

**RQ3: are types outside UFG-SIC development recognised?** Weakly.
- G2 SurgIR-R reaches 7.8% L2, I2T 15.3%.
- The 5 orthopaedic types that no earlier step had used reach 11.1% (I2T 16.7%, R@20 89.4%).
- Only 3 of the 13 G2 types exceed 30% top-1 with SurgIR-R: Deaver, Langenbeck, bone holding forceps.
- Six G2 types are at 0% for every method: microvascular needle holder, Gillies, periosteal elevator, sharp hook, DeBakey needle holder, Bonney.

### Domain gap and class interference (descriptive; explanations are hypotheses)

**Image retrieval collapses onto a few reference types.**
- 80.7% of all I2I top-1 predictions fall on 5 KB types. The Crile references alone take 36% of all images.
- Its accuracy is high only where the hub type is the GT: Crile 93%, Mayo scissors 99%, DeBakey 98%.
- Text retrieval spreads its top-1 over 59 types.
- Likely cause (hypothesis): HOSPI frames show a small instrument on cloth with a ruler, sometimes several instruments, in a 600×400 photo. The references are tight crops or drawings on white.

**Same-family confusion dominates the errors.**
- 1,455 of the 2,421 SurgIR-R errors (60%) keep the correct L1.
- Largest confusions:
  - Metzenbaum → Mayo scissors (195);
  - Bonney, Gillies and scalpel handle → DeBakey forceps (164 / 139 / 156);
  - microvascular → Mayo-Hegar needle holder (105);
  - periosteal elevator → Graefe hook (96);
  - Hohmann → bone lever (76);
  - Deaver → Hohmann (70).

**Design variation inside one KB type.** The KB periosteal-elevator references are broad raspatories, while the HOSPI elevators are narrow and curved (visual check).

**Per-type results are nearly all-or-nothing.** The effective sample is the 23 types and 37 folders, not 3,324 independent images. Hence the wide class intervals.

### Amendment 1: single-instrument frames only (post hoc)

**What was done.**
- **Decision:** the project owner decided, after the folder-label analysis above, to exclude every frame with more than one instrument. The criterion and procedure are in protocol §8a.
- **Review:** a blind, shuffled visual review of all 3,324 G1 + G2 frames excluded 1,139 frames (34.3%): 644 in G1 and 495 in G2. That leaves 2,185 frames: G1 1,010, G2 1,175, General Surgery 1,626, Orthopaedics 559.
- **Excluded share by domain:**
  - General Surgery G1 39.0%, General Surgery G2 41.7%;
  - Orthopaedics G1 33.3% (the towel clip), Orthopaedics G2 6.8%.
- **Pre-commitment:** the exclusion list was committed (f026d9d) before this subset was scored.
- **Scoring:** the frozen rankings of the same run were re-scored, with nothing re-run.
- **Check:** an independent re-scoring reproduces every top-1 accuracy.

**L2 accuracy, folder labels → single-instrument frames:**

| Method | G1 + G2 | G1 | G2 | G2 never-used types | General Surgery | Orthopaedics |
|---|---|---|---|---|---|---|
| DINOv2 | 10.0 → 10.5 | 10.5 → 9.6 | 9.5 → 11.2 | 4.3 → 4.7 | 11.3 → 12.5 | 4.4 → 4.5 |
| SigLIP2 I2I | 17.4 → 18.0 | 31.9 → 35.0 | 3.1 → 3.4 | 1.4 → 1.5 | 21.0 → 23.7 | 1.3 → 1.4 |
| SigLIP2 I2T | 30.1 → 34.1 | 45.0 → 51.8 | 15.3 → 18.8 | 16.7 → 17.9 | 33.3 → 39.9 | 15.8 → 17.2 |
| SurgIR-R | 27.2 → 30.8 | 46.7 → 55.1 | 7.8 → 9.9 | 11.1 → 11.9 | 30.9 → 37.5 | 10.5 → 11.4 |

**SurgIR-R on the single-instrument frames** (G1 + G2, 2,185 images):

| L1 Acc | Macro-F1 | R@5 | R@20 | MRR |
|---|---|---|---|---|
| 71.0 | 25.1 | 61.5 | 92.2 | 0.465 |

| Group | R@5 | R@20 |
|---|---|---|
| G1 | 83.5 | 98.5 |
| G2 | 42.6 | 86.7 |

**Paired comparisons on the single-instrument frames** (L2 accuracy; 37 folders; Holm over three):

| Population | Comparison | Δ | 95% CI folder | 95% CI class | Holm p |
|---|---|---|---|---|---|
| G1 + G2 (primary) | SurgIR-R − I2I | +12.8 | [+2.5, +24.1] | [+1.2, +26.3] | 0.027 |
| G1 + G2 (primary) | SurgIR-R − I2T | −3.2 | [−14.5, +7.2] | [−17.2, +9.8] | 0.41 |
| G1 + G2 (primary) | SurgIR-R − DINOv2 | +20.3 | [+7.6, +33.0] | [+5.1, +36.8] | 0.027 |
| G1 | SurgIR-R − I2T | +3.4 | [−18.1, +22.1] | [−24.3, +30.9] | 0.97 |
| G2 | SurgIR-R − I2T | −8.9 | [−19.8, +0.0] | [−21.8, −0.1] | 0.32 |

**Reading.** Removing multi-instrument frames raises every method by 0.5-4 points, the text channel and SurgIR-R most. The conclusions do not change:
- SurgIR-R beats image retrieval and DINOv2. Against I2I, the class interval now also excludes 0.
- SurgIR-R does not beat the text channel alone (−3.2, not significant).
- On G2 it stays weak: 9.9%, against 18.8% for I2T.
- Per-type results keep the same all-or-nothing pattern, e.g. scalpel handle I2T 91% vs SurgIR-R 15%, Crile I2I 100% vs I2T 1%.
- 878 of the 1,512 SurgIR-R errors (58%) keep the correct L1.
- Main confusions: Metzenbaum → Mayo scissors (107), periosteal elevator → Graefe hook (96), Bonney → DeBakey (91).

### Limitations

- **Folder labels.** The pre-registered analysis used folder labels. Amendment 1 re-scored only single-instrument frames (34.3% excluded). It was decided after the first analysis; the review was blind to labels and predictions and done by the assistant, not an expert.
- **Type-level exposure.** The KB vocabulary was built with the HOSPI class list known. The pilot had seen every General Surgery G1 / G2 type.
- **Independence.** Physical instrument identity is unknown, so independence is shown only at image level and the folder is the unit.
- **One run, nothing tuned.** One frozen configuration was run once. Accuracy covers KB-covered types only (32.8% of eligible images).
