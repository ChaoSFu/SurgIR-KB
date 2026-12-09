# HOSPI-Tools external validation, phases 0-2: results

Protocol: `docs/hospi_external_validation_protocol.md`. Mapping rules and open review items: `docs/hospi_taxonomy_mapping_rules.md`.

Full local reports (not in Git):
- `reports/hospi_phase0_*`
- `reports/ufgsic_single_view_ablation.{md,json}`
- `reports/hospi_frozen_kb_*`, after the formal run

**Status, 2026-12-09:**
- **Phase 0:** complete, with the mapping *proposed*.
- **Phase 1:** complete.
- **Phase 2:** code, tests and smoke run done. The formal run waits for the mapping review (§6 of the protocol), so there are no HOSPI accuracy numbers yet.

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

Done so far:
- H01-H04 implemented.
- 19 HOSPI tests pass. The synthetic end-to-end evaluation passes. The full suite has 338 tests.
- The smoke run on 8 label-free sample ids checked image loading with sha256, both encoders, the 94-type rankings and the output format. No accuracy was computed.

Not done:
- the formal G1 + G2 run;
- Tables B-D;
- the case page.

These wait for the mapping approval and the frame-review decision.
