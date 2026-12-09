# HOSPI-Tools external validation, phase 3: full G1 benchmark B01-B17 - results

Protocol: `docs/hospi_phase3_cross_domain_protocol.md` (committed 66c61d3 before any phase-3 model call).

Full local reports (not in Git):
- `reports/hospi_phase3_preflight_audit.md`
- `reports/hospi_g1_benchmark_results.{md,json,csv}`
- `reports/hospi_g1_cross_domain_analysis.md`
- `reports/hospi_g1_retrieval_recognition_analysis.md`
- `reports/hospi_g1_cases.html` (embeds HOSPI images)
- `reports/hospi_phase3_b08_api_plan.json`

> **HOSPI is partially unblinded.** The phase-2 retrieval results (B12-B15) and the amendment-1 single-instrument selection were seen before phase 3. This phase is a supplementary external comparison of frozen methods, not a blinded confirmatory study.

**Status, 2026-12-09: all 17 methods complete; the phase stops here.**

Runs:
- Server A100, code 66c61d3, protocol sha256 `b6aa5fe8…`:
  - B01-B04: TopCam-only source training, 3 seeds each, plus the legacy dual-view control;
  - B05-B07, B09-B11, B16, B17 on HOSPI G1 and on the matched UFG-SIC TopCam subset.
- B08: run by the project owner through the API (qwen4-max, returned model id `qwen4-max`, 2026-12-09, $1.44 in total).
- B12-B15: the frozen phase-1/2 rankings, reused with verified hashes.

Every run: 0 parse errors, 0 inference errors, one query image per request, smoke runs excluded.

Sets:
- HOSPI G1: 1,010 single-instrument images, 10 L2 types, 15 capture folders.
- UFG-SIC matched subset: 288 test_v2 records of the same 10 types, TopCam only.

Scoring: the frozen HOSPI evaluator; generative answers through the frozen alias map; Unknown / Unmapped count as wrong.

## Engineering checks

Done before any interpretation, as the protocol requires for anomalous results.

- **B11 candidates.** Identical to the frozen R14 KB-level top 5 on all 1,010 HOSPI and 288 UFG records; the committed protocol is recorded in every candidate manifest.
- **CLIP features.** The features inside B16 / B17 reproduce the B05 run's top 1 on all 1,010 images.
  - So the very low B05 / B17 accuracies are CLIP's own behaviour, not a pipeline fault.
  - The same happened on UFG-SIC in benchmark phase 1: B05 3.1%, B17 0.0%.
- **G2D.** Every image goes to Route B with K = 10: the CLIP top-1 probability stays at or below 0.26 (95th percentile), and the full-distribution entropy is 3.1-3.9 nats.
  - The shortlist contains the GT type for only 6.1% of images, and the verifier answered within the shortlist (exact match) every time.
  - Nothing was tuned.
- **Net gain.** (corrected - corrupted) / N equals final - direct accuracy exactly, for B11, B16 and B17.
- **Reused rankings.** Re-scoring H01-H04 with the phase-3 evaluator gives 9.6 / 35.0 / 51.8 / 55.1%, the phase-2 values.
- **Supervised models.**
  - Epoch counts were selected on dev_v2 only (B01 50, B02 50, B03 30, B04 50).
  - Linear probes leave all backbone tensors unchanged; fine-tuning updates them.
  - Predictions use eval mode only.
- **Unmapped generative answers.** These are family-level names, not types:
  - B07: "Hemostat" 559, "Spatula" 78, "Hemostatic Forceps" 35;
  - B08: "Hemostatic Forceps" 339, "Needle Holder" 91;
  - B09: "Hemostatic Forceps" 273.

  They count as wrong under the frozen rules. No alias was added.

## Table A - full HOSPI G1 benchmark (Protocol A, original vocabularies)

Supervised: mean ± SD over seeds 42 / 123 / 2026.

| ID | Method | Task training | External KB | L1 Acc | L2 Acc | L2 Macro-F1 | Macro Recall |
|---|---|---|---|---:|---:|---:|---:|
| B01 | EfficientNet-B7 LP | UFG | No | 67.2 ± 0.6 | 38.7 ± 0.4 | 28.0 ± 0.4 | 28.2 ± 0.4 |
| B02 | EfficientNet-B7 FT | UFG | No | 10.4 ± 5.1 | 9.2 ± 4.5 | 6.2 ± 1.7 | 6.8 ± 3.3 |
| B03 | ViT-B/16 LP | UFG | No | 41.3 ± 2.8 | 28.1 ± 1.6 | 18.7 ± 2.9 | 19.6 ± 1.6 |
| B04 | ViT-B/16 FT | UFG | No | 35.1 ± 10.9 | 21.9 ± 4.0 | 19.1 ± 3.1 | 16.9 ± 3.2 |
| B05 | CLIP Zero-shot | 0 | No | 15.8 | 1.0 | 1.1 | 0.7 |
| B06 | SigLIP2 Zero-shot | 0 | No | 95.0 | **57.4** | **54.8** | 51.5 |
| B07 | Qwen3.5-9B | 0 | No | 21.1 | 9.2 | 7.5 | 9.2 |
| B08 | qwen4-max (API) | 0 | No | 46.7 | 15.7 | 13.3 | 12.1 |
| B09 | Text RAG | 0 | Yes | 40.0 | 9.6 | 11.4 | 7.8 |
| B10 | FineG-RAG (Adapted) | 0 | Yes | 50.9 | 13.6 | 14.1 | 13.0 |
| B11 | SurgIR-V | 0 | Yes | 81.6 | 34.3 | 29.0 | 26.9 |
| B12 | DINOv2 Retrieval | 0 | Yes | 43.4 | 9.6 | 13.1 | 11.2 |
| B13 | SigLIP2 I2I | 0 | Yes | 67.2 | 35.0 | 25.4 | 38.0 |
| B14 | SigLIP2 I2T | 0 | Yes | 95.2 | 51.8 | 44.9 | 40.1 |
| B15 | SurgIR-R | 0 | Yes | 85.8 | 55.1 | 48.8 | **53.6** |
| B16 | RAR (Adapted) | 0 | Yes | 44.2 | 11.0 | 7.9 | 12.8 |
| B17 | G2D (Adapted) | 0 | No | 25.6 | 0.1 | 0.1 | 0.1 |

- Per-seed L2 accuracy:
  - B01: 38.9 / 38.3 / 39.0;
  - B02: 11.9 / 4.0 / 11.7;
  - B03: 26.7 / 29.8 / 27.7;
  - B04: 26.5 / 19.7 / 19.4.
- All 1,010 images are unique (sha256). Capture-folder-macro L2: B06 59.1, B15 50.8, B14 51.3, B11 30.7, B01 38.6.

## Table B - matched cross-domain comparison (shared types, single view)

UFG-SIC TopCam (288 records) vs HOSPI (1,010 images), Protocol A. Change = HOSPI - UFG, with a 95% CI from an independent cluster bootstrap (UFG TopCam image, HOSPI capture folder). Retention is auxiliary only.

| Method | UFG L2 | HOSPI L2 | Change [95% CI] | Retention | UFG Macro Recall | HOSPI Macro Recall | Macro Recall change |
|---|---:|---:|---|---:|---:|---:|---:|
| B01 EfficientNet-B7 LP | 83.1 | 38.7 | -44.4 [-62.8, -25.5] | 0.47 | 78.3 | 28.2 | -50.1 |
| B02 EfficientNet-B7 FT | 86.6 | 9.2 | -77.4 [-85.6, -66.2] | 0.11 | 85.5 | 6.8 | -78.7 |
| B03 ViT-B/16 LP | 85.0 | 28.1 | -56.9 [-73.0, -38.6] | 0.33 | 80.3 | 19.6 | -60.6 |
| B04 ViT-B/16 FT | 90.5 | 21.9 | -68.6 [-79.6, -56.3] | 0.24 | 88.0 | 16.9 | -71.1 |
| B05 CLIP Zero-shot | 0.7 | 1.0 | +0.3 [-1.3, +2.0] | (1.43) | 0.5 | 0.7 | +0.2 |
| B06 SigLIP2 Zero-shot | 29.2 | 57.4 | +28.3 [+10.9, +45.3] | 1.97 | 24.2 | 51.5 | +27.3 |
| B07 Qwen3.5-9B | 9.0 | 9.2 | +0.2 [-12.4, +19.1] | 1.02 | 8.1 | 9.2 | +1.1 |
| B08 qwen4-max | 8.0 | 15.7 | +7.8 [-5.2, +25.6] | 1.97 | 9.4 | 12.1 | +2.7 |
| B09 Text RAG | 8.7 | 9.6 | +0.9 [-6.8, +9.2] | 1.11 | 7.9 | 7.8 | -0.1 |
| B10 FineG-RAG (Adapted) | 2.8 | 13.6 | +10.8 [+0.5, +23.1] | (4.88) | 2.7 | 13.0 | +10.3 |
| B11 SurgIR-V | 36.8 | 34.3 | -2.5 [-21.8, +17.6] | 0.93 | 31.3 | 26.9 | -4.4 |
| B12 DINOv2 Retrieval | 0.7 | 9.6 | +8.9 [+3.4, +15.4] | (13.8) | 0.8 | 11.2 | +10.4 |
| B13 SigLIP2 I2I | 31.2 | 35.0 | +3.7 [-21.1, +29.0] | 1.12 | 26.7 | 38.0 | +11.3 |
| B14 SigLIP2 I2T | 26.0 | 51.8 | +25.7 [+9.0, +41.2] | 1.99 | 23.1 | 40.1 | +17.0 |
| B15 SurgIR-R | 54.9 | 55.1 | +0.3 [-20.6, +19.2] | 1.01 | 45.4 | 53.6 | +8.1 |
| B16 RAR (Adapted) | 3.1 | 11.0 | +7.9 [-3.7, +22.7] | (3.52) | 3.1 | 12.8 | +9.7 |
| B17 G2D (Adapted) | 0.3 | 0.1 | -0.2 [-1.1, +0.3] | (0.29) | 0.2 | 0.1 | -0.2 |

Retention in parentheses: the source accuracy is below 5%, so the ratio carries no information.

Supervised source-domain performance (UFG-SIC test_v2, TopCam only):

| Method | All 516 records, L2 | Shared types, L2 | HOSPI L2 |
|---|---:|---:|---:|
| B01 | 71.4 ± 0.4 | 83.1 | 38.7 |
| B02 | 82.6 ± 2.5 | 86.6 | 9.2 |
| B03 | 77.2 ± 0.6 | 85.0 | 28.1 |
| B04 | 86.3 ± 1.1 | 90.5 | 21.9 |

Legacy control (frozen BP1 dual-view models, one image through `forward_single`), HOSPI L2: B01 26.6, B02 16.8, B03 27.7, B04 17.2.

## Table C - vocabulary sensitivity (Protocol B: the 24 dev_v2-seen types)

| Method | HOSPI original | HOSPI seen vocabulary | Difference | UFG TopCam original | UFG TopCam seen |
|---|---:|---:|---:|---:|---:|
| B05 CLIP Zero-shot | 1.0 | 5.9 | +5.0 | 0.7 | 18.1 |
| B06 SigLIP2 Zero-shot | 57.4 | 70.1 | +12.7 | 29.2 | 56.9 |
| B12 DINOv2 Retrieval | 9.6 | 12.3 | +2.7 | 0.7 | 3.8 |
| B13 SigLIP2 I2I | 35.0 | 35.2 | +0.3 | 31.2 | 35.8 |
| B14 SigLIP2 I2T | 51.8 | 69.4 | +17.6 | 26.0 | 58.3 |
| B15 SurgIR-R (both branches restricted, then RRF) | 55.1 | 54.7 | -0.5 | 54.9 | 60.8 |

B01-B04 predict only the 24 seen types by construction. Generative methods were not re-run.

## Table D - domains within G1 (L1 / L2 accuracy)

- **General Surgery (988 images):**
  - B06 94.9 / 58.5; B15 85.5 / 56.4; B14 95.1 / 52.9;
  - B01 66.6 / 39.6; B13 66.5 / 35.7; B11 81.2 / 34.9;
  - all other methods ≤ 28.7 L2.
- **Orthopaedics (22 images, one type: Backhaus towel clamp):**
  - L2 is 0.0% for every method except B06 (9.1%) and B11 (4.5%);
  - L1 is 100% for most retrieval and RAG methods.

## Table E - retrieval-recognition analysis (HOSPI G1)

| Method | Direct L2 | Candidate coverage | In-candidate Acc (n) | Out-of-candidate Acc (n) | Final L2 | Corrected | Corrupted | Net gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RAR (Adapted) | 7.3 | 25.7 | 42.7 (111/260) | 0.0 (0/750) | 11.0 | 47 | 10 | +3.7 |
| G2D (Adapted) | 0.0 | 6.1 | 1.6 (1/62) | 0.0 (0/948) | 0.1 | 1 | 0 | +0.1 |
| SurgIR-V | 55.1 | 83.5 | 41.0 (346/843) | 0.0 (0/167) | 34.3 | 139 | 350 | -20.9 |

Other candidate-based methods:
- Text RAG (BM25 top 5): coverage 24.9%, in-candidate accuracy 37.5% (94/251).
- FineG-RAG (DINOv2 top-1 group): coverage 9.6%, in-candidate accuracy 83.5% (81/97).

SurgIR-V vs SurgIR-R on HOSPI:
- 207 retained, 350 corrupted, 139 corrected, 314 unresolved.
- Correction rate 30.7%, corruption rate 62.8%.
- By the GT's R14 rank:
  - rank 1 (557 images): final 37.2% (350 corrupted);
  - rank 2-5 (286): 48.6% (139 corrected);
  - outside the top 5 (167): 0%.
- Within the R14 candidates, the VLM picked rank 1 for 293, rank 2 for 247, rank 3 for 221, rank 4 for 148 and rank 5 for 87 images; 14 answers fell outside.
- By family:
  - Forceps (DeBakey): 100.0% → 4.7%. The VLM mostly answers "Standard Dressing (Anatomical) Forceps" / "Standard Surgical (Tissue) Forceps", candidates 3-4.
  - Clamps: 58.9 → 19.2.
  - Scissors: 47.4 → 60.4.
  - Hemostatic forceps (Crile, the BP1 hard family): 55.1 → 71.8.

The same pattern appears on UFG TopCam (shared types): direct 54.9, coverage 89.9, final 36.8, 26 corrected / 78 corrupted.

## Pre-registered comparisons (HOSPI G1, L2)

- Difference = other - reference, per image (supervised: seed-mean per image).
- 95% CI: capture-folder cluster bootstrap (15 folders); near-duplicate-group CI as sensitivity.
- p: two-sided folder-level sign-flip test; Holm within each family.

| Family | Comparison | Diff (pp) | 95% CI folder | 95% CI near-dup | p Holm |
|---|---|---:|---|---|---:|
| Retrieval contribution | B15 - B12 | +45.5 | [+27.0, +62.0] | [+36.9, +52.2] | **0.004** |
| | B15 - B13 | +20.2 | [-0.2, +42.6] | [+10.8, +28.6] | 0.135 |
| | B15 - B14 | +3.4 | [-18.1, +22.1] | [-5.3, +10.5] | 0.974 |
| Knowledge vs existing | B15 - B05 | +54.2 | [+34.1, +71.9] | [+46.7, +60.0] | **0.006** |
| | B15 - B06 | -2.3 | [-21.3, +13.2] | [-8.5, +3.4] | 0.472 |
| | B11 - B07 | +25.0 | [-3.4, +50.5] | [+17.9, +32.6] | 0.137 |
| | B11 - B09 | +24.7 | [+5.7, +44.6] | [+19.0, +31.5] | 0.101 |
| | B11 - B10 | +20.7 | [-0.7, +41.7] | [+13.8, +27.8] | 0.137 |
| | B11 - B16 | +23.3 | [+3.4, +45.0] | [+17.3, +29.8] | 0.137 |
| | B11 - B17 | +34.2 | [+16.3, +52.9] | [+29.5, +40.1] | **0.003** |
| VLM contribution | B11 - B15 | -20.9 | [-47.4, +8.1] | [-29.3, -10.1] | 0.152 |
| Supervised | B15 - B01 | +16.4 | [-12.1, +41.3] | [+4.7, +25.4] | 1.000 |
| | B15 - B02 | +46.0 | [+21.7, +66.1] | [+36.8, +53.2] | 0.115 |
| | B15 - B03 | +27.1 | [-1.4, +51.9] | [+16.2, +35.6] | 0.381 |
| | B15 - B04 | +33.3 | [+11.9, +53.1] | [+25.2, +40.3] | 0.122 |
| | B11 - B01 | -4.5 | [-29.1, +18.3] | [-12.0, +1.9] | 1.000 |
| | B11 - B02 | +25.1 | [+2.4, +46.9] | [+19.5, +30.9] | 0.592 |
| | B11 - B03 | +6.2 | [-4.3, +19.3] | [+2.1, +11.0] | 1.000 |
| | B11 - B04 | +12.4 | [-2.5, +28.3] | [+7.5, +18.6] | 1.000 |

With 15 capture folders the folder-level test has little power: an exact sign-flip test over 15 units, with large between-folder heterogeneity. The near-duplicate-group CIs are narrower, but they treat folders as partly independent. Non-significance is not equivalence.

## Table F - efficiency (HOSPI, per image)

Hardware and caches differ between methods; latencies are not algorithmic differences.

| Method | Trainable params | Source training (s / seed) | Latency | VLM calls |
|---|---:|---:|---:|---:|
| B01 / B03 (LP) | 61k / 18k | 0.6 / 0.4 | 24 / 5 ms | 0 |
| B02 / B04 (FT) | 63.8M / 86.9M | 93 / 44 | 27 / 6 ms | 0 |
| B05 / B06 | 0 | - | 8 / 12 ms | 0 |
| B07 / B11 (Qwen3.5-9B, A100) | 0 | - | 2.0 / 2.5 s | 1 |
| B08 (API) | 0 | - | 1.9 s | 1 |
| B09 | 0 | - | 9.4 s | 2 |
| B10 | 0 | - | 2.5 s | 1 |
| B16 / B17 | 0 | - | 1.9 / 0.5 s per call | 1 |

B12-B15 are reused rankings computed on a Mac (MPS) in phase 2.

## Answers to the 12 questions of the task (§32)

The answers separate what was observed from interpretation; any interpretation is marked as possible or unverified.

1. **Supervised models on the UFG single-view source domain:** 71.4-86.3% L2 on all 516 test_v2 records (TopCam only), and 83.1-90.5% on the shared types.
2. **The same models on HOSPI:** 9.2-38.7% L2. Macro recall falls by 50-79 points. Linear probes transfer better than fine-tuning: B01 38.7 vs B02 9.2; B03 28.1 vs B04 21.9. EfficientNet-B7 FT is also seed-unstable (4.0-11.9).
   - Possible explanation (unverified): models trained on 94 UFG TopCam images learn the UFG imaging setup, and full fine-tuning specialises the backbone further.
3. **Best absolute cross-domain accuracy:** B06 SigLIP2 zero-shot (57.4% L2), B15 SurgIR-R (55.1%, with the highest macro recall, 53.6%) and B14 SigLIP2 I2T (51.8%). The VLM-based systems are lower: B11 34.3%, B08 15.7%, B07 9.2%.
4. **Best retention**, among methods with a meaningful source accuracy:
   - B06 and B14 improve on HOSPI (+28.3, +25.7 pp; retention ≈ 2);
   - B13 and B15 are stable (+3.7, +0.3; macro recall +11.3, +8.1);
   - B11 changes by -2.5;
   - the supervised models lose 44-77 pp.
   - A high retention does not offset a low absolute accuracy: B07 / B09 stay below 10%.
5. **SurgIR vs RAR, G2D and FineG-RAG:** SurgIR-V is higher than RAR (+23.3), G2D (+34.2) and FineG-RAG (+20.7 pp). After Holm, only the comparison with G2D is significant (p 0.003); RAR and FineG-RAG give p 0.137. SurgIR-R is descriptively higher still (55.1 vs 11.0 / 0.1 / 13.6).
6. **SurgIR-R's advantage over SigLIP2 I2T is not reliable:** +3.4 pp, folder CI [-18.1, +22.1], Holm p 0.97, with 208 images gained and 174 lost; the near-duplicate CI also crosses 0. On L1, I2T is better by 9.4 points.
7. **SurgIR-V does not exceed SurgIR-R:** it is lower by 20.9 pp. The folder CI [-47.4, +8.1] crosses 0 (p 0.15); the near-duplicate CI [-29.3, -10.1] does not.
8. **VLM corrections and corruptions:**
   - HOSPI: 139 corrected, 350 corrupted (correction rate 30.7%, corruption rate 62.8%).
   - UFG TopCam: 26 corrected, 78 corrupted.
   - RAR: 47 / 10. G2D: 1 / 0.
9. **The retrieval-recognition gap reappears on HOSPI, and is larger.** The GT is in the five candidates for 83.5% of images. Yet SurgIR-V's final accuracy (34.3%) is below the direct top 1 (55.1%). On covered images the VLM is right 41.0% of the time; R14's own top 1 is right 66.1% of the time there (557/843).
   - Observed: the VLM picks candidate 1 for only 29% of images.
   - In benchmark phase 1 (UFG-SIC dual view) the VLM step was neutral (+0.0). With one image it is negative in both domains (HOSPI -20.9, UFG TopCam -18.1). Whether the single view causes this is not tested here.
10. **The class space changes the ranking.**
    - Restricted to the 24 dev_v2-seen types, the text channels gain most: B06 70.1 (+12.7), B14 69.4 (+17.6). B13 is unchanged (+0.3) and B15 slightly lower (54.7).
    - Under the matched vocabulary, SurgIR-R is therefore below SigLIP2 zero-shot and I2T on HOSPI. The supervised models, which only ever predict these 24 types, stay below them too.
    - The Protocol A comparison is not class-space controlled.
11. **Limitations:**
    - Partial unblinding.
    - Only 15 capture folders and no instrument-entity ids, so power is low and the image-level intervals are optimistic.
    - Only 10 types, all dev_v2-seen and KB-covered (a favourable setting for SurgIR); General Surgery dominates; one Orthopaedics type with 22 images.
    - Single-instrument frames come from one reviewer's frame-level review (amendment 1).
    - The TopCam-only source models differ from the BP1 dual-view models.
    - Strict frozen alias mapping: family-level answers count as wrong.
    - The B08 API version can drift.
    - UFG TopCam has 288 records but only 200 unique TopCam images.
    - Hardware differs between methods.
12. **Supported claims:**
    - A training-free, knowledge-based retriever (SurgIR-R) holds its accuracy across the domain shift: 54.9 → 55.1 L2, macro recall 45.4 → 53.6. The UFG-trained supervised models lose 44-77 pp.
      - Caveat: the supervised comparisons are not significant after Holm at the folder level.
    - SurgIR-R is clearly better than image-only DINOv2 retrieval and CLIP zero-shot (Holm p ≤ 0.006).
    - SurgIR-V beats G2D (Holm p 0.003).

    **Not supported:**
    - SurgIR-R beating its own I2T channel or SigLIP2 zero-shot;
    - a positive VLM contribution (it is negative on single images);
    - SurgIR-V being the best method on HOSPI (B06, B15, B14 and B01 are higher).
