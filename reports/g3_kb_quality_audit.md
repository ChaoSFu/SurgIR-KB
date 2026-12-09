# G3 KB extension: knowledge quality audit (KB-E4)

Generated 2026-12-09T09:28:35+00:00 by `scripts/audit_g3_kb.py`. Knowledge quality only: no recognition result.

## 1. Coverage statistics (task section 21)

| metric | value |
|---|---|
| G3 target L2 types | 31 |
| L1 used (new L1 created in this phase) | 15 (12 declared extension L1, 0 new) |
| FULL (image + text + mapping + permission) | 16 |
| IMAGE_ONLY | 2 |
| TEXT_ONLY | 1 |
| PARTIAL | 0 |
| AMBIGUOUS | 2 |
| PERMISSION_BLOCKED | 9 |
| MISSING | 1 |
| types in the formal extension index (FULL + IMAGE_ONLY) | 18 |
| candidate reference images downloaded | 125 |
| reviewed whole-instrument images | 89 |
| eligible main-pool images | 84 |
| final representatives | 57 |
| photographs / line illustrations among representatives | 14 / 43 |
| facts with source evidence (explicitly stated) | 1072 |
| facts pending human review | 1075 |
| type-weighted coverage (formal index / FULL) | 58.1% / 51.6% |
| HOSPI-image-weighted coverage (formal index / FULL) | 80.8% / 63.3% |

The denominator is always the 31 frozen target types (or their 6,815 HOSPI images); no type was dropped.

## 2. Per type

| type | L1 | status | index | products (indep.) | manufacturers | images dl / whole / eligible | reps (photo/illus.) | facts | attr. texts | aliases |
|---|---|---|---|---|---|---|---|---|---|---|
| g3:awl | Awls, Probes & Trocars | FULL | yes | 12 (9) | Aesculap, KLS Martin, Sklar | 17 / 11 / 11 | 5 (1/4) | 109 | 2 | Bone Awl |
| g3:pedicle_feeler_probe | Awls, Probes & Trocars | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:pick_bent_tip_probe | Awls, Probes & Trocars | AMBIGUOUS | no | 3 (0) | Sklar | 1 / 0 / 0 | 0 (0/0) | 15 | 2 | - |
| g3:trocar | Awls, Probes & Trocars | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:ball_socket_towel_clamp | Clamps | FULL | yes | 1 (1) | Sklar | 1 / 1 / 1 | 1 (0/1) | 9 | 0 | Ball and Socket Towel Clamp |
| g3:littlewood_tissue_forceps | Clamps | FULL | yes | 1 (1) | Sklar | 1 / 1 / 1 | 1 (0/1) | 16 | 1 | - |
| g3:mayo_artery_forceps | Clamps | MISSING | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:roberts_artery_forceps | Clamps | FULL | yes | 9 (3) | Aesculap, Sklar | 9 / 6 / 6 | 5 (2/3) | 140 | 6 | Roberts Haemostatic Forceps, Roberts Hemostatic Forceps, Roberts Forceps |
| g3:watson_cheyne_probe | Depressors | FULL | yes | 6 (4) | Aesculap, KLS Martin, Sklar | 8 / 5 / 5 | 5 (1/4) | 65 | 4 | Watson-Cheyne Dissector |
| g3:depth_gauge | Depth Gauges | FULL | yes | 6 (3) | Sklar | 5 / 4 / 3 | 3 (0/3) | 29 | 1 | Screw Depth Gauge |
| g3:drill_guide_sleeve | Drill Guides & Sleeves | IMAGE_ONLY | yes | 4 (3) | Sklar | 4 / 4 / 4 | 4 (0/4) | 22 | 0 | Drill Guide, Drill Sleeve |
| g3:pin_guide_block | Drill Guides & Sleeves | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:bone_tap | Drilling & Tapping Instruments | FULL | yes | 3 (1) | Sklar | 3 / 3 / 2 | 1 (0/1) | 21 | 2 | Tap |
| g3:countersink | Drilling & Tapping Instruments | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:drill_bit | Drilling & Tapping Instruments | FULL | yes | 12 (4) | KLS Martin, Sklar | 4 / 4 / 4 | 4 (0/4) | 62 | 2 | Twist Drill |
| g3:electrosurgical_pencil | Electrosurgical Instruments | IMAGE_ONLY | yes | 2 (1) | Sklar | 2 / 2 / 2 | 1 (0/1) | 8 | 0 | - |
| g3:plate_holding_forceps | Holding & Reduction Forceps | FULL | yes | 2 (2) | Sklar | 2 / 2 / 2 | 2 (0/2) | 24 | 1 | Bone Plate Holding Forceps |
| g3:rod_holder | Holding & Reduction Forceps | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:impactor | Impactors & Mallets | FULL | yes | 18 (6) | Aesculap, KLS Martin, Sklar | 21 / 9 / 9 | 5 (3/2) | 157 | 4 | Tamper |
| g3:bone_graft_funnel | Other Orthopaedic Instruments | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:laminoplasty_trial | Other Orthopaedic Instruments | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:plate_bending_iron | Pliers & Benders | TEXT_ONLY | no | 3 (0) | Sklar | 0 / 0 / 0 | 0 (0/0) | 29 | 2 | Bending Iron |
| g3:cobra_retractor | Retractors | FULL | yes | 5 (1) | Sklar | 3 / 3 / 3 | 1 (0/1) | 56 | 3 | - |
| g3:morris_retractor | Retractors | FULL | yes | 7 (2) | Aesculap, Sklar | 7 / 6 / 6 | 4 (2/2) | 88 | 5 | - |
| g3:ollier_rake_retractor | Retractors | FULL | yes | 5 (3) | Aesculap, KLS Martin, Sklar | 7 / 4 / 4 | 4 (1/3) | 47 | 2 | Ollier Retractor, Ollier Rake |
| g3:st_marks_retractor | Retractors | FULL | yes | 9 (3) | Aesculap, KLS Martin, Sklar | 16 / 13 / 13 | 5 (1/4) | 99 | 6 | - |
| g3:screw_extraction_bolt | Screwdrivers & Drivers | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:screwdriver | Screwdrivers & Drivers | FULL | yes | 7 (6) | Aesculap, Sklar | 7 / 7 / 7 | 5 (2/3) | 56 | 1 | - |
| g3:articulated_tension_device | Spreading & Tensioning Instruments | PERMISSION_BLOCKED | no | 0 (0) | - | 0 / 0 / 0 | 0 (0/0) | 0 | 0 | - |
| g3:spreader_forceps | Spreading & Tensioning Instruments | AMBIGUOUS | no | 2 (0) | KLS Martin | 4 / 2 / 0 | 0 (0/0) | 12 | 1 | - |
| g3:wrench_spanner | Wrenches & Keys | FULL | yes | 2 (1) | Aesculap, Sklar | 2 / 2 / 1 | 1 (1/0) | 11 | 1 | - |

## 3. Manufacturers and sources

| source | products | representatives |
|---|---|---|
| G3-S01 | 23 | 13 |
| G3-S02 | 23 | 8 |
| G3-S03 | 73 | 36 |

The orthopaedic manufacturers of the HOSPI systems (G3-S04 to S08) and the AO / Elsevier textbooks contributed nothing: their permission is pending, not allowed (J&J terms prohibit automated access and data mining) or there is no lawful copy. `reports/g3_source_to_type_coverage.csv` shows every type x source cell.

## 4. Old and new KB

|  | KB v1 base | G3 extension |
|---|---|---|
| retrieval types | 94 | 18 |
| representative images | 373 | 57 |
| photo / illustration | 127 / 246 | 14 / 43 |
| products | 1982 | 119 |
| facts | 11360 | 1075 |
| sources | Aesculap, KLS Martin, Sklar (web + KLS PDF) | Aesculap, KLS Martin, Sklar (web) |
| granularity | general surgery, ophthalmic, micro + few orthopaedic types | general surgery + orthopaedic operating tools |

## 5. Nine checks per type (task section 18)

- Canonical names come from the frozen HOSPI L2; aliases only from official product names of the type (`verified_aliases`).
- Image-type match and whole-instrument scope: assistant visual review of every downloaded image (not an expert review); mismatches are in `reports/g3_kb_conflicts.csv` (kind image_text_mismatch).
- Every fact carries source id, locator and verbatim evidence; type-typical values are observed consistency over >= 2 products; sizes, lengths and sides stay variant / product level.
- Conflicts and review questions: 58 rows in `reports/g3_kb_conflicts.csv`.
- Semantic duplicates of KB v1 types and the L1/L2 definitions: `reports/g3_knowledge_gap_audit.md`.

