# HOSPI-Tools taxonomy mapping rules (hospi_label_mapping_v1)

Machine-readable table: `configs/hospi_external/label_mapping.yaml`.
- **Status:** `approved` (2026-12-09, project owner: all 19 review items accepted as proposed, before any HOSPI retrieval result). The frame-level review was not done; the formal run uses folder labels.
- **Builder:** `scripts/build_hospi_taxonomy.py`.
- **Review page:** `reports/hospi_phase0_mapping_review.html`, local, 4 sample images per folder.

The table was written from:
- the folder names;
- the frozen taxonomy `bp1_taxonomy_v1`: 94 KB v1 retrieval types, canonical names, verified aliases, benchmark L1, the frozen L2 normaliser and its name index;
- the KB v1 type taxonomy: 118 type ids, `../configs/taxonomy.yaml`;
- the dataset hierarchy;
- a visual check of 4 random images per folder (assistant, not an expert).

No model output was used. In particular, no R14, DINOv2, SigLIP2 or Qwen prediction was used.

## 1. Chain and statuses

Raw folder → object kind → canonical L2 → L1.

| Status | Meaning | Group |
|---|---|---|
| `exact_match` | The folder name is the KB canonical name, or one of its "/" alternatives, after removing size and variant tokens. Spelling fixes are noted. | G1 / G2 |
| `verified_alias` | The folder name is a verified KB alias, or the frozen L2 normaliser maps it to the type through the frozen name index. | G1 / G2 |
| `family_only` | The L1 is reliable, but the L2 is not reliably one KB type. Candidate types are listed. | G4 |
| `novel_type` | A reliable L2 that the 94 KB retrieval types do not cover. | G3 pool |
| `ambiguous` | Neither L1 nor L2 is reliable. | Excluded |
| `excluded` | Out of scope. The reason is recorded. | Excluded |

A folder that matches no KB type is never mapped to the most similar one. A type that the KB taxonomy defines without retrieval references counts as **not covered**. The 7 such types here: Ollier, Morris, St Mark's, Littlewood, Watson-Cheyne, ball-and-socket towel clamp, depth gauge.

## 2. Object kinds and scope

The study target is single surgical operating instruments.

**In scope:**
- general-surgery instruments;
- orthopaedic hand instruments, including working parts used as instruments: drill bits, taps, countersinks, screwdriver blades and shafts, drill guides and sleeves, depth gauges, wrenches, awls, trocars, impactors, bending irons.

**Excluded, recorded by object kind:**
- **Implants:** plates, screws, pegs, pins, K-wires, washers, clips, sleds.
- **Fixation components:** rods, couplings, posts, external-fixator and spinal clamps.
- **Instrument attachments:** handles, chucks, holding sleeves, bolt-cutter heads, quick-release extenders, torque limiters.
- **Sets and trays:** sets, trays, caddies, extra-image folders.
- **Documents:** `Day8`, which shows photos of an inventory binder.
- **Mixed folders:** `wires_and_drills`.
- **Images above the tool folders:** 62 images in `General_Major`, which are instrument bundles.

Ordered folder-name rules classify implants and components by object, not by one word. Instrument rules come first, so these names stay instruments:
- `Plate_Holder_Forcep_Type`;
- `Countersink_for_…_Screws`;
- `Threaded_Drill_Guide_for_…_Plate`.

## 3. L2 merging rules

**Merged into one L2:**
- **Size, length or model only.** The number is kept as `raw_variant`; its unit is not inferred. Example: 38, 50 and 75 Deaver become Deaver Retractor.
- **Handle numbers.** No3, No4 and No7 BP handles become Scalpel Handle.
- **Small, large and baby versions of one design.**

**Not merged mechanically.** These are decided by the frozen definitions:
- **Tooth pattern.** The frozen L2 normaliser treats it as a variant attribute (it merges dressing and toothed standard forceps). KB v1 has one Bonney type. So Bonney toothed and non-toothed share the L2 Bonney Tissue Forceps, with `raw_variant` toothed / non-toothed. Flagged for review.
- **Curvature.** A variant: Curved Mayo Scissors map to Mayo Dissecting Scissors.
- **Different eponyms, working ends or functions.** Kept apart. Mayo artery forceps and Roberts artery forceps are new types, not Kelly or Crile.

## 4. L1 rules

**Benchmark L1.** Covered KB types keep their frozen bp1 L1: Clamps, Forceps, Needle Holders, Retractors, Scissors, Scalpel Handles, and Hooks, Depressors and the other eye-tray L1.

**Extension L1.** The 11 KB types without a benchmark L1 get a pre-declared extension L1:

| KB type | Extension L1 |
|---|---|
| periosteal / Cobb / Freer elevator | Elevators |
| bone holding / reduction forceps | Holding & Reduction Forceps |
| bone cutting forceps, rongeur, osteotome, curette | Bone Cutting Instruments |
| wire cutter / pliers | Pliers & Benders |
| mallet | Impactors & Mallets |
| bone lever | Retractors (same as Hohmann, alias "Hohmann Bone Lever") |

**New types (G3, G4).** They take an L1 from the declared list (14 new names), or the benchmark L1 of their KB-taxonomy family. Example: the towel clamps family gives Clamps.

**KB-internal families** (`thumb_forceps`, `hemostatic_forceps`, …) are never used as L1. The predicted L1 is always the evaluator L1 of the predicted type.

## 5. Items that need the reviewer's decision (19 folders)

Sample images for every folder are on the local review page. Each item below shows the group it gets if the proposal is accepted.

| # | Folder | Images | Proposal | Group | Question |
|---|---|---|---|---|---|
| 1-2 | 6 / 8_Mayo_Needle_Holder | 75 / 146 | verified alias → Mayo-Hegar Needle Holder | G1 | "Mayo Needle Holder" is a KB v1 verified alias, and the images show ring-handled needle holders with tungsten-carbide rings. The 2026-11 coverage audit matched it at family level only. Accept the equivalence? |
| 3 | Bonneys_Non_Toothed_Dissector | 95 | verified alias → Bonney Tissue Forceps, variant non-toothed | G2 | Same L2 as the toothed Bonney under the frozen variant rule. Accept? |
| 4 | bacchus_towel_clip (orthopaedic spinal set) | 33 | verified alias → Backhaus Towel Clamp | G1 | "bacchus" is read as Backhaus. Some frames also show a long forceps. Accept? |
| 5-6 | Sharp_Hook (AO), sharp_hook (LCP) | 44 / 69 | canonical "Skin / Sharp Hook" | G2 | These are orthopaedic sharp hooks, larger than plastic-surgery skin hooks. LCP frames often show a drill bit too. Accept as Skin / Sharp Hook? |
| 7 | Dressing_Scissors | 133 | family only, Scissors | G4 | The frozen normaliser gives Standard Surgical Scissors. The KB taxonomy rule gives Lister bandage scissors. The images show straight sharp/blunt operating scissors. Keep G4, or accept Standard Surgical Scissors? |
| 8-11 | Universal_Bending_Pliers, Bending_Cutting_Pliers, Bending_Pliers, Wire_Bender | 90 / 55 / 51 / 62 | family only, Pliers & Benders | G4 | The KB rule puts "bending pliers" under Wire Cutter / Pliers, but no name or alias covers them. Keep G4? |
| 12-14 | Bone_Clamp, Plate_Holding_Forceps_with_Swivel_Foot, 90mm_Termite_Forceps | 55 / 44 / 49 | family only, Holding & Reduction Forceps | G4 | Bone-holding designs that are not a KB name or alias. Keep G4, or map them to Bone Holding / Reduction Forceps? |
| 15 | Bone_Cutter (laminoplasty) | 48 | family only, Bone Cutting Instruments | G4 | Double-action cutter: bone cutting forceps or rongeur? |
| 16 | Ball_&_Socket_Towel_Clips | 151 | new type, Clamps | G3 | Not Backhaus. All sampled frames also show a long haemostat. |
| 17 | Valley_Lab_Diathermy | 21 | new type "Electrosurgical Pencil", new L1 Electrosurgical Instruments | G3 | Brand-named folder showing the hand piece with its cable. |
| 18 | Watson_Cheyne_Probe | 93 | new type, L1 Depressors | G3 | The frozen bp1 maps the KB family `probes` to Depressors; that L1 is kept. Some frames show a dissecting forceps. |
| 19 | Pin_Clamp (Trimed instrument tray) | 56 | ambiguous | Excluded | Instrument, or fixation component? |

**Second decision: the image-level frame review.** In a fixed-seed sample of 148 G1 + G2 frames:

| Frame | Share |
|---|---|
| One instrument | 73.6% |
| Several instruments of the labelled type | 14.9% |
| Another instrument type visible | 11.5% |

The mixed frames were 13 of 104 in General Surgery and 4 of 44 in Orthopaedics (all 4 in the bacchus towel clip and LCP sharp hook folders). The protocol excludes mixed frames. There are two options:
- review the 3,324 G1 + G2 frames on `reports/hospi_image_review.html` (click to mark, export the JSON);
- run on folder labels with `--folder-labels-only`, which is recorded as a limitation.

## 6. Spelling and name normalisation recorded in the table

| Folder spelling | Normalised to |
|---|---|
| Langebeck | Langenbeck |
| Hohman | Hohmann |
| bacchus | Backhaus (review item) |
| Bonneys | Bonney's (frozen normaliser) |
| Olliers | Ollier |
| St-Marks | St Mark's |
| Robert | Roberts |
| Depth_Guage | Depth Gauge |
| Balfour Retractor | Balfour Abdominal Retractor (the only Balfour type) |
