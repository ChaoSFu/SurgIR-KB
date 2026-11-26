# HOSPI-Tools retrieval pilot (exploratory, 50 queries)

**Question:** can a HOSPI-Tools photo be named by retrieving similar *official reference views* from SurgIR-KB
(frozen DINOv2-B + FAISS, no VLM, no training)?

## Setup
* Queries: 50 photos from `SurgIR_Bench/Hospitools_Dataset_DSLR/General_Surgery/General_Major`, seed 2027.
  There is one image per class for the 30 classes whose ground-truth type exists in the KB, plus 20 second images from random classes.
  8 classes are not answerable by construction (type absent from the KB): Littlewood, Morris, Watson-Cheyne, Mayo/Robert
  artery forceps, ball-and-socket clips, diathermy, set photo.
* Ground truth: folder name mapped to a canonical type with the audit-only rules (`configs/audit/label_rules.yaml`,
  unreviewed). Evaluation is type-level only: no size or variant, because a single unscaled answer cannot fix a size.
* Retrieval: query embedded with the KB pipeline (pad to square, 448 px, CLS + mean patch). Search over the **global** index
  (986 whole-instrument views); the answer is a similarity-weighted vote over the top-20 neighbours' types. Evidence
  (top-5 reference SKUs) is stored per query in `results/<prep>/predictions.jsonl`.
* Isolation: query images and vectors stay in `results/` (git-ignored). The KB (`data/`) is opened read-only and not modified.

## Results (`results/pad/summary.json`)

| reference set | type top-1 | type top-5 | nearest neighbour = type | family top-1 |
|---|---|---|---|---|
| all references | **0.10** | 0.32 | 0.16 | 0.24 |
| photo references only | 0.02 | 0.36 | 0.16 | 0.12 |
| illustration references only | 0.14 | 0.24 | 0.14 | 0.36 |

Correct at type level: scalpel handles No.3/No.4, Deaver (50/75), Metzenbaum 7". Correct family but wrong type: scissors
(Mayo → standard surgical / Mayo), St Mark's → Deaver, DeBakey dissector → other thumb forceps.

## Failure analysis (`results/pad/qualitative_00.png`)
1. **Domain / framing gap.** Queries show a small instrument on dark cloth with a ruler across the frame; references are tightly
   cropped catalogue photos or drawings on white. The global embedding is dominated by background, ruler and scale.
2. **Multiple instruments** in some query frames (e.g. two Bonney forceps).
3. **Fine-grained types are not separable globally.** Even within the KB, Kelly's nearest whole-instrument views are Kocher,
   Mixter, Mosquito etc. (cos ≥ 0.98). Part views separate better (partial vs full jaw serration).
4. A naive, training-free query crop (`results/crop_white/`) **failed**: about 80% of crops picked the ruler or cloth patches
   (`crops_overview.png`). Its lower scores (top-1 0.04) reflect the broken segmentation, not cropping itself.

## Caveats
* Exploratory pilot: n = 50, one seed, unreviewed label mapping. The crop heuristic was designed after looking at these queries,
  so any further method choices must be fixed on a separate dev split (other images or classes) before a formal test.
* Results must not be used to modify the KB.

## Next steps (method side, KB unchanged)
1. Localise the instrument in the query with a zero-shot detector/segmenter (e.g. OWLv2 / Grounding DINO + SAM; requires a model
   download), then mask it onto white.
2. Part-level retrieval: localise the working end in the query and search the **part** index (689 official working-end views).
3. Use the ruler: the query photos carry a metric scale, which makes length-based variant decisions observable.
4. VLM re-ranking with retrieved references and discriminative cards (FineG-RAG style / AD-VRAG; needs API budget).
