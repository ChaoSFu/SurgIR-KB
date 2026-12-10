# Phase 8.0: baseline reproduction

Generated 2026-12-10T01:52:05+00:00 by `SurgIR_Bench/scripts/phase8_eval.py` from `retrieval/phase8_dev_v2` (dev_v2, 124 records). L2 = evaluation-type accuracy (= R@1), F1 = L2 macro-F1; % values except MRR.

## Checks

- R12b_reproduced: **True**
- R13_reproduced: **True**
- R14_reproduced: **True**
- K05_equals_historical_K2_texts: **True**
- K01_equals_R13_texts: **True**
- K01_reencoded_reproduces_R13: **True**
- I-max_equals_R12b: **True**
- KB v1 hash before / after: `7ffc2306` / `7ffc2306`
- Frozen caches: references `9b91aa0b6a74e160`, R13 texts `bde838c081be7d99`

## Baselines (94 types)

| Method | L1 | L2 | F1 | MRR | R@5 | R@20 |
|---|---|---|---|---|---|---|
| K00 | 43.5 | 18.5 | 16.9 | 0.317 | 44.4 | 77.4 |
| R12b | 69.4 | 21.8 | 13.1 | 0.376 | 54.8 | 90.3 |
| R13 | 74.2 | 27.4 | 21.6 | 0.446 | 66.9 | 82.3 |
| R14 | 79.8 | 34.7 | 24.1 | 0.511 | 69.4 | 96.0 |
| F-K00 | 81.5 | 37.1 | 25.9 | 0.506 | 59.7 | 96.0 |
| K05 | 76.6 | 25.0 | 19.1 | 0.426 | 66.1 | 83.1 |
| F-K05 | 79.0 | 32.3 | 21.8 | 0.497 | 67.7 | 96.0 |

K00 = SigLIP2 zero-shot (B06 template), F-K00 = name-only RRF with R12b, K05 = historical K2 (identical texts), F-K05 = F-K2.

## 24-type candidate space (bp1 dev_seen_types)

| Method | L1 | L2 | F1 | MRR | R@5 | R@20 |
|---|---|---|---|---|---|---|
| K00 | 78.2 | 43.5 | 32.3 | 0.573 | 75.8 | 100.0 |
| R12b | 79.8 | 33.9 | 17.8 | 0.496 | 73.4 | 100.0 |
| R13 | 77.4 | 47.6 | 33.5 | 0.614 | 79.0 | 100.0 |
| R14 | 79.0 | 46.0 | 34.8 | 0.629 | 85.5 | 100.0 |
| F-K00 | 83.1 | 53.2 | 41.2 | 0.648 | 85.5 | 100.0 |

Historical retrieval reports scored at the KB-type level; these tables use the unified evaluation types (the two standard forceps types merged), so R@1 equals the L2 accuracy of the unified evaluator.
