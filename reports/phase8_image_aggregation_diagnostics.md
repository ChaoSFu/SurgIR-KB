# Phase 8C: image aggregation diagnostics (R12b references unchanged)

Generated 2026-12-10T01:52:05+00:00 by `SurgIR_Bench/scripts/phase8_eval.py` from `retrieval/phase8_dev_v2` (dev_v2, 124 records). L2 = evaluation-type accuracy (= R@1), F1 = L2 macro-F1; % values except MRR.

| Rule | Types covered | L1 | L2 | F1 | MRR | R@5 | R@20 |
|---|---|---|---|---|---|---|---|
| I-max | 94 | 69.4 | 21.8 | 13.1 | 0.376 | 54.8 | 90.3 |
| I-top3 | 94 | 50.8 | 21.0 | 9.9 | 0.387 | 57.3 | 95.2 |
| I-mean | 94 | 50.0 | 16.9 | 6.6 | 0.320 | 41.1 | 90.3 |
| I-photo | 61 | 67.7 | 23.4 | 13.5 | 0.354 | 46.8 | 79.8 |
| I-illus | 89 | 78.2 | 12.1 | 7.5 | 0.277 | 43.5 | 76.6 |

Photo-only and illustration-only rank only the types that have a reference of that form; a type without one is not counted as a visual failure. Common-coverage subset: 110 records whose GT type has both forms.

| Comparison | n | ΔL2 [95% CI dup] | ΔMRR [95% CI dup] | gained/lost |
|---|---|---|---|---|
| I-top3-vs-R12b | 124 | -0.008 [-0.092, +0.078] | +0.011 [-0.041, +0.064] | 9/10 |
| I-mean-vs-R12b | 124 | -0.048 [-0.144, +0.048] | -0.056 [-0.124, +0.011] | 9/15 |
| I-photo-vs-R12b | 124 | +0.016 [+0.000, +0.050] | -0.022 [-0.045, +0.004] | 2/0 |
| I-illus-vs-R12b | 124 | -0.097 [-0.218, +0.026] | -0.099 [-0.206, +0.008] | 15/27 |
| I-photo-vs-R12b-common | 110 | +0.018 [+0.000, +0.057] | -0.014 [-0.037, +0.013] | 2/0 |
| I-illus-vs-R12b-common | 110 | -0.164 [-0.282, -0.045] | -0.158 [-0.262, -0.054] | 9/27 |
| I-photo-vs-I-illus-common | 110 | +0.182 [+0.058, +0.305] | +0.144 [+0.026, +0.260] | 29/9 |
