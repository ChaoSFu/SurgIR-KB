# Phase 8.0: oracle analysis

Generated 2026-12-10T01:52:05+00:00 by `SurgIR_Bench/scripts/phase8_eval.py` from `retrieval/phase8_dev_v2` (dev_v2, 124 records). L2 = evaluation-type accuracy (= R@1), F1 = L2 macro-F1; % values except MRR.

| Combination | Baseline L2 | Oracle L2 | Recoverable errors | R@5 ceiling | R@10 ceiling | R@20 ceiling | both / only base / only alt / both wrong |
|---|---|---|---|---|---|---|---|
| K00+R12b | 18.5 | 33.9 | 18.8 | 70.2 | 87.1 | 100.0 | 8/15/19/82 |
| K00+R13 | 18.5 | 33.1 | 17.8 | 66.9 | 76.6 | 83.1 | 16/7/18/83 |
| K00+R14 | 18.5 | 43.5 | 30.7 | 72.6 | 86.3 | 96.0 | 12/11/31/70 |
| R12b+R13 | 21.8 | 41.9 | 25.8 | 80.6 | 91.1 | 100.0 | 9/18/25/72 |
| K00+R12b+R13+R14 | 18.5 | 53.2 | 42.6 | 82.3 | 94.4 | 100.0 | - |

Baseline = the first method of the combination. Recoverable errors = baseline errors that another method of the combination gets right.

## Per GT family (L2 accuracy, K00 + R12b + R13 + R14)

| Family | n | K00 | R12b | R13 | R14 | Oracle |
|---|---|---|---|---|---|---|
| Clamps | 54 | 3.7 | 13.0 | 9.3 | 14.8 | 33.3 |
| Forceps | 22 | 27.3 | 31.8 | 36.4 | 45.5 | 45.5 |
| Needle Holders | 12 | 8.3 | 66.7 | 8.3 | 75.0 | 83.3 |
| Retractors | 12 | 33.3 | 8.3 | 41.7 | 50.0 | 58.3 |
| Scalpel Handles | 6 | 66.7 | 0.0 | 100.0 | 33.3 | 100.0 |
| Scissors | 18 | 33.3 | 22.2 | 50.0 | 44.4 | 83.3 |
