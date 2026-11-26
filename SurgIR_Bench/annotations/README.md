# annotations/

Holds the three-level answer mapping used to build the benchmark (not modified by any code):

* `UFG_SIC_hierarchical_answers.json` - `classes[]` + `folder_mapping[]` (L1/L2/L3, variant_status, review_status, notes)
* `UFG_SIC_folder_answers.csv` - the same mapping, one row per tray/class folder

Both files are **git-ignored** (public repository, UFG-SIC redistribution licence not confirmed).
Copy them to the server together with `benchmark/` (see the main README, "Copy labels and benchmark").
