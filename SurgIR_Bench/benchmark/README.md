# benchmark/  (frozen UFG-SIC dual-view QA benchmark)

Built by `python scripts/prepare_dataset.py --dataset-root FGVC12_CVPR2025_Datasets --out benchmark`:

| file | content | read by |
|---|---|---|
| `questions.jsonl` | sample_id, images (`view`, path relative to dataset_root, sha256), question | inference |
| `ground_truth.jsonl` | sample_id, class_id, original_label, tray, L1, L2, L3, statuses, duplicate_group | evaluation only |
| `ufg_sic_dual_view_qa.jsonl` | full records (questions + answers + annotation status) | audit |
| `benchmark_manifest.json` | version, file hashes, image digest, counts, dev subset | both |
| `dataset_audit.json` / `.md` | pairing, integrity, duplicates, annotation checks, unverified labels | humans |
| `splits/dev30_seed42.json` | recorded 30-sample development subset | debugging |

Label-bearing files are **git-ignored**; copy this folder to the server (rsync/scp). Re-running
`prepare_dataset.py` on a frozen benchmark only verifies it and never overwrites it.
