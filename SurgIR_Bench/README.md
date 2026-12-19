# SurgIR-Bench — E1: VLM zero-shot dual-view three-level instrument recognition

E1 is the first experiment of the MICCAI study *Training-Free Adaptive Discriminative Visual Retrieval
for Fine-Grained Surgical Instrument Recognition*. A frozen VLM receives the two views of one
UFG-SIC instrument: **Image 1 = topCam (top view)** and **Image 2 = sideView (side view)**. It must name the
instrument at three levels:

* **L1** family
* **L2** type
* **L3** variant (shape, structure, size)

E1 uses no external knowledge. There is no RAG, no candidate list, no few-shot examples, no training and no fine-tuning. Later
experiments (E2 text RAG, E3 FineG-RAG, E4 AD-VRAG) reuse the same benchmark, clients and evaluation.
They only change the inference method.

```
SurgIR_Bench/
├── configs/        e1_qwen35_9b_local.example.yaml, e1_closed_vlm_api.example.yaml, e1_mock.yaml,
│                   answer_aliases.json (frozen evaluation dictionary)
├── prompts/        zero_shot_v1.txt (the unified prompt, identical for all models)
├── annotations/    UFG_SIC_hierarchical_answers.json, UFG_SIC_folder_answers.csv      (git-ignored)
├── benchmark/      frozen QA benchmark + audit + dev split                            (git-ignored)
├── src/surgir_bench/
│   ├── dataset/    pairing.py, audit.py, annotations.py, benchmark.py, questions.py (inference-side loader)
│   ├── models/     base.py (BaseVLMClient, image anonymisation), local_qwen.py, api_client.py, mock_client.py
│   ├── methods/    zero_shot.py (E1), text_rag.py (E2), fineg_rag.py (E3), parsing.py
│   ├── knowledge/  fineg_kb.py (E3 FineG-RAG knowledge database built from SurgIR-KB)
│   ├── retrieval/  visual.py (E3 image-to-image retrieval with the KB's frozen DINOv2)
│   ├── evaluation/ normalization.py, scoring.py, metrics.py, error_analysis.py, ground_truth.py, evaluate.py
│   ├── reporting/  report.py
│   └── runner.py   incremental inference, resume, metadata
├── scripts/        prepare_dataset.py, run_experiment.py, evaluate.py, check_environment.py
├── tests/          pytest suite (offline; includes a tiny random Qwen3.5 model for the local backend)
├── knowledge/, retrieval/      E3 derived knowledge DB + retrieval results (manufacturer content, git-ignored)
├── FGVC12_CVPR2025_Datasets/   UFG-SIC images                                     (git-ignored)
└── results/        E1/<backend>/<model>/<run_id>/                                  (git-ignored)
```

## 1. What is and is not in Git

The GitHub repository is **public**. Only code, tests, prompts, config templates, the alias
dictionary and documentation are committed. These stay local and are copied to the server with `rsync`/`scp`:

* the UFG-SIC images
* model weights and Hugging Face caches
* `.env`, `configs/*.server.yaml` and `configs/*.local.yaml`
* `results/`, `logs/` and `reports/`
* the label-bearing files: `annotations/` and `benchmark/`, because the dataset redistribution licence is not confirmed

If the repository becomes private or the licence allows it, delete the `annotations/*` and `benchmark/*`
lines in `SurgIR_Bench/.gitignore` to version them.

## 2. Frozen benchmark (built once, on the Mac)

```bash
cd SurgIR-KB/SurgIR_Bench
python scripts/prepare_dataset.py --dataset-root FGVC12_CVPR2025_Datasets --out benchmark
```

**Pairing.** Within the same tray directory and the same class folder, `<id>_topCam.png` is paired with
`<id>_sideView.png` by exact prefix. Pairs are never matched by position, across folders or across trays. Missing views,
duplicate prefixes, unexpected names and corrupt images are recorded and excluded.

**Sample IDs.** IDs are stable and path-derived: `ufg_{tray}_{sha256('UFG-SIC|tray_dir|folder')[:8]}_{pair_id}`.
The smoke sample is `ufg_minor_f7591737_09` (minor, SCISSORS METZ CURVED 7, pair 09).

**Ground truth.** Ground truth comes from the existing answer mapping, unmodified. L3 is scored strictly only where
`variant_status == specified` and `review_status == draft_normalized`, following the label policy:
*adjudicate flagged rows before strict evaluation*.

**Result of the scan (benchmark v1.0):**

* 113 class folders (eye 41, major 34, minor 38) and 2,260 images, all 1000×1000 RGB PNG.
* 1,130 valid pairs (eye 410, major 340, minor 380) across 95 classes. There are 0 missing views, 0 corrupt images and 0 unexpected files.
* L3 is strictly evaluable for 860 samples and null for 130. 160 samples carry flagged labels.
* 18 classes appear in both the major and the minor tray with **byte-identical images**: 324 samples in 162 groups.
  Records are kept per tray (`duplicate_group` in the ground truth). The evaluation also reports a de-duplicated
  analysis on 968 unique samples. Apart from these copies, there are no near-duplicates across folders (4,096-bit dHash).
* A recorded development subset of 30 samples is stored as `benchmark/splits/dev30_seed42.json`. It has 10 samples per tray, 10 families and no duplicates.

**Retrieval splits v2** (`scripts/make_splits.py`, benchmark side; reads the ground truth, inference only gets the sample list).
The retrieval experiments are evaluated only on samples that retrieval can answer at all:

* the tray is major or minor (the eye tray is outside the catalogue scope of the KB: Aesculap, KLS Martin, Sklar general surgery);
* the GT class maps to a SurgIR-KB type (audit label rules), that type has FineG reference images, and its KB name or an alias
  is scored L2-correct for the GT with the frozen aliases.

This keeps 640 samples in 47 classes (major 320, minor 320). They are split inside every class by image pair, so the two copies
of a duplicate pair always stay on the same side: 2 image pairs per class go to dev, the rest to test. The 17 eligible dev30
samples (already inspected) and their duplicate copies are forced into dev.

| file | samples | image pairs | classes |
|---|---|---|---|
| `benchmark/splits/dev_v2_seed42.json` | 124 | 94 | 47 |
| `benchmark/splits/test_v2_seed42.json` | 516 | 394 | 47 |

The manifest (`splits_v2_seed42_manifest.json`) records the criteria, input hashes and every class with its KB type and its
dev/test counts; `splits_v2_seed42.md` lists the kept classes (GT -> KB mapping to review) and the dropped ones with the
reason. Written splits are frozen (`--overwrite` or another `--name` to change them). Full-benchmark runs need no re-run:
`compare_runs.py --sample-list` restricts them to a split.

```bash
python scripts/make_splits.py --dry-run          # counts only
python scripts/make_splits.py                    # writes benchmark/splits/{dev,test}_v2_seed42.json + manifest + report
rsync -avR benchmark/splits user@server:/path/to/SurgIR-KB/SurgIR_Bench/
```

If `benchmark/benchmark_manifest.json` already exists, the same command **only verifies**: it rescans the images,
recomputes and compares the hashes, and writes the result to `reports/benchmark_verification.json`. Exit code 2 means a mismatch; do not run formal
experiments in that case. It overwrites only with `--overwrite --version X`.

## 3. Local (Mac) development: offline only

```bash
cd SurgIR-KB/SurgIR_Bench
python -m pip install -r requirements.txt          # or reuse the SurgIR-KB .venv
python -m pytest tests -q                            # 103 tests, offline
python scripts/run_experiment.py --config configs/e1_mock.yaml --smoke
python scripts/run_experiment.py --config configs/e1_mock.yaml --limit 30 --seed 42
```

The mock backend returns configured strings. Its reports are labelled **MOCK** and are not experimental results.

## 4. GPU server: first deployment

```bash
git clone git@github.com:ChaoSFu/SurgIR-KB.git
cd SurgIR-KB
git checkout bench/e1-zero-shot          # until the branch is merged into main
cd SurgIR_Bench

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-local.txt    # local Qwen3.5 backend (reuse an existing CUDA torch / conda env if present)
pip install -r requirements-api.txt      # API backend
```

**Copy the labels, the benchmark and the images.** Run this from the Mac, inside `SurgIR-KB/SurgIR_Bench`:

```bash
rsync -avR annotations benchmark user@server:/path/to/SurgIR-KB/SurgIR_Bench/
rsync -av FGVC12_CVPR2025_Datasets/eye_tray_images_fgvc12 FGVC12_CVPR2025_Datasets/major_tray_images_fgvc12 \
      FGVC12_CVPR2025_Datasets/minor_tray_images_fgvc12 user@server:/data/UFG-SIC/
```

**Model weights.** Download them once yourself, for example
`hf download Qwen/Qwen3.5-9B --local-dir /data/models/Qwen3.5-9B`. The code never downloads weights:
`local_files_only: true` is the default.

**Server configs.** These files are git-ignored:

```bash
cp configs/e1_qwen35_9b_local.example.yaml configs/e1_qwen35_9b_local.server.yaml   # set dataset.root, model.model_path
cp configs/e1_closed_vlm_api.example.yaml configs/e1_closed_vlm_api.server.yaml     # set model.name, model.base_url
cp .env.example .env && chmod 600 .env                                                # put VLM_API_KEY here
set -a; source .env; set +a
```

**Checks.**

```bash
python scripts/check_environment.py --config configs/e1_qwen35_9b_local.server.yaml
python scripts/check_environment.py --config configs/e1_closed_vlm_api.server.yaml
python scripts/prepare_dataset.py --dataset-root /data/UFG-SIC --out benchmark     # verify the frozen benchmark on the server
```

`check_environment.py` reports Python, torch, transformers (and whether they support multimodal Qwen3.5), CUDA, the GPU
and its memory, the checkpoint type, the dataset, the benchmark hashes, and whether the API key variable is set. It never prints the key itself.
Add `--deep` to hash every image.

## 5. Updating the code on the server

```bash
cd SurgIR-KB
git status                 # must be clean
git pull --ff-only
cd SurgIR_Bench
```

If `git status` shows local modifications or `git pull --ff-only` refuses because of a conflict, stop and resolve it manually
(`git stash`, or commit the local change on its own branch). Do **not** use `git reset --hard`.

## 6. Running E1

Use tmux for long runs: `tmux new -s surgir-e1`. Detach with `Ctrl-b d` and reattach with `tmux attach -t surgir-e1`.

```bash
# smoke test: the confirmed Metzenbaum pair (minor / SCISSORS METZ CURVED 7 / 09)
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --smoke
python scripts/run_experiment.py --config configs/e1_closed_vlm_api.server.yaml --smoke
# or any single sample
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --limit 1

# small-scale run: 30 samples, seeded round-robin over trays and classes (identical for every model)
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --limit 30 --seed 42
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json

# full benchmark (1,130 samples)
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml
python scripts/run_experiment.py --config configs/e1_closed_vlm_api.server.yaml --yes    # --yes = cost authorised

# resume after an interruption
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --resume

# re-evaluate a finished run
python scripts/evaluate.py --run-dir results/E1/local/Qwen3.5-9B/<run_id>
```

**Optional flags:**

* `--sample-id ID[,ID]` (repeatable), `--tray eye|major|minor`, `--class-name "CLAMP KELLY 6"`
* `--limit N`, `--seed S`, `--sample-list FILE`, `--smoke`
* `--dataset-root`, `--benchmark-root`, `--model-path`, `--model-name`, `--output-dir`
* `--overlay FILE` (repeatable): merges a partial config on top of `--config`, before `--set`. Each overlay's path and hash are
  recorded in `experiment_config.json` and in `experiment_metadata.json` -> `config_overlays`.
* `--resume`, `--run-id`, `--new-run`, `--yes`, `--no-eval`

**Decoding settings.** There are three settings, and each answers a different question:

| setting | used for | decoding |
|---|---|---|
| **main** (the experiment configs) | the paired E1-E4 method comparison and every paper claim about the methods | thinking off, greedy (`do_sample: false`; API `temperature: 0`) |
| **thinking check** (`--overlay configs/decoding/thinking_local_qwen.yaml`) | robustness: does the gain hold when the model runs in its recommended state? | thinking on, sampling with the checkpoint's own defaults, `max_new_tokens: 8192`, seeds 1-3 |
| **API reference** (`--overlay configs/decoding/api_provider_default.yaml`) | a closed model as a reference point, outside the paired comparison | provider default: thinking as shipped, temperature not sent, `max_output_tokens: 8192`, `timeout: 600` |

* **Why the main setting is deterministic.** The claims are about the methods, so E1-E4 must share one model state. With greedy
  decoding the same input always gives the same output, so a sample that E3 gets right and E1 gets wrong differs only because of
  retrieval, and the paired McNemar test and bootstrap apply. A sampled run is one random draw, and a reliable difference would
  need several seeds per experiment.
* **Why there is a thinking check.** The vendor recommends sampling in thinking mode and advises against greedy decoding there,
  so the main setting is not the model's recommended state. Reviewers can fairly ask whether a zero-shot baseline with thinking
  closes the gap. Run E1 and the final method with the same overlay and the same seeds, and report the mean and spread over
  seeds next to the main result. If the gain disappears, report that too.
  * Sampling values left `null` come from the checkpoint's `generation_config.json`. The checkpoint defaults are recorded in
    `model.checkpoint.generation_defaults` and the values actually used in `model.effective_generation_config`. Compare them with
    the model card before the first run.
  * Each call is seeded from `generation.seed` and its own input (text and pixels), so a sampled output does not depend on sample
    order, resume or other samples. Batching would break this, hence `batch_size: 1`.
  * The thought is split from the answer at the `</think>` token, by token id, so this works whether or not the tokenizer treats
    the tag as special. `raw_response` is the answer only; the thought is kept in `extra.reasoning` and counted in
    `reasoning_tokens`. A thought that hits the token limit gives an empty answer (`thought_closed: false`, `finish_reason: length`).
    It is counted as truncated and never scored from the thought's text.
  * The client warns about thinking with greedy decoding, thinking with fewer than 2048 new tokens, and sampling with `batch_size` > 1.
* **The API reference.** A closed model is not part of the paired comparison, so it runs in its provider-default state. Its
  outputs are not guaranteed to be reproducible even at temperature 0. The client records `reasoning_tokens` (when the provider
  reports them) and `extra.reasoning_chars`. A no-thinking API variant is a separate run with `model.extra_body`, and must be
  named as such.
* `compare_runs.py --strict` refuses to compare runs whose decoding differs. Compare main runs with main runs, thinking runs with
  thinking runs of the same seed, and use the API reference without `--strict`.

```bash
# thinking check (local; repeat for seeds 2 and 3, and for the final method's config)
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --overlay configs/decoding/thinking_local_qwen.yaml --sample-list benchmark/splits/dev30_seed42.json
python scripts/run_experiment.py --config configs/e1_qwen35_9b_local.server.yaml --overlay configs/decoding/thinking_local_qwen.yaml --set generation.seed=2 --sample-list benchmark/splits/dev30_seed42.json
# API reference
python scripts/run_experiment.py --config configs/e1_closed_vlm_api.server.yaml --overlay configs/decoding/api_provider_default.yaml --smoke
```

Environment variables `SURGIR_DATASET_ROOT`, `SURGIR_BENCHMARK_ROOT`, `SURGIR_MODEL_PATH` and `SURGIR_OUTPUT_DIR` override
the config. CLI flags override both.

**Resume and isolation.**

* Every run stores `run_fingerprint.json`, which covers the model (checkpoint config hash or API model and endpoint), the prompt hash,
  the benchmark version and questions hash, the generation parameters, the method, the input mode, the image preprocessing and the parser version.
* `--resume` continues only a run whose fingerprint and sample list are identical. Otherwise it stops and lists the differences.
* Without `--resume`, an identical existing run is also continued. `--new-run` forces a fresh run.
* Samples that already have an answer, including unparseable ones, are **never sent again**. Only samples with no record or with a
  service or inference error are retried.
* The local and API backends never fall back to each other.
* API runs with more than `run.api_confirm_threshold` (default 30) pending samples stop before any call. They print an
  estimated cost, based on the token counts of earlier calls and `model.pricing`, and continue only with `--yes`.

**Progress.** Progress is printed per sample: done/total, successes, parse errors, inference errors, average latency and ETA.
Every finished sample is appended to `predictions.jsonl` immediately, with fsync, and logged to `run.log`.

## 7. Outputs

Each run writes to `results/E1/{local|api|mock}/{model_name}/{run_id}/`:

| file | content |
|---|---|
| `experiment_config.json` | resolved config, paths, CLI arguments |
| `experiment_metadata.json` | git SHA, branch and dirty flag; benchmark version and hashes; GT version; prompt version and hash; model identity (checkpoint hashes, HF snapshot, dtype, device map, effective generation config, **effective thinking state**); Python and package versions; GPU; sessions with start and end times; seed; full sample list |
| `run_fingerprint.json`, `sample_list.json` | resume guard, selected samples |
| `predictions.jsonl` | per sample: raw response, parsed prediction, status, error, latency, tokens (input, output, reasoning), cost, model version, retry attempts, images sent (original and sent size), resolution seen by the model |
| `evaluated_results.jsonl` | per-sample scoring (L1, L2, L3 attributes, error type) |
| `metrics.json` | all metrics with numerators and denominators |
| `metrics_by_tray.csv`, `metrics_by_family.csv`, `metrics_by_class.csv`, `attribute_metrics.csv` | breakdowns |
| `confusion_pairs.csv`, `error_cases.jsonl` | confusions at L1, L2 and variant level; every non-correct case with its raw response |
| `confusion_matrix_L1.png`, `confusion_matrix_L2.png` | row-normalised confusion matrices |
| `report.md` | dataset, configuration, overall, per-tray, per-family and per-class results, attributes, confusions, failure cases, Unknown and failure rates, speed and cost, limitations |

## 8. Evaluation rules (`configs/answer_aliases.json`, current version aliases_v2)

**Versions.**

* aliases_v1 was frozen before any model result existed.
* aliases_v2 (2026-11-27) adds a single L1 synonym: "Tweezers" counts as Forceps. You accepted it from
  `configs/alias_review_candidates.yaml` after the dev30 runs and before any full-benchmark result was viewed.
* L2 and L3 rules are unchanged. Every run is re-evaluated with the current version, which `metrics.json` records as
  `aliases_version` together with the file hash.

**Parsing.**

* Model output is parsed in this order: `<think>` blocks are stripped, then the whole text is tried as JSON, then a fenced block, then the first balanced `{...}` object holding L1, L2 and L3 keys.
* There is no repair and no second request.
* A response that is not exactly one JSON object is reported as format non-compliance.

**L1.** An exact alias is tried first. Otherwise the head noun that occurs last decides the family ("tissue forceps" → Forceps).
"Hemostat" and "hemostatic forceps" map to **Clamps**, as in UFG-SIC. A diagnostic metric with Clamps and Forceps merged is reported separately.

**L2.** L2 strings are compared as a canonical token bag:

* case, accents, hyphens, plurals and abbreviations are normalised (metz → metzenbaum, needle driver → needle holder, …);
* variant words and generic descriptors (tissue, dissecting, eye, …) are dropped;
* a missing head noun is completed from the predicted L1;
* each GT type has its own list of approved alternative names (e.g. Kelly Clamp = Kelly Hemostat = Kelly Hemostatic Forceps).

There is **no fuzzy matching**. Uncertain equivalences are listed under `pending_review` and are not applied. Examples are
"Westcott scissors", which could be either Westcott type, and "Castroviejo forceps".

**L3.** L3 is parsed into attributes:

* curvature, length_mm, tip_size_mm, gauge, tooth_pattern, locking and prong_count;
* other attributes such as tip type, blade size, delicacy, size class, connector, material, patient size and handle length.

Strict L3 is correct only if every GT attribute is present and equal. A partial specification earns per-attribute credit only.
Extra predicted attributes are not penalised, but their rate is reported.

**Lengths.**

* Inch values must equal the nominal size (5 1/4 = 5.25 in).
* Metric values are compared after exact conversion with a pre-registered ±3% tolerance: manufacturer metric sizes deviate ≤1.6%, while same-type GT sizes differ by at least 6.7%.
* Agreement under exact conversion alone is reported as a sensitivity metric.

**Unknown** is never counted as correct and is not treated as a justified abstention.

**Metrics.** Every rate is reported **end-to-end** (failures count as not recognised) and **on valid outputs**, with
denominators. The metrics are:

* accuracy at L1, L2 and strict L3;
* L3 given a correct L2;
* full identity (L2 and L3);
* hierarchical exact match;
* attribute accuracy;
* macro-F1 at L1, L2 and full class;
* Unknown rates per level;
* JSON parse failure and inference failure rates;
* latency, tokens and cost.

Costs and tokens that the backend does not report stay `null`.

**Breakdowns.** Results are broken down by tray, family, class, review status and error type:

* Wrong Instrument Family
* Correct Family but Wrong Type
* Correct Type but Wrong Variant
* Missing Variant Attribute
* Incorrect Size
* Incorrect Curvature
* Unknown Prediction
* Invalid Response

Any change to the rules requires a new alias version and re-evaluation of every run. It must not be motivated by test results.
Use only `benchmark/splits/dev30_seed42.json` for debugging.

## 9. Backends

* **Local** (`local_qwen.py`): Qwen3.5-9B from `model_path`.
  * It is loaded once with `AutoModelForImageTextToText` and the class is checked to be `Qwen3_5ForConditionalGeneration`; the text-only `Qwen3_5ForCausalLM` is rejected. The processor is `AutoProcessor` (`Qwen3VLProcessor`).
  * Inference runs in eval mode under `torch.inference_mode()`, with greedy decoding by default. Sampling knobs from the checkpoint are unset when `do_sample: false`; with `do_sample: true` the checkpoint's values are used unless the config sets them (see "Decoding settings" in section 6).
  * `enable_thinking` is a chat-template variable. It is passed only if the template uses it, and the effective state is read back from the rendered prompt. With thinking on, the answer is separated from the thought at the `</think>` token.
  * There are clear errors for a missing path, a text-only checkpoint, a missing processor, no CUDA, OOM and an old transformers.
  * Verified offline against a tiny randomly initialised Qwen3.5 model; see `tests/test_local_qwen_tiny.py`.
* **API** (`api_client.py`): OpenAI-compatible `POST {base_url}/chat/completions`.
  * Both images are sent as clean base64 PNGs, followed by the prompt.
  * There are no tools and no web search.
  * The key comes from the environment variable named by `api_key_env`.
  * Retries happen only on transport errors and HTTP 408, 409, 425, 429 and 5xx.
  * Tokens, reasoning tokens and cost are recorded when the provider reports them.
  * Other native APIs plug in through `PROVIDERS`.
* **Image anonymisation.** Pixels are copied into a fresh image, so no file name, PNG text chunk, EXIF or ICC data reaches the model.
  The original resolution of 1000×1000 is sent by default; `image.max_side` and `image.max_pixels` only downscale. The original size, the sent size and
  the size seen by the vision tower are recorded.

## 10. E3: VLM + FineG-RAG (re-implementation)

Paper: L. Jin, C. Lin, X. Xiang, Y. Sun, Z. Li, J. Tang, *FineG-RAG: Fine-Grained Retrieval-Augmented Generation for
Multimodal Large Language Models*, IEEE TCSVT 36(6), 2026 (doi 10.1109/TCSVT.2026.3686876). **No official code was found** (paper and
web search, 2026-11-26). The re-implementation follows the paper and adapts it to SurgIR as follows. All settings were fixed before any E3 result.

| FineG-RAG (paper) | E3 here |
|---|---|
| knowledge DB from the dataset's training images | SurgIR-KB only: 97 canonical instrument types, 901 single-type official images (no benchmark image is used) |
| per class: k-means++ with K=5 on encoder features, image nearest each centre | identical (K=5, k-means++, best of 10, Euclidean on L2-normalised vectors); multi-type images and near-duplicates removed first → 373 representative images for 94 types |
| encoder DINOv2-L (DFN for cars) | the KB's frozen DINOv2-B (`facebook/dinov2-base`, pinned revision, CLS+mean-patch, 448 px); query and reference vectors share one space |
| expert-crafted descriptions: hierarchical / appearance / category-specific | the same three perspectives, generated **deterministically from SurgIR-KB facts** (family and aliases; documented differences to similar types from the discriminative cards; common attributes and catalogue variant ranges; specialties and manufacturer-specific designs). No LLM, nothing invented |
| image-to-image retrieval, top-m with m=1 | identical; dual-view query: similarity = mean of the top-view and side-view cosines (`max`, `top_only` and `side_only` are available) |
| prompt: query image + groups of retrieved images with descriptions + 4 steps | `prompts/fineg_rag_v1.yaml`: the paper's wording, two query images, then Group i images, Description i, the 4 steps, then the unchanged E1 three-level JSON task (interleaved images and text) |
| variants RAG-D / RAG-(I+D) | `fineg.augmentation: description_only` / `image_description` (default) |
| evaluation: multiple choice (rAcc / cAcc / aAcc) | **not used**: E3 keeps the open-ended E1 evaluation (same benchmark, aliases and metrics) so E1–E4 stay comparable |

Pipeline (steps 1–3 run on the Mac; they need torch and the cached DINOv2-B):

```bash
python scripts/build_fineg_kb.py --kb-root .. --out knowledge/fineg_kb_v1
python scripts/retrieve_fineg.py --fineg-kb knowledge/fineg_kb_v1 --out retrieval/fineg_kb_v1__mean --fusion mean
python scripts/evaluate_retrieval.py --retrieval retrieval/fineg_kb_v1__mean --sample-list benchmark/splits/dev30_seed42.json
python scripts/preview_prompt.py --config configs/e3_mock.yaml --smoke      # exactly what the VLM receives
python scripts/run_experiment.py --config configs/e3_mock.yaml --sample-list benchmark/splits/dev30_seed42.json   # offline pipeline check
rsync -avR knowledge/fineg_kb_v1 retrieval/fineg_kb_v1__mean user@server:/path/to/SurgIR-KB/SurgIR_Bench/
```

On the server, copy `configs/e3_fineg_rag_qwen35_9b_local.example.yaml` (or `e3_fineg_rag_api.example.yaml`) to `*.server.yaml`. Then:

```bash
python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --smoke
python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json
python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml
```

Results are written to `results/E3/{backend}/{model}/{run_id}/`. They contain the same files as E1, plus:

* the retrieved groups for every sample in `predictions.jsonl`;
* report section 12 with the retrieval diagnostics: GT-type hit of the shown group, L2 accuracy when retrieval hits vs misses, how often the model copies the retrieved type, and whether copying the KB name would score as correct.

The GT→KB-type mapping uses the KB's audit-only label rules, which are unreviewed; 86 of 95 classes map. Every `fineg.*` setting
(`top_m`, `augmentation`, `group_images`, `perspectives`, `reference_max_side`, the knowledge DB and the retrieval file) is part of the run
fingerprint. Paper ablations therefore become separate runs:

* RAG-D;
* an m sweep;
* all K representatives per group;
* single perspectives;
* view fusion;
* a photo-only knowledge DB (`build_fineg_kb.py --modalities photo --out knowledge/fineg_kb_v1_photo`).

Compare these on the dev split only.

**Retrieval-only result (no VLM; fixed settings, full benchmark, 1,040 samples whose class maps to a KB type):**

* The GT type is the top-1 retrieved image for **8.9%** of samples (eye 8.6%, major 6.5%, minor 11.4%).
* Within the top 3 images: 19.6%. Within the top 5 types: 32.0%.
* Retrieval concentrates on a few "hub" types: Crile, Kelly and Iris forceps take 59% of all top-1 retrievals.

The cause is the domain gap between official catalogue images (white background, 66% line drawings) and tray photographs (blue tray, holder,
grazing side view). With m = 1, most E3 prompts will therefore show a wrong reference type. Whether the VLM is helped or misled is
exactly what the E3 run measures, through report section 12. This motivates the adaptive retrieval of E4.

### E3 development-split findings and variants (2026-11-27)

These are findings on the 30 development samples (`benchmark/splits/dev30_seed42.json`), Qwen3.5-9B. They are not results.

* **E1 baseline:** L1 26.7% (46.7% with Clamps and Forceps merged), L2 0/30. The model never produced an eponymous type name, and
  answered "Surgical Instrument" as the family for 11/30 samples.
* **E3:** L1 63.3%, L2 2/30. The model copied the retrieved type in 28/30 samples. L2 was correct only where retrieval was correct
  (2/2), and wrong whenever it was not (0/26). Copying the retrieved KB family name alone would score L1 on exactly 19/30 samples, the
  same as E3's L1.
* **Retrieval granularity:** the KB family of the top-1 retrieved type matches 39% of the time; the KB group, 57%; the exact type, 7%.
* **Specification copying:** the model copied SKU sizes from the "Example catalogue names" of the description into L3 (e.g. "5-1/2 inch").

The report diagnostics now include:

* `kb_family_hit_group1` and `kb_group_hit_group1` (same family / group as the GT type in the KB taxonomy);
* `copied_family_would_score_L1`;
* `L3_numbers_found_in_reference` (numbers in L3 that also occur in a shown description).

**Variants.** Explore them on the dev split only; the original E3 (v1, m = 1) stays the paper-faithful result.

* `knowledge/fineg_kb_v2`: descriptions without catalogue example names. It is built with `build_fineg_kb.py --no-catalogue-examples`
  and keeps the same images, vectors and retrieval rankings as v1. Its retrieval file is `retrieval/fineg_kb_v2__mean`, made with
  `retrieve_fineg.py --query-vectors-from retrieval/fineg_kb_v1__mean/query_vectors.npz`, so no re-encoding is needed.
* Any config value can be overridden from the command line with `--set` (e.g. `--set fineg.top_m=3`). Every setting is part of the run
  fingerprint, so each variant gets its own run directory.

```bash
rsync -avR knowledge/fineg_kb_v2 retrieval/fineg_kb_v2__mean user@server:/path/to/SurgIR-KB/SurgIR_Bench/      # from the Mac
python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json \
       --set fineg.knowledge_root=knowledge/fineg_kb_v2 --set fineg.retrieval_root=retrieval/fineg_kb_v2__mean
python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json --set fineg.top_m=3
python scripts/run_experiment.py --config configs/e3_fineg_rag_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json --set fineg.augmentation=description_only
python scripts/evaluate.py --run-dir results/E3/local/Qwen3.5-9B/<run_id>       # re-evaluate older runs to add the new diagnostics
python scripts/compare_runs.py --runs <E1 run> <E3 run> <E3 variant run> --labels E1 E3 E3-v2 --samples --out reports/compare_dev30.md
```

**Comparing runs** (`scripts/compare_runs.py`, evaluation side only). Runs are compared on their common samples, each against the
first run given:

* **Comparability.** The script checks the transformers / torch versions, the Python env (when recorded), the model checkpoint
  (config and weights-index hashes, shards, dtype, thinking), the generation parameters (do_sample, max_new_tokens, temperature,
  top_p, top_k, repetition_penalty), image preprocessing, the benchmark (questions hash, content hash), the ground-truth version,
  the parser, the alias dictionary (version and hash), the scoring rules, and the ordered sample list. A field that an old run did
  not record is shown as `unknown`; it never causes a crash.
* **`--strict`** refuses with exit code 2 and writes nothing if any of these differ, or if one run did not record one of them (the
  Python env only counts when every run recorded it). Use it for every number that goes into the paper. Without `--strict`, the
  differences are printed as a warning and the comparison is diagnostic only.
* **Paired differences** for L2 (the primary endpoint), L1 and merged L1:
  * the difference with a 95% percentile CI from a cluster bootstrap (`--bootstrap 10000`, `--seed 0`);
  * the discordant counts and an exact two-sided McNemar p-value (sample level).
* **Bootstrap unit** (`--cluster`):
  * `duplicate_group` (default): byte-identical image pairs kept in both trays are resampled together, and every other sample on
    its own.
  * `class`: all samples of a GT class are resampled together. This is conservative and is the unit to use when the claim should
    hold for other instrument classes. Example: the E3 − E1 L2 difference on the full benchmark is +0.042, with a 95% CI of
    [+0.022, +0.061] by duplicate group and [−0.011, +0.101] by class. (Those two runs also differ in their library versions, so
    `--strict` refuses them.)
  * `sample`: single samples.
* **`--sample-list`** restricts every run to a split (e.g. `benchmark/splits/test_v2_seed42.json`). Every run must contain
  the whole split (in strict mode the ordered sample list is compared on the split), so full-benchmark runs and runs made on the
  split itself can be compared. Run-level retrieval diagnostics are left out, because they were computed on each run's own samples.

```bash
python scripts/compare_runs.py --runs <E1 run> <E3 run> <E4 run> --labels E1 E3 E4 --strict --out reports/compare_dev30.md
python scripts/compare_runs.py --runs <E1 run> <E4 run> --strict --cluster class        # conservative CI
python scripts/compare_runs.py --runs <E1 full> <E3 full> <E4 test run> --labels E1 E3 E4 --sample-list benchmark/splits/test_v2_seed42.json --strict
```

Candidate synonyms observed on the dev split are kept, unapplied, in `configs/alias_review_candidates.yaml`
(e.g. "Tweezers" for Forceps). Decide them before looking at full-benchmark results; accepting any of them means a new aliases
version and re-evaluating every run.

## 10b. E2: VLM + Text RAG (SurgIR-KB Text Knowledge Base)

**Two calls per sample.** Both calls get the same two anonymised query images.

1. **Describe call** (`prompts/e2_describe_v1.txt`). The model returns JSON with the visible features (overall shape, handle,
   joint/lock, working end, tip, curvature, other) and up to three candidate names. It is asked to describe only what is visible.
2. **Retrieval.** The description and the candidate names form the text query (`text_rag.query_mode`: `description+candidates` by
   default, or `description`, or `candidates`).
   * Search uses `surgir_kb.text_kb.retrieval.TextRetriever` over the released corpus: BM25, the top 5 entries, type and variant
     cards, one entry per instrument type.
   * No filters are applied, so nothing derived from ground truth can reach retrieval.
   * The model is never asked again. How the query is built is set by `text_rag.query_builder`:
     * `strict_v2` (default): only the fields of the query mode are used. `description` uses the seven feature fields,
       `candidates` uses `candidate_names`, and `description+candidates` uses both. Unknown and empty values are dropped item by
       item, and other keys are ignored (listed in `retrieval.ignored_keys`). If the output is not valid JSON, its raw text is the
       query only in `description+candidates`, because it cannot be split into the two parts. Otherwise the query is empty,
       nothing is retrieved, and the answer prompt says that no entries were found. `retrieval.empty_reason` records why:
       `unparseable_description`, `requested_fields_missing`, `requested_fields_empty_or_unknown`, `empty_description`, or
       `no_hits` (BM25 found nothing).
     * `legacy_v1`: the builder of the first E2 runs, kept so they can be reproduced. JSON without the requested fields fell back
       to all its string values, and raw text was used in every mode. As a result `description` could retrieve with the
       candidate names and `candidates` with the description. Runs made with it keep their old fingerprint.
     * `python scripts/check_e2_queries.py --run-dir <E2 run>` rebuilds a finished run's queries from its recorded descriptions
       with another builder or mode, with no model call, and counts how many would change.
3. **Answer call** (`prompts/e2_text_rag_v2.yaml`). The prompt holds the retrieved entries, an instruction to use an entry only if it
   matches the images and to answer directly, and **the unchanged E1 task**, so all experiments share one output format and one
   evaluation.
   * v2 adds "Answer directly: do not describe the images, compare the entries or explain your reasoning". With v1 the model wrote a
     comparison of the entries first, and in the smoke run it reached the 512-token limit before the JSON. v1 is kept for that run.
   * `max_new_tokens` stays 512 as in E1/E3 (their answers stay under 100 tokens). An answer that reaches the limit is recorded
     as `finish_reason: "length"` and counted in `output_truncated_rate`; it is never re-requested.

Every prediction records:

* the description, the query and its source;
* the retrieved entries (card, type, score);
* tokens and latency summed over both calls.

The fingerprint includes the text-KB version, the corpus hash, the describe-prompt hash, `query_mode`, `query_builder` (absent for
`legacy_v1`), `top_k`, the card types, the de-duplication and the backend.

**Diagnostics** (report section 12; evaluation side only):

* Retrieval hits: the GT type is the top-1 entry or among the shown entries; KB family and group hit of the top-1 entry.
* L2 accuracy when the GT type is or is not among the shown entries.
* `query_sources` and `empty_retrieval_reasons`: how each query was built and why a retrieval was empty.
* `description_query_names_a_candidate` (`description` mode only): the description fields themselves contain one of the model's
  own candidate names, so the sample is not a clean description-only ablation. This is an exact, case-insensitive match, so it is a
  lower bound.
* How often the answer follows the top-1 entry.
* `own_first_candidate_L2_correct`: the model's own first candidate name, before retrieval.
* `retrieval_fixed_answer` / `retrieval_broke_answer`: retrieval changed a wrong first candidate into a correct L2, or a correct
  one into a wrong L2.

**Deployment.** The text KB release is git-ignored. Copy it once from the machine that built it. From the SurgIR-KB root on the Mac
(≈ 58 MB):

```bash
rsync -avR data/text_knowledge/*.jsonl data/text_knowledge/knowledge_manifest.json indexes/text user@server:/path/to/SurgIR-KB/
```

Then, on the server (`text_rag.text_kb_root` defaults to `../data/text_knowledge` relative to `SurgIR_Bench/`):

```bash
cp configs/e2_text_rag_qwen35_9b_local.example.yaml configs/e2_text_rag_qwen35_9b_local.server.yaml   # set dataset.root, model.model_path
python scripts/preview_prompt.py --config configs/e2_text_rag_qwen35_9b_local.server.yaml --smoke      # describe prompt, query, entries, answer prompt
CUDA_VISIBLE_DEVICES=0 python scripts/run_experiment.py --config configs/e2_text_rag_qwen35_9b_local.server.yaml --smoke
CUDA_VISIBLE_DEVICES=0 python scripts/run_experiment.py --config configs/e2_text_rag_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json
CUDA_VISIBLE_DEVICES=0 python scripts/run_experiment.py --config configs/e2_text_rag_qwen35_9b_local.server.yaml
python scripts/compare_runs.py --runs <E1 run> <E2 run> <E3 run> --labels E1 E2 E3 --out reports/compare.md
```

An E2 run makes two model calls per sample, so it takes about twice as long as E1 (≈ 11 s per sample on one GPU with the PyTorch
fallback kernels). Offline pipeline check: `python scripts/run_experiment.py --config configs/e2_mock.yaml --smoke`.

## 10c. E4: AD-VRAG (adaptive discriminative visual retrieval)

E4 (`experiment.method: ad_vrag`) makes at most two VLM calls per sample. Encoders and the VLM stay frozen; the knowledge
bases are read-only; inference reads only `questions.jsonl`, the anonymised images and official KB evidence.

1. **Global recall.** The query vectors from E3 (`retrieval/fineg_kb_v1__mean/query_vectors.npz`, checked against the
   benchmark and encoder) are compared with every FineG representative image and aggregated per KB type. The pool holds the
   best `candidates_k` (5) distinct types, one image each. Per-view rankings, the fused ranking (`fusion: mean` = E3 ranking,
   or `rank` = reciprocal-rank fusion) and the cosine margin are recorded. Ties are broken by type id.
2. **Trigger.** Local verification is attempted when a configured condition fires: low fused cosine margin, top-2 in the
   same KB family, or (off by default) top-1 disagreement between the views. `trigger.policy: always | never` are variants.
3. **Evidence.** Pairs among the top `verify_top_n` (3) candidates are looked up in the E4 package (`knowledge/e4_kb_v1`,
   `scripts/build_e4_kb.py`). An attribute is usable only if both candidates have values backed by official facts, the values
   are disjoint, and no metric scale is needed. Up to `max_attributes` (2) are chosen; with none, the sample gets the global
   answer (`fallback_reason`).
4. **Observe call.** Only the two query images and the feature questions are shown, with the part, the observability
   conditions and the attribute's KB-wide value vocabulary. No candidate names, reference images or candidate values are shown.
   The answer (image, 0-1000 box, visibility, issues, value) is validated. Not visible, occluded, reflections, invalid boxes
   and invalid values all count as missing evidence and are never re-requested.
5. **Part retrieval** (`evidence: cards_parts`). The observed box is cropped from the query image (box recorded) and encoded
   with the KB DINOv2 encoder (local weights only, self-check against the stored KB part vectors). For each candidate of the
   pair, the most similar verified official close-up of a compatible part is chosen. Products that document the attribute
   are preferred. Without this step the run is labelled **card mode**.
6. **Answer call.** The query images and candidates are shown. Only when a feature was observed are the documented
   differences (with product coverage and manufacturers), the model's own observation and the close-ups added. The open-ended
   task is identical to E3; no forced choice.

Controls (same pool, task and budget): `mode: global` (global references only, one call) and `mode: generic_observe`
(equal-call control: on the samples E4 would verify, a general morphology observation, then the same pool with extra
global images up to the part-image budget and no difference cards). `trigger.policy: always` gives the always-verify mode.

```bash
python scripts/build_e4_kb.py --kb-root .. --out knowledge/e4_kb_v1          # on the Mac (SurgIR-KB machine)
rsync -avR knowledge/e4_kb_v1 user@server:/path/to/SurgIR-KB/SurgIR_Bench/  # + knowledge/fineg_kb_v1 and retrieval/fineg_kb_v1__mean if missing
python scripts/run_experiment.py --config configs/e4_mock.yaml --smoke         # offline pipeline check
python scripts/e4_candidate_stats.py --config configs/e4_ad_vrag_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json
CUDA_VISIBLE_DEVICES=0 python scripts/run_experiment.py --config configs/e4_ad_vrag_qwen35_9b_local.server.yaml --smoke
CUDA_VISIBLE_DEVICES=0 python scripts/run_experiment.py --config configs/e4_ad_vrag_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev30_seed42.json
```

`e4_candidate_stats.py` prints, without labels, the margin distribution, view disagreement, same-family rate, the share with
usable evidence and trigger rates per threshold. `--recall` adds the evaluation-side Recall@K of the pool. Settings are fixed
on dev30 before any full run. Report section 12 gives the evidence funnel with denominators (mappable, KB has a reference,
in the pool, card available, feature observed, L2 correct), paths, fallbacks, observation outcomes, candidate following,
calls per sample and p95 latency.

Package built 2026-11-28 from the current SurgIR-KB (`e4_kb_v1`, unreviewed): 485 type-vs-type cards, 97 pairs with a usable
attribute (107 attributes; 132 size attributes excluded as needing a scale), and 665 verified part images of 74 types.
Kelly/Crile keeps serration extent and jaw-to-shank ratio; Mayo/Metzenbaum has no usable difference and falls back.
dev30 (inference side): median cosine margin 0.004, view top-1 disagreement 93%, usable evidence in the top-3 pairs 47%.

## 10d. Retrieval diagnostics, stage 1 (dev_v2 only)

Basic retrieval mechanisms tested on their own, before any further E4 work. Rules: the 124 dev_v2 samples only (test
splits are refused), frozen DINOv2-base, read-only KBs, E3 and the existing E4 untouched, no VLM call; the rankings are
written without ground truth (`scripts/retrieval_diag.py`) and scored by a separate evaluation script.

| variant | what changes against R0 |
|---|---|
| R0 | nothing: per reference image the mean of the two views' cosines, then the max per type (the E3 / E4 ranking; reproduced on 124/124 samples) |
| R1 | training-free foreground crop on both query views and on the references (`retrieval/foreground.py`, fg_v1: blue-excess / brightness ratio, components, white background) |
| R1-top | foreground crop on the top view (and the references) only |
| R2 | view-decoupled: max per type in each view first, then the mean of the two type scores (R2-rrf: rank fusion) |
| R3 | top view vs whole-instrument references + side view vs the 665 official part close-ups (74 types; side-view global score where a type has none), per-query z-scores averaged |
| R4 | R2's mechanism alone: the only one with a gain at the wide cutoffs and no loss at K=5 |

```bash
python scripts/retrieval_diag.py --sample-list benchmark/splits/dev_v2_seed42.json --dataset-root <UFG-SIC root> --r4 fg=none,fusion=type_mean,side=global
python scripts/eval_retrieval_diag.py --diag-dir retrieval/diag_dev_v2 --out reports/retrieval_stage1_dev_v2.md
```

Results on dev_v2 (code commit 9968515; 124 samples, 24 GT types; p = exact McNemar on the samples gained / lost):

| variant | R@1 | R@5 | R@10 | R@20 | macro R@20 | MRR | wrong Kelly/Crile top-1 | vs R0 @10 | vs R0 @20 |
|---|---|---|---|---|---|---|---|---|---|
| R0 | 8.9% | 34.7% | 51.6% | 76.6% | 74.3% | 0.222 | 79 | - | - |
| R1 | 5.7% | 17.7% | 26.6% | 59.7% | 58.4% | 0.146 | 0 | +15 / -46, p=0.0001 | +11 / -32, p=0.002 |
| R1-top | 12.9% | 27.4% | 44.4% | 66.1% | 64.1% | 0.230 | 28 | +16 / -25, p=0.21 | +8 / -21, p=0.02 |
| R2 | 8.9% | 34.7% | 58.9% | 81.5% | 78.1% | 0.222 | 72 | +16 / -7, p=0.09 | +9 / -3, p=0.15 |
| R2-rrf | 8.9% | 34.7% | 58.9% | 76.6% | 71.7% | 0.231 | 69 | +16 / -7, p=0.09 | +5 / -5, p=1 |
| R3 | 6.5% | 27.4% | 37.9% | 44.4% | 42.7% | 0.168 | 0 | +27 / -44, p=0.06 | +13 / -53, p<0.001 |
| R4 (= R2) | 8.9% | 34.7% | 58.9% | 81.5% | 78.1% | 0.222 | 72 | +16 / -7, p=0.09 | +9 / -3, p=0.15 |

1. **Foreground: not as a whole-image crop.** On both views it is clearly worse; the side-view masks are unreliable (tray
   grooves and shadows survive, checked by eye). On the top view alone it raises R@1 (8.9 -> 12.9%), removes most wrong
   Kelly/Crile top-1 (79 -> 28) and fixes scissors (R@5 8 -> 15 of 18), but loses clamps and needle holders and R@20
   (-10.5 points). The background drives the Kelly/Crile hub, but cropping alone moves the hub to other types (with both
   views cropped: Tonsil and Rochester-Pean) instead of removing it.
2. **View-decoupling: a modest gain at the wide cutoffs.** R2 adds 7.3 points at R@10 and 4.9 at R@20 and changes
   nothing at R@5; not significant on 124 samples. The top-view channel alone reaches R@20 79.8%: the side view's global
   similarity is the noisy part.
3. **Side view against part close-ups: no.** The part channel alone gives R@5 16.9% / R@20 32.3% (side view against
   global references: 18.6% / 58.1%); fused, R@20 drops to 44.4%. Coverage is not the cause: 108 of 124 samples have a GT
   type with part close-ups (22 of 24 types); 83% of those close-ups are catalogue illustrations of jaws, blades and
   working ends. The union of the top-5 global and top-5 part candidates (9.6 on average) recalls 40.3%, less than R0's
   top 10 (51.6%).
4. **Wide candidate pool: slightly better (R@20 76.6 -> 81.5%), the E4 pool (K=5) unchanged (34.7%).**
5. **Remaining errors are mostly recall failures.** At K=5, 81 of 124 samples have no GT type in the pool; E4-global
   (dev_v2 run) answered 23 correctly, so at least 20 of the 43 in-pool samples were not disambiguated. With R4, 51 samples
   are still outside the top 10 and 23 outside the top 20. Disambiguation inside a wider pool is untested (no VLM call in
   this stage).

Typical failures (GT type below rank 20 under R4): Ferris Smith forceps (3 references, rank ~50), Backhaus towel clamps,
Webster needle holders and Metzenbaum scissors 5-3/4 (Kelly / Crile on top), toothed general forceps (1 reference).
Forceps reach the top 5 for at most 2 of 22 samples (R3; 0 in every other variant). Conditions met for the next stage: gallery-based hubness calibration (the hub
persists and only moves), 373 vs 901 references (types with 1-3 references fail), and semantic candidates from E1 for
families retrieval never reaches. None of them is implemented yet.

Outputs (git-ignored; copy with rsync): `retrieval/diag_dev_v2/<variant>/{rankings.jsonl,config.json}` (spec, input
hashes, encoder, fg version, commit, self-checks, timings), `retrieval/diag_dev_v2/part_audit.json`,
`retrieval/diag_dev_v2/_cache/crops/` (query crops), `reports/retrieval_stage1_dev_v2.{md,json}` (all metrics, per-family
recall, channels and unions, gained / lost samples, failure cases). Encoding on a Mac (MPS): 248 query crops in 34 s,
373 references in 30 s; ranking < 0.3 ms per sample.

## 10e. Retrieval diagnostics, stage 2 (dev_v2 only)

Candidate-recall mechanisms on top of R2, over the full 94-type space, with the same rules as stage 1 (dev_v2 only, frozen
DINOv2-base and Qwen3.5-9B, no new VLM call, read-only KBs, rankings written without ground truth). Fixed settings in
`configs/retrieval_stage2.yaml`; derived images and features only under `retrieval/diag_dev_v2/_cache/`.

| Method | R@1 | R@5 | R@10 | R@20 | MRR | vs R2 @5 | vs R2 @20 |
|---|---:|---:|---:|---:|---:|---|---|
| R2 view-decoupled | 8.9% | 34.7% | 58.9% | 81.5% | 0.222 | - | - |
| R5 rotation-aware references (top view) | 11.3% | 43.5% | 59.7% | 75.0% | 0.264 | +13 / -2, p=0.007 | +3 / -11, p=0.06 |
| R6 safe ROI of the top view | 8.1% | 37.1% | 58.9% | 85.5% | 0.238 | +9 / -6, p=0.61 | +9 / -4, p=0.27 |
| R7 full 901-image gallery | 7.3% | 37.1% | 58.1% | 74.2% | 0.222 | +8 / -5, p=0.58 | +1 / -10, p=0.012 |
| R8 gallery hubness calibration | 2.4% | 21.0% | 40.3% | 58.1% | 0.133 | +6 / -23, p=0.002 | +0 / -29, p<0.001 |
| R9a / R9b E1 semantic rescue (pool of 5) | N/A | 33.1% / 33.9% | N/A | N/A | N/A | +0 / -2, +3 / -4 | N/A |
| R10 safe ROI + rotation | 10.5% | 41.1% | 64.5% | 81.5% | 0.256 | +13 / -5, p=0.10 | +6 / -6, p=1 |

Rotation is the only significant gain at the E4 pool size (but it also lifts wrong types and loses at R@20); safe ROI gains
a little at both ends; the full gallery, hubness calibration and E1 rescue do not help. Score gaps between candidates are a
few thousandths. The full write-up, including the audit and the answers to the stage-2 questions, is
`docs/retrieval_stage2_dev_v2.md`; per-sample intermediate results stay local (`reports/retrieval_stage2_pipeline_dev_v2.html`).

```bash
python scripts/retrieval_stage2.py --sample-list benchmark/splits/dev_v2_seed42.json --dataset-root <UFG-SIC root> --e1-run results/E1/local/Qwen3.5-9B/<run_id> --r10 top_input=roi,rotation=1,gallery=fineg,hub=0
python scripts/eval_retrieval_stage2.py --e1-run results/E1/local/Qwen3.5-9B/<run_id> --e4-compare reports/compare_e4_dev_v2.md
python scripts/retrieval_stage2_html.py --dataset-root <UFG-SIC root>
```

## 10f. Retrieval diagnostics, stage 3 (dev_v2 only)

Other frozen encoders and image-to-text retrieval, with the stage-1/2 rules (dev_v2 only, no new VLM call, read-only KBs,
full 94-type space, rankings written without ground truth). Encoders live in `src/surgir_bench/retrieval/encoders.py`
(local weights only, never downloaded); KB type texts in `src/surgir_bench/retrieval/type_text.py`; fixed settings in
`configs/retrieval_stage3.yaml`.

| Method | R@1 | R@5 | R@10 | R@20 | MRR | vs R2 @5 | vs R2 @20 |
|---|---:|---:|---:|---:|---:|---|---|
| R2 view-decoupled (DINOv2) | 8.9% | 34.7% | 58.9% | 81.5% | 0.222 | - | - |
| R11a DINOv3 image-to-image | 7.3% | 38.7% | 54.0% | 77.4% | 0.219 | +21 / -16, p=0.51 | +5 / -10, p=0.30 |
| R11b DINOv3 + rotation | 8.1% | 29.8% | 51.6% | 79.0% | 0.212 | +18 / -24, p=0.44 | +6 / -9, p=0.61 |
| R12a SigLIP2 image-to-image | 23.4% | 58.1% | 71.8% | 86.3% | 0.389 | +38 / -9, p<0.001 | +15 / -9, p=0.31 |
| R12b SigLIP2 + rotation | 21.8% | 54.8% | 73.4% | 88.7% | 0.375 | +34 / -9, p<0.001 | +15 / -6, p=0.08 |
| R13 SigLIP2 image-to-text (KB type texts) | 27.4% | 66.9% | 73.4% | 82.3% | 0.445 | +58 / -18, p<0.001 | +22 / -21, p=1 |
| R14 RRF of R12b and R13 | 34.7% | 69.4% | 83.1% | 96.0% | 0.509 | +54 / -11, p<0.001 | +23 / -5, p<0.001 |

* SigLIP2 (`google/siglip2-base-patch16-384`, revision f775b65, Apache-2.0) sits in the local Hugging Face cache only.
* DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, gated, DINOv3 License) is a local snapshot. Pass it with
  `--dinov3-path`; its folder is git-ignored. With no Hub revision, the run records the SHA-256 of the weights.
* DINOv3 is no reliable gain over DINOv2 on the tray photos, and rotation hurts it (R@5 -8.9 points, p=0.03). On the
  KB's own images it is better (leave-one-out 1-NN type accuracy 29.5% vs DINOv2 24.1%, SigLIP2 30.3%), so the gap is
  the catalogue-to-tray domain shift. SigLIP2 stays the visual branch of R14.
* SigLIP / SigLIP2 were trained on lowercased text, and type texts are lowercased before tokenising. A first R13 run
  without lowercasing was at chance on the KB's own reference images (R@5 8% vs 63% lowercased); it stays on record as
  `R13-v0`.
* R14 ran because its pre-set condition held: R13's top 20 recovers 14 samples that R12b's top 20 misses (at least 3
  were required).
* dev_v2 holds 30 byte-identical duplicates (94 unique image pairs). The evaluator reports recall on the unique pairs and
  cluster-bootstrap intervals: R14 vs R2 is ΔR@5 +34.7 points [+21.0, +47.9] and ΔR@20 +14.5 [+4.7, +24.6], with
  duplicate groups resampled whole.
* All 5 samples outside R14's top 20 are hemostatic forceps, which DINOv2 ranked 1–4 and DINOv3 ranked 3–9.

The R13 fix and the R14 visual branch were chosen after seeing dev results, so these numbers need confirming on test_v2
(done in §10k: R14 beats R12b on test_v2).

* Write-up, including the answers to the eight stage-3 questions: `docs/retrieval_stage3_dev_v2.md`.
* KB/benchmark alignment audit (read-only), with its review checklist: `docs/kb_alignment_audit.md`,
  `docs/kb_alignment_review.csv`.
* Per-sample intermediate results stay local: `reports/retrieval_stage3_pipeline_dev_v2.html`.

```bash
python scripts/retrieval_stage3.py --sample-list benchmark/splits/dev_v2_seed42.json --dataset-root <UFG-SIC root> --dinov3-path <local DINOv3 snapshot>
python scripts/retrieval_stage3.py --sample-list benchmark/splits/dev_v2_seed42.json --dataset-root <UFG-SIC root> --variants --r14-visual R12b
python scripts/eval_retrieval_stage3.py --out reports/retrieval_stage3_dev_v2.md
python scripts/kb_alignment_audit.py --out docs/kb_alignment_audit.md
python scripts/retrieval_stage3_html.py --dataset-root <UFG-SIC root>
```

## 10g. Phase 4: Adaptive Discriminative Retrieval (ADR), dev_v2 only

ADR reorders the frozen R14 Top-20 using KB attributes that differ between the candidates. For each sample it:

1. picks at most 3 attributes;
2. shows anonymous official references for two value states of each;
3. asks Qwen3.5-9B, in one call, to observe those attributes on the query images (never to name the instrument);
4. reranks: +1 if a candidate's usable KB values support the observation, -1 if they refute it, 0 if the knowledge is
   missing (never penalised).

The variants differ only in how the attributes are picked: A1 uses a fixed priority, A2 discriminability over the
candidate set (all 190 pairs as denominator), A3 discriminability x a per-view observability prior. A0 is R14. Every
setting is fixed in `configs/adr_v1.yaml` before any VLM call, and the prompt is `prompts/adr_observe_v1.yaml`. The
inference side (`src/surgir_bench/adr/`, `adr_freeze_candidates`, `adr_build_index`, `adr_plan`, `adr_run`) never reads
ground truth and refuses test splits.

| step | script | output (git-ignored) |
|---|---|---|
| freeze R14 Top-20 (re-fused from R12b + R13 and checked) | `adr_freeze_candidates.py` | `retrieval/adr_dev_v2/` |
| Discriminative Evidence Index (read-only from SurgIR-KB) | `adr_build_index.py` | `knowledge/adr_v1/` |
| attribute plans A1-A3 and pilot list, no VLM | `adr_plan.py` | `results/ADR/dev_v2/plans/` |
| VLM observation and reranking (GPU server) | `adr_run.py` | `results/ADR/dev_v2/<backend_model>/<run_id>/` |
| evaluation of plans or runs; knowledge audit; local HTML | `eval_adr.py`, `adr_knowledge_audit.py`, `adr_html.py` | `reports/` |

Steps 1-2 ran on the Mac. The VLM steps did not: the Mac has no Qwen3.5-9B weights.

* Among the 24 KB types of the 47 dev/test classes, only 5 of the 30 same-family pairs have any usable attribute
  difference (hemostatic forceps 3/15, thumb forceps 0/10).
* Of the 119 samples with the GT in the Top-20, the A2/A3 plans can separate the GT from a rival in 34 (A1: 15).
* Fine-detail reference images mostly do not show their attribute in an assistant spot check (2 of 11).
* All KB knowledge is unreviewed.

The adr_v1 20-pair pilot on the server showed invented tooth counts, wrong curvature from the top view, and documentation
bias. `configs/adr_v2.yaml` and `prompts/adr_observe_v2.yaml` fix this with four generic changes, made before any adr_v2
call:

* a `not_applicable` answer;
* an observation scores only if it splits the candidates that have usable knowledge;
* a view hint per attribute;
* text-only evidence for fine-detail attributes.

adr_v1 stays reproducible. To run v2, give `adr_run.py` the option `--adr-config configs/adr_v2.yaml`.

The full dev_v2 run with adr_v2 (Qwen3.5-9B, 232 calls) lowers R@1:

* A2 from 34.7% to 25.0% (+6 / -18, p=0.02); A3 to 25.8% (p=0.05);
* A3's R@5 is about unchanged (68.5%).

Almost every loss comes from confident but wrong fine-detail observations (tip profile, jaw surface, teeth). For
example, every Mayo scissors sample gets "sharp/sharp" tips, so Mayo is refuted and other scissors win. Re-scoring the
same observations without fine-detail evidence gives A3 37.1% (+7 / -4); that is post hoc, not a result.
Details, the open decisions and the server commands are in `docs/adr_phase4_dev_v2.md`; statistics of the knowledge
audit are in `docs/adr_knowledge_audit_dev_v2.md`.

```bash
python scripts/adr_freeze_candidates.py --sample-list benchmark/splits/dev_v2_seed42.json
python scripts/adr_build_index.py
python scripts/adr_plan.py
python scripts/eval_adr.py --plans-only
```

On the server: rsync the three outputs above, then run the 20-pair pilot first.

```bash
python scripts/adr_run.py --config configs/adr_qwen35_9b_local.server.yaml --sample-list retrieval/adr_dev_v2/pilot_20pairs.json
python scripts/eval_adr.py --run-dir results/ADR/dev_v2/local_Qwen3.5-9B/<run_id>
```

## 10h. Multimodal retrieval study, phase 1: multi-granular text (dev_v2 only)

This phase asks whether splitting the R13 type text into semantic groups, and matching each camera view to its own
groups, ranks types better than one mean text embedding. Everything else stays fixed:

* frozen SigLIP2 (model, revision, preprocessing and text length from `configs/retrieval_stage3.yaml`);
* KB v1 with exactly the R13 knowledge inventory;
* the 94-type space;
* dev_v2 only;
* no training, no VLM call.

Code: `src/surgir_bench/retrieval/multigranular.py`; fixed rules: `configs/retrieval_mg.yaml`.

* **Groups.** identity (name, verified aliases, family), global morphology (curvature, angle, jaw-to-shank ratio),
  handle / joint / locking, and working end. Structure texts carry no instrument name.
* **T0** is R13, reused. Recomputed here, it matches R13 sample for sample, and its RRF with R12b reproduces R14.
* **T1 / T2** use names only / structure only.
* **T3** encodes each group on its own and fuses the z-scored group channels with equal weights. A missing group takes
  the T0 channel.
* **T4** matches the top view to identity + global + handle and the side view to the working end.

| Method | R@1 | R@5 | R@20 | MRR |
|---|---:|---:|---:|---:|
| T0 = R13 | 27.4% | 66.9% | 82.3% | 0.445 |
| T1 names only | 19.4% | 63.7% | 82.3% | 0.368 |
| T2 structure only (no names) | 6.5% | 11.3% | 45.2% | 0.128 |
| T3 multi-granular | 9.7% | 22.6% | 64.5% | 0.184 |
| T4 view-aware | 9.7% | 16.1% | 61.3% | 0.164 |
| R14 = R12b + T0 (RRF k=60) | 34.7% | 69.4% | 96.0% | 0.509 |
| R12b + T3 (best multi-granular by the pre-set rule) | 29.0% | 61.3% | 91.1% | 0.424 |
| R12b + R13 top-view text only | 36.3% | 71.0% | 100.0% | 0.517 |
| R12b + T1 | 37.1% | 71.0% | 97.6% | 0.526 |

* R13's gain comes mainly from instrument names. The KB v1 structure texts barely separate types: the 30 handle-group
  types share 3 distinct texts.
* Multi-granular and view-aware text are clearly worse than T0, both alone and fused with R12b.
* With the T0 fallback, the 30 types without structure knowledge take most top-1 places: 81 of 124 under T3. A neutral
  fallback (post-hoc diagnostic) flips the bias.
* Using only the top-view text channel in the fusion keeps R@1 and R@5 and lifts R@20 to 100% (+5 / -0, p=0.06). This
  is a dev observation, not a result.

* Write-up with the step-1 text audit and the answers to the five questions: `docs/retrieval_mg_phase1_dev_v2.md`.
* Per-type texts and per-sample results stay local: `reports/type_text_audit.*`, `reports/retrieval_mg_dev_v2.*`,
  `retrieval/mg_dev_v2/`.

```bash
python scripts/type_text_audit.py
python scripts/retrieval_mg.py --sample-list benchmark/splits/dev_v2_seed42.json
python scripts/eval_retrieval_mg.py --out reports/retrieval_mg_dev_v2.md
```

## 10i. Multimodal retrieval study, phase 2: knowledge effectiveness and recognition (dev_v2 only)

Phase 2 asks two questions: does professional morphology add information beyond instrument names, and does a strong
candidate generator improve final recognition? It keeps frozen SigLIP2, the 94-type space, KB v1 unchanged and dev_v2
only.

* **Candidate generators.** `scripts/freeze_candidates_p2.py` freezes three generators from the stored rankings, each
  re-derived and checked: B0 R14, B1 R14-TopText (exploratory) and B2 R14-Name (exploratory).
* **Knowledge controls.** `retrieval/knowledge_controls.py` and `scripts/retrieval_p2_text.py` build K0 names, N (name
  repetition matched to R13), S (split encoding), K1 = R13, K3 (same-family shuffled values, diagnostic only) and
  K2 = K1 + checked KB v3 visual claims.
* **E4-New** (method `candidate_rec`, `configs/e4new_*.yaml`) shows Qwen3.5-9B the R14 top 5. The conditions add
  knowledge one layer at a time: A names, B + KB v1 text, C + one catalogue image per candidate. The task stays the
  open-ended E1 task, so this is candidate-assisted open recognition, not closed-set.

| Recognition (124 records) | L1 | L2 | HEM | L2 when GT in top 5 |
|---|---:|---:|---:|---:|
| E1 zero-shot (no candidates) | 35.5% | 2.4% | 1.6% | 3.5% |
| A names (R14 top 5) | 81.5% | 40.3% | 8.9% | 58.1% |
| B + KB v1 text | 77.4% | 23.4% | 2.4% | 33.7% |
| C + text + image | 83.1% | 37.1% | 6.5% | 51.2% |
| C with R14-TopText top 5 | 81.5% | 37.9% | 6.5% | 52.3% |

* **Names carry most of the gain.** R12b + names alone (MRR 0.526) matches R14 (0.509). The rest of R13's text gain
  comes from the "name + attribute" sentence form: true morphology values are no better than same-family shuffled ones.
  KB v3 additions slightly lower retrieval.
* **KB v1 text hurts recognition.** It lowers L2 by 16.9 points (+6 / -27, p=0.0003). Adding images recovers to A's
  level but not beyond. R14-TopText leaves L2 unchanged (+7 / -6).
* **Remaining C errors.** Of C's 78 wrong L2 answers: 46% candidate recall, 37% VLM disambiguation, 17% misled by
  knowledge or image.
* Only `.venv` server runs are evaluated; three runs made by mistake in another environment are listed and excluded.

* Write-up with the six answers: `docs/retrieval_p2_dev_v2.md`.
* KB v1 quality review list for the KB v3 audit: `docs/kb_quality_review_p2.csv`.

## 10j. Phase 3: visual evidence effectiveness (dev_v2 only)

Phase 3 completes the 2 x 2 text x image ablation of E4-New and tests two things: query-conditioned reference images,
and more candidate names. Everything else stays frozen: R14 ranking, KB v1 / v2 / v3, the 373 FineG representatives,
SigLIP2 and Qwen3.5-9B. All four new runs used one A100 and the `.venv` environment.

* **D0** gives names plus one fixed rank-0 catalogue image per candidate, with no feature text.
* **D1** is D0, but each candidate's image is the type's representative with the best mean of its rotation-aware
  top-view and side-view SigLIP2 similarity to the query (`retrieval/refsel.py`, `scripts/build_refsel_p3.py`).
* **A20** gives the R14 top-20 names.

| Method (124 records) | candidates | knowledge | L1 | L2 | HEM |
|---|---:|---|---:|---:|---:|
| E1 | 0 | none | 35.5% | 2.4% | 1.6% |
| A (re-run on one A100) | 5 | names | 81.5% | 40.3% | 8.9% |
| B | 5 | names + text | 77.4% | 23.4% | 2.4% |
| C | 5 | names + text + fixed images | 83.1% | 37.1% | 6.5% |
| D0 | 5 | names + fixed images | 82.3% | 37.1% | 9.7% |
| D1 | 5 | names + query-conditioned images | 83.1% | 41.1% | 8.1% |
| A20 | 20 | names | 72.6% | 21.8% | 8.9% |

* **Reproduction.** The one-GPU re-run of A reproduces the original 3-GPU run response for response.
* **Images do not help on their own.** D0 vs A: -3.2 points. They only undo the damage of the feature text: the
  interaction (C - B) - (D0 - A) is +16.9 [+6.2, +28.0].
* **Query-conditioned images: positive direction, not established.** D1 vs D0: +4.0 [-1.6, +10.4], +8 / -3, p=0.23.
  They mostly swap line drawings for photos, and match the GT curvature no better than the fixed images.
* **More candidates make recognition much worse.** GT coverage rises from 69.4% to 96.0%, but L2 falls by 18.5 points
  (+2 / -25). Only 1 of the 33 newly recalled samples is answered correctly.
* Write-up: `docs/retrieval_p3_dev_v2.md`. Local case page with images: `reports/p3_cases_dev_v2.html` (git-ignored).

## 10k. test_v2 confirmation (one-shot, pre-registered)

The dev_v2 conclusions of phases 2 and 3 were checked once on test_v2 (516 records, 394 unique image pairs, the same
47 classes as dev_v2), following the approved plan `docs/test_v2_confirmation_plan.md` (commit c3e1545). test_v2 is now
unblinded and must not be used for further method development.

* **Gate.** `src/surgir_bench/protocol.py` accepts a test split only with the approved, committed, unmodified plan, and
  every output records its hash. `scripts/confirm_test_v2_retrieval.py` (Mac, no ground truth) writes the frozen
  candidates and reference selections; its `--check-dev` mode reproduced all 25 stored dev outputs exactly.
* **Runs.** The seven recognition arms ran on one A100 in `.venv` with `--no-eval`.
  `scripts/confirm_test_v2_eval.py --protocol docs/test_v2_confirmation_plan.md` scores them and evaluates everything
  once. It refuses to overwrite its report unless `--rerun-reason` is given, and records that reason.

| Hypothesis (L2, Holm over 7) | test_v2 | 95% CI (dup groups) | Holm p | dev_v2 |
|---|---:|---|---:|---:|
| H2a-c: A > E1 / E2 / E3 | +25.4 / +24.6 / +19.4 | lower bounds +20.5 / +19.8 / +13.7 | < 1e-9 | +37.9 / +37.1 / +31.5 |
| H3: B < A (KB v1 text) | -3.1 | [-7.3, +1.0] | 0.135 | -16.9 |
| H5: (C - B) - (D0 - A) | +0.4 | [-3.5, +4.4] | 0.73 | +16.9 |
| H6: D1 != D0 | -2.9 | [-5.7, -0.2] | 0.060 | +4.0 |
| H7: A20 < A | -7.9 | [-11.7, -4.4] | 0.0016 | -18.5 |

* **Confirmed.** Candidate-assisted recognition with names only (A, L2 29.3%) beats E1, E2 and E3. Top-20 candidates
  hurt.
* **Not confirmed on test_v2.** KB v1 text harm (H3), the text x image interaction (H5), and D1 vs D0 (H6, which points
  the other way).
* **Decisions.** Under the plan's rules, A stays the default (D1 is not adopted), and "more candidates lower
  recognition" is reported.
* **H4 (descriptive).** D0 - A is +4.8 [+1.4, +8.4]. The class-resampled interval [-0.6, +10.4] crosses 0.
* **Retrieval.** R14 beats R12b again (R@5 +16.7, MRR +0.132). B1 adds nothing.
* **Reference.** qwen4-max zero-shot reaches an L2 of 30.6%.
* **Deviation (logged).** The first evaluation could not find the `--no-eval` runs and wrote a partial report. The
  evaluator was fixed (aef253a) and the evaluation re-run with a recorded reason; no analysis or setting changed.
* Write-up: `docs/test_v2_confirmation_report.md`. Full local report: `reports/confirm_test_v2.{md,json}` (git-ignored).

## 10l. Next Generation phase 1: small-set candidate comparison (dev_v2 only, exploratory)

This phase tests whether splitting the wide R14 candidate set into small comparison tasks keeps the top-20 coverage
without the top-20 interference. Everything is frozen: R14 ranking, the 94-type space, KB v1 names, Qwen3.5-9B, one A100
and `.venv`. The new method `candidate_compare` (`src/surgir_bench/methods/candidate_compare.py`, prompt
`prompts/ng1_compare_v1.yaml`, overlay `configs/ng1_compare.yaml`) refuses any test split.

* **P2** asks for one R14 top-5 candidate ID or Unknown.
* **P3** compares all 10 pairs of the top 5 and aggregates the wins with fixed rules. On 20 pre-fixed image pairs, the
  order of every pair is also swapped.
* **P4** splits the top 20 into 4 groups of 5. Each group gives an ID or Unknown, and the winners go to the original
  open-recognition prompt. If no group gives a winner, P4 falls back to the top 5.
* **P5** is P4 plus the protected R14 top 1.
* P0 / P1 reuse the phase 3 runs A / A20.

| Method (124 records) | protocol | L2 | vs reference (L2, dup-group CI) |
|---|---|---:|---|
| R14 top 1, no VLM | candidate ID | 29.8% | - |
| P2 ID selection | candidate ID | 1.6% | -28.2 vs top 1; Unknown in 83% of records |
| P3 pairwise | candidate ID | 24.2% | -5.6 [-16.7, +5.1] vs top 1 |
| P0 top 5 | open | 40.3% | - |
| P1 top 20 | open | 21.8% | - |
| P4 setwise | open | 32.3% | -8.1 [-15.9, -0.8] vs P0; +10.5 [+1.7, +19.2] vs P1 |
| P5 setwise + top 1 | open | 37.1% | -3.2 [-11.9, +5.5] vs P0; +15.3 [+5.0, +25.6] vs P1 |

* **No small-set method beats P0.**
* **The gain over P1 comes from the fallback.** In 68 of 124 records all four groups answer Unknown, and P4 / P5 fall
  back to the P0 input (reproduced response for response). On the 56 records with a group winner, P4 gets 8 right,
  P1 10 and P0 18.
* **The extra recall is not used.** Only 1 of the 33 GTs at ranks 6-20 reaches the final set.
* **Unknown says little about the GT.** Groups with the GT answer Unknown in 83% of cases, groups without it in 88%.
* **Pairwise comparison costs 10x the calls of P0 and does not beat the R14 top 1.** 22.5% of the swapped pairs flip,
  and 44% of the samples have intransitive cycles.
* Write-up: `docs/ng1_small_set_dev_v2.md` §7. Evaluation: `scripts/eval_ng1.py`, which writes
  `reports/ng1_dev_v2.{md,json}`. Local case page with images: `scripts/ng1_cases_html.py`, which writes
  `reports/ng1_cases_dev_v2.html`. Both outputs are git-ignored.

## 10m. Next Generation phase 2: structure-aware part matching (KB and dev_v2, exploratory)

This phase tests whether matching corresponding parts (working end, handle) with frozen encoders adds fine-grained
evidence that global features miss. There is no VLM call, no training and no test_v2. The KB is read-only.

* **2A-0 audit.** `scripts/ng2_audit.py`, `src/surgir_bench/retrieval/part_roi.py` (`part_roi_v1`) and
  `src/surgir_bench/retrieval/ng2_kb.py`. The checklists were reviewed by eye.
  * The KB has 769 part cards. All of them are working ends: there are no handle images and no part boxes.
  * Of the 1,013 eligible KB images: 543 of the 632 part images are usable working ends. The others are jaw-insert
    faces (51), broken PDF renders (18), non-working-end images (13) and type mismatches (7). Of the 381 global
    images, 367 show one whole instrument.
  * Brand and imaging mode are confounded: KLS Martin is almost all line drawings; Aesculap globals are photos.

| ROI source (dev_v2: 94 unique pairs) | right | decision |
|---|---:|---|
| KB handle: box of the two finger rings | 165 / 165 | usable, ring-handled instruments only |
| query top-view working-end box | 93 / 94 | usable |
| query side view used whole as the working end | 84 / 94 | blocked (rule: at least 90%) |
| query top-view handle box | 67 / 94 | blocked |

* **2A-1, KB-only cross-product matching.** `scripts/ng2_kb_match.py`. The rules and the 2B gate were committed
  before the run (2b311e7).
  * Queries are 266 product groups.
  * Related references are excluded: same image, pHash near-duplicate, same source page, or DINOv2 >= 0.97.

| Level (`main`, 239 queries) | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| L0 SigLIP2 global | 47.3% | 84.5% | 0.633 |
| L1 SigLIP2 working end | 35.1% | 66.5% | 0.490 |
| L4 DINOv2 working end | 33.1% | 59.4% | 0.447 |
| L0 + L1 (RRF) | 45.6% | 77.8% | 0.601 |
| L2 handle / L3 working end vs handle (111 groups with rings) | 11.7% / 2.7% | 48.6% / 23.4% | - |

* **The working end carries part-specific information** (L1 - L3 +30.6) **but less than the whole instrument**:
  L1 - L0 is -12.1 [-19.7, -4.6], and fusion does not help (-1.7 [-8.0, +4.6]).
  * Across brands or imaging modes, L1 falls to an R@1 of 14-19%.
  * Only drawing to drawing is L1 close to L0 (-3.0, 66 queries).
* **Why it fails.** Working ends of same-family types look alike, and the part images have no common scale, so
  length and proportion cues are lost. Local matches follow the imaging mode: 97% of L1 top-1 references have the
  query's mode, against 72% for L0. Finger rings carry almost no type information.
* **The 2B gate is not met.** The first condition fails, so there is no rerank of the R14 top 20 and S0-S4 were not
  run. The phase stops here with the failure analysis.
* Write-up: `docs/ng2_structure_matching_dev_v2.md`. KB image checklist: `docs/ng2_kb_image_review.csv`.
* Local and git-ignored: `reports/ng2_audit_dev_v2.{md,json,html}`, `reports/ng2_query_roi_review.csv`,
  `reports/ng2_kb_match.{md,json}` and `reports/ng2_kb_match_cases.html`.

## 10n. Next Generation phase 3: hierarchical and domain-invariant retrieval (KB and dev_v2, exploratory)

The protocol, parameters and continuation rules were committed before any run (567d437). There is no VLM call, no
training and no test_v2.

* **3A, family priors inside the frozen R14 top 20.** `retrieval/hierarchy.py`, `scripts/ng3_hierarchy.py` (no GT)
  and `scripts/eval_ng3_hierarchy.py`. Each variant fuses an auxiliary family-ordered ranking with R14 by
  equal-weight RRF. Ranks 21-94 never move, so R@20 is unchanged.
  * H1: the family prior comes from R14's own ranking.
  * H2: SigLIP2 image-to-family-text, with one fixed sentence per taxonomy family.

| 124 records | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| H0 R14 | 34.7% | 69.4% | 83.1% | 0.509 |
| H1 | 34.7% | 70.2% | 87.1% | 0.518 |
| H2 | 36.3% | **75.8%** | 87.1% | 0.527 |
| oracle (GT family first; evaluation only) | 57.3% | 89.5% | 96.0% | 0.712 |

* **H2 meets the R@5 rule.** It is +6.5 (+8/-0, duplicate-group CI [+1.6, +12.4]); H1 does not (+0.8).
  * The gain comes from 5 classes and 6 unique image pairs: scalpel handles, sponge forceps and retractors.
  * The H2 family prior puts the GT family first for only 17/124 records and is biased towards probes and
    self-retaining retractors.
  * Hemostatic and thumb forceps, where the oracle shows the most room, do not move.
  * The gain needs fresh data to confirm: dev_v2 is R14's development split.
* **3B, whole-instrument representations in the KB.** `retrieval/domain_repr.py` and `scripts/ng3_domain_match.py`.
  * The phase-2 pools, exclusions and statistics are reused unchanged. G0 reproduces phase-2 L0 on all 239
    queries.
  * G3 / G4 (silhouette shape descriptors) are blocked: the fg_v1 silhouettes are right for only 251/326 images
    (77.0% < 90%; `docs/ng3_mask_review.csv`).

| R@1 (queries) | G0 original | G1 grayscale | G2 edge map |
|---|---:|---:|---:|
| main (239) | 47.3% | 48.1% (+0.8 [-2.9, +4.6]) | 39.3% (-8.0 [-13.4, -2.5]) |
| cross_brand (201) | 46.8% | 46.3% | 47.3% (+0.5 [-6.0, +7.0]) |
| photo_drawing / drawing_photo (65 / 84) | 44.6% / 44.0% | 43.1% / 42.9% | 44.6% / 41.7% |

* **No reliable gain, so the representation route stops.**
  * Across brands, every top-1 reference has the other imaging mode, so brand and mode cannot be separated in this
    KB.
  * Edge maps lose the most between photos (R@1 -13.0).
* Write-up: `docs/ng3_hierarchy_domain_dev_v2.md`.
* Local and git-ignored: `reports/ng3_hierarchy_dev_v2.{md,json}`, `reports/ng3_hierarchy_cases_dev_v2.html`,
  `reports/ng3_domain_match.{md,json}` and `reports/ng3_domain_match_cases.html`.

## 10o. Next Generation phase 4: hierarchical retrieval validation (dev_v2, exploratory)

The protocol and the rules for going on were committed before any run (c9beb2e). Retrieval runs on the Mac without a
VLM; recognition uses P0's frozen Qwen3.5-9B setup on one A100. test_v2 was not used.

* **Retrieval.** `scripts/ng4_prototypes.py` and `scripts/eval_ng4_retrieval.py`.
  * H3 uses family visual prototypes: SigLIP2 means of the reviewed `whole` KB images (367 images, 69/94 types,
    16/20 families), each type weighted equally. Types of families without a prototype keep their slots.
  * H4 is the RRF of the H2 and H3 family orders. It ran because H3 passed its rule.
* **End-to-end recognition.** `configs/ng4_e2e.yaml` and `scripts/eval_ng4_e2e.py`. It is P0 (P3A) with the
  candidate generator changed and nothing else.

| 124 records | R@5 | Family R@1 | L2 | L2 vs P0 (dup-group CI) | L2 with GT in top 5 |
|---|---:|---:|---:|---|---:|
| P0 / H0 (R14) | 69.4% | 62.1% | 40.3% | - | 58.1% |
| H2 family text | 75.8% | 13.7% | 35.5% | -4.8 [-12.1, +1.7] | 46.8% |
| H3 family prototypes | 75.8% | 38.7% | 34.7% | -5.6 [-16.4, +5.2] | 44.7% |
| H4 text + prototypes | 79.8% | 46.8% | 38.7% | -1.6 [-10.8, +7.4] | 48.5% |

* **H3 and H4 pass the retrieval rules.** H4 R@5 is +10.5 against R14 (+13/-0, [+4.1, +18.0]). But every prior ranks
  the GT family worse than R14 itself, so the type gains do not come from recognising the family.
* **No configuration beats P0 end to end.** None of the 8 GT newly brought into the top 5 by H2 is answered correctly
  by H2, H3 or H4: they sit at positions 4-5.
* **Why.** Accuracy falls with the GT's position (P0: 31/43 at position 1, 4/19 at positions 3-4). The family
  priors also pack same-family competitors into the top 5 (1.55 -> 1.83 / 1.69 / 2.02 per GT), so accuracy with
  the GT in the set drops from 58.1% to 44.7-48.5%.
* **The phase stops here.** No other configuration is searched.
* Write-up: `docs/ng4_hierarchy_validation_dev_v2.md`. Local and git-ignored:
  * `reports/ng4_prototypes.{md,json}`;
  * `reports/ng4_retrieval_dev_v2.{md,json}` and `reports/ng4_retrieval_cases_dev_v2.html`;
  * `reports/ng4_e2e_dev_v2.{md,json}`;
  * `retrieval/candidates_ng4_dev_v2/`.

## 10p. Next Generation phase 5: cross-VLM capability validation (dev_v2, exploratory; API runs by the user)

Same conditions as before, with a stronger API model (Model B) beside Qwen3.5-9B (Model A, existing runs only).
The protocol is in `docs/ng5_cross_vlm_dev_v2.md` and was committed before any API call.

| condition | input | Model A (existing) | Model B (new) |
|---|---|---|---|
| M0 | zero-shot, E1 protocol | E1 | `NG5M0` |
| M1 | R14 top 5 + names | P0 (P3A) | `NG5M1` |
| M2 | R14 top 20 + names | P1 (P3A20) | `NG5M2` |
| M3 | H4 top 5 + names | NG4H4 | `NG5M3` |

M4 (fixed visual references) is not run.

* **No images are sent by the assistant.** The user did not authorise sending images to an external API, and the
  dataset licence is unconfirmed. API calls are run by the user, with the key only in `VLM_API_KEY`.
* **Model B's config is copied, not guessed.** `scripts/ng5_make_api_configs.py` copies provider, model id and
  endpoint from the recorded E1 API run into git-ignored `configs/ng5_*_api.local.yaml`.
  * The API returns no fixed model version.
  * The historical run had thinking on and provider-default decoding, so M0 is re-run.
* **Decoding.**
  * Main: `configs/ng5_decoding_main.yaml` (temperature 0, 512 tokens, thinking off).
  * Fallback, only if the smoke test shows thinking cannot be switched off:
    `configs/ng5_decoding_provider_thinking.yaml`.
* **Cache.** `results/_vlm_input_cache_ng5`, keyed on the model fingerprint, decoding, prompt (with the candidates
  in order) and image pixels. Predictions are never shared between models. The `zero_shot` method gained an opt-in
  cache (`experiment.inference_cache`, off by default).
* **Estimate.** At most 369 new calls; about 1.4 USD without thinking and 3.2 USD with thinking, at the recorded
  but unverified price (`reports/ng5_cost_estimate.md`).
* **Reference arm (protocol amendment, section 9a).** Model B runs M0-M3 again with the provider-default decoding
  (`configs/decoding/api_provider_default.yaml`: thinking as shipped, provider temperature, 8192 tokens), as
  `NG5Def*`.
  * It is descriptive only and never in the Holm family. It shows how thinking and default sampling change the three
    effects, and gives RQ3 under the strongest out-of-the-box setting.
  * About 369 more calls and 3.2 USD.

Commands, from `SurgIR_Bench`. Set the key in your own shell (`export VLM_API_KEY=...`); it is never written to a
file.

```bash
../.venv/bin/python scripts/ng5_make_api_configs.py && ../.venv/bin/python scripts/ng5_prepare.py
# smoke test: 3 fixed pairs x 4 conditions (<= 12 calls), interface check only
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_m0_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/ng5_smoke3_dev_v2.json --set experiment.id=NG5SmokeM0
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/ng5_smoke3_dev_v2.json --set experiment.id=NG5SmokeM1
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/ng5_smoke3_dev_v2.json --set experiment.id=NG5SmokeM2 --set candidate_rec.top_k=20
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/ng5_smoke3_dev_v2.json --set experiment.id=NG5SmokeM3 --set candidate_rec.generator=H4
../.venv/bin/python scripts/ng5_smoke_check.py
# formal runs (124 records each; --yes = spend authorised by you); if the smoke check says "fallback",
# use --overlay configs/ng5_decoding_provider_thinking.yaml in all four
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_m0_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5M0 --yes
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5M1 --yes
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5M2 --set candidate_rec.top_k=20 --yes
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5M3 --set candidate_rec.generator=H4 --yes
# reference arm (protocol amendment, section 9a): provider-default decoding, after the main runs; descriptive only
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_m0_api.local.yaml --overlay configs/decoding/api_provider_default.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5DefM0 --yes
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/decoding/api_provider_default.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5DefM1 --yes
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/decoding/api_provider_default.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5DefM2 --set candidate_rec.top_k=20 --yes
../.venv/bin/python scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/decoding/api_provider_default.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG5DefM3 --set candidate_rec.generator=H4 --yes
../.venv/bin/python scripts/eval_ng5.py        # reports/ng5_dev_v2.{md,json}, local reports/ng5_cases_dev_v2.html
```

**Results.** All 12 runs were run by the user on 2026-12-07; the smoke test confirmed thinking was off. 738 API
calls, about 4.3 USD at the unverified recorded price. The model id returned is always `qwen4-max`, with no fixed
version.

| strict L2, 124 records | M0 zero-shot | M1 R14 top 5 | M2 R14 top 20 | M3 H4 top 5 |
|---|---:|---:|---:|---:|
| A Qwen3.5-9B | 2.4% | 40.3% | 21.8% | 38.7% |
| B qwen4-max, controlled (temperature 0, no thinking) | 7.3% | 43.5% | 45.2% | 37.1% |
| R qwen4-max, provider default (thinking; reference) | 29.8% | 50.0% | 48.4% | 54.0% |

* **RQ1 supported.** Candidates help both models about equally: A +37.9, B +36.3, interaction -1.6.
* **RQ2 supported.** The top-20 degradation depends on the model: A -18.5, B +1.6, interaction +20.2 [+9.0, +32.0],
  Holm p = 0.0024. Even so, B gains nothing net from top 20 over top 5.
* **RQ3 not supported under controlled decoding.** H4 vs R14: B -6.5 [-16.5, +3.9]; the interaction is -4.8, not
  significant.
* **Reference arm (descriptive).** With thinking on, H4 is +4.0 and the best system is R:M3 at 54.0%. This is a
  system-level difference: run-to-run drift is large, and only 18/124 answers repeat verbatim against the 2026-11-29
  run.
* **No clear gain inside the candidates.** With the GT in the top 5, B reaches 60.5% against A's 58.1%. Naming and
  alias errors under strict scoring do not shrink.
* Details: `docs/ng5_cross_vlm_dev_v2.md` section 10. Local reports: `reports/ng5_dev_v2.{md,json}` and the case page
  `reports/ng5_cases_dev_v2.html`.

The evaluator scores and reports:
* L1 / L2 / L2T / L3 / HEM, Unknown and invalid, per family;
* the candidate-set measures and a GT-in/answer-in table, with denominator checks;
* nine primary comparisons with Holm correction: per model M1-M0, M2-M1 and M3-M1, plus the three interactions
  (B difference - A difference), with duplicate-group and class bootstrap intervals;
* the failure analyses listed in the protocol.

## 10q. Next Generation phase 6: controlled reasoning and visual knowledge (dev_v2, exploratory; runs by the user)

The protocol is in `docs/ng6_reasoning_visual_knowledge_dev_v2.md` and was committed before any run.

* **Evaluation uses dev-only GT.** Every phase-6 evaluator reads the separate `benchmark/dev_v2_ground_truth.jsonl`
  (made once by `scripts/ng6_make_dev_gt.py`); inference runs with `evaluation.run_after_inference=false`.
  Rescoring P3A, NG4H4 and E1 with it reproduces the standard scores exactly.
* **6A: fair retrieval baseline (Qwen3.5-9B, P0 setup, only the generator changes).**
  * Generators: F0 R2 (DINOv2), F1 R12b, F2 R13, F3 R14 (= P3A, reused) and F4 H4 (= NG4H4, reused).
  * The frozen generators are in `retrieval/candidates_ng6_dev_v2` (`scripts/ng6_freeze_candidates.py`).
  * `scripts/eval_ng6a.py` reports retrieval metrics, the no-VLM top-1 control (type R@1 and strict L2), and the
    candidate-assisted run.
  * Primary comparisons: F3 - F0, F3 - F1 and F3 - F2 in strict L2, with Holm over three and McNemar on the unique pairs.
* **6B: controlled thinking (qwen4-max).**
  * Conditions: T0 R14 off, T1 R14 on, T2 H4 off, T3 H4 on.
  * `configs/ng6_think_{off,on}.yaml` differ only in `enable_thinking`. Both use temperature 0 and 8192 tokens; the
    seed is sent.
  * Three replicates (seed 1001 / 2002 / 3003), each with its own cache `results/_vlm_input_cache_ng6_r<k>`.
  * The conditions of a replicate start together. An uncached input is locked across processes until its answer is
    stored, so an input shared by two conditions is still sent once.
* **6C: D0 references (T4 R14 + refs off, T5 R14 + refs on).** Was BLOCKED.
  * 2026-12-08: the user stated they hold the rights and wrote the authorization record (local, not committed).
  * T0-T3 had already started, so amendment 6a applies: T4/T5 replicate k starts when T0-T3 replicate k starts. In
    replicates already under way they start late and overlap only partly. The analysis is unchanged; call windows and
    per-replicate effects are reported.
  * All 44 reference images used are recorded as manufacturer local-research-use-only.
  * The runner refuses API runs with reference images unless `candidate_rec.reference_image_authorization` names
    the user's own authorization record.
* **Estimate.** Up to 1,650 API calls (6B: 1,086). The price is not confirmed, so the cost is unknown; about 10.4 USD
  at the phase-5 recorded price (historical, unverified). See `reports/ng6_prepare.md`, made by
  `scripts/ng6_prepare.py`.
* **Statistics.** `scripts/eval_ng6.py` works on per-record means over the three replicates, with paired effects and
  interactions, duplicate-group and class bootstrap, and per-replicate direction checks. Holm is applied within 6B
  {T3-T1, (T3-T1)-(T2-T0)} and within 6C {T4-T0, T5-T1, (T5-T1)-(T4-T0)}.

Commands, from `SurgIR_Bench`; `$PY` is the environment's Python.

```bash
# 6A on the GPU server (one GPU, P0 setup); repeat with NG6F1 / R12b and NG6F2 / R13
CUDA_VISIBLE_DEVICES=<gpu> $PY scripts/run_experiment.py --config configs/e4new_qwen35_9b_local.server.yaml --sample-list benchmark/splits/dev_v2_seed42.json --overlay configs/ng6_fair_baseline.yaml --set experiment.id=NG6F0 --set candidate_rec.generator=R2 --set evaluation.run_after_inference=false
# 6B smoke test (phase-5 pairs, replicate-1 seed and cache); then the interface check
$PY scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng6_think_off.yaml --sample-list benchmark/splits/ng5_smoke3_dev_v2.json --set experiment.id=NG6SmokeT0 --set candidate_rec.generator=B0 --set generation.seed=1001 --set candidate_rec.inference_cache=results/_vlm_input_cache_ng6_r1
#   ... T1 (think_on, B0), T2 (think_off, H4), T3 (think_on, H4), then: $PY scripts/ng6_smoke_check.py
# 6B formal: per replicate k (seed 1001 / 2002 / 3003), start T0-T3 together, wait, then the next replicate
$PY scripts/run_experiment.py --config configs/ng5_cand_api.local.yaml --overlay configs/ng6_think_off.yaml --sample-list benchmark/splits/dev_v2_seed42.json --set experiment.id=NG6T0R1 --set candidate_rec.generator=B0 --set generation.seed=1001 --set candidate_rec.inference_cache=results/_vlm_input_cache_ng6_r1 --yes
# evaluation on the Mac after syncing results/NG6* back
$PY scripts/eval_ng6a.py && $PY scripts/eval_ng6.py
```

**Results.** Run by the user on 2026-12-08. All scoring uses the dev-only GT. Details are in section 13 of the
protocol; the reports `reports/ng6a_dev_v2.md` and `reports/ng6_dev_v2.md` are local only.

* **Integrity.**
  * Every run succeeded and parsed, with finish reason "stop". The smoke tests passed for T0-T5.
  * Every thinking-on answer carried reasoning; no thinking-off answer did.
  * 1,650 API calls, exactly as estimated. Inputs shared by conditions started together were sent once.
  * About 9.9 USD at the unverified recorded price.
  * T0-T3 ran 03:38-04:10. All three T4/T5 replicates ran 05:52-06:06, so no 6C replicate is aligned with
    T0/T1 (amendment 6a).

| 6A, Qwen3.5-9B, strict L2 | R@5 | top 1, no VLM | top-5 candidate-assisted |
|---|---:|---:|---:|
| F0 R2 DINOv2 | 34.7% | 8.9% | 16.1% |
| F1 R12b SigLIP2 image-to-image | 54.8% | 21.8% | 26.6% |
| F2 R13 SigLIP2 image-to-text | 66.9% | 24.2% | 37.1% |
| F3 R14 (P3A) | 69.4% | 29.8% | 40.3% |
| F4 H4 (NG4H4) | 79.8% | 37.9% | 38.7% |

* **RQ1 partly supported.**
  * R14 beats both image-only retrievers: F3 - F0 +24.2 (Holm p 7.6e-05) and F3 - F1 +13.7 (Holm p 0.016; the
    class-resampled interval crosses 0).
  * Against text-only R13 the difference is +3.2 (Holm p 0.38): insufficient evidence.
  * The VLM adds 10.5 points over R14's top 1, but only 0.8 over H4's top 1.

| 6B / 6C, qwen4-max, strict L2, mean of 3 replicates | mean | replicates |
|---|---:|---|
| T0 R14, thinking off | 45.4% | 40.3 / 47.6 / 48.4 |
| T1 R14, thinking on | 48.1% | 46.0 / 47.6 / 50.8 |
| T2 H4, thinking off | 40.9% | 39.5 / 37.1 / 46.0 |
| T3 H4, thinking on | 48.7% | 45.2 / 51.6 / 49.2 |
| T4 R14 + D0 references, thinking off | 37.4% | 37.1 / 37.9 / 37.1 |
| T5 R14 + D0 references, thinking on | 48.4% | 47.6 / 50.8 / 46.8 |

* **RQ2: insufficient evidence.** With controlled thinking, H4 still gives no reliable gain: T3 - T1 +0.5 (Holm p
  0.885); the thinking x hierarchy interaction is +5.1 (Holm p 0.476). Thinking on its own is not reliable either:
  T1 - T0 +2.7 and T3 - T2 +7.8, both intervals include 0.
* **RQ3 not supported.** References add nothing reliable: T5 - T1 +0.3 and T4 - T0 -8.1 (Holm p 0.24). The
  thinking-off drop is concentrated in records whose GT reference is a photo (76.2% -> 29.8%, n = 28; descriptive).
* **RQ4: insufficient evidence.** The thinking x visual interaction is +8.3 [-0.8, +17.6] (Holm p 0.24), with the
  same direction in all three replicates.
  * The interaction equals (T5 - T4) - (T1 - T0). Each term is a within-window comparison, so a time drift shared by
    both thinking modes cancels.
  * The main 6C effects include about 2 h of drift.
* **Replicates differ** by up to 8.9 points within a condition at temperature 0 with a fixed seed.
* **Cost.** Thinking doubles the cost and multiplies the median latency by about 4-5.
* **Stop.** Phase 6 stops here as planned. Nothing was run on test_v2.

## 10r. Benchmark phase 1: comparative evaluation on UFG-SIC (L1 / L2; supplementary benchmark, test_v2 already unblinded)

The protocol is in `docs/benchmark_phase1_ufgsic_protocol.md` and `configs/benchmark_phase1/protocol.yaml`. Both were
committed before any phase-1 training or test evaluation.

* **Task.** Hierarchical recognition, scored on L1 (family) and L2 (type) only; L3 is no longer a target.
  * Train on dev_v2: 124 records, 94 unique pairs. Test on test_v2: 516 records, 394 unique pairs. 47 classes and 24
    types in both splits.
  * Isolation is at the image-pair level only: there is no instrument id, and 8 single views are byte-identical across
    the splits.
* **Unified type space** (`bp1_taxonomy_v1`, `scripts/bp1_freeze_taxonomy.py`, local file, sha256 frozen).
  * Types: the 94 SurgIR-KB canonical types; class -> type comes from the split manifest.
  * type -> L1: from the benchmark classes of the type, else from its KB family.
  * Types the frozen name normaliser cannot tell apart (dressing / toothed standard forceps) are scored as one type.
  * Generative answers are mapped by the frozen normaliser and name index, never by ground truth. Unmapped answers
    count as wrong.
* **Methods.**
  * B01-B04: EfficientNet-B7 / ViT-B/16 (torchvision ImageNet-1k weights) with a shared dual-view backbone, summed
    features and a linear head; linear probe and fine-tuning. Epochs come from {10, 20, 30, 50} by 2-fold grouped
    validation inside dev; seeds 42 / 123 / 2026.
  * B05 / B06: CLIP ViT-B/16 and R14's SigLIP2, zero-shot over the 94 names with one template.
  * B07, B09, B10, B11: historical full runs (E1, E2, E3, TV2A), rescored only.
  * B08 (qwen4-max): the controlled run on test_v2 is missing and is run by the user; the provider-default E1 run is a
    descriptive reference.
* **Statistics.** SurgIR - {B07, B09, B10, B05, B06} in L2 type accuracy: duplicate-group cluster bootstrap (10,000,
  seed 0) and McNemar on unique pairs, with Holm over the five. The supervised models are compared on seed means,
  descriptively.
* **Amendment 1: direct retrieval B12-B15** (`configs/benchmark_phase1/amendment_1_retrieval.yaml`; `protocol.yaml`
  unchanged, so runs recorded under it stay valid).
  * The top-1 type of a frozen retrieval is the L2 prediction: B12 R2 (DINOv2), B13 R12b, B14 R13, B15 R14. No VLM.
  * B13-B15 reuse the frozen test_v2 confirmation rankings (sha256 checked). B12 is recomputed from the cached DINOv2
    query vectors with the stage-1 R2 code, which first reproduces the dev R2 rankings exactly.
  * Reported: R@1/3/5/10/20 and MRR at the evaluation-type and KB-type levels, plus the online cost per pair (Mac MPS,
    re-encoding the queries).
  * Ablation, separate from the Holm family: SurgIR - R14 direct retrieval, split by the retrieval outcome.
* **Amendment 2: published retrieval-augmented baselines B16 RAR (Adapted) and B17 G2D (Adapted)**
  (`configs/benchmark_phase1/amendment_2_rar_g2d.yaml`, `rar.yaml`, `g2d.yaml`, `prompts/bp1_rar_rank_icl_v1.yaml`,
  `prompts/bp1_g2d_verifier_v1.yaml`; committed after the 15-method evaluation and before any B16 / B17 call).
  * Paper / official-code audit and every adaptation: `docs/benchmark_rar_g2d_method_audit.md`; protocol section 15.
  * B16: CLIP ViT-B/16 (the B05 weights) k-NN over R14's 373 FineG reference images (mean of the two views' cosines),
    5 distinct types, the paper's in-context-learning ranking prompt, official parsing (retrieval order kept on a format
    error). Training-free; no FineR pipeline.
  * B17: strict G2D(1theta): CLIP "a photo of a {classname}." over the 94 names, mean of the two views' logits, full
    softmax; max p >= 0.70 -> CLIP top-1; else entropy-adaptive K (3-10), the official candidate-only verifier prompt with
    the CLIP probabilities, and exact -> fuzzy (>= 0.85) -> trie-constrained beam-5 re-generation
    (`models/constrained_qwen.py`, LocalQwenClient unchanged).
  * Both run the frozen Qwen3.5-9B of the SurgIR (TV2A) server config, thinking off, on the server; one shared CLIP
    feature cache and a new isolated VLM input cache. SurgIR - B16 / B17 have their own Holm family; the report adds a
    three-method table and a diagnostic table (direct top 1, candidate coverage, corrections, corruptions, VLM calls).
* **Controlled comparison C0-C4** (`docs/benchmark_rar_surgir_controlled_protocol.md`,
  `configs/benchmark_phase1/controlled_rar_surgir.yaml`; exploratory, after B01-B17): C0 R14 direct (B15), C1 RAR (B16),
  C2 RAR ranking over SurgIR's R14 top 5 (names), C3 = C2 + SurgIR's condition-A lines (name, alias, family) rebuilt with
  SurgIR's own renderer and matched byte for byte to the TV2A requests, C4 SurgIR (B11). Only C2 / C3 are new runs;
  five pre-specified comparisons (C2-C1, C3-C2, C3-C4, C2-C0, C3-C0) with Holm, and correction / corruption against R14.
  Results (`docs/benchmark_rar_surgir_controlled_results.md`): L2 C0 30.8, C1 8.3, C2 24.2, C3 27.9, C4 30.8. Only the
  retriever swap is significant (C2 - C1 +15.9, Holm p 2e-16). Compact knowledge (+3.7), ranking vs open-ended (-2.9)
  and both RAR variants vs R14 direct (-6.6, -2.9) are not significant after Holm. No VLM step beats R14 direct, and
  RAR's 82.7% in-candidate accuracy came from which records CLIP-kNN happened to cover.
* **Amendment 3 (exploratory, post hoc): B16S / B17S = B16 / B17 with R14's SigLIP2 in place of CLIP**
  (`configs/benchmark_phase1/amendment_3_siglip2_encoder.yaml`, `rar_siglip2.yaml`, `g2d_siglip2.yaml`; protocol section
  16). Only the discriminative encoder changes (pinned revision, R14 / B06 settings); G2D's softmax uses SigLIP2's own
  logits (scale * cosine + bias). Reported descriptively: SurgIR - B16S / B17S and the swaps B16S - B16, B17S - B17,
  Holm over these four.

**Results** (2026-12-08, one evaluation; `docs/benchmark_phase1_results_ufgsic.md`). L2 type accuracy on 516 test records:

| method | L2 | L1 | method | L2 | L1 |
|---|---:|---:|---|---:|---:|
| B01 EfficientNet-B7 LP | 85.5 ± 0.3 | 96.0 | B09 Text RAG | 6.8 | 49.0 |
| B02 EfficientNet-B7 FT | 91.0 ± 1.3 | 99.5 | B10 FineG-RAG (Adapted) | 10.3 | 63.8 |
| B03 ViT-B/16 LP | 85.7 ± 0.1 | 97.3 | B11 SurgIR | 30.8 | 78.9 |
| B04 ViT-B/16 FT | 90.1 ± 0.4 | 98.4 | B12 DINOv2 direct (R2) | 8.7 | 63.8 |
| B05 CLIP zero-shot | 3.1 | 14.1 | B13 SigLIP2 I2I direct (R12b) | 19.0 | 61.8 |
| B06 SigLIP2 zero-shot | 15.9 | 46.1 | B14 SigLIP2 I2T direct (R13) | 18.2 | 71.3 |
| B07 Qwen3.5-9B zero-shot | 3.9 | 22.5 | B15 R14 direct | 30.8 | 77.1 |
| B08 qwen4-max (controlled / provider default) | 8.3 / 30.6 | 43.8 / 61.0 | B16 RAR (Adapted), amendment 2 | 8.3 | 26.4 |
| | | | B17 G2D (Adapted), amendment 2 | 0.0 | 17.1 |
| | | | B16S RAR with SigLIP2, amendment 3 (exploratory) | 23.4 | 65.1 |
| | | | B17S G2D with SigLIP2, amendment 3 (exploratory) | 14.3 | 56.6 |

* **Among methods without task labels, SurgIR is best.** It beats B07 / B09 / B10 / B05 / B06 by +26.9 / +24.0 /
  +20.5 / +27.7 / +14.9; every Holm p < 1e-7.
* **The VLM adds nothing over its own retrieval on test_v2.** SurgIR - R14 direct is +0.0 [-5.1, +5.2]: the VLM
  rescues 57 top-5 records and breaks 58 top-1-correct ones. On dev the gain was about +10, so the dev design was
  optimistic.
* **The supervised models win by 55-60 points.** They are trained on the same 47 classes, and the split isolates
  image pairs only (no instrument ids), so this is not evidence of generalisation.
* **Amendment 2: SurgIR beats both published baselines.** SurgIR - RAR is +22.5 [+17.5, +27.6] and SurgIR - G2D
  +30.8 [+26.3, +35.6] (Holm p < 1e-23). CLIP ViT-B/16 rarely finds the type (k-NN R@5 10.1, zero-shot R@10 20.7).
  RAR's ranking is right in 43 of the 52 records whose GT is among its 5 candidates. G2D never reaches theta 0.70,
  and its verifier never picks the GT, even in the 107 records where it is among the 10 candidates
  (`docs/benchmark_phase1_results_ufgsic.md` section 11).
* **Amendment 3 (exploratory, post hoc): with SigLIP2 the gap shrinks but stays.** SigLIP2 instead of CLIP lifts RAR
  by +15.1 and G2D by +14.3. SurgIR - RAR (SigLIP2) is +7.4 [+2.1, +12.9], but the class-resampled interval crosses 0
  ([-3.6, +19.0]). SurgIR - G2D (SigLIP2) is +16.5 [+11.2, +21.9]. With SigLIP2, RAR's ranking ends 1.4 below its own
  k-NN top 1 (section 12).

Commands, from `SurgIR_Bench`; `$PY` is the environment's Python and `$RUNCFG` the server experiment config (for
`dataset.root`).

```bash
# Mac -> server: the frozen taxonomy and the dev-only GT (local files, not in Git)
rsync -av benchmark/phase1_taxonomy_v1.json benchmark/dev_v2_ground_truth.jsonl benchmark/dev_v2_ground_truth.manifest.json <server>:<repo>/SurgIR_Bench/benchmark/
# server: weights (torchvision checks the hashes; SigLIP2 at R14's pinned revision)
$PY -c "from torchvision.models import EfficientNet_B7_Weights as E, ViT_B_16_Weights as V; [w.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True) for w in (E, V)]"
$PY -c "from huggingface_hub import snapshot_download as d; d('google/siglip2-base-patch16-384', revision='f775b65a79762255128c981547af89addcfe0f88'); d('openai/clip-vit-base-patch16')"
# smoke (dev only): B01-B04 and B05 / B06
for M in B01 B02 B03 B04; do $PY scripts/train_supervised.py --method $M --stage smoke --run-config $RUNCFG; done
for M in B05 B06; do $PY scripts/run_discriminative_baseline.py --method $M --split smoke --run-config $RUNCFG; done
# formal: per method, epoch selection in dev, then the final 3 seeds with test predictions; then the zero-shot test runs
for M in B01 B02 B03 B04; do $PY scripts/train_supervised.py --method $M --stage select --run-config $RUNCFG && $PY scripts/train_supervised.py --method $M --stage final --run-config $RUNCFG; done
for M in B05 B06; do $PY scripts/run_discriminative_baseline.py --method $M --split test --run-config $RUNCFG; done
# Mac (amendment 1): direct-retrieval rankings B12-B15, then the online cost (re-encodes the test queries; no GT)
$PY scripts/bp1_direct_retrieval.py rank
$PY scripts/bp1_direct_retrieval.py timing --dataset-root FGVC12_CVPR2025_Datasets
# B08 controlled (API, by the user; about 394 calls after the duplicate cache)
$PY scripts/run_experiment.py --config configs/ng5_m0_api.local.yaml --overlay configs/ng5_decoding_main.yaml --sample-list benchmark/splits/test_v2_seed42.json --set experiment.id=BP1B08 --set evaluation.run_after_inference=false --yes
# Mac, after syncing results/BP1 and results/BP1B08 back: one evaluation
$PY scripts/eval_benchmark_phase1.py
# server (amendment 2), with the SurgIR / TV2A server config; needs knowledge/fineg_kb_v1 and the B05 CLIP snapshot
for M in B16 B17; do $PY scripts/run_bp1_rar_g2d.py --method $M --split smoke --run-config configs/e4new_qwen35_9b_local.server.yaml; done
for M in B16 B17; do $PY scripts/run_bp1_rar_g2d.py --method $M --split test --run-config configs/e4new_qwen35_9b_local.server.yaml; done
# Mac, after syncing results/BP1/BP1B16 and results/BP1/BP1B17 back: the evaluation again (17 methods)
$PY scripts/eval_benchmark_phase1.py
# server (amendment 3, exploratory): the same with SigLIP2; B16S first (it writes the shared SigLIP2 feature cache)
for M in B16S B17S; do $PY scripts/run_bp1_rar_g2d.py --method $M --split smoke --run-config configs/e4new_qwen35_9b_local.server.yaml; done
for M in B16S B17S; do $PY scripts/run_bp1_rar_g2d.py --method $M --split test --run-config configs/e4new_qwen35_9b_local.server.yaml; done
# Mac, after syncing results/BP1/BP1B16S and results/BP1/BP1B17S back: the evaluation again (19 methods)
$PY scripts/eval_benchmark_phase1.py
# controlled comparison C0-C4 (docs/benchmark_rar_surgir_controlled_protocol.md): Mac input audit first, then the server runs
$PY scripts/eval_controlled_rar_surgir.py audit
for C in C2 C3; do $PY scripts/run_controlled_rar_surgir.py --condition $C --split smoke --run-config configs/e4new_qwen35_9b_local.server.yaml; done
for C in C2 C3; do $PY scripts/run_controlled_rar_surgir.py --condition $C --split test --run-config configs/e4new_qwen35_9b_local.server.yaml; done
# Mac, after syncing results/BP1/BP1C2 and results/BP1/BP1C3 back
$PY scripts/eval_controlled_rar_surgir.py evaluate
```

## 10s. HOSPI-Tools external validation, phases 0-2 (frozen KB, single view, no VLM)

Protocol: `docs/hospi_external_validation_protocol.md`. Mapping rules and review items: `docs/hospi_taxonomy_mapping_rules.md`.
Results: `docs/hospi_external_validation_results.md`. Everything frozen: KB v1, the 94 types, the 373 references,
SigLIP2 / DINOv2 and their caches, the R13 texts, RRF k = 60, the UFG-SIC taxonomy and results.

* **Phase 0** (`scripts/audit_hospi_dataset.py`, `scripts/build_hospi_taxonomy.py`, `configs/hospi_external/`): full scan of
  `Hospitools_Dataset_DSLR` (24,924 images, all valid), exact and pHash duplicates, leakage against the KB, the references,
  UFG-SIC and the 2026-11 HOSPI pilot, the raw folder -> L1 / L2 mapping table, groups G1 / G2 / G3 pool / G4 / Excluded, label-free
  inference manifests and a freeze record (`data/manifests/`, local). The mapping is **proposed**: 19 folders need the user's review,
  plus the frame-level review (`scripts/hospi_image_review_page.py`); approved 2026-12-09 as proposed; the G1 + G2 frames were then reviewed for multiple instruments (amendment 1, 1,139 of 3,324 excluded).
* **Phase 1** (`src/surgir_bench/retrieval/views.py`, `scripts/run_view_ablation.py`): R2 / R12b / R13 / R14 for any number of query
  views; 15 regression gates (dual view identical to B12-B15 and the confirmation run); UFG-SIC test_v2 TopCam / SideView / dual ablation.
* **Phase 2** (`scripts/run_hospi_retrieval.py`, `scripts/eval_hospi_retrieval.py`, `src/surgir_bench/evaluation/hospi_eval.py`):
  H01 DINOv2, H02 SigLIP2 I2I, H03 SigLIP2 I2T, H04 SurgIR-R on single HOSPI images (topCam reference-rotation protocol, 94 types).
  `run` refused until the mapping was approved (approved 2026-12-09, commit 5ffeff6; run on folder labels).

```bash
../.venv/bin/python scripts/audit_hospi_dataset.py
../.venv/bin/python scripts/build_hospi_taxonomy.py
../.venv/bin/python scripts/run_view_ablation.py rank && ../.venv/bin/python scripts/run_view_ablation.py evaluate
../.venv/bin/python scripts/run_hospi_retrieval.py smoke
../.venv/bin/python scripts/run_hospi_retrieval.py run && ../.venv/bin/python scripts/eval_hospi_retrieval.py   # after approval
```

Results so far (2026-12-09):

| Item | Value |
|---|---|
| G1 / G2 / G3 pool / G4 images | 1,654 / 1,670 / 6,815 / 585 (23 KB-covered L2 of 54 eligible; image coverage GS 73.7%, Ortho 9.4%) |
| Leakage | no HOSPI image in the KB, the references or UFG-SIC; 50 pilot images excluded; the KB vocabulary and the pilot had seen every GS G1 / G2 type |
| UFG-SIC R14 L2, TopCam / SideView / dual | 36.4% / 5.2% / 30.8% (dual - TopCam -5.6, Holm p 0.017; exploratory) |
| HOSPI G1 + G2 L2, DINOv2 / SigLIP2 I2I / I2T / SurgIR-R, primary: single-instrument frames (2,185 images, amendment 1) | 10.5 / 18.0 / 34.1 / 30.8% (G1 55.1%, G2 9.9% for SurgIR-R); SurgIR-R - I2I +12.8 and - DINOv2 +20.3 (Holm p 0.027 each), - I2T -3.2 (n.s.) |
| Sensitivity analysis: folder labels, all 3,324 G1 + G2 images (pre-registered) | 10.0 / 17.4 / 30.1 / 27.2% (G1 46.7%, G2 7.8%); same conclusions |

## 10t. HOSPI-Tools external validation, phase 3: full G1 benchmark B01-B17 (frozen methods, single image)

Protocol: `docs/hospi_phase3_cross_domain_protocol.md` (committed before any phase-3 model call; HOSPI is partially
unblinded). Configuration: `configs/hospi_external/benchmark_phase3/` (registry, reuse map, statistics, overlays), single-view
prompts `prompts/hospi_phase3/` (generated from the frozen prompts by `src/surgir_bench/hospi/single_view_prompts.py`).

* Inputs (`scripts/hospi_phase3_prepare.py`): label-free HOSPI G1 question set (1,010 single-instrument images, alias paths
  `<sample_id>.jpg`), the matched UFG-SIC test_v2 TopCam list (288 records, 10 shared types), B11 candidates from the frozen
  H04 / V07 rankings, B10 single-view FineG retrieval; `preflight` writes the audit.
* Runs: B07-B11 through `scripts/run_experiment.py` with the frozen server config + `--overlay configs/hospi_external/benchmark_phase3/bXX_{hospi,ufg}.yaml`
  (input modes `single_view` / `top_only`); B05 / B06 / B16 / B17 with `scripts/run_hospi_g1_benchmark.py`; B01-B04 TopCam-only
  source training with `scripts/train_ufg_single_view_supervised.py`; B12-B15 reused; B08 (API) is the user's: `run_hospi_g1_benchmark.py b08-plan`
  writes the request plan only.
* Evaluation: `scripts/eval_hospi_g1_benchmark.py` (Tables A-F, cross-domain, Protocol B, correction / corruption, Holm; reports local).
  Results: `docs/hospi_phase3_results.md`.

```bash
../.venv/bin/python scripts/hospi_phase3_prepare.py build && ../.venv/bin/python scripts/hospi_phase3_prepare.py aliases
../.venv/bin/python scripts/hospi_phase3_prepare.py preflight
../.venv/bin/python scripts/eval_hospi_g1_benchmark.py          # after the server runs (results copied back)
```

## 10u. Phase 10A: SigLIP2 local patch matching feasibility (dev_v2, exploratory)

Branch `research/phase10a-siglip2-local-feasibility` (own worktree). Protocol: `docs/phase10a_siglip2_local_feasibility_protocol.md`
(142177f, before any dev_v2 local-matching computation; amendment 1, b4129dd, before any accuracy computation). Settings:
`configs/phase10a_local_matching.yaml`. Code: `src/surgir_bench/local_visual_matching/` (patch tokens of the frozen SigLIP2 vision tower,
fgp_v2 patch foreground, chunked symmetric nearest-neighbour matching, R12b-identical aggregation, top-10 reranking, fixed RRF fusion).
No training, no LLM / VLM, dev_v2 only (test splits refused), GT read by the evaluator only.

```bash
../.venv/bin/python scripts/phase10a_audit.py                                  # frozen assets, R12b / R13 / R14 reproduction, encoder audit
../.venv/bin/python scripts/phase10a_local_matching.py encode-match --resolution native
../.venv/bin/python scripts/phase10a_local_matching.py encode-match --resolution high   # 768, interpolated position embedding
../.venv/bin/python scripts/phase10a_local_matching.py timing
../.venv/bin/python scripts/phase10a_local_matching.py rank
../.venv/bin/python scripts/phase10a_eval.py                                   # reports ../reports/phase10a_*.md
../.venv/bin/python scripts/phase10a_html.py                                   # local pages (benchmark + manufacturer images; never committed)
```

| dev_v2 (124 records) | L2 | MRR |
|---|---:|---:|
| L03 global I2I (R12b) | 21.8 | 0.376 |
| L04 uniform patch matching | 33.1 | 0.460 |
| L05 foreground patch matching | 24.2 | 0.408 |
| L06 / L07 768 global / foreground patch | 5.6 / 16.9 | 0.193 / 0.341 |
| L00 R14 | 34.7 | 0.511 |
| L08-F R14 + foreground patch (fixed RRF inside the R14 top 10) | 41.1 | 0.561 |

Decision under the frozen gates: CONDITIONAL GO (gates A and B pass; gate C fails: 62.5% of the fusion's net corrections are one class,
and the local score is below the global one with photographs only). Local-only reranking of the top 10 loses (corruption rate 30-51%).
Summary: `../reports/phase10a_final_summary.md`.

## 10v. Phase 10A+: local representation and discriminative matching refinement (dev_v2, exploratory)

Branch `research/phase10aplus-local-matching-refinement` (own worktree, from the Phase 10A results f7b6957). Protocol:
`docs/phase10aplus_protocol.md` (915b8a2, before any new-method accuracy; amendment A1 with the code, b4e2572). Settings:
`configs/phase10aplus.yaml`. New modules in `src/surgir_bench/local_visual_matching/` (preprocessing P00-P03, foreground weights,
long-axis coordinates, matching variants incl. mutual / geometry-aware, candidate-contrastive matching, view aggregation). Phase 10A
caches are read only (sha256 snapshot before and after). Native 384 only; no training, no LLM / VLM, dev_v2 only, GT read by the
evaluator only; module choices go to the ranking side as ids only (`selection.json`).

```bash
../.venv/bin/python scripts/phase10aplus_stage0.py                           # fingerprints, frozen reproduction (--final: cache integrity)
../.venv/bin/python scripts/phase10aplus_engine.py prepare --prep P00         # P01 / P02 / P03 also encode (about 2.8 GiB tokens each)
../.venv/bin/python scripts/phase10aplus_engine.py match --prep P00 --names S00,M01,M02,M03,M04,S01,S02
../.venv/bin/python scripts/phase10aplus_engine.py supports --prep P00 --names S00,S01,S02
../.venv/bin/python scripts/phase10aplus_engine.py rank                      # repeat after each evaluation round
../.venv/bin/python scripts/phase10aplus_engine.py timing
../.venv/bin/python scripts/phase10aplus_eval.py                             # selection rounds, Holm, gates, ../reports/phase10aplus_*.md
../.venv/bin/python scripts/phase10aplus_html.py                             # local case page (benchmark + manufacturer images; never committed)
```

| dev_v2 (124 records) | L2 | MRR |
|---|---:|---:|
| L04 uniform patch (P00, Phase 10A) | 33.1 | 0.460 |
| P02 safe foreground crop + uniform patch | 37.1 | 0.525 |
| P01 aspect-preserving padding + uniform patch | 16.1 | 0.302 |
| S01 mutual NN / S02 geometry-aware / M03 soft foreground | 9.7 / 31.5 / 28.2 | 0.245 / 0.467 / 0.443 |
| CCLM D01, R14 top 10, local only / fused | 16.9 / 30.6 | 0.376 / 0.489 |
| L08-F R14 + foreground patch (Phase 10A) | 41.1 | 0.561 |
| A05 R14 + P02 uniform patch (fixed RRF inside the R14 top 10) | 45.2 | 0.585 |

Decision under the frozen gates: GO for the simple method only (gate C passes; gate A passes through P02; gate B fails). Of the new
modules only the safe foreground crop entered; padding, soft foreground, mutual NN, geometry and CCLM did not (P01, S01 and CCLM are
Holm-significantly worse). A05 vs L08-F +4.0 L2, CI [-5.0, +13.1], Holm p = 1.0; P02 was chosen on the same dev set.
Summary: `../reports/phase10aplus_final_summary.md`.

## 10w. Phase 10B.0: frozen best method on UFG-SIC test_v2 (retrospective)

Branch `research/phase10b0-frozen-test-evaluation` (own worktree). Protocol: `docs/phase10b0_frozen_test_protocol.md` (80001dc, before any
test_v2 inference); runner / evaluator committed after the dev_v2 regression gate and before the test run (c89f85b). Settings:
`configs/phase10b0_frozen_test.yaml`. SurgIR-MG-v1 (working name) = Phase 10A+ A05-FT02: frozen F-T02 (R12b + Phase 8 T02 name / alias
I2T, RRF k = 60) and, inside its Top-10, RRF with P02 safe-crop uniform patch matching (S00). The runner reuses the Phase 8 / Phase 10A+
code and caches (no reference re-encoding), accepts only the registered test_v2 / dev_v2 lists and reads no GT.

```bash
../.venv/bin/python scripts/run_phase10b0_test.py audit
../.venv/bin/python scripts/run_phase10b0_test.py encode --split dev --prep P02   # also P00; then match, rank (--split dev): regression gate
../.venv/bin/python scripts/eval_phase10b0_test.py --split dev                    # must reproduce 51.6 / 45.6 / 0.630, 16 / 0
../.venv/bin/python scripts/run_phase10b0_test.py encode --split test --prep P02  # also P00; then match, rank, timing
../.venv/bin/python scripts/eval_phase10b0_test.py --split test                   # ../reports/phase10b0_*.md
../.venv/bin/python scripts/phase10b0_html.py                                     # local case page (test + manufacturer images; never committed)
```

| test_v2 (516 records, 94 candidate types) | L1 | L2 | L2 Macro-F1 | MRR |
|---|---:|---:|---:|---:|
| R14 / SurgIR-R (B15) | 77.1 | 30.8 | 23.8 | 0.476 |
| F-T02 | 80.8 | 30.6 | 25.2 | 0.484 |
| P02 uniform patch (direct) | 83.7 | 33.7 | 28.3 | 0.491 |
| F-T02 + P00 patch (ablation) / + P02 crop global (ablation) | - | 33.3 / 33.1 | 28.1 / 25.9 | 0.509 / 0.499 |
| SurgIR-MG-v1 | 88.6 | 38.8 | 33.8 | 0.546 |

All four primary comparisons are Holm-significant: vs R14 +7.9 [+3.9, +12.0], vs F-T02 +8.1 (46 corrected / 4 corrupted), vs no crop +5.4,
vs the same-ROI global embedding +5.6. dev_v2 51.6% shrinks to 38.8% (F-T02's dev gain does not hold on test; the P02 local gain does).
TopCam-only: no gain over F-T02 (-0.6). Retrospective evaluation of a frozen development-selected method; test_v2 was used before.
Summary: `../reports/phase10b0_final_summary.md`.

## 10x. Phase 10B.1: domain-independent instrument localization and single-view retrieval (dev_v2, exploratory)

Branch `research/phase10b1-domain-independent-localization` (own worktree, from b94a4f4). Protocol: `docs/phase10b1_protocol.md`
(2523025, before any new-method accuracy; amendment A1 and tests 5e2c9a6, also before accuracy). Settings:
`configs/phase10b1_localization.yaml`. SurgIR-MG-v1 is read, never changed. Localizers (`local_visual_matching/localization/`) see the
image (R04 also its frozen full-image SigLIP2 tokens) and their own config only - no dataset name, view, class label or GT:
R01 fixed centre crop, R03 generic foreground (border colour model + Otsu + edges, `gfg_v2`), R04 SigLIP2 border-contrast token
saliency, R05 SAM ViT-B (`facebook/sam-vit-base` @ 70c1a07f, Apache-2.0) automatic masks with a class-agnostic selection rule;
R02 = frozen P02 (UFG-specific control). Query ROIs are matched against the frozen full-image references; fusion is the frozen
single-view F-T02 Top-10 + RRF (k = 60).

```bash
../.venv/bin/python scripts/run_phase10b1_retrieval.py baselines          # Stage 0: 33 frozen baselines, all views (regression)
../.venv/bin/python scripts/eval_phase10b1.py stage0
../.venv/bin/python scripts/audit_phase10b0_coverage.py                    # isolated, read-only 10B.0 coverage audit (aggregates only)
../.venv/bin/python scripts/run_phase10b1_localization.py audit
../.venv/bin/python scripts/run_phase10b1_localization.py localize --arm R03   # R00-R05, AMC-R03/R04/R05; then encode --arm
../.venv/bin/python scripts/run_phase10b1_retrieval.py match --arm R03 --ref P00
../.venv/bin/python scripts/run_phase10b1_retrieval.py rank
../.venv/bin/python scripts/eval_phase10b1.py select                       # Gate A -> Stage 4 localizer (R03)
../.venv/bin/python scripts/run_phase10b1_localization.py refs --arm R03    # then match R00/R03 vs --ref R03, rank
../.venv/bin/python scripts/eval_phase10b1.py full && ../.venv/bin/python scripts/phase10b1_reports.py
../.venv/bin/python scripts/phase10b1_html.py loc                          # local pages (images; never committed)
```

| dev_v2 TopCam-only | Local direct L2 | F-T02 + ROI Local L2 | corrected / corrupted vs F-T02 | fallback |
|---|---:|---:|---|---:|
| R00 full image | 15.3 | 37.1 | 4 / 10 | - |
| R01 centre crop | 15.3 | 30.6 | 4 / 18 | 0 % |
| R02 P02 (query only, UFG-specific) | 29.8 | 41.9 | 4 / 4 | 26 % |
| R03 generic foreground | 29.8 | 41.9 | 4 / 4 | 12 % |
| R04 SigLIP2 saliency | 14.5 | 36.3 | 3 / 10 | 69 % |
| R05 SAM ViT-B | 14.5 | 41.1 | 6 / 7 | 68 % |
| F-T02 (G0) | - | 41.9 | - | - |

CONDITIONAL GO. R03 is the only generic localizer passing Gate A (local +14.5 over the full image, equal to P02, no tray / holder /
view rule; the same-size centre crop gives 10.5); it does not improve TopCam-only F-T02 (41.9, 4 / 4; Gate B failed) and its local
evidence is not more discriminative than the same ROI's global embedding (Gate C, C3). Reference-side ROIs add nothing. The
candidate-restricted oracle (50.8 vs 41.9) points at the fusion decision. Development-set exploratory evidence; no test_v2 / HOSPI
run. Summary: `../reports/phase10b1_final_summary.md`.

## 10y. Phase 10B.2: single-view reference discriminability and evidence-aware fusion (dev_v2 TopCam-only, exploratory)

Branch `research/phase10b2-single-view-discriminative-fusion` (own worktree, from 71f80e4). From this phase on the main task is
single-image, training-free recognition with an extensible KB (UFG-SIC TopCam-only; HOSPI single image; no dual-view optimisation).
Protocol: `docs/phase10b2_protocol.md` (eb21d99, before any new-method accuracy); code and tests c304d5f. Settings:
`configs/phase10b2.yaml`. The runner reads TopCam rows only (memory-mapped frozen caches; no SideView pixel / feature / score),
never GT, and re-encodes nothing. Modules: `reference_statistics.py` (product groups, KB-only reference-to-reference matrices,
cross-class background prior B(r)), `reference_aggregation.py` (H00-H03), `evidence_fusion.py` (F01-F06),
`conservative_reranking.py` (E03-E05), `single_view_diagnostics.py`.

```bash
../.venv/bin/python scripts/run_phase10b2.py audit
../.venv/bin/python scripts/run_phase10b2.py baselines     # B00-B09, regression against 10B.1 TopCam
../.venv/bin/python scripts/eval_phase10b2.py stage0
../.venv/bin/python scripts/run_phase10b2.py refsim        # offline KB index: 373 x 1492 S00 in ~65 s (MPS)
../.venv/bin/python scripts/run_phase10b2.py rank
../.venv/bin/python scripts/eval_phase10b2.py select       # entry gates -> selection.json (module ids only)
../.venv/bin/python scripts/run_phase10b2.py rank && ../.venv/bin/python scripts/run_phase10b2.py timing
../.venv/bin/python scripts/eval_phase10b2.py full && ../.venv/bin/python scripts/phase10b2_reports.py
../.venv/bin/python scripts/phase10b2_html.py              # local case page (images; never committed)
```

| dev_v2 TopCam-only | L2 | MRR | unique-image L2 | corrected / corrupted vs F-T02 |
|---|---:|---:|---:|---|
| F-T02 | 41.9 | 0.588 | 44.7 | - |
| SurgIR-MG-v1 / F-T02 + R03 local | 41.9 / 41.9 | 0.586 / 0.578 | 44.7 / 44.7 | 4 / 4, 4 / 4 |
| F03 / F04 / F05 three-branch RRF | 37.9 / 41.9 / 40.3 | 0.568 / 0.594 / 0.589 | 39.4 / 43.6 / 42.6 | 5 / 10, 5 / 5, 3 / 5 |
| E03 / E04 / E05 consensus | 38.7 / 41.9 / 41.9 | 0.569 / 0.591 / 0.591 | 39.4 / 43.6 / 43.6 | 2 / 6, 2 / 2, 2 / 2 |
| F-T02 + H01-corrected ROI global / local | 45.2 / 47.6 | 0.600 / 0.624 | 45.7 / 45.7 | 11 / 7, 14 / 7 (unique 7 / 6, 8 / 7) |

CONDITIONAL GO. No three-branch fusion or consensus rule passes the fusion entry gate (A03-A05 GATE_NOT_PASSED). The KB-only
cross-class prior (H01, lambda 0.5) passes its entry gate on the ROI-global branch and lifts GT-vs-F-T02-top-1 discrimination
(local 0.373 -> 0.593), but its record-level gains shrink to +1 unique image; lambda 1.0 collapses. Cases C (oracle 58.9 within the
candidates, unused) and D (no ROI representation beats F-T02's own same-family ranking) hold: next, local visual information
(high-resolution part-level representation), not more fusion. Summary: `../reports/phase10b2_final_summary.md`.

## 10z. Phase 10B.3: knowledge-guided discriminative visual evidence retrieval, KDVER (dev_v2 TopCam-only, exploratory)

Branch `research/phase10b3-knowledge-guided-evidence` (own worktree, from 4bb6db7).

* **Order of commits.** Protocol `docs/phase10b3_protocol.md` and `configs/phase10b3.yaml` (899c30c, before any new-method
  result); code and tests 09106d0, before any pairwise result.
* **Constraints.** Frozen F-T02 Top-10, KB v1 / FineG KB v1 (read only) and SigLIP2 pooled features. No SideView, test_v2, HOSPI,
  training, LLM or VLM.
* **Modules** (`src/surgir_bench/kdver/`):
  * `knowledge.py`: KB attribute index (scope, conflict, observability, synonym dimensions), pairwise differences and
    deterministic part selection;
  * `parts.py`: R03 / fgp_v2 PCA axial regions, square affine crops from the original pixels, two-template working-end /
    handle roles;
  * `matching.py`: contrastive part deltas, M00-M06, exact random / shuffled expectations.

```bash
../.venv/bin/python scripts/run_phase10b3.py audit
../.venv/bin/python scripts/run_phase10b3.py knowledge     # Stage 1, no images
../.venv/bin/python scripts/eval_phase10b3.py stage0      # baselines + 10B.2 pairwise values reproduced
../.venv/bin/python scripts/run_phase10b3.py parts         # Stage 2, 4,996 crops (~163 s, MPS)
../.venv/bin/python scripts/run_phase10b3.py evidence      # Stage 3-4, 5,580 Top-10 candidate pairs, GT-free
../.venv/bin/python scripts/eval_phase10b3.py full        # gates, primary comparisons, decision
../.venv/bin/python scripts/run_phase10b3.py tokens        # pre-registered S00 control (triggered), then rerun eval full
../.venv/bin/python scripts/run_phase10b3.py timing
../.venv/bin/python scripts/phase10b3_html.py review && ../.venv/bin/python scripts/phase10b3_html.py cases   # local pages only
```

**Result: INCONCLUSIVE.** Reports: `reports/phase10b3_{knowledge_audit,part_representation,knowledge_contribution,final_summary}.md`.

* **Knowledge.** KB v1 gives usable, type-level, visual, deterministic differences for only 231 / 4,371 type pairs.
  * In the F-T02 Top-10, 88.9% of candidate pairs have no comparable knowledge.
  * Where knowledge selects a part (2.2%), it is always the working end. Handle attributes take the same value in every type,
    and no attribute describes the joint.
  * Feasibility and knowledge-variation gates: 0 / 20 images.
* **Parts.**
  * Only 35% of queries get valid semantic parts: R03 foreground includes tray / holder, and 48 / 94 axes are unstable.
  * Reference role ambiguity is 43.5%.
  * Part-level pooled matching is far below the whole ROI on the same pairs (working end -37.3 pp, uniform parts -24.7 pp).
    The triggered S00 token control does not help.
  * PCA vs grid crops: -8.1 pp, Holm p 0.74.
* **Knowledge vs controls.** M06 equals the fixed working end pair by pair.
* **Stop.** The evidence gate failed, so the final recognition step was not run.
* **Registry.** The summary is in `reports/phase10b3_registry_summary.json` (`surgir-experiment-result/v1`).

## 10za. Phase 10B.4: VLM-assisted semantic grounding, step 1 (dev_v2 TopCam + FineG references, diagnostic, STOP)

Branch `research/phase10b4-vlm-grounding` (own worktree, from ea959a3). Principle: Qwen locates, SigLIP2 compares.

* **Order of commits.**
  * Protocol `docs/phase10b4_protocol.md` and the annotation schema: 50abb41. Code: e9ffece. Both came before any Qwen call.
  * Amendment 1 (protocol section 9): c2c1a84 for the protocol and d8d90b1 for the code. Both came after the original
    coordinate smoke test failed, and before any rerun or annotation.
  * Amendment 2 (post hoc, format-tolerant parser P2 and prediction-blind annotation): 837475d for the protocol and
    5e86acf for the code. Both came before any annotation.

```bash
# server (local Qwen3.5-9B snapshot, never downloaded): smoke first; the pilot refuses to run without a passing smoke.json
python scripts/run_phase10b4_grounding.py smoke --server-config <server yaml>
python scripts/run_phase10b4_grounding.py pilot --server-config <server yaml>
# Mac
../.venv/bin/python scripts/phase10b4_pilot_prepare.py     # pilot manifest (30 queries + 30 references) and G00 / G01 boxes
../.venv/bin/python scripts/phase10b4_reparse.py           # amendment 2: P2 re-parse of the saved responses (no reinference)
../.venv/bin/python scripts/phase10b4_review.py            # local annotation page (never committed), predictions hidden until done
../.venv/bin/python scripts/phase10b4_pilot_stats.py       # GT-free automatic statistics
../.venv/bin/python scripts/eval_phase10b4_grounding.py --annotations <exported JSON>   # after the human annotation
../.venv/bin/python scripts/phase10b4_eval_sensitivity.py --annotations <exported JSON> --draft <AI draft JSON>   # provenance / sensitivity
```

* **Coordinate convention.** The original smoke test failed (relative 0-1000 median IoU 0.71): Qwen3.5-9B mixes coordinate
  conventions on non-square images. With every image letterboxed to 1000 x 1000, the smoke test passes (median IoU 0.95, 8 / 8).
* **Pilot.** All 60 images inferred, with no parse failure.
  * Under the frozen parser P0, 21 boxes of four nulls (absent fixture / joint) and 3 labelled-box list answers count as
    failures. That is 35% per image, so step-2 entry-gate item 4 cannot pass under P0.
  * Amendment 2's parser P2 (post hoc, approved before any annotation) reads the four nulls as missing and the lists
    through a fixed label map. It does not change coordinates and does not re-run inference, and gives 0 failures.
  * Results and the gate are reported under P0 and P2. The decision is taken under P2.
  * Report: `reports/phase10b4_grounding_pilot.md`. Registry summary: `reports/phase10b4_registry_summary.json`.
* **Annotation (deviation).** The annotation is not a blind one from scratch. The owner reviewed and edited an external AI
  pre-annotation draft on the prediction-blind page (60 / 60 done, 0 revealed).
  * Instrument and fixture boxes were kept unchanged on 60 / 60. On the queries they lie within 5 px of Qwen's boxes in 10 / 30 and 9 / 30.
  * Working-end boxes were moved on 14 and added on 9; 9 of the 14 moved boxes moved away from Qwen.
  * Results are labelled "AI pre-annotation + human review".
* **Localization (P2).**
  * Query G03 working-end success (IoU >= 0.5) is 46.7%, against 0% for G00 / G01.
  * Working-end / handle confusion is 20%, all on instruments without a joint.
  * Reference G03 working-end success is 56.7%.
* **Gate: STOP under P2 and P0.** Items 1-3 fail under P2; all four fail under P0. With the unreviewed draft as GT it is still
  STOP. Step 2 (94 + 373 images, Stages 3 / 4) is not run.

## 10zb. Phase 10B.5: VLM-grounded visual evidence retrieval, Stage 1 (60 pilot images, diagnostic, INCONCLUSIVE)

Branch `research/phase10b5-vlm-evidence-retrieval` (own worktree, from 5adf848). Phase 10B.4's STOP is unchanged; this is a
separate exploratory mechanism diagnosis: do the (imperfect) Qwen and the human-reviewed instrument / working-end regions
improve SigLIP2 pairwise discrimination on the frozen F-T02 Top-10?

* **Order of commits.** Protocol `docs/phase10b5_protocol.md` and `configs/phase10b5.yaml`: 7b321f5. Code: cf31cd3. Both
  came before any Stage-0 count, crop encoding or pairwise result.
* **What it reuses.** No new Qwen call, no prompt or annotation change, no training, no parameter search; no test_v2 / HOSPI / SideView.
  It reuses the 10B.4 pilot, the P2 boxes, the reviewed annotation, the R03 ROI and the frozen SigLIP2.

```bash
../.venv/bin/python scripts/run_phase10b5.py boxes      # per arm V00-V05: box in original pixels (GT-free)
../.venv/bin/python scripts/eval_phase10b5.py stage0    # evidence feasibility audit (the evaluator is the only GT reader)
../.venv/bin/python scripts/run_phase10b5.py encode     # crops -> pooled SigLIP2, type scores over the pilot references
../.venv/bin/python scripts/run_phase10b5.py locdiag    # coverage / precision / area ratio vs the reviewed boxes
../.venv/bin/python scripts/eval_phase10b5.py full      # pairwise V00-V07, primary comparisons, decision
../.venv/bin/python scripts/phase10b5_html.py           # local case page (never committed)
```

* **Stage 0: INCONCLUSIVE.** 18 unique queries with a GT-vs-other pair (54 pairs), below the pre-registered 20.
  * 9 queries have no pilot reference of the GT type; 3 have the GT outside the Top-10.
  * Two more KB types (one reference each) would reach 20; this needs new Qwen calls and review, which is the owner's decision.
* **Descriptive only (no interval).**
  * Working-end-only crops are near chance: V03 0.485, V05 0.510.
  * The human-reviewed working end is below the human-reviewed instrument: −0.235, with 4 pairs corrected and 16 corrupted.
  * The working end does not complement R03: V06 −0.056, V07 −0.119.
  * The Qwen instrument box is slightly above R03: +0.061.
* **Localization diagnosis.** On queries, Qwen working-end boxes cover the reviewed box (median 0.90) but are 1.6x larger, and
  4.0x without a joint. On references they are smaller (0.76x).
* Reports: `reports/phase10b5_final_summary.md` (and `phase10b5_feasibility_audit.md`, `_localization_diagnosis.md`,
  `_visual_matching_results.md`). Registry summary: `reports/phase10b5_registry_summary.json`.

## 10zc. Phase 10B.6: semantic global grounding and region-aware visual retrieval, step 1 (diagnostic)

Branch `research/phase10b6-semantic-visual-retrieval` (own worktree, from 6ca5eba). Phase 10B.4 STOP and 10B.5 INCONCLUSIVE
are unchanged.
* **Hypotheses.** H1: Qwen whole-instrument grounding improves visual retrieval. H2: region tokens inside the whole ROI beat
  working-end crops.
* **Order of commits.** Protocol, config and cache audit: fc1f44c. Track B code: f4510c1. Track A code: 363893b. All came
  before any Track-B result, any new Qwen call and any Track-A GT read.

```bash
../.venv/bin/python scripts/phase10b6_cache_audit.py         # GT-free: feature caches, Qwen cache of the 94 queries, query manifest
../.venv/bin/python scripts/run_phase10b6_trackB.py          # Track B: whole-ROI tokens, centre-in-box selection, S00 (60 pilot images)
../.venv/bin/python scripts/eval_phase10b6_trackB.py         # Track B descriptive evaluation (10B.5 common subset)
../.venv/bin/python scripts/run_phase10b6_trackA.py baselines   # GT-free: A00 / A01 / A02 / A05 / A05r, F-T02 (= frozen B04)
# step 2 (server): run_phase10b4_grounding.py smoke / pilot on retrieval/phase10b6_dev_v2/grounding/query_manifest.json (shared cache)
# step 2 (Mac): phase10b4_reparse.py --pilot ... ; run_phase10b6_trackA.py qwen ; eval_phase10b6_trackA.py
```

* **Cache audit.**
  * Historical raw / R03 features equal a fresh pass with the protocol preprocessing.
  * 30 of the 94 TopCam queries already have a cached Qwen response, so 64 still need inference.
  * Reference gate G2: 33% of the pilot references have a Qwen instrument box under 90% of the image (passes).
* **Track B (descriptive, 18 queries, 54 pairs).**
  * Working-end tokens inside the whole ROI beat working-end crops: B04 0.644 / 0.674 vs B02 0.485 / 0.510 (Qwen / human).
  * They are no better than size-matched random tokens (B06 0.683 / 0.663) and below handle tokens (0.777).
  * They do not complement the whole ROI: B07 0.759 / 0.732 vs B00 0.773.
  * No extra discrimination is shown, so knowledge-guided part localization and local token selection stop.
* **Track A (step 2, 124 records / 94 unique images).**
  * Grounding: 64 new Qwen calls plus 30 cached, no fallback.
  * The Qwen query box is a positive trend over R03 (pooled), not established: A03 − A01 L2 +3.2 pp [−8.0, +14.6], unique
    image +5.3 pp, Holm p 1.0. L1 is 0.871 vs 0.758 and R@10 0.984 vs 0.871 (descriptive).
  * S00 (A06) shows no gain.
  * F-Qwen = RRF(A03, T02) is not above F-T02 in L2 (0.395 vs 0.419; MRR equal). Its macro-F1 is higher (0.385 vs 0.280).
  * The secondary Top-10 re-ranking T10-Qwen reaches L2 0.460 (+4.0 pp, CI includes 0).
  * The frozen reference gate passed (G1 +5.3 pp, G2 33%).
* **Track A step 3 (reference grounding, 373 references).**
  * Grounding: 343 new calls plus 30 cached; 15 references (4%) fall back to the full image.
  * A04 (Qwen boxes on both sides, pooled) reaches L2 0.379, the best visual branch of the phase (F-T02 0.419). Over A03 that
    is +7.3 pp [−3.2, +17.8], with 17 records corrected and 8 corrupted: a positive trend, not established. Macro-F1 is 0.355.
  * L1 drops from 0.871 to 0.806.
  * S00 (A07 − A06) +0.8 pp.
  * RRF(A04, T02) was not pre-registered and is not computed.
* Reports: `reports/phase10b6_final_summary.md`, `_global_grounding_results.md`, `_region_token_results.md`; registry
  summary `reports/phase10b6_registry_summary.json`.

## 10zd. Phase 10B.7: semantic grounding-enhanced multimodal retrieval (frozen test_v2 TopCam-only evaluation)

Branch `research/phase10b7-grounded-multimodal-retrieval` (own worktree, from 8304606). Protocol `docs/phase10b7_protocol.md` and
`configs/phase10b7.yaml`: c7078ba, before any audit output or test_v2 output. Amendment A1 and the frozen code came before any test_v2
run. The amendment adds a sensitivity analysis that excludes the 4 test records whose TopCam image is byte-identical to a dev image.

* **Methods.** C00-C09 are frozen earlier methods (K00, T02, A00, A01, A03, A04, R14, F-T02, F-Qwen, T10-Qwen). Two are new:
  * C10 = RRF(A04, T02), k = 60;
  * C11 = `rrf_topk`(F-T02 Top-10, A04 scores).
* **Primary comparisons.** C10 - C07 and C11 - C07 on test_v2 L2 (Holm over 2). Practical target +3 pp, registered before any test
  result.
* **Stage 0 (GT-free).**
  * The test_v2 list sha256 equals the 10B.0 registration: 516 records, 394 pairs, 382 unique TopCam images.
  * No shared sample ids, but 4 shared TopCam images (handled by A1). No test near-duplicate groups.
  * The reference grounding cache is consistent (same fingerprint / prompt / decoding).
  * Test grounding needs 378 new Qwen calls (about 96 min on one A100).
* **Stage 1 (dev, no accuracy).**
  * C00-C09 reproduce the frozen rankings; C03 has 1 near-tie swap at rank 43 (3.6e-7).
  * C10 / C11 pass the structural checks (independent RRF; Top-10 set and tail unchanged).
* test_v2 was used before (§10k, §10r, §10t, §10w) and is not presented as a blind set.
* **Stage 2.** 378 new Qwen calls plus 4 cached on one A100; no error, truncation, parse failure or fallback.
* **Stage 3 (GT-free checks first).** C01 / C02 / C06 / C07 equal the frozen 10B.0 TopCam test rankings.

| test_v2 TopCam (516 records) | L2 | Macro-F1 | MRR | R@10 | L1 |
|---|---|---|---|---|---|
| C02 raw I2I | 0.205 | 0.143 | 0.388 | 0.787 | 0.657 |
| C05 A04 (Qwen both sides) | 0.326 | 0.289 | 0.510 | 0.948 | 0.814 |
| C07 F-T02 | 0.382 | 0.280 | 0.553 | 0.911 | 0.862 |
| C10 RRF(A04, T02) | 0.329 | 0.279 | 0.550 | 0.930 | 0.936 |
| C11 Top-10 + A04 | 0.378 | 0.317 | 0.574 | 0.911 | 0.911 |

* **Primary comparisons: no improvement for either.**
  * C10 − C07: −5.2 pp [−10.4, 0.0], Holm 0.107, 52 corrected / 79 corrupted. With duplicate-group clusters and under A1 the
    interval is below 0.
  * C11 − C07: −0.4 pp [−4.9, +4.2].
* **Secondary.** C05 − C02 (grounding for pure visual retrieval) +12.0 pp [+5.7, +18.4], Holm 0.0005: established. C05 − C04
  is +5.2 pp (trend). C10 − C08 is −0.8 and C11 − C09 is +1.2.
* **Decision.** Do not adopt C10 / C11; F-T02 stays the TopCam-only L2 reference; no HOSPI run.
* Reports: `reports/phase10b7_final_summary.md` (with `_test_results`, `_ablation_results`, `_complementarity_analysis`,
  `_per_class_analysis`, `_integrity_audit`); registry summary `reports/phase10b7_registry_summary.json`.

```bash
../.venv/bin/python scripts/phase10b7_audit.py                         # Stage 0 (GT-free) + test grounding manifest
../.venv/bin/python scripts/run_phase10b7.py features --split dev     # Stage 1: then rank --split dev, verify
# Stage 2 (server): run_phase10b4_grounding.py smoke / pilot --out retrieval/phase10b7_test_v2/grounding --manifest .../query_manifest.json
# Stage 3 (Mac): phase10b4_reparse.py; run_phase10b7.py features / rank --split test; testcheck; eval_phase10b7.py --split test
```

## 10ze. Phase 10B.8: hierarchical discrimination bottleneck analysis (retrospective diagnostic)

Branch `research/phase10b8-hierarchical-discrimination` (own worktree, from c3d84e1). Protocol `docs/phase10b8_protocol.md`, config,
analysis code and tests: 6c36f31, before any new metric.
* **Inputs.** Only the frozen 10B.7 rankings / class scores, the GT, the taxonomy, cached Phase 8 text embeddings (T06 / T07) and the
  KB (read only).
* **Not done.** No model inference, Qwen call, training, weight search or KB change; no HOSPI / SideView.
* **Splits.** dev_v2 and test_v2 are reported separately. test_v2 is no longer an independent confirmation set for methods built on
  these findings.

```bash
../.venv/bin/python scripts/phase10b8_analysis.py --split dev     # also --split test: Stage 0, D01-D05
../.venv/bin/python scripts/phase10b8_knowledge.py                # KB checks and rule-based failure labels of the focus confusion pairs
../.venv/bin/python scripts/phase10b8_html.py --split test        # local confusion-pair page (never committed)
```

* **Stage 0.** All checks pass on both splits: same records / 94 types, L1 derived from the predicted L2, finite scores, T02
  recomputed equals 10B.7.
* **D01 (test).** Under the GT family, F-T02 rises only from 0.382 to 0.434 (+5.2 pp). L1 is already 0.862, but L2 given a correct
  L1 is 0.443; Clamps are at 0.29.
* **D02 (test).** No branch separates instruments within the family.
  * Within-family top-1 is 0.434 for F-T02, 0.428 for R14 and 0.407 for A04, all below the registered 0.70.
  * Discriminative / contrastive I2T (T06 / T07) reach only 0.17 / 0.19.
* **D03 (test).** F-T02 filtered to C10's family: +2.9 pp [+0.8, +5.3], with only 2 correct types excluded; below the +3 pp target.
* **D04 (test).** Recall is not the bottleneck: F-T02 Top-10 recall is 0.911 and the union with A04 is 0.986. 58% of the records
  with the GT in the Top-10 are still wrong, and the Top-10 holds about 6 same-family distractors.
* **D05.** The frequent confusions are same-family.
  * Branches contradict each other per pair: Qwen grounding loses Mayo-Hegar vs Webster (GT win rate 0.00 vs 0.68 raw).
  * Only 1 / 11 focus pairs has a usable, observable KB difference.
* **Decision.** By rule, no new hierarchical method. Prioritise a new fine-grained visual representation over more RRF branches;
  the owner decides on any next phase.
* Reports: `reports/phase10b8_final_summary.md` (with `_integrity_audit`, `_family_oracle`, `_intrafamily_discrimination`,
  `_complementarity`, `_confusable_instruments`); registry summary `reports/phase10b8_registry_summary.json`.

## 10zf. Phase 10B.9: reference quality and visual discriminability audit (audit / retrospective diagnostic)

Branch `research/phase10b9-reference-quality-audit` (own worktree, from c83ec57). Protocol `docs/phase10b9_protocol.md`, config, annotation
schema, code and tests: 0f4c8af, before any audit statistic; revision R1 (duplicate confirmation) before any report.
* **Not done.** No training, new Qwen call, HOSPI, new fusion or recognition experiment, KB change, reference deletion or new test
  evaluation. All test_v2 numbers are retrospective.

```bash
../.venv/bin/python scripts/phase10b9_reference_audit.py         # Stage A: provenance, check items, duplicates (R1)
../.venv/bin/python scripts/phase10b9_reference_html.py          # local blind review page for the 373 references (never committed)
../.venv/bin/python scripts/phase10b9_matching.py --split dev    # Stage B (also --split test; --annotations after the human review)
../.venv/bin/python scripts/phase10b9_preprocess.py              # Stage C: processor audit, geometry, local page
../.venv/bin/python scripts/phase10b9_visual_audit_html.py       # Stage D: original-resolution blind A/B page + local key
../.venv/bin/python scripts/phase10b9_data_audit.py              # Stage E: data feasibility
../.venv/bin/python scripts/phase10b9_reference_index.py --annotations <export.json>   # new index, only after the full human review
```

* **Stage A.**
  * KB role heuristics call all 373 references "global", and none of the 696 product-to-type mappings is human-reviewed.
  * Several priority-type references carry product names of other instruments (to be confirmed on the page): Adson-Baby
    ligature forceps under Adson; Kocher goitre forceps and Ochsner thread forceps under Kocher; Collin / Lister / Waugh under
    standard dressing.
  * Duplicates (R1): 2 near-identical cross-type catalogue drawings (F098 / F164, F190 / F353).
* **Stage B.**
  * Raw-image I2I (A00) errors come from a few hub references: on test the top 10 references give 97% of the errors, and F095
    (Crile) alone gives 157 / 297.
  * 85% of A00 winners are square, against 20% of the pool. Square references are Sklar web images, so aspect and source are
    confounded.
  * One reference usually decides a type score; Adson's score is mostly F006 (the Adson-Baby product).
* **Stage C.** The SigLIP2 processor resizes to 384 x 384 without keeping the aspect ratio.
  * 67% of the references are stretched at least 2x; TopCam queries are not stretched.
  * The working end covers about 20 of 576 tokens in the raw query input.
* **Stage D.** 117 blind A/B items (104 unique query images) for the 11 confusion pairs, at original resolution. The answer key is
  kept in a separate file. The images are retrospective, so the page is no independent blind test.
* **Stage E.**
  * dev_v2 and test_v2 were split within class folders: all 47 folders are in both splits, and 322 / 382 test images have a dev
    image with SigLIP2 cos >= 0.97.
  * 9 / 23 types have a single folder. Instance-disjoint metric learning is not possible on UFG-SIC; new instance-level
    evaluation images are needed.
* **Next step (owner).** Annotate the 373 references and the A/B page; then build the new reference index. No KB change.
* Reports: `reports/phase10b9_reference_provenance_audit.md`, `_reference_matching_diagnosis.md`, `_preprocessing_audit.md`,
  `_training_data_audit.md`; schema `reports/phase10b9_reference_annotation_schema.json`; registry summary
  `reports/phase10b9_registry_summary.json`.

## 10zg. Phase 11A: contrastive knowledge construction (knowledge build + review preparation)

Branch `research/phase11a-contrastive-knowledge` (own worktree, from 802d009). Protocol `docs/phase11a_protocol.md`, config, schemas,
code and tests: 51cba6e, before the KB and any coverage statistic.
* **Research goal (re-stated).** External expert knowledge to help VLMs discriminate visually similar instruments, with cross-domain
  and novel-class generalisation. Retrieval tuning is no longer the innovation; SigLIP2 / F-T02 / R14 / A04 stay as candidate
  generators and baselines.
* **Not done.** No training, new Qwen / VLM / LLM inference, KB change, reference deletion or benchmark rerun.

```bash
../.venv/bin/python scripts/phase11a_evidence.py          # Stage A: evidence pool with quote verification (local, holds source text)
../.venv/bin/python scripts/phase11a_build_kb.py          # Stage B: cards from configs/phase11a_contrastive_draft.yaml, rule-based statuses
../.venv/bin/python scripts/phase11a_coverage.py          # Stage C: coverage, 117-item support, taxonomy checks
../.venv/bin/python scripts/phase11a_knowledge_html.py    # Stage D: local knowledge review page
../.venv/bin/python scripts/phase11a_visual_html.py       # Stage E: staged visual review (also --portable: 4 self-contained pages)
```

* **Assets.**
  * Useful knowledge comes from the KB v3 education facts and contrast sentences (textbooks T01-T09, education sites) and the KB v1
    manufacturer type statements. KB v1 product specs and derived texts help little; HOSPI G3 has no overlap with these types.
  * ADR (Phase 4) already did name-blind attribute verification, with KB v1 product-level knowledge.
* **Evidence.** 1,629 items; 563 / 606 education facts and 18 / 20 contrast sentences verified in the stored sources.
* **KB.** 11 cards, 14 attributes: 8 NEEDS_HUMAN_REVIEW, 6 VARIANT_DEPENDENT, 0 VERIFIED.
  * Candidate knowledge for 5 pairs: Kelly / Crile serration extent (3+ sources per side, S08 contrast), Babcock / Allis, Kocher /
    Kelly, Kelly / Allis, sponge / Allis.
  * No valid knowledge for Mayo-Hegar / Webster, DeBakey / merged dressing class, Mayo / Kelly scissors, Tonsil / Kelly, Adson /
    DeBakey, Ferris-Smith / DeBakey.
* **Coverage.** 64 / 117 items (54 / 104 unique images) are knowledge-supported (upper bound; visibility not yet assessed).
* **Phase 11B design.** M01-M09 + H01 on the 64 items: 704 Qwen calls, about 1.2-2.7 A100 hours; detects about 20 pp (mechanism
  pilot only).
* **Next step (owner).** Review the knowledge and the staged visual pages; add the missing sources; then pre-register Phase 11B.
* Reports: `reports/phase11a_final_summary.md` (with `_existing_asset_audit`, `_knowledge_provenance`, `_taxonomy_validity_audit`,
  `_knowledge_coverage`, `_pilot_protocol`, `_independent_evaluation_plan`); KB `reports/phase11a_contrastive_kb.jsonl`.

## 10zh. Phase 11A.1: focused knowledge and visual evidence review (no inference)

Same branch as Phase 11A; protocol, configs, code and tests c791cfd. Protocol `docs/phase11a1_protocol.md` (revision R1: diagnostic `jaw_curvature`), config
`configs/phase11a1.yaml`, revision overlay `configs/phase11a1_revision.yaml`. Trigger: the researcher's AI-assisted review of the 11A
pages (not an expert gold standard). No Qwen / VLM / LLM inference, no training, no KB change, no HOSPI; nothing is VERIFIED.

```bash
../.venv/bin/python scripts/phase11a1_build_kb.py        # KB v1.1 = 11A draft + overlay -> knowledge_version_hash, attribute hashes
../.venv/bin/python scripts/phase11a1_whitelist.py init  # bind the whitelist (all pending); later: apply --review <export.json>
../.venv/bin/python scripts/phase11a1_ai_draft.py        # AI-assisted visual review saved as a draft (never a human annotation)
../.venv/bin/python scripts/phase11a1_composition.py     # P03 + P05 composition (local per item; committed aggregates), power, cost
../.venv/bin/python scripts/phase11a1_knowledge_html.py  # local knowledge review page bound to the KB version
../.venv/bin/python scripts/phase11a1_visual_html.py     # local staged page (28 items); --portable: P03 / P05 self-contained pages
```

* **Knowledge (KB v1.1).** 15 attributes: 9 NEEDS_HUMAN_REVIEW (1 deferred), 6 VARIANT_DEPENDENT, 0 VERIFIED; other 9 pairs unchanged.
  * P03 serration extent kept as primary (S08 / S09 / Sklar per side, S08 contrast). It now asks about the whole effective gripping
    surface, has a 4-way serration visibility and rules: partial view -> unknown only. The S05 citation (Kelly vs Rochester) was removed.
    The jaw / shank ratio is deferred (one vendor source).
  * P05 jaw_state added. Closure shape reduced to what T02 states and used only when closed. Tip teeth keep the Beasley-Babcock exception
    (teeth support Allis but do not exclude Babcock; no_teeth vs unknown). Grasping-end geometry is a new exploratory attribute: Babcock
    side supported, Allis side not described, S01 calls both "slightly rounded".
  * Six T01 page-13 facts (sponge holding section) were mislabelled as Babcock by the KB v3 rules extraction. 11A did not cite them;
    11A.1 excludes them; KB v3 untouched.
* **Whitelist.** 8 attributes, all pending, bound to `knowledge_version_hash` and per-attribute hashes. Changed only from the
  researcher's review export; stage C and the 11B knowledge conditions use approved attributes only.
* **Pages (local).** Version-bound knowledge review; staged visual review of the 28 P03 / P05 items. Stage B records jaw_state,
  jaw_curvature, per-attribute visibility / value / UNKNOWN reason with consistency rules and an optional Oracle ROI. Stage C stays
  closed until an attribute is approved. Import refuses AI-assisted files and other KB versions.
* **Composition.** 28 items / 28 images, 6-8 per class, dev 12 / test 16. P03 has one independent folder per class (likely two
  physical instruments; the Crile folder is curved). P05 has 3 Babcock vs 2 Allis folders. Exact McNemar floor 21.4 pp (P03 alone 50,
  P05 alone 37.5).
* **Phase 11B minimal pilot (designed, not run).** Round 1 names / general knowledge / contrastive knowledge / name-blind observation +
  rule; round 2 full image + cached Qwen ROI. 352-368 main calls plus at most 172 Oracle-ROI calls, about 1.2-2.6 A100 hours, no new
  grounding calls.
* Reports: `reports/phase11a1_summary.md` (with `_knowledge_revision`, `_pilot_composition`, `_minimal_pilot_protocol`); KB
  `reports/phase11a1_contrastive_kb.jsonl`; draft `reports/phase11a1_ai_assisted_visual_review_draft.json`.

## 10zi. Phase 11A.2 + 11B: visual-evidence availability and KAVE (mechanism pilot run 2026-12-18: no gain over F-T02)

Branch `research/phase11b-kave` (own worktree, from 7721990). Protocol, configs, code and tests e821ab6, before any 11B inference.
Protocol `docs/phase11b_protocol.md`, config `configs/phase11b.yaml`, knowledge overlay `configs/phase11a2_knowledge_revision.yaml`,
server runbook `../reports/phase11_server_runbook.md`. Mechanism pilot on the 28 exposed P03 / P05 items (7 independent
folders): no confirmatory, cross-domain or novel-class claim. No training, no HOSPI run, no full test_v2, no historical KB change.

```bash
../.venv/bin/python scripts/phase11a2_prepare.py all        # review audit, KB v1.2, SideView pairing, native crops, GT-free manifest
../.venv/bin/python scripts/phase11a2_review_html.py         # local multi-view review pages (E02 crop, E03 SideView, E04 joint)
../.venv/bin/python scripts/eval_phase11a2_visibility.py --review <P03.json> <P05.json>   # before any 11B inference
# server: run_phase11b.py preflight / smoke / run / status (see the runbook)
../.venv/bin/python scripts/eval_phase11b.py --results results/phase11b/main --review11a2 <P03.json> <P05.json>
../.venv/bin/python scripts/phase11b_cases_html.py --results results/phase11b/main
```

* **Review audit.**
  * The researcher's AI-assisted human review export (reviewer F) is bound to KB v1.1 `cdc5babc5eac`.
  * 8 knowledge entries and 28 items; every attribute hash matches; 60 TopCam observations; 0 rule violations.
  * It is not a blind annotation (no Stage A / B locks); nothing is VERIFIED.
* **KB v1.2** (`e4643447c45e`) has four pilot attributes:
  * P03 serration extent: primary typical, two-sided;
  * P05 tip teeth: supportive only, Beasley-Babcock exception;
  * P05 closure shape: conditional supportive, only when the jaws are closed; a gap supports Babcock, no gap is recorded only;
  * P05 grasping-end geometry: exploratory observation only.
  * The P06 / P07 / P09 reviews are recorded and not in the pilot. B02's general text is the KB v1 type card with every
    discriminative or proxy attribute removed.
* **Inputs.**
  * 28 / 28 SideView pairs are valid, taken from the dataset's own pairing record.
  * 28 / 28 working-end crops are cut from the original pixels: cached Qwen box plus 25% margin, aspect kept, 131-439 px native.
  * One P03 box touches the image border.
* **KAVE.**
  * Name-blind single-view observation (TopCam, then a crop or the SideView on demand, at most 3 calls).
  * Deterministic fusion and SUPPORT / CONTRADICT verification; a decision only with exactly one supported candidate and no conflict,
    otherwise the F-T02 order.
  * Methods B01-B07, B08 (KAVE), R08 (matched-input replay), AO1-AO4 (attribute observation per input condition).
  * At most 570 new Qwen calls with the shared cache, about 1.3-3.0 A100 hours (to be measured by the smoke test).
* **Tests.** 14 new offline tests, including a mock end-to-end run; the full suite passes.
* **11A.2 visibility (human E01-E04, frozen before the run, commit ff259fa).** P03 serration extent is observable in 0 / 12 TopCam
  originals, 5 / 12 crops, 5 / 12 SideViews and 11 / 12 with TopCam + SideView; across all pilot attributes 4 / 60, 12 / 60,
  35 / 60 and 44 / 60. No E01-E04 conflict.
* **11B results** (`../reports/phase11b_results.{json,md}`; one A100, 13 / 13 methods, 0 inference errors, 0 parse failures,
  about 35 min). Main metric: both orders correct; UNKNOWN counts as wrong. All on 28 exposed items.
  * F-T02 23 / 28. B01 / B04 / B06 14 / 28; with contrastive knowledge B03 9, B05 7, B07 8; B08 (KAVE) 16; R08 14.
  * **Name prior.** Qwen Direct picks Crile on every P03 item and Babcock on every P05 item, in both orders. The crop and the
    SideView change no answer.
  * **P03 knowledge does not fit this dataset's Kelly.** In the human E04 review the Kelly items show full-length serrations, as
    Crile does, so clearer evidence maps to the wrong candidate (B05 P03 0 / 12). This was found post hoc on exposed items.
  * **KAVE never acquired evidence.** From the TopCam original, Qwen reports definitive serration (12 / 12) and tip teeth (16 / 16)
    where humans see almost nothing (0 / 12, 2 / 16). So B08 decided from TopCam alone (28 / 28, no crop or SideView call):
    5 corrected and 12 broken against F-T02.
  * B08 vs B07 is Holm-significant (p 0.031) only because B07 is lowered by the P03 knowledge. R08 equals B01 by construction.
  * **One positive signal.** On the SideView, Qwen's definitive tip-teeth answers are 8 / 8 right; "teeth present" is reliable
    and "no teeth" is its default. Post-hoc diagnostic only: on P05, SideView evidence corrects 2 of F-T02's 3 errors and breaks
    none.

## 10zj. Phase 12 (V2K): visual-to-knowledge semantic retrieval (run 2026-12-18: no gain over F-T02; see §10zk)

Branch `research/phase12-v2k-semantic-retrieval` (own worktree, from the 11B results archive deb9afe). Protocol
`docs/phase12v2k_protocol.md`, config `configs/phase12v2k.yaml`, code `src/surgir_bench/v2k/`, server runbook
`../reports/phase12_server_runbook.md`. Qwen only turns an image into a name-blind, part-structured description. Candidate
knowledge is matched by text retrieval, and the frozen F-T02 top 10 is re-ranked. The VLM never decides the class. No training,
no new knowledge text, no test_v2 / HOSPI run this round.

```bash
../.venv/bin/python scripts/phase12v2k_prepare.py all            # knowledge index + audit, GT-free manifest, frozen top-10 candidates, call plan
# server: run_phase12v2k_describe.py preflight / smoke / run / status (see the runbook)
../.venv/bin/python scripts/phase12v2k_match.py --results results/phase12v2k/main
../.venv/bin/python scripts/eval_phase12v2k.py --results results/phase12v2k/main --review11a2 <P03.json> <P05.json>
../.venv/bin/python scripts/phase12v2k_cases_html.py --results results/phase12v2k/main
```

* **Descriptions.**
  * One call per unique image and kind: TopCam (all five parts), working-end crop and SideView (working end only).
  * V01 / V02 / V03 merge them with frozen rules: the close-up wins on the working end, disagreements are kept as conflicts, and
    UNKNOWN is never negative evidence.
* **Knowledge index** (`v2k_kindex_v1`).
  * Built from the KB v1 attribute index, KB v3 facts (rules and qwen4-max) and KB v1.2.
  * Template phrases only. Product and manufacturer facts are indexed but never matched.
  * Part coverage over the 94 types: overall 37%, working end 84%,
    joint 0%, shank 4%, handle 43%.
  * In the frozen F-T02 top 10, 96% of the candidates have matchable knowledge.
* **Matching.**
  * S01: whole text. S02: part-aligned, comparable parts only. S03: candidate-difference-aware structured support, never negative.
  * Text encoders: BAAI/bge-base-en-v1.5 (primary, downloaded with the owner's consent) and SigLIP2 text.
  * Re-ranking: R01 semantic, R02 RRF inside the top 10, R03 selective (frozen tau 0.5, margin 0.25).
  * Methods M00-M09, knowledge ablation K00-K04, inputs V01-V03 (V03 in the dual-view setting only).
* **Call plan.** 110 TopCam + 110 SideView unique images; 370 Qwen calls (top 110, crop 110, side 110, blank / shuffled
  controls 40).
* **Tests.** 11 offline tests, including a mock end-to-end run; the full suite passes.
* **Results** (`../reports/phase12v2k_results.md`, evaluator fixed in Phase 12.1). 370 Qwen calls on the server, 0 parse
  failures. dev_v2, bge, V01, L2 correct of 124: M00 (F-T02) 52; M06 46, M07 27, M08 38, M09 40; pure semantic re-ranking
  M02-M05 / K00-K02 8-19. No V2K method beats the frozen first stage.

## 10zk. Phase 12.1: V2K failure analysis (2026-12-19, existing caches only)

Protocol `docs/phase12_1_protocol.md`, config `configs/phase12_1.yaml`, script `scripts/phase12_1_diagnose.py`, report
`../reports/phase12_1_failure_analysis.md` (answers to the nine questions) with the aggregates in `../reports/phase12_1_diagnosis.md`.
No Qwen call, no training, no KB change, no weight search, no test_v2 / HOSPI run; GT for evaluation and diagnosis only.

```bash
../.venv/bin/python scripts/phase12_1_diagnose.py --results results/phase12v2k/main --review11a2 <P03.json> <P05.json>
```

* **Program error found and fixed.**
  * `eval_phase12v2k.py` scored a correct merged evaluation type ranked first as wrong: the bp1 top-1 mapping rejects
    `merged:` ids. MRR was right.
  * Fixed with `kb_view`. The pre-fix results are kept as `../reports/phase12v2k_results_prefix.*`.
  * 30 method-run L2 values rose, for example M09 36 -> 40 of 124; M00 is unchanged and the conclusion is unchanged.
* **V03 anomaly.** It is not a data, candidate or mapping error: every check passes and the dev first-stage L2 re-derives the
  10B.0 numbers. Phase 12 V03 used the dual-view F-T02 (10B.0 T05) as its candidates, whose top 1 is Towel Clamp on 18 / 28
  stage A items. With the candidates held fixed (V03F, TopCam top 10) M00 is 17 / 28 and dev M08 / M09 are 42 / 43 vs 52.
* **Main causes.**
  * Matching: S01 follows the amount of candidate knowledge (r = 0.58); S02 follows which parts a candidate has knowledge
    for (part cosine baselines 0.50-0.82, while GT and wrong candidates differ by < 0.01 per part); BGE barely separates
    single attribute values (swapped-value phrases cosine 0.84).
  * Fusion: RRF lets near-random semantic orders change 40-65% of the top 1.
  * Descriptions: TopCam descriptions are near-uniform and over-definitive (UNKNOWN 0.2%; tip teeth "absent" on 92 / 94
    images).
  * Knowledge: coverage caps the gain.
* **Human-observation oracle** (AI-assisted, 28 exposed items, 3 mapped attributes, diagnostic only). SideView human values
  with S03 + RRF: 21 / 28 vs M00 17 (+4 / -0). P05 gains, P03 breaks on the known Kelly knowledge conflict; whole-text S01
  breaks even with human input.
* **Decision.** Stop S01, S02, equal-weight RRF, SigLIP2 long-text matching and free-text queries. Keep the frozen first
  stage, the description cache, the vocabulary and S03 only as an abstaining module on faithful SideView working-end
  attributes. No new GPU run: V03 already covers all of dev_v2.

## 10zl. Phase 13 (CCEM): candidate-conditioned contrastive evidence matching (implemented; server comparisons not run)

Branch `research/phase13-candidate-contrastive-matching` (own worktree, from the Phase 12.1 results b526e09). Protocol
`docs/phase13_protocol.md`, config `configs/phase13.yaml`, code `src/surgir_bench/ccem/`, server runbook
`../reports/phase13_server_runbook.md`. Qwen compares the query with ONE anonymous candidate at a time and reports
per-attribute observations and relations. It never names or picks a class. A separate deterministic module scores the evidence
and re-ranks the frozen TopCam F-T02 top 10. No training, no new knowledge, no test_v2 / HOSPI run.

```bash
../.venv/bin/python scripts/phase13_prepare.py                     # manifest: records, frozen top 10, one reference per query x candidate, anonymous cards, controls, call plan
# server: run_phase13_compare.py preflight / smoke / run / status (see the runbook)
../.venv/bin/python scripts/phase13_score.py --results results/phase13/main --views V01
../.venv/bin/python scripts/eval_phase13.py --results results/phase13/main --views V01 --review11a2 <P03.json> <P05.json>
../.venv/bin/python scripts/phase13_cases_html.py --results results/phase13/main --view V01 --stage A
```

* **Fixed inputs.**
  * The same TopCam F-T02 top 10 for every method and for both visual settings (V01 TopCam, V02 TopCam + SideView).
  * One reference image per query and candidate: the frozen SigLIP2 I2I best match (the F-T02 image branch). The same
    reference is used by C02 and C03. 10B.9 risk flags are recorded, nothing is filtered.
  * Anonymous knowledge cards from the Phase 12 part-level index (type / variant visual facts, names scrubbed,
    disagreeing sources marked).
* **Modes.** C01 query + knowledge, C02 query + reference, C03 query + reference + knowledge. All three use the same 18
  attributes, output format and greedy decoding.
* **Evidence.**
  * The model's relation is kept only if its own observations support it (C01: computed from q and the card).
  * Cross-candidate consistency voids conflicting query values.
* **Scoring.**
  * Pairwise Copeland on shared attributes: S01 (w = 1) or S02 (knowledge-difference weights).
  * Re-ranking: R01 (by Copeland) or R02 (selective: the challenger replaces the top 1 only with a margin of >= 2; otherwise
    fallback).
* **Methods.** M00 F-T02; M01 Phase 12 M09 (reused); M02-M04 C01 / C02 / C03 with R01; M05 / M06 F-T02 + C02 / C03 with
  R02; M07 M06 with S02; A01-A03 ablations. Primary comparisons: M04 vs M03 and M06 vs M05. Five frozen controls on 4 x 10
  stage A pairs.
* **Call plan** (`../reports/phase13_call_plan.json`).
  * Stage A V01: 837 calls (C01 277, C02 280, C03 280); about 4.7 h at the measured Phase 12 speed of 0.039 s per output
    token, before multi-image prefill.
  * Controls: 200 calls.
  * Stage B V01 needs 2,414 more calls.
* **Tests.** 9 offline tests, including a mock end-to-end run (prepare, smoke with 1 / 2 / 3 images, run, resume, controls,
  score, evaluate, case page).
* **Amendment S1: SGLang backend** (registered 2026-12-19 before any SGLang output; `docs/phase13_amendment_sglang.md`,
  `configs/phase13_sglang.yaml`, runbook `../reports/phase13_sglang_runbook.md`). The HF run (tag `main`) is unchanged:
  `configs/phase13.yaml`, the model fingerprint and the cache keys stay the same.
  * Same checkpoint, prompts, parser, images, cards, references and scoring. Only the inference engine changes: a local SGLang
    server (`model.backend: sglang`, `src/surgir_bench/models/sglang_client.py`) with up to 16 concurrent requests, its own
    cache folder and its own tag `sgl`.
  * Greedy decoding is sent explicitly (temperature 0, top_p 1, top_k 1), because SGLang fills omitted sampling keys from
    `generation_config.json`. `max_new_tokens` 1024 is sent as `max_tokens`, thinking is off, the radix cache must be off,
    and images go as lossless PNG.
  * Gates: G1, the smoke with a batch-invariance check (12 concurrent copies must equal their solo answer). G2,
    `scripts/phase13_backend_parity.py` on stage A V01 + controls against HF: all jobs succeed, prompt token counts are
    100% equal, and parse failures / truncations are at most HF + 1% of the calls.
  * A comparison never mixes backends. The stage A frozen results stay HF. V02 / stage B move to SGLang only if both gates
    pass and the researcher decides so.
  * An existing SGLang environment is checked with `scripts/phase13_sglang_envcheck.py` (standard library only, so the one
    file can be copied to the server before a pull). `env` mode checks:
    * the SGLang environment is not the benchmark venv;
    * the checkpoint architecture is implemented, and the launch flags exist;
    * deterministic mode offers flashinfer or triton;
    * torch sees a GPU, and transformers reads the checkpoint.

    `live` mode checks the running server:
    * the server arguments and model path;
    * the runner's exact request, with one generated image;
    * repeat equality;
    * a small concurrent preview of the smoke check.

    Runbook Step 2b.
  * 7 more offline tests (fake SGLang server: request body, retries, fingerprint, concurrent run and resume, batch-dependent
    server fails the smoke, radix-cache check, tag guard; concurrent = sequential on the mock; parity gates; the environment
    check script in both modes and its constants equal to the backend's).

```bash
../.venv/bin/python scripts/phase13_backend_parity.py --a results/phase13/main --b results/phase13/sgl --stage A --views V01 --controls \
    --eval-a ../reports/phase13_results.json --eval-b ../reports/phase13_sgl_results.json
```

* **Stage A V01 description and knowledge review** (diagnostic, cached outputs only: no model call; knowledge, prompts,
  scoring and results unchanged). `scripts/phase13_description_review.py` builds:
  * a local interactive page, `reports/phase13_description_review.html` (never committed: dataset / vendor images by
    relative link, GT, knowledge). It shows, per sample and per frozen top-10 candidate:
    * the sent reference image and the knowledge with its sources;
    * the raw C02 / C03 responses and prompts;
    * C02 and C03 aligned per attribute, with change / knowledge / DIFFERENT flags;
    * cross-candidate consistency;
    * GT next to the F-T02 top 1;
    * filters, and a review form with browser storage and JSON export.
  * aggregate diagnostics in `../reports/phase13_description_review.{md,json}`, and a local case report.

  Every prompt is rebuilt with the runner's `request()` and matched to its cache key (560/560), every stored parse is
  re-parsed (560/560), and the frozen evidence rules reproduce the traces (56/56). Known-answer review, not a blind
  annotation. 3 more tests (`tests/test_phase13_review.py`).

```bash
../.venv/bin/python scripts/phase13_description_review.py --results results/phase13/main \
    --review11a2 reports/phase11a2_multiview_review_P03_F.json reports/phase11a2_multiview_review_P05_F.json
```

## 11. Status and known issues

| item | status |
|---|---|
| benchmark build, audit, verification | implemented, run on the real data (1,130 samples) |
| local Qwen3.5 backend | implemented, offline-tested with a tiny random model; **real Qwen3.5-9B smoke test pending on the GPU server** |
| API backend | implemented, offline-tested with mocked HTTP; **real smoke test pending (needs model name, endpoint and key)** |
| evaluation, error analysis, reports | implemented, tested; mock end-to-end runs only |
| E2 text RAG (describe call, text-KB retrieval, answer call, diagnostics) | implemented and tested (mock end to end on the real text KB `text_kb-1.0+17ac6e2f6202`); **VLM runs pending on the server** |
| E3 FineG-RAG (knowledge DB, retrieval, prompt, method, diagnostics) | implemented and tested; knowledge DB and retrieval run on the real data; **VLM runs pending on the server** |
| E4 AD-VRAG (evidence package, recall, trigger, observe, part retrieval, answer, controls, diagnostics) | implemented and tested (mock end to end on the real KBs, real DINOv2 self-check on the Mac); **VLM runs pending on the server** |
| retrieval diagnostics, stages 1-3 (§10d-10f) | implemented, tested and run on dev_v2; R12b, R13 and R14 also evaluated once on test_v2 in the confirmation (§10k: R14 beats R12b); the other arms **not run on test_v2** |
| ADR, Phase 4 (§10g) | run on dev_v2: adr_v1 and adr_v2 pilots, full dev_v2 with adr_v2. ADR lowers R@1 (A2 34.7% -> 25.0%, p=0.02) through wrong fine-detail observations; see `docs/adr_phase4_dev_v2.md` §13-14; **not run on test_v2** |
| multi-granular text retrieval, phase 1 (§10h) | implemented, tested and run on dev_v2: multi-granular and view-aware text do worse than R13; see `docs/retrieval_mg_phase1_dev_v2.md`; only T1 (names, = K0) and the B1 / B2 generators were run on test_v2 (§10k); T2-T4 **not run on test_v2** |
| knowledge effectiveness and E4-New recognition, phase 2 (§10i) | implemented, tested and run on dev_v2 (Qwen3.5-9B on the server): names carry the gain, KB v1 text lowers L2; see `docs/retrieval_p2_dev_v2.md`; on test_v2 (§10k) A > E1 / E2 / E3 is confirmed, the KB v1 text harm is **not confirmed** |
| visual evidence effectiveness, phase 3 (§10j) | implemented, tested and run on dev_v2 (one A100): images alone do not help, top-20 names hurt; see `docs/retrieval_p3_dev_v2.md`; on test_v2 (§10k) top-20 names hurt (confirmed), D1 vs D0 and the text x image interaction are **not confirmed** |
| test_v2 confirmation (§10k) | run once under the approved plan (c3e1545); see `docs/test_v2_confirmation_report.md`; test_v2 is now unblinded |
| Next Generation phase 1, small-set candidate comparison (§10l) | implemented, tested and run on dev_v2 only (one A100), exploratory: no method beats P0, setwise gains over top 20 come from the top-5 fallback; see `docs/ng1_small_set_dev_v2.md`; **not run on test_v2** (the method refuses test splits) |
| Next Generation phase 2, structure-aware part matching (§10m) | audit and KB-only matching implemented, tested and run (Mac, no VLM), exploratory: the working end is weaker than the global view (R@1 -12.1), so the 2B gate failed and no dev_v2 rerank was run; see `docs/ng2_structure_matching_dev_v2.md`; **not run on test_v2** |
| Next Generation phase 3, family priors and domain-reducing matching (§10n) | implemented, tested and run (Mac, no VLM), exploratory: the image-to-family-text prior H2 raises R@5 69.4% -> 75.8% on dev_v2 (small families only, needs confirmation); grayscale / edge maps give no reliable gain and the silhouette route is blocked; see `docs/ng3_hierarchy_domain_dev_v2.md`; **not run on test_v2** |
| Next Generation phase 4, hierarchical retrieval validation (§10o) | implemented, tested and run (retrieval on the Mac, recognition on one A100), exploratory: H3 / H4 family priors raise R@5 to 75.8% / 79.8% but no prior beats P0 in L2 (H2 -4.8, H3 -5.6, H4 -1.6 points); see `docs/ng4_hierarchy_validation_dev_v2.md`; **not run on test_v2** |
| Next Generation phase 5, cross-VLM validation (§10p) | implemented, tested and run (API runs by the user, 2026-12-07), exploratory: candidate assistance holds for both models; the top-20 degradation is model-dependent (interaction +20.2, Holm p=0.0024); H4 gives no recognition gain under controlled decoding; see `docs/ng5_cross_vlm_dev_v2.md`; M4 not run; **not run on test_v2** |
| Next Generation phase 6, fair retrieval baseline + controlled reasoning + visual knowledge (§10q) | implemented, tested and run (6A on one A100, 6B / 6C API runs by the user, 2026-12-08), exploratory: R14 beats the image-only retrievers but not R13; controlled thinking gives H4 no reliable gain; fixed references add nothing reliable; 6C ran about 2 h after T0 / T1 (amendment 6a); see `docs/ng6_reasoning_visual_knowledge_dev_v2.md`; **not run on test_v2** |
| Benchmark phase 1, UFG-SIC comparative evaluation B01-B15 (§10r) | run and evaluated once on test_v2 (2026-12-08; supplementary benchmark, test_v2 was already unblinded): SurgIR best without task labels (L2 30.8%), equal to its own R14 retrieval (VLM adds +0.0); supervised baselines 85-91% under image-pair-level isolation only; see `docs/benchmark_phase1_results_ufgsic.md`; amendment 2 (B16 RAR, B17 G2D; `docs/benchmark_rar_g2d_method_audit.md`) run and evaluated once (2026-12-08): L2 8.3% / 0.0%, SurgIR better by +22.5 / +30.8; amendment 3 (exploratory, SigLIP2 instead of CLIP): L2 23.4% / 14.3%, SurgIR better by +7.4 (class interval crosses 0) / +16.5; controlled comparison C0-C4 (2026-12-09): only the retriever helps (C2 - C1 +15.9); no VLM step beats R14 direct |
| HOSPI-Tools external validation, phases 0-2 (§10s) | phase 0 done, mapping approved as proposed, multi-instrument frames of G1 + G2 reviewed (amendment 1); phase 1 done (TopCam-only R14 36.4% vs dual 30.8% on test_v2, exploratory); phase 2 run once after the mapping approval (2026-12-09); primary result on 2,185 single-instrument KB-covered images: SurgIR-R L2 30.8% (G1 55.1%, G2 9.9%), better than SigLIP2 I2I / DINOv2 but not than the text channel alone (34.1%); folder-label sensitivity analysis 27.2% vs 30.1%; 67% of eligible images are of types KB v1 does not cover; see `docs/hospi_external_validation_results.md` |
| HOSPI phase 3, full G1 benchmark B01-B17 (§10t) | all 17 methods run once on HOSPI G1 (1,010 single-instrument images) and on the matched UFG-SIC TopCam subset (2026-12-09; B08 by the user): best L2 SigLIP2 zero-shot 57.4%, SurgIR-R 55.1% (highest macro recall, stable across domains), SurgIR-V 34.3% (VLM corrupts 350 / corrects 139); supervised 9-39% after 71-86% on UFG TopCam; SurgIR-R - I2T +3.4 n.s.; see `docs/hospi_phase3_results.md` |
| Phase 10A, SigLIP2 local patch matching feasibility (§10u) | run on dev_v2 only (Mac, no VLM, 2026-12-10), exploratory: uniform patch matching +11.3 L2 over global I2I (Holm n.s.), pairwise GT-vs-distractor win rate +8 to +11 (CI excludes 0), R14 + local fixed RRF 41.1% (+6.5 vs R14); foreground filtering and 768 input do not help; CONDITIONAL GO; see `../reports/phase10a_final_summary.md`; **not run on test_v2 / HOSPI** |
| Phase 10A+, local representation and matching refinement (§10v) | run on dev_v2 only (Mac, no VLM, 2026-12-10), exploratory: the safe foreground crop (P02) is the only new module that entered (uniform patch 33.1 -> 37.1, TopCam-only 15.3 -> 29.8); R14 + P02 local 45.2% (+4.0 vs L08-F, Holm n.s.); padding, soft foreground, mutual NN, geometry and candidate-contrastive matching do not help; GO for the simple method only; see `../reports/phase10aplus_final_summary.md`; **not run on test_v2 / HOSPI** |
| Phase 10B.0, frozen best method on test_v2 (§10w) | run once on UFG-SIC test_v2 (Mac, no VLM, 2026-12-10), retrospective: SurgIR-MG-v1 (= A05-FT02) L2 38.8% (L1 88.6%, F1 33.8%) vs R14 30.8% and F-T02 30.6%; all four primary comparisons Holm-significant (+7.9 / +8.1 / +5.4 / +5.6); 46 corrected / 4 corrupted vs F-T02; no TopCam-only gain; dev 51.6% did not hold in size; see `../reports/phase10b0_final_summary.md`; **not run on HOSPI** |
| Phase 10B.1, domain-independent localization and single-view retrieval (§10x) | run on dev_v2 only (Mac MPS, no VLM, 2026-12-11), exploratory: CONDITIONAL GO. Generic foreground ROI R03 (no tray / holder / view rule) lifts TopCam local direct 15.3 -> 29.8 (= P02) and passes Gate A, but F-T02 + R03 local stays at 41.9 (= F-T02, 4 / 4; Gate B failed); SigLIP2 saliency and SAM ViT-B fall back on ~68 % of images; reference-side ROI adds nothing; candidate-restricted oracle 50.8 points at the fusion decision. No test_v2 / HOSPI run |
| Phase 10B.2, single-view reference discriminability and evidence-aware fusion (§10y) | run on dev_v2 TopCam-only (Mac MPS, no VLM, no re-encoding, 2026-12-11), exploratory: CONDITIONAL GO. Three-branch fusion F03 / F04 / F05 37.9 / 41.9 / 40.3 and consensus rules E03-E05 do not beat F-T02 (41.9); KB-only cross-class reference prior H01 passes its entry gate (ROI global) and improves GT-vs-distractor discrimination, but F-T02 + corrected ROI gains (45.2 / 47.6) shrink to +1 unique image; next: local visual information acquisition. No test_v2 / HOSPI / SideView |
| Phase 10B.3, knowledge-guided discriminative part evidence KDVER (§10z) | run on dev_v2 TopCam-only (Mac MPS, no VLM, 2026-12-11), exploratory: INCONCLUSIVE. KB v1 differences exist for 5.3 % of type pairs and only at the working end, so knowledge-guided part selection equals the fixed working end (feasibility 0 / 20 images); part-level pooled / S00 matching is far below the whole ROI; final recognition not run. No test_v2 / HOSPI / SideView |
| Phase 10B.4, VLM-assisted semantic grounding, step 1 (§10za) | coordinate smoke test, amendment 1 (1000 x 1000 letterbox) and the 60-image Qwen3.5-9B grounding pilot run on one A100 (2026-12-11), diagnostic: amended smoke passes (median IoU 0.95), pilot 60 / 60 inferred; four-null boxes and labelled-box lists count as failures under the frozen parser P0 (35% per image, gate item 4 cannot pass); post-hoc parser P2 (amendment 2, before any annotation) gives 0 failures; evaluated against an owner-reviewed AI pre-annotation (2026-12-13, deviation): query G03 working-end success 46.7% (G00 / G01 0%), confusion 20%, reference 56.7%; step-2 gate STOP under P2 and P0, step 2 not run. No test_v2 / HOSPI / SideView |
| Phase 10B.5, VLM-grounded visual evidence retrieval, Stage 1 (§10zb) | run on the 60 Phase 10B.4 pilot images (Mac MPS, no new Qwen call, 2026-12-13), diagnostic: INCONCLUSIVE, 18 < 20 pre-registered evaluable queries; descriptive: working-end-only crops near chance (V03 0.485, V05 0.510), human working end below human instrument (-0.235), no complement to R03 (V06 -0.056, V07 -0.119). No test_v2 / HOSPI / SideView |
| Phase 10B.6, semantic global grounding and region-aware retrieval, step 1 (§10zc) | protocol frozen; Track B run on the 60 pilot images (Mac MPS, 2026-12-13), descriptive: working-end tokens inside the whole ROI beat crops (B04 0.644 / 0.674 vs B02 0.485 / 0.510) but not size-matched random tokens and do not complement the whole ROI (B07 < B00); Track A query grounding run (64 Qwen calls on one A100, 2026-12-13): Qwen query box vs R03 L2 +3.2 pp (positive trend, not established; L1 0.871 vs 0.758), F-Qwen not above F-T02 in L2 (0.395 vs 0.419), secondary Top-10 re-ranking 0.460; reference gate passed; step 3 (343 reference calls): Qwen boxes on both sides A04 L2 0.379 (+7.3 pp over query-only, not established). No test_v2 / HOSPI / SideView |
| Phase 10B.7, semantic grounding-enhanced multimodal retrieval (§10zd) | frozen methods run once on test_v2 TopCam-only (378 Qwen calls on one A100, 2026-12-14; test_v2 used before): C10 RRF(A04, T02) vs F-T02 L2 -5.2 pp [-10.4, 0.0], C11 Top-10 + A04 -0.4 pp: no improvement; A04 vs raw I2I +12.0 pp (established); C10 / C11 not adopted. No HOSPI / SideView |
| Phase 10B.8, hierarchical discrimination bottleneck analysis (§10ze) | retrospective diagnostic on the frozen 10B.7 dev / test rankings (no model inference, 2026-12-14): bottleneck is within-family discrimination (F-T02 0.382 -> 0.434 under the GT family; best within-family top-1 0.434 < 0.70; recall 0.911 / union 0.986); KB covers 1 / 11 frequent confusions; recommendation: new fine-grained visual representation, not more RRF branches. No HOSPI / SideView |
| Phase 10B.9, reference quality and visual discriminability audit (§10zf) | audit pages and reports (no model inference, 2026-12-14): A00 errors driven by a few square hub references (top 10 = 97% of test errors); SigLIP2 resize stretches 67% of references >= 2x; dev / test share all 47 class folders; several priority-type references named after other instruments; **human review of the 373 references and the A/B page pending**; no KB change, no training |
| Phase 11A, contrastive knowledge construction (§10zg) | knowledge build and review preparation (no inference, 2026-12-17): evidence pool with quote verification; 11 contrastive cards, 8 candidate attributes in 5 pairs (0 VERIFIED); 64 / 117 items knowledge-supported; local knowledge review, staged visual review and 4 portable pages; Phase 11B pilot (704 Qwen calls) designed, not run; **human knowledge and visual review pending** |
| Phase 11A.1, focused knowledge and visual evidence review (§10zh) | knowledge revision and review tooling (no inference, 2026-12-17): KB v1.1 with version and attribute hashes (0 VERIFIED); P03 serration extent with visibility rules, ratio deferred; P05 jaw_state, closure shape only when closed, tip teeth with Beasley-Babcock exception, exploratory grasping-end geometry; 6 mislabelled KB v3 facts excluded; whitelist (8, all pending); AI-assisted draft kept apart; version-bound review pages; 28-item P03 / P05 pilot designed (P03 = likely two instruments), not run; **knowledge approval and human visual review pending** |
| Phase 11A.2 + 11B, visual-evidence availability and KAVE (§10zi) | run 2026-12-18 (one A100, 13 / 13 methods): 11A.2 visibility frozen before inference; no method beats F-T02 (23 / 28); Qwen Direct shows a class-name prior; P03 knowledge does not fit the dataset's Kelly; KAVE never acquired evidence (TopCam overconfidence); SideView tip teeth 8 / 8 when definitive (post hoc). Retrospective mechanism pilot on exposed items |
| Phase 12 V2K, visual-to-knowledge semantic retrieval (§10zj) | run 2026-12-18 (370 Qwen calls on one A100, matching and evaluation on the Mac): no V2K method beats F-T02 on dev_v2 (M00 52 / 124; best fused M09 40 after the evaluator fix); pure semantic re-ranking 8-19 / 124 |
| Phase 12.1, V2K failure analysis (§10zk) | done 2026-12-19 on existing caches (no inference): evaluator merged-type bug fixed and registered; V03 anomaly = different first stage (dual-view T05), not a data error; failure mainly from text matching (knowledge-amount and part-composition bias, weak attribute contrast) and equal-weight fusion, then uninformative TopCam descriptions and knowledge coverage; see `../reports/phase12_1_failure_analysis.md` |
| Phase 13 CCEM, candidate-conditioned contrastive evidence matching (§10zl) | implemented, not run (2026-12-19): reference selection, anonymous knowledge cards, C01-C03 prompts and parser, cached per-candidate runner with 1 / 2 / 3-image smoke, evidence consistency, S01 / S02, R01 / R02 with fallback, M00-M07 / A01-A03, evaluator, controls, case page, runbook; **stage A server comparisons (837 calls) running on HF**; amendment S1 (SGLang backend, gates G1 / G2) implemented and tested offline, not run |

* No Qwen3.5-9B weights, CUDA GPU or API key are available on the development Mac, so no real model has been run yet.
* `batch_size > 1` for the local backend uses left-padded batched generation. It is tested on the tiny model, and `1` is the validated default.
* Without `flash-linear-attention` and `causal-conv1d`, the Gated-DeltaNet layers of Qwen3.5 use a slower PyTorch fallback.
* The ground truth is a draft (v0.1). 160 samples carry flagged labels and are excluded from strict L3, with a sensitivity metric reported.
