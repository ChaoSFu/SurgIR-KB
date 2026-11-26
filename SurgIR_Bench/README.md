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
│   ├── methods/    zero_shot.py, parsing.py
│   ├── evaluation/ normalization.py, scoring.py, metrics.py, error_analysis.py, ground_truth.py, evaluate.py
│   ├── reporting/  report.py
│   └── runner.py   incremental inference, resume, metadata
├── scripts/        prepare_dataset.py, run_experiment.py, evaluate.py, check_environment.py
├── tests/          pytest suite (offline; includes a tiny random Qwen3.5 model for the local backend)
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

If `benchmark/benchmark_manifest.json` already exists, the same command **only verifies**: it rescans the images,
recomputes and compares the hashes, and writes the result to `reports/benchmark_verification.json`. Exit code 2 means a mismatch; do not run formal
experiments in that case. It overwrites only with `--overwrite --version X`.

## 3. Local (Mac) development: offline only

```bash
cd SurgIR-KB/SurgIR_Bench
python -m pip install -r requirements.txt          # or reuse the SurgIR-KB .venv
python -m pytest tests -q                            # 79 tests, offline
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
* `--resume`, `--run-id`, `--new-run`, `--yes`, `--no-eval`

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

## 8. Evaluation rules (frozen before any model result: `configs/answer_aliases.json` v1)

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
  * Inference runs in eval mode under `torch.inference_mode()` with greedy decoding. Sampling knobs from the checkpoint are unset when `do_sample: false`.
  * `enable_thinking` is a chat-template variable. It is passed only if the template uses it, and the effective state is read back from the rendered prompt.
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

## 10. Status and known issues

| item | status |
|---|---|
| benchmark build, audit, verification | implemented, run on the real data (1,130 samples) |
| local Qwen3.5 backend | implemented, offline-tested with a tiny random model; **real Qwen3.5-9B smoke test pending on the GPU server** |
| API backend | implemented, offline-tested with mocked HTTP; **real smoke test pending (needs model name, endpoint and key)** |
| evaluation, error analysis, reports | implemented, tested; mock end-to-end runs only |

* No Qwen3.5-9B weights, CUDA GPU or API key are available on the development Mac, so no real model has been run yet.
* `batch_size > 1` for the local backend uses left-padded batched generation. It is tested on the tiny model, and `1` is the validated default.
* Without `flash-linear-attention` and `causal-conv1d`, the Gated-DeltaNet layers of Qwen3.5 use a slower PyTorch fallback.
* The ground truth is a draft (v0.1). 160 samples carry flagged labels and are excluded from strict L3, with a sensitivity metric reported.
