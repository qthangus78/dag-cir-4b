# DAG-CIR-4B: Autonomous Composed Image Retrieval System

Official repository for **CS419 — Introduction to Information Retrieval (Fall 2026)** Final Project: **Composed Image Retrieval (CIR)**.

## Key Highlights
* **[Run PinPoint with 50 + 20 + 20](#pinpoint-three-round-retrieval)** using WeMM V2-D, V12-D, centered and filled fusion, and voting for the local report. Both one- and two-reference queries use all three rounds.
* **Main development pipeline on Kaggle** uses WeMM Query LoRA V2-D and Reranker LoRA V12-D. Validation selected one retrieval pass with 80 reranked candidates. The run counted 3,987,925,824 parameters after vocabulary pruning. This includes indexing and both adapters. TA confirmation is pending for AI-assisted training text and labels. The local CLI and demos default to Shared Qwen. [Model selection](docs/decisions/0037-wemm-v2d-v12d.md) · [Candidate count](docs/decisions/0038-second-round-v12d.md)
* **Zero Proprietary APIs & 100% Autonomous Inference:** Strictly no external commercial APIs and no manual prompt/ranking intervention.
* **PinPoint Anti-Leakage Lock:** `DatasetSplitGuard` enforces a hard runtime lock preventing any training or fine-tuning on the PinPoint benchmark.
* **Multi-Image, Paraphrase & Hard-Negative Ready:** Natively handles `1..N` reference images, canonicalizes conversational/question queries, and suppresses reference clones & explicit hard negatives.
* **Bonus (+20%) MVP Included:** Interactive multi-turn visual search web application (**ComposeSearch Studio**) in `app/server.py`.

---

## Repository Structure

```text
├── AGENTS.md                           # Instructions for AI coding agents (all tools)
├── .agents/                            # Shared rules, review checklist and skills
├── docs/
│   ├── requirements.md                 # Requirement spec with IDs, open questions, traceability
│   ├── team-masterplan.md              # Architecture, parameter budget, ablation ideas
│   ├── three-week-execution-plan.md    # Assignments, experiment plan, milestones
│   ├── decisions/                      # Architecture Decision Records (ADR)
│   ├── research/                       # Data preparation and offline review workflows
│   ├── experiments/                    # One record per experiment / ablation run
│   ├── submissions/log.md              # Codabench submission log
│   ├── report/                         # Technical report checklist & disclosures
│   └── reference/                      # Original course PDF
├── configs/
│   ├── shared_qwen_huy_phuc.yaml       # Default indexing, retrieval and demo configuration
│   ├── wemm_v10.yaml                   # WeMM + V10 settings for Kaggle
│   ├── shared_qwen_lora_v10.yaml       # Shared Qwen with the V10 adapter
│   └── default_4b_pipeline.yaml        # BGE with the trainable DAG-CIR head
├── src/
│   ├── data/                           # CIRR & PinPoint readers, schemas, query normalizer
│   ├── models/                         # Backbones, DAG-CIR head, VLM reranker, <=4B auditor
│   ├── indexing/                       # Offline FAISS / NumPy vector indexer + cost logger
│   ├── pipeline/                       # Autonomous two-stage retrieval & score fusion engine
│   ├── training/                       # Hard-Negative Margin InfoNCE + Clone Repulsion loss
│   ├── evaluation/                     # mAP@K, Recall@K, NegRecall@10, Ling.Sens & Profiler
│   └── submission/                     # Codabench exporter & strict submission validator
├── scripts/
│   ├── build_index.py                  # Offline gallery indexing CLI
│   ├── train_dag_head.py               # Train DAG-CIR head on CIRR (blocks PinPoint!)
│   ├── run_retrieval.py                # Autonomous inference & Codabench ZIP generator
│   └── run_demo_check.py               # Self-contained end-to-end verification benchmark
├── kaggle/                             # Private notebook builders, runtimes and collectors
│   ├── build_wemm_lora.py              # WeMM query adapters, including V2-D
│   ├── build_reranker_lora_v12.py      # V12 series, including V12-D
│   ├── build_wemm_v12d.py              # Evaluate the paired adapters
│   ├── build_wemm_rounds.py            # Compare one pass with a second search
│   ├── run_pinpoint.py                 # Three rounds, filled fusion and voting
│   ├── build_pinpoint_reference.py     # Build the four 50 + 20 evaluation notebooks
│   ├── join_full_rounds.py             # Assemble original and grouped rankings locally
│   └── score_full_rounds.py            # Report frozen rankings on PinPoint
├── app/
│   └── server.py                       # Bonus (+20%) ComposeSearch Studio Web MVP
└── tests/
    └── test_pipeline_and_metrics.py    # Automated compliance, metric & pipeline unit tests
```

---

## 1. Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Versions:** Qwen3-VL needs `transformers>=4.57` and `qwen-vl-utils>=0.0.14`. Verified on Windows with Python 3.13, `torch 2.14.1+cu126` (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` before `requirements.txt`) and `transformers 5.24.1`. `BAAI/BGE-VL-large` ships remote CLIP code; the wrapper repairs its `position_ids` buffer, which transformers 5 leaves uninitialized.
>
> **Disk.** The two Qwen checkpoints are cached separately. Allow roughly 9 GB for BF16 weights and 12 GB for CIRR. To move the cache, run `setx HF_HOME "D:\hf_cache"` and reopen the terminal.
>
> **GPU memory.** The default configuration targets CUDA with native BF16 support. The [CIRR benchmark](docs/experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) peaked around 9.55 GiB allocated during indexing. Memory use varies with batch size and input resolution.
>
> **Note:** For instant CPU verification before downloading multi-GB HuggingFace checkpoints, the codebase works out-of-the-box with `numpy`, `Pillow`, `PyYAML`, `fastapi`, and `uvicorn`.

---

## 2. Quick Verification & Unit Tests

```powershell
# Run compliance, metrics, and submission format unit tests
python -m unittest discover -s tests -v

# Run self-contained end-to-end verification and generate a demo ZIP marked DO_NOT_SUBMIT
python scripts/run_demo_check.py
```

---

## 3. Reproducing Training, Indexing & Codabench Submissions

> **Default CLI and demo configuration.** Indexing, retrieval and the demos use Shared Qwen. Start at Step B. Retrieval requires the default `--phase all` so both stages share live weights. Use a matching 2,048-dimensional Qwen index. Rebuild any existing BGE index in a separate directory. The WeMM V2-D + V12-D development runs use the Kaggle builders below. The WeMM + V10 YAML is for the earlier Kaggle baseline. [Shared Qwen config](configs/shared_qwen_huy_phuc.yaml) · [WeMM + V10 config](configs/wemm_v10.yaml)
>
> **Strict mode.** `build_index.py` and `run_retrieval.py` require the configured weights. Indexing loads the retriever alone for Shared Qwen. Use `--allow-fallback` only for debugging. Fallback exports carry `model_mode.valid_for_submission: false` and the suffix `*.FALLBACK_DO_NOT_SUBMIT.zip`.
>
> **PinPoint anti-leakage.** Right after downloading PinPoint, register it as evaluation-only once: `python -m src.data.pinpoint_dataset data/pinpoint`. Training rejects directories with the evaluation marker and stops if a single image ID, with or without a source prefix such as `fashioniq:`, is in the local registry `.cs419/eval_only_registry.json`. A damaged registry also stops the run. A `RuntimeWarning` means the registry is missing or too small to hold PinPoint, so register it first.

### Dataset and retrieval explorer

Run `python -m uvicorn app.server:app --host 127.0.0.1 --port 8000` and open
[CIR Explorer](http://127.0.0.1:8000/explorer). Browse the synthetic demo or the
local CIRR train, val, and test1 splits. The demo executes with lightweight CPU
models. On CIRR, select a saved run to compare the Stage 1 pool, Stage 2 scores
used by the gate, and the final ranking. The query list can filter by final
Hit@K or Miss@K using the dataset's positive labels. Query details also show
the first positive rank in Stage 1 and in the final results. If a ranking is
shorter than the selected K, the badge shows the available depth. The run
source panel shows its configuration, scope, results, and diagnostics.
Missing trace files leave the saved final ranking available. The custom-query
studio at the home page loads its model on the first retrieval request.

PinPoint is reserved for final evaluation and its queries and labels are
outside the explorer.

To browse another dataset, add it to the untracked
`data/explorer_datasets.local.json` and restart Uvicorn.

```json
{
  "datasets": [
    {
      "id": "my-dev",
      "label": "My dev dataset",
      "root": "data/my-dev",
      "split": "val",
      "runs": [
        {
          "id": "my-dev-p1",
          "label": "P1",
          "output": "outputs/my-dev-p1",
          "work": "artifacts/my-dev-work"
        }
      ]
    }
  ]
}
```

- The dataset can use the official CIRR directory layout or the unified
  `corpus.json` and `queries.json` schema shown in `data/demo_benchmark/`.
  Gallery image paths are relative to the dataset root. Optional
  `positive_ids` and `hard_negative_ids` enable the relevance labels.
- Omit `runs` when you only want to browse images and queries. An optional run
  reads `results.jsonl` from its `output` directory. To inspect both stages,
  include `pipeline_diagnostics.json`, the matching `stage1.jsonl` and
  `rerank_scores.*.jsonl` in the declared `work` directory, and keep the
  original YAML under `configs/`. Explorer checks its SHA-256 against the saved run.
- Extra datasets use saved results. Use the benchmark CLI to generate them.
  Evaluation-only datasets remain outside the explorer.
>
> **Traceability.** For either phase, open `pipeline_diagnostics.json` beside the ZIP. Under `run_config`, `config_path` identifies the pipeline YAML, `config_sha256` fingerprints the bytes loaded and `config_yaml` preserves them. Keep secrets out of YAML. Preflight checks this trace and prints the path and hash. Git status and source snapshots are optional. See [ADR 0018](docs/decisions/0018-yaml-submission-trace.md).

Training and fine-tuning are allowed on eligible data. New DAG checkpoints and validation reports include `training_config`. New LoRA training manifests include `training_yamls`. The index CLI writes `index_config.json`. Phased retrieval preserves stage 1 and rerank traces alongside the final fusion config. Verify the actual weights and runtime settings against the report, especially when several adapters share a base YAML.

### CIRR data layout

`CIRRDataset` expects the official annotations directly under `data/CIRR` and the NLVR2 images in `dev/`, `train/` and `test1/` beside them:

```
data/CIRR/
├── captions/cap.rc2.{train,val,test1}.json      # from github.com/Cuberick-Orion/CIRR (cirr/captions)
├── image_splits/split.rc2.{train,val,test1}.json
├── dev/  dev-*.png                              # NLVR2 images (request access at lil.nlp.cornell.edu/nlvr)
├── test1/ test1-*.png
└── train/<0..99>/train-*.png
```

Check: `CIRRDataset("data/CIRR", split="val")` must load 4,181 queries over 2,297 images (test1: 4,148 / 2,315; train: 28,225 queries over 16,939 images). The [P0 and P1 experiments](docs/experiments/README.md) used snapshots from Git commit `2c6b361`. The FashionIQ gallery miner now reads the same BGE backbone settings from `configs/default_4b_pipeline.yaml` and uses native BGE encoding.

### Merged train and validation data

`data/cir/` is the one place to read train and validation data from. It exists only on the team machine and is not in Git.

| Folder | Content |
| --- | --- |
| `data/cir/train/` | **The only train set for every model**: 36,221 queries, 50,885 gallery images, and the 8B scores of 19,417 queries |
| `data/cir/val/` | **Current validation set for every checkpoint choice**: 1,403 queries, 62,434 gallery images. Marked evaluation only. |
| `data/cir/photos/` | 93,968 photos shared by both sets |

Load a set with `CIRRDataset("data/cir/val", split="val")` or `CIRRDataset("data/cir/train", split="train", for_training=True)`. Training code reads `src/data/cir_train.py` and opens no other label file. A version that needs fewer labels filters those rows ([ADR 0031](docs/decisions/0031-one-train-set.md)). `data/cir/summary.json` records where each file came from and its SHA-256.

All label files were merged into this set on 28 December 2026, and the one-time merge script was removed. Add new labels to the rows of `data/cir/train/queries_train.json`.

The V10 builder still reads the frozen folders that its recorded hashes refer to: `cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train`, `external_cir` and `cir_split_1212_val`. Keep those folders to rebuild V10. The older merged train sets were removed on 26 December 2026, because `data/cir/train/` holds all their queries. Their sampling schedules are in `artifacts/old_train_sampling/`.

### External CIR data import

The default training command uses CIRR train. For the optional augmented set, follow the [external data guide](docs/research/external-cir-import.md). The FashionIQ importer selects queries and their images. `mine_fashion_cir_gallery.py` builds the gallery used by the merger. The MERIT importers also require `requests` (`python -m pip install requests`).

The OACIRR Fashion supplement adds 220 queries and 1,600 images. To train on the [gallery ranked with the reference image and modification text](docs/research/external-cir-import.md#xếp-hạng-oacirr-bằng-ảnh-tham-chiếu-và-câu-chỉnh-sửa), pass `--train-data-dir data/cir/train`, which also holds the later FashionIQ and CIRR queries. The merged manifest with only the OACIRR queries was removed on 26 December 2026. Use CIRR val for checkpoint selection.

The current training set is `data/cirr_augmented_multi/` with **31,116 queries and 27,017 gallery images**. For the optional BGE head experiment, add `--train-data-dir data/cirr_augmented_multi --save-path checkpoints/dag_cir_augmented.pt` to Step A. Keep `--data-dir data/CIRR` for checkpoint selection on official CIRR val. To use this checkpoint for retrieval, set `retriever.dag_head.checkpoint_path` to the same path in the BGE retrieval config. Default Shared Qwen retrieval skips Step A.

The 17 December research snapshot replaces 800 of 1,891 MERIT texts in both training manifests. Preserve the edited source files `data/external_cir/{merit,merit_shoes,merit_multi}/train_queries.json` and `data/external_cir/merit_rewrites.json`. The merger copies source captions. The distillation exporter uses the rewrite map to verify teacher labels against the original texts. [MERIT snapshot and V4 notebook](docs/research/external-cir-import.md#viết-lại-truy-vấn-merit)

For a fresh import, first prepare the base sources above, including both MERIT evaluation cohorts. The commands below rebuild the expanded set from source captions. To reproduce the edited snapshot, restore the edited source manifests after import and before the merge. Skip the import if those manifests are already in place.

```powershell
python scripts/import_merit_multi.py
python scripts/merge_external_cir_train.py --include-merit-multi
```

The merger keeps 2,500 FashionIQ images by default with `--include-merit-multi`, preserving every positive and hard negative and filling the remaining slots from the saved BGE rankings. The 3,878 reference-only images remain available via `reference_paths`. To reproduce the intermediate 28,517-image gallery, add `--fashion-gallery-size 4000 --output data/cirr_augmented_multi_4000` to the merge command.

#### Visual500 validation with i-CIR

This section rebuilds an older frozen set, kept only to reproduce V10. Choose checkpoints on `data/cir/val/` instead. The importer adds 152 i-CIR queries and 1,000 gallery images, plus 70 reference-only images. The second command joins the sample to `data/cir_split_1060_val/`.

~~~powershell
python scripts/import_icir_eval.py
python scripts/merge_icir_visual500_val.py
~~~

Load the result with `CIRRDataset("data/cir_split_1212_val", split="val")` only to reproduce V10. It references the locked Visual500 and i-CIR image files in place. See the [evaluation sample and license](docs/research/external-cir-import.md#i-cir-trong-visual500-val).

#### Offline label distillation

The [CIRR speed comparison](docs/experiments/2026-12-26-s1-top50-train.md#tốc-độ-trên-cirr-val) used the original 450 queries and 9,000 pairs. For the frozen CIRR train builder, add `--optimized` to `kaggle/build_cir_s1_mining_notebooks.py` to use [VRAM-based batch settings](configs/s1_mining.yaml) instead of fixed batch sizes. These models are for offline research only.

Run `python scripts/export_cir_review.py` after the merge. Keep the older `data/cirr_augmented/corpus_train.json`, the [CIRR review export](docs/research/cir-labeling-kaggle.md), Phuc's Hybrid v2 output, the [six hard CIRR train shards](docs/experiments/2026-12-12-cirr-train-label-review.md#kiểm-tra-trên-1080-truy-vấn-khó) and all seven `artifacts/kaggle/external-cir/source32-retry-merit/*/*/output/external-retry.zip` files available locally. The script writes a separate training manifest under `data/cirr_distill/` and restores missing positive IDs from the older train gallery. For Step A, use `--train-data-dir data/cirr_distill --save-path checkpoints/dag_cir_distill.pt` and keep `--data-dir data/CIRR` for validation. The distillation gallery has 27,577 images. The teacher is used only through exported labels. The TA approved large models for offline training labels as recorded in [ADR 0015](docs/decisions/0015-offline-labeling-approval.md). Existing research exports marked `valid_for_submission: false` remain ineligible for submission. See [ADR 0010](docs/decisions/0010-offline-label-distillation.md) for label rules and [dataset counts](docs/research/external-cir-import.md).

In `outputs/cir_review/`, join each source's `queries.jsonl` and `labels.jsonl` on `query_id`. Resolve ordered `reference_ids` via `images.jsonl` relative to that directory. The text-only `MERIT_queries.zip` contains three separate JSONL files and editing instructions. Review files contain rejected candidates and must stay separate from the filtered training manifest.

Running the merger without flags reproduces the older Kaggle review set in `data/cirr_augmented/` (29,960 queries and 23,347 gallery images). Its cached train index covers a different set of IDs. Build a matching index before retrieval on the current gallery.

This variant reuses part of the published MERIT test split for training. Only the frozen 80 MERIT holdout and 30 shoe validation queries remain evaluation sets for MERIT. Use `--plan-only` on the importer to inspect the selection before downloading images.

The [MERIT gallery experiment](docs/experiments/2026-12-14-external-cir.md#mở-rộng-merit) reports the visual similarity of positives to hard negatives and unjudged images in the same category.

#### FashionIQ training supplement

Run `python -m scripts.prepare_fashioniq_train` with the local V8 manifests and label sidecar, `data/external_cir/fashion_bge/`, the seven archived Qwen 32B retries, and `data/cir_split_1212_val/`. It creates `data/cirr_distill_visual500_oacirr_fashioniq500_train/` with unified train manifests and label provenance. The supplement adds 120 queries from the released FashionIQ validation split and uses the full `visual_1212` for checkpoint selection. Label weights come from `configs/reranker_lora_v10.yaml`.

The [LaSCo selection and teacher run](docs/experiments/2026-12-26-s1-top50-train.md#lọc-lasco) is complete. WeMM + V10 does not require selecting or rescoring LaSCo.

#### Reranker LoRA V12-D

The original V11 run missed reviewed labels, and the V12 run on V11-B was canceled because it still omitted CIRR labels from Qwen 32B. V12-D uses the corrected V11-C pack. The pack builder reuses the uploaded photo locations from `outputs/reranker_lora_v11c/photo_locations.json`. On another machine, give the builder that file or the original V11 pack containing the locations.

```powershell
python kaggle/build_v11_pack.py --version v11c --output outputs/reranker_lora_v11c   # only when building new packs
python -B kaggle/build_reranker_lora_v12.py --v12d
```

V12-D balances the label loss for correct and wrong photos ([ADR 0037](docs/decisions/0037-wemm-v2d-v12d.md#reranker-v12-d)). It rebuilds the validation input from the stored WeMM V1 lists and V10 scores and checks the pack hashes against the copies on the second team account. The shared validation upload is under `outputs/reranker_lora_v12/val/`. The generated V12-D notebook is under `outputs/reranker_lora_v12d/`.

V12-D beat V10 on validation with Overall 0.5584 against 0.5477. The experiment used the 1,403-query validation set for checkpoint selection and used PinPoint only for the separate report. The Shared Qwen baseline uses V10. The three-round PinPoint CLI uses V12-D. [ADR 0037](docs/decisions/0037-wemm-v2d-v12d.md#reranker-v12-d) · [Experiment log](docs/experiments/2026-12-28-reranker-lora-v12d.md)

#### Stage 1 embedder train set

**WeMM query LoRA V2-B** is a retired experiment on the V11-B data. Its exact YAML is embedded in the saved notebooks under `outputs/wemm_lora_v2b/`. The V2-C and V2-D builders still reuse its stored validation scores. [Experiment log](docs/experiments/2026-12-28-wemm-query-v2.md#v2-b)

**V2-C** uses the V11-C pack and a new input for queries with two photos ([ADR 0037](docs/decisions/0037-wemm-v2d-v12d.md#wemm-query-v2-d)). Build it with `python -B kaggle/build_wemm_lora.py --v2c --bao`. After its results are in `artifacts/kaggle/cs419-wemm-query-lora-v2c/run-v1/`, `--v2c-pinpoint` builds a notebook that trains nothing and only ranks the fixed 1,000 PinPoint queries. [Results](docs/experiments/2026-12-28-wemm-query-v2.md#v2-c)

**V2-D** teaches the same queries for one epoch, and 4,000 other CIRR train queries without labels keep their vector near the original WeMM ([ADR 0037](docs/decisions/0037-wemm-v2d-v12d.md#wemm-query-v2-d)). Build it with `python -B kaggle/build_wemm_lora.py --v2d --bao`. It beat the original WeMM on validation and tied with V2-C ([log](docs/experiments/2026-12-28-wemm-query-v2.md#v2-d)). `python -B kaggle/build_wemm_v12d.py` builds a notebook that scores V2-D with the V12-D reranker, without training ([ADR 0037](docs/decisions/0037-wemm-v2d-v12d.md)). The pair won on validation: Overall 0.5665 against 0.5584 for the original WeMM with V12-D ([log](docs/experiments/2026-12-29-wemm-v2d-v12d.md)). The three-round PinPoint CLI loads the V2-D and V12-D adapters directly. `python -B kaggle/build_wemm_rounds.py` builds the notebook that tests fewer scored photos and a second search for this pair ([ADR 0038](docs/decisions/0038-second-round-v12d.md)). Validation picked one search with 80 photos and rejected the second search ([log](docs/experiments/2026-12-29-wemm-v2d-v12d-rounds.md)).

**V3** added a ranking loss on hard negatives. Rebuilding or replaying this retired experiment requires the saved notebook at `outputs/wemm_lora_v3/bao_notebook/cs419-wemm-query-lora-v3.ipynb`. Both commands read its original settings in memory and check the YAML checksum. [Validation retained V2-D](docs/experiments/2026-12-30-wemm-v3-routing.md). Routing by reference count showed no clear gain. With the earlier top-80 run under `artifacts/kaggle/cs419-wemm-v2d-v12d-rounds/run-v1/` and one V3 run under `artifacts/kaggle/cs419-wemm-query-lora-v3/`, run `python -B kaggle/replay_wemm_v3_routes.py` to reproduce the CPU comparison in `outputs/wemm_v3_routes/validation.json`. This uses saved rankings only.

#### PinPoint three-round retrieval

Run [the PinPoint CLI](kaggle/run_pinpoint.py) for the report pipeline. Every query uses the same **50 + 20 + 20** searches. WeMM embeds the gallery without LoRA. V2-D encodes the query with layout D and strength 0.5. After each of the first two rounds, up to ten candidates with V12-D probability at least 0.5 pull the original query toward their weighted mean (pull 0.25). Each round excludes reference images and previously scored candidates.

V12-D scores 90 distinct images per query. Centered and Filled Fusion estimate scores for another 150 images without additional model calls. Voting combines top-50 lists within groups sharing the same ordered reference IDs. A single reference used more than 30 times skips voting. [The archived run](docs/experiments/2026-12-30-filled-fusion.md) scored **0.278365 Overall** locally on 7,635 queries. PinPoint is evaluation-only. [ADR 0038](docs/decisions/0038-second-round-v12d.md) records the separate validation decision.

**Fresh inference** requires a CUDA GPU with BF16 support, the dependencies in `requirements.txt`, and Transformers with `Qwen3_5ForConditionalGeneration`. The original notebooks used an RTX PRO 6000. Put the official `pinpoint_licensed.parquet` and `index_signatures.txt` in `data/pinpoint/`. Extract the gallery JPEGs as `data/pinpoint/images/<signature>.jpg` or pass `--images DIRECTORY`. The [preset](configs/pinpoint_three_rounds.yaml) checks the ordered query fields and the gallery against the full release (109,600 images) or the original mirror (109,598 images after two HTTP 403 responses).

Download the [two adapters](https://github.com/qthangus78/dag-cir-4b/releases/tag/wemm-v2d-reranker-v12d) and pinned base models once. Run from the repository root in the active Python environment.

```powershell
$release = 'https://github.com/qthangus78/dag-cir-4b/releases/download/wemm-v2d-reranker-v12d'
$adapters = @{ 'wemm-query-lora-v2d' = 'wemm_lora_v2d'; 'reranker-lora-v12d' = 'reranker_lora_v12d' }
foreach ($name in $adapters.Keys) {
    $zip = Join-Path $env:TEMP "$name.zip"
    curl.exe -fL "$release/$name.zip" -o $zip
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $name" }
    Expand-Archive -LiteralPath $zip -DestinationPath "checkpoints/$($adapters[$name])"
}
python -c "from huggingface_hub import snapshot_download; snapshot_download('tencent/WeMM-Embedding-2B', revision='bbd6cd4bf52cfc6716f752a2df80b2706720bd95', local_dir='checkpoints/wemm/model', allow_patterns=['*.safetensors','*.json','*.jinja','LICENSE'])"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-Reranker-2B', revision='4bd860ac4f15ad1897a214615cccc700f8f71818')"
python -B kaggle/run_pinpoint.py
```

**Replay** runs `python -B kaggle/run_pinpoint.py --replay --output-dir outputs/pinpoint_replay` on the original private caches. It verifies the 70-candidate pools and third-round candidates in `outputs/third_round/`, V2-D gallery vectors and IDs, V12-D third-round scores under `artifacts/kaggle/`, and query fields from the local PinPoint mirror. It recomputes fusion and voting without reading relevance labels or saved final rankings. Fresh inference can differ due to GPU precision, batching and gallery coverage.

Both modes require a new output directory. Fresh inference defaults to `outputs/pinpoint_three_rounds/`. Exports include a configuration trace, parameter audit and `codabench_submission.NEEDS_TA_DO_NOT_SUBMIT.zip`. Voting and AI-assisted training sources still need TA confirmation.

#### Earlier two-round PinPoint runs

**PinPoint 50 + 20 and voting (report only).** The only input experiment retained is [voting across queries with the same reference photos](docs/experiments/2026-12-30-full-rounds.md). The reference photos and sentence stay together for retrieval and reranking. The original ranking is retained for single-photo queries whose photo appears more than 30 times. Cross-query voting still needs TA approval before submission.

With the V2-D, V12-D, paired, top-80 and earlier 50 + 20 runs downloaded, build each private notebook with `python -B kaggle/build_pinpoint_reference.py` and one flag per call. Download the results of `--clusters` to `outputs/full_rounds/clusters/` and `--shared` to `outputs/full_rounds/shared/`. Keep `rounds_DO_NOT_SUBMIT.json` and `rounds_p_yes.jsonl` in each folder for the join, plus `rounds_vectors.npz` to rebuild the third round. Download both `--full1` and `--full2` results to `outputs/full_rounds/`. Run `python -B kaggle/join_full_rounds.py` to produce the original and voted rankings. Use `python -B kaggle/score_full_rounds.py` for the full report or `python -B kaggle/score_cluster_rounds.py` for the original cluster sample.

The team dropped the LoRA on the Qwen3-VL-Embedding-2B embedder on 26 December 2026. The finished train set `data/embed_train_v1/` was removed, and its labels and photos are now part of `data/cir/train/` and `data/cir/photos/`. The frozen labels are in `outputs/data_backup_20261228/train_embed/`. The two offline teacher passes are complete. Their original notebook builders are available at Git commit `2c6b361`. See [label selection](docs/decisions/0025-embed-train-data.md) and `configs/embed_train.yaml` for the thresholds.

The [training data record](docs/decisions/0031-one-train-set.md) distinguishes Qwen3-VL-32B-Instruct positive and negative labels from other reviews. Earlier MERIT documentation names Qwen3.8-27B. The December 24 batch used in V11-C records Claude for 1,851 MERIT and 887 FashionIQ rewrites. See the [source disclosure](docs/report/README.md#nguồn-nhãn-và-câu-viết-lại).

Check the eligibility of rewritten queries before submission ([ADR 0025](docs/decisions/0025-embed-train-data.md)). The Qwen Stage 1 query and image adapters are [retired Kaggle workflows](#retired-kaggle-workflows).

### Step A — Optional BGE experiment with a trained DAG-CIR head

The head trainer defaults to `configs/default_4b_pipeline.yaml` and requires BGE features. To use that model after training, pass `--config configs/default_4b_pipeline.yaml` to both Steps B and C and choose a separate BGE index directory.
```powershell
python scripts/train_dag_head.py `
  --config configs/default_4b_pipeline.yaml `
  --dataset-name CIRR `
  --data-dir data/CIRR `
  --epochs 10 `
  --batch-size 128
```
The backbone, head size, blend weight and checkpoint path come from `--config`, so the head is trained for exactly the pipeline that will load it. Features are cached once; the head is selected on CIRR `val` by `(R@5 + R_subset@1) / 2` and saved to `retriever.dag_head.checkpoint_path`. The validation history, including the backbone-only baseline at epoch 0, is written next to it as `*.val.json`.

### Step B — Build Offline Vector Index (Logs Offline Indexing Cost Separately)
```powershell
python scripts/build_index.py `
  --dataset-type cirr `
  --data-dir data/CIRR `
  --split test1 `
  --output-dir artifacts/cirr_test1_shared_qwen_index
```

### Step C — Run Autonomous Inference & Export a Local ZIP + Diagnostics

This example runs inference on the local CIRR `test1` split. For Training – Public Test, use CIRR `val` and its matching index. For Private Test, use PinPoint. In either case, pass `--submission-queries <phase>/queries.csv` to `--phase all` or `--phase fuse`. The CLI checks full coverage and maps raw query and image IDs to the phase IDs from [Q4](docs/requirements.md#11-câu-hỏi-mở-cần-hỏi-ta). Local evaluation keeps the original IDs. Without this flag, the CLI exports local IDs.

```powershell
python scripts/run_retrieval.py `
  --dataset-type cirr `
  --data-dir data/CIRR `
  --split test1 `
  --index-dir artifacts/cirr_test1_shared_qwen_index `
  --output-dir outputs/cirr_test1_submission `
  --top-k 50
```
With both models loaded, a complete Shared Qwen run produces the following files even when the checkout has uncommitted changes or Git is unavailable.
* `outputs/cirr_test1_submission/codabench_submission.zip`, containing only UTF-8 `submission.csv` at its root. The header is `input_id,image_ids` and the second column contains a JSON array of 0–50 ranked gallery IDs. `results.json` and `results.jsonl` are available alongside the ZIP for local analysis.
* `outputs/cirr_test1_submission/pipeline_diagnostics.json` (Exact parameter audit, hardware specs, offline indexing cost, average/P95 query latency, and peak RAM/VRAM).

On labeled data, diagnostics include `Overall_Score`, the harmonic mean of weighted mAP and Recall at K = 1, 5, 10, 25, 50. This score uses weights 30%, 20%, 20%, 15%, 15%, respectively.

### Optional BGE experiment on small GPUs
The following historical examples use the frozen P0 and P1 configurations. Restore the missing snapshots only when reproducing those runs. The default Shared Qwen workflow does not need them.

```powershell
foreach ($name in @('p0_stage1_only', 'p0_native_rerank', 'p1_rerank_gate_margin')) {
  $path = "configs/$name.yaml"
  if (!(Test-Path -LiteralPath $path)) { git restore --source=2c6b361 --worktree -- $path }
}
python scripts/build_index.py --config configs/p0_stage1_only.yaml --dataset-type cirr --data-dir data/CIRR `
  --split val --output-dir artifacts/cirr_val_index
```

For BGE with a trained DAG head, complete Step A before running the following stages. Separate processes can resume reranking from cached scores.
```powershell
$common = @("--config", "configs/default_4b_pipeline.yaml", "--dataset-type", "cirr",
            "--data-dir", "data/CIRR", "--split", "val", "--top-k", "50",
            "--index-dir", "artifacts/cirr_val_index", "--work-dir", "artifacts/cirr_val_work",
            "--output-dir", "outputs/cirr_val")
python scripts/run_retrieval.py --phase stage1 @common   # backbone + DAG head + index only
python scripts/run_retrieval.py --phase rerank @common   # reranker only, appends cached P(yes)
python scripts/run_retrieval.py --phase fuse   @common   # model-free: gate + fusion + export
```
* `--shard 0/2` and `--shard 1/2` split the rerank phase across two processes or GPUs (for example Kaggle 2xT4); `fuse` merges the shards.
* Tuning on CIRR `val`: run the rerank phase once with `--score-full-pool`, then re-run only `--phase fuse` with different `reranker.adaptive_gate` / `fusion` values or `--top-k` (seconds per trial). `fuse` refuses cached outputs produced with a different retriever or reranker configuration.
* Fixed CIRR subset (full val reranking takes ~16 h on a 6 GB laptop GPU): `--phase rerank --shard 0/14 --score-full-pool` scores every 14th query (299 of 4,181), and `--phase fuse --shard 0/14` evaluates only those queries. A subset export is flagged `SUBSET_DO_NOT_SUBMIT` and `valid_for_submission: false`; it is refused on PinPoint. Scoring the other shards later (e.g. on Kaggle) completes the full set without rescoring this one.
* Grid search instead of one `fuse` per trial (same gate + fusion code, nothing exported):
  ```powershell
  python scripts/sweep_fusion.py --config configs/p0_native_rerank.yaml --data-dir data/CIRR --split val `
    --output-dir outputs/p0_cirr_val_rerank --shard 0/14
  ```
  It sweeps `fusion.rerank_weight_alpha`, `fusion.tail_prior_scale` and the gate's `margin_threshold` / `entropy_threshold` / `min_rerank_k` (override with `--alphas`, `--tail-priors`, `--margins`, `--entropies`, `--min-ks`). It writes `<output-dir>/sweep/fusion_sweep.csv` plus a summary with the stage-1-only baseline, the best row, a 2-fold held-out estimate (the best in-sample row is optimistic), a paired bootstrap CI and the accuracy/latency Pareto front. Freeze the chosen values in a new config and log the result with `--phase fuse`. CIRR caches only.
* Kaggle (2xT4) in one call: `scripts/kaggle_run.py` runs stage 1, one `--phase rerank` process per GPU (GPU j scores shard `(i + j*n)/(n*k)` of `--shard i/n`), then `--phase fuse`, each as a plain `run_retrieval.py` call. T4/P100 have no bf16 tensor cores, so it refuses bf16 configs there: copy `configs/p1_rerank_gate_margin.yaml` to a new file under `configs/` and set both model `dtype` values to `float16`. The copy is a separate method that must first be validated against the bf16 run on CIRR val shard 0/14. Build the private upload bundle (code dataset + kernel; no data, checkpoints or secrets) and print the `kaggle` upload commands with:
  ```powershell
  python scripts/kaggle_package.py --username <kaggle-user> --name p1fp16_val_shard0of14 `
    --config configs/<fp16-copy>.yaml --split val --shard 0/14 --score-full-pool
  ```
  The packager generates `kernel/run_bge.py` with the job settings. It installs the pinned dependencies, finds the code and CIRR mirror under `/kaggle/input`, and writes results to `/kaggle/working/out/<name>`. This split-phase runner is for BGE experiments. Use the Shared Qwen notebook below for the default pipeline.
* Per-query latency in two-phase diagnostics = stage-1 time + gate-selected candidates x measured reranker time per candidate + fusion time.
* Cached files are bound to the exact stage-1 run (sha256) and configuration; scores from a fallback reranker, from another stage-1 run, or from an edited file are refused (strict mode) or flagged `FALLBACK_DO_NOT_SUBMIT`.
* PinPoint (`--dataset-type pinpoint`) supports inference and optional evaluation with `--final-pinpoint-eval`. The CLI rejects `--score-full-pool` on PinPoint and rejects fallback mode for explicit scoring. Choose models and tune on CIRR `val` only. Method fingerprints record provenance. [PinPoint policy](docs/decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint)

---

### Shared Qwen retrieval and verifier (default)

`configs/shared_qwen_huy_phuc.yaml` combines Huy's native Qwen retrieval and Phuc's per-condition verifier. The pinned checkpoints share one vision encoder and one token embedding. The audit partitions the live modules into four disjoint components totaling 3,536,942,080 parameters. An automatic rule splitter uses explicit image roles, with holistic scoring when the text is ambiguous or has a single reference. [Architecture and budget](docs/decisions/0008-shared-qwen-retrieval-verifier.md)

Run both stages together with `--phase all`. Reuse the verified val index at `artifacts/cirr_val_shared_qwen_index` when it is available and its image paths match the local CIRR gallery. Run the build command to create the index on a fresh checkout.

```powershell
$config = 'configs/shared_qwen_huy_phuc.yaml'
$index = 'artifacts/cirr_val_shared_qwen_index'
python scripts/build_index.py --config $config --dataset-type cirr --split val --data-dir data/CIRR --output-dir $index
python scripts/run_retrieval.py --config $config --phase all --dataset-type cirr --split val `
    --data-dir data/CIRR --index-dir $index --output-dir outputs/cirr_val_shared_qwen --top-k 50
```

For Kaggle, generate the self-contained notebook with `python kaggle/build_shared_qwen_notebook.py`, then import `artifacts/kaggle/shared-qwen-huy-phuc/shared-qwen-huy-phuc.ipynb`. Attach CIRR, enable GPU and Internet, and use `QUERY_LIMIT = 8` for a smoke run or `None` for the full selected shard. The notebook records the exact shared-weight audit and can combine finished shards from the same run configuration. Only a complete run or merge can produce an eligible ZIP.

The gallery index stores one native 2,048-dimensional vector per image. Changes confined to the query text, query instruction, reranker or batch sizes can reuse a compatible index. The query instruction must still produce vectors in the gallery's embedding space. Changes to the gallery encoder checkpoint, precision, image preprocessing or gallery embedding representation require a matching set of gallery vectors and a matching index. When a vector transformation can be applied directly to saved vectors, the new index can be built from the transformed vectors. Huy's original index covers the same 2,297 val image IDs, but its vectors and rankings differ. Use it to reproduce his baseline and use the verified Shared Qwen index for this configuration. [Index comparison](docs/experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md#đối-chiếu-index-của-huy)

For RTX PRO 6000, the starting batches are 32 gallery images and 16 reranker pairs. Each reranker pair includes the candidate and all references for that scoring call. CPU prefetch prepares the next reranker batch during GPU scoring. Compare batch 16 and 32 for reranking on the same CIRR val queries using `runtime_performance_this_session` (P95 and peak VRAM) and `evaluation_metrics`. Use smaller batches on GPUs with less memory. The notebook's index cache is shared across batch settings. To share the exact index across Kaggle sessions or shards, attach the first run's index output and set `GALLERY_INDEX_DIR`. All sessions must use the same CIRR image paths. Shard profiling is recorded in each shard's diagnostics.

The checkpoint tensors alone occupy about 7.07 GB at 16-bit precision. For fp16 GPUs, set both model `dtype` values to `float16` in a copy of the config and build its index with that precision. CPU runs use `retriever.device: cpu` and a supported dtype. The regular phase ID and export rules apply.

<a id="final-configuration-lora-v10"></a>

#### Shared Qwen with LoRA V10

`configs/shared_qwen_lora_v10.yaml` is the default configuration plus the selected reranker adapter ([ADR 0024](docs/decisions/0024-choose-lora-v10.md)). The adapter has 34,865,152 parameters, so the audit reports 3,571,807,232 in total. It needs `peft==0.22.0`, which is in `requirements.txt`.

Git does not hold the adapter. Download both files (140 MB) from the [reranker-lora-v10 release](https://github.com/qthangus78/dag-cir-4b/releases/tag/reranker-lora-v10):

```powershell
$adapter = 'checkpoints/reranker_lora_v10'
$release = 'https://github.com/qthangus78/dag-cir-4b/releases/download/reranker-lora-v10'
New-Item -ItemType Directory -Force $adapter | Out-Null
foreach ($file in 'adapter_config.json', 'adapter_model.safetensors') { curl.exe -fL "$release/$file" -o "$adapter/$file" }
(Get-FileHash "$adapter/adapter_model.safetensors").Hash  # 6BEC8E19...EDDEEA, full value in the YAML
```

Then use the commands above with `$config = 'configs/shared_qwen_lora_v10.yaml'` and a new `--output-dir`. The gallery index is the same for both configurations, because the adapter only changes the reranker. Strict mode stops when an adapter file is missing, has another SHA-256 or does not fit the reranker. With `--allow-fallback` the run continues without a verified adapter and the export is marked `FALLBACK_DO_NOT_SUBMIT`. Both models must fit on one GPU, about 7.2 GB for the weights alone.

#### Full CIRR benchmark on RTX PRO 6000

Run `python kaggle/build_shared_qwen_benchmark.py` to generate two private Kaggle notebooks. Run the CPU `inputs` notebook first to stage the pinned checkpoint revisions and wheels, then run the offline RTX PRO 6000 notebook with those outputs and CIRR attached. The BF16 benchmark batches 64 gallery images, 32 validation queries or 25 reranking pairs per forward. It embeds all 16,939 train images and 2,297 val images in separate indexes. It saves the 4,181 val query embeddings used for retrieval and evaluates against the val gallery using `target_hard`.

Download `cirr_shared_qwen_benchmark.zip` from the GPU notebook output. It contains the two gallery indexes and vector matrices, ordered query IDs and vectors, Stage 1 and Stage 2 rankings, metrics and profiling. The metrics CSV includes mAP and Recall at 1, 5, 10, 25 and 50 plus the overall score for cosine retrieval, verifier-only reranking and fused reranking. Stage 2 latency covers verifier and fusion after candidate retrieval. Query encoding and offline gallery indexing have their own timings. The ZIP is a development benchmark artifact.

```powershell
python kaggle/check_shared_qwen_benchmark.py path/to/cirr_shared_qwen_benchmark.zip --cirr-root data/CIRR
```

#### Train LoRA V10 on RTX PRO 6000

V10 is the selected reranker adapter ([ADR 0024](docs/decisions/0024-choose-lora-v10.md)). It trains a new rank 32 adapter on the original Qwen reranker for one epoch, using complete Qwen 8B top-20 lists. [Recipe](docs/decisions/0023-reranker-lora-v10.md) · [Training log](docs/experiments/2026-12-24-reranker-lora-v10.md)

The preflight runs on CPU. It needs the train manifest `data/cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train/`, `data/external_cir/fashioniq_train_500_addition/`, the teacher archive in `outputs/cir-v8-teacher-s1-rerank8b-bao/kaggle-dataset-v2/`, `fashioniq-addition.zip` in `outputs/fashioniq_expansion_work/kaggle-final-upload/`, and `artifacts/kaggle/cir-reranker-lora/v9c/overlay.json`.

```powershell
python -B kaggle/build_reranker_lora_v10.py --preflight
python -B kaggle/build_reranker_lora_v10.py
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-v10 --timeout 25200 --accelerator NvidiaRtxPro6000
```

Score the frozen adapter on the fixed 1,000-query PinPoint sample:

```powershell
python -B kaggle/build_reranker_lora_v10.py --pinpoint
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-v10-pinpoint --timeout 7200 --accelerator NvidiaRtxPro6000
```

This sample run is evaluation only and does not produce a submission ZIP.

#### PinPoint on RTX PRO 6000

The WeMM benchmark only replays saved candidates through the V10 reranker. It does not run Stage 1 or generate a submission. The previous sample and full-run modes have been retired.

```powershell
python kaggle/build_wemm_pinpoint.py --owner thngtrnnhquc --replay outputs/kaggle_runs/wemm_pinpoint_1000/wemm_pinpoint
```

The input directory must contain the original `run.json`, `gallery_ids.json`, `wemm_stage1.jsonl` and `p_yes_new.jsonl`. The private notebook in `outputs/wemm_pinpoint/replay` uses the pinned reranker and wheels from the owner's shared checkpoint bundle, PinPoint gallery and V10 adapter. The Qwen embedding checkpoint is optional for replay. It times only the new reranker pairs.

`python kaggle/build_pinpoint_shared_qwen.py` writes three private Kaggle notebooks:

- **`inputs`** (CPU, Internet on) stages the pinned checkpoints and wheels.
- **`gallery`** (CPU, Internet on) mirrors the PinPoint release at commit `059d6e4` and its 109,600 images into ZIP shards. The images are stored as the notebook's output on Kaggle.
- **The RTX notebook** (offline) indexes the gallery, then runs Stage 1, the verifier and fusion for all 7,635 queries.

By default the RTX notebook runs inference only. It saves the gallery index, the rankings and `run.json` for provenance. Use `--query-limit 20` for a smoke run. Use `--resume-from owner/slug` to reuse an earlier run's gallery index, its Stage 1 and the Stage 2 lines it already wrote.

For local metrics use `python scripts/score_pinpoint.py --run-dir <run-dir> --data-dir data/pinpoint`. Add `--ablations` for separate Stage 1, verifier and available replay metrics. The scorer checks the source bundle, configuration, data and Stage 2 integrity. [Local scoring rules](docs/decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint)

Full Kaggle runs of Shared Qwen with a YAML trace, validated rankings and an exact model audit produce `export/codabench_submission.zip` and diagnostics under the run directory. The ZIP uses `pinpoint:q:00001` and `pinpoint:img:<signature>` IDs. The notebook has not checked the independent phase files (`phase_ids_verified: false`). Check the official Private Test query and gallery IDs, packaging and report method before submission. Regenerate the notebook before starting a new run. Old runs marked `valid_for_submission: false` remain ineligible.

See the [CIRR validation experiment](docs/experiments/2026-12-15-cirr-condition-compare.md) for the comparison of verifier aggregations on the same candidates.

```powershell
python kaggle/build_pinpoint_shared_qwen.py --query-limit 20 --slug cs419-pinpoint-shared-qwen-smoke
# Generate a full inference notebook only. Scoring is a separate local step.
python kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_huy_phuc.yaml
# The same Shared Qwen run with LoRA V10. The adapter comes from the training notebook's output.
python kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_lora_v10.yaml `
    --adapter-from thngtrnnhquc/cir-reranker-lora-v10 --slug cs419-pinpoint-lora-v10
```

### Grouped CIRR validation and full Top-50 control

First [restore the P1 snapshot and build the BGE val index](#optional-bge-experiment-on-small-gpus) if either is missing. Generate query-ID lists before inspecting scores. The generator groups queries by shared `img_set` images, keeps the same gallery for both splits, and excludes the queries in the historical `0/14` and `7/14` shards from the holdout. Set sample sizes according to the measured GPU budget.

```powershell
python scripts/make_cirr_holdout.py --data-dir data/CIRR --output-dir artifacts/cirr_grouped_val `
  --tune-count 64 --holdout-count 64
$common = @('--dataset-type', 'cirr', '--data-dir', 'data/CIRR', '--split', 'val',
            '--index-dir', 'artifacts/cirr_val_index', '--work-dir', 'artifacts/cirr_gate_work', '--top-k', '50')
$full = 'configs/bge_qwen_full_top50.yaml'
if (!(Test-Path -LiteralPath $full)) {
  git restore --source=10e99aa --worktree -- $full
}
python scripts/run_retrieval.py --phase stage1 @common --config $full
foreach ($setName in @('tune', 'holdout')) {
  python scripts/run_retrieval.py --phase rerank @common --config $full --score-full-pool `
    --query-ids "artifacts/cirr_grouped_val/$setName.json"
}
python scripts/sweep_fusion.py --config configs/p1_rerank_gate_margin.yaml --data-dir data/CIRR `
  --work-dir artifacts/cirr_gate_work --output-dir outputs/gate_tune --query-ids artifacts/cirr_grouped_val/tune.json
foreach ($name in @('bge_qwen_full_top50', 'p1_rerank_gate_margin')) {
  python scripts/run_retrieval.py --phase fuse @common --config "configs/$name.yaml" `
    --query-ids artifacts/cirr_grouped_val/holdout.json --output-dir "outputs/gate_holdout/$name"
}
```

`--query-ids` applies before `--shard`, only to CIRR val rerank/fusion or tuning. Fused query subsets are always flagged `DO_NOT_SUBMIT`. The full Top-50 control and P1 share model and fusion settings, so their paired comparison isolates the gate. Freeze any selected settings before running on the holdout.

For the multi-reference experiment, copy `configs/bge_qwen_full_top50.yaml`, add `multi_reference_rrf: {enabled: true, rank_constant: 60}` under `retriever`, and use the copy with a labeled, non-PinPoint multi-image dev gallery. Run the full Top-50 control on the same queries and gallery. The prototype changes which candidates enter the pool and uses the original combined-vector cosine to order that pool. Give each pool a separate `--work-dir`, because reranker caches are tied to their stage-1 candidates.

### Local export preflight

Point this example at a ZIP exported with phase IDs and at the gallery index verified against the phase's `images.csv`. Use the original `queries.csv` from the same phase. The checker compares the original `input_id` strings and verifies candidate IDs against the gallery. It accepts either a raw local index or an index with phase prefixes. Check Private Test packaging against the phase instructions before upload.

```powershell
python scripts/check_retrieval_export.py --zip outputs/cirr_public_submission/codabench_submission.zip `
  --queries-csv artifacts/codabench_public/queries.csv --index-dir artifacts/codabench_public_index
```

### Retired Kaggle workflows

Git revision `2c6b361` contains the retired scripts and their tests. To inspect a script, use `git show 2c6b361:kaggle/build_external_cir.py`. Historical commands in the linked notes refer to those scripts and may require older data snapshots such as `data/cirr_augmented/`.

- [External CIR gallery, candidate selection and label review with Direct, Source-ID and Checklist Retry](docs/experiments/2026-12-14-external-cir.md).
- [CIRR training label review](docs/experiments/2026-12-12-cirr-train-label-review.md) and [validation candidate review](docs/experiments/2026-12-12-cirr-val-review-450.md).
- [MERIT V4 paraphrase generation](docs/research/external-cir-import.md#viết-lại-truy-vấn-merit) and the Stage 1 image adapter (`configs/embed_lora_image.yaml` in the same revision).
- Qwen Stage 1 query LoRA (rank 32, frozen gallery, Visual 1,212 selection). In a checkout of `2c6b361`, `python kaggle/build_embed_lora.py` builds the packs and notebooks in `outputs/embed_lora/`. It needs `data/embed_train_v1/`, `outputs/embed_teacher_round2/dataset/embed_teacher_round2.bin`, `data/cir_split_1212_val/` and V10 results on the fixed 1,000-query sample in `artifacts/kaggle/cir-reranker-lora/`. The photo mirror ran before the query notebook. PinPoint evaluation used the locked checkpoint in a separate process.

The current S1 Top 50 workflow still uses `kaggle/external_cir.py` and `kaggle/external_mining.py`. Keep the exported labels, teacher scores and rewrite maps for downstream training.

### Offline CIRR data generation on Kaggle

The workflow reuses 1,200 locked CIRR train queries. The builder verifies the local S1 v4 query list and manifest in `artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/` by default. On another machine, supply the original snapshot directory containing `queries.jsonl` and `manifest.json` via `--cohort`. BGE-VL-MLLM-S1 retrieves 20 candidates per query, Qwen3-VL-Reranker-8B selects a 6+2 shortlist, and Qwen3-VL 32B Source-ID Direct proposes pair labels and ranking pairs.

```powershell
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining-qwen8b --s1-batch-size 12 --rerank-batch-size 8
python kaggle/build_cir_candidate_judge.py --sourced-full
```

Run and verify S1 and Qwen8B before building 32B, or reuse the verified `artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip`. The judge builder checks the frozen ZIP checksum and writes ten shard bundles to `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-rebuild/`. Both the source-ID pass and the direct pass cap generation at 900 tokens. Completed shards produce `proposals.jsonl` and `ranking_proposals.jsonl` with `train_eligible: false` and `valid_for_submission: false`. [Runbook and data formats](docs/research/cir-labeling-kaggle.md) · [Measured results](docs/experiments/2026-12-11-cirr-candidate-judge-sources-top8-direct.md)

The historical CIRR val review used 450 queries from distinct image groups and scored 20 candidates per query. Keep the official CIRR labels for standard metrics. [Val run settings and artifacts](docs/experiments/2026-12-12-cirr-val-review-450.md#lọc-ứng-viên-bằng-s1-và-qwen8b)

The subsequent 32B review of this shortlist is part of the [retired Kaggle workflows](#retired-kaggle-workflows).

## 4. Launch Bonus (+20%) MVP Web App: ComposeSearch Studio

```powershell
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to test multi-image reference selection, custom image uploads, live Stage-1 vs Stage-2 `P("yes" | Q, C)` scoring breakdown, and multi-turn iterative refinement.

Open [CIRR shortlist review](http://127.0.0.1:8000/cirr-review) to browse the 1,200 locked CIRR train queries. Use `?q=30541` to open a query by ID. The page reads the verified shortlist ZIP above, local CIRR train images, and available Qwen 32B outputs under `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/`. Restart the server after adding a judge output.

The review groups candidates with identical RGB pixels within each query. It keeps the official target ID when present in a group and otherwise keeps the best reranker rank. The proposed label takes the highest priority in this order `positive > uncertain > hard_negative > negative`. The original labels and merged IDs remain available for review. Run `python -m app.cirr_review` to write the deduplicated proposals to `artifacts/cirr_review_dedup/proposals.jsonl`. [Review export format](docs/research/cir-labeling-kaggle.md#bản-rà-đã-gộp-ảnh-trùng)

Search by ID, edit text, or target image ID. The review page shows the official target, up to eight distinct shortlist candidates, and available model judgments. Manual labels, notes, and progress are stored in the current browser. Use **Xuất CSV** to save a copy of the review.
