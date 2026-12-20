# DAG-CIR-4B: Autonomous Composed Image Retrieval System

Official repository for **CS419 — Introduction to Information Retrieval (Fall 2026)** Final Project: **Composed Image Retrieval (CIR)**.

## Key Highlights
* **Shared Qwen by default.** Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B share the vision encoder and token embeddings. The pipeline audits 3,536,942,080 unique parameters against the 4B cap.
* **Zero Proprietary APIs & 100% Autonomous Inference:** Strictly no external commercial APIs and no manual prompt/ranking intervention.
* **PinPoint Anti-Leakage Lock:** `DatasetSplitGuard` enforces a hard runtime lock preventing any training or fine-tuning on the PinPoint benchmark.
* **Multi-Image, Paraphrase & Hard-Negative Ready:** Natively handles `1..N` reference images, canonicalizes conversational/question queries, and suppresses reference clones & explicit hard negatives.
* **Bonus (+20%) MVP Included:** Interactive multi-turn visual search web application (**ComposeSearch Studio**) in `app/server.py`.

---

## Repository Structure

```text
├── AGENTS.md                           # Instructions for AI coding agents (all tools)
├── CLAUDE.md                           # Claude Code entry point (imports AGENTS.md)
├── .claude/                            # Claude Code: settings, path-scoped rules, subagents, skills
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

> **Default configuration.** Indexing, retrieval and the demos use [Shared Qwen](configs/shared_qwen_huy_phuc.yaml). Start at Step B. Retrieval requires the default `--phase all` so both stages share live weights. Use a matching 2,048-dimensional Qwen index. Rebuild any existing BGE index in a separate directory.
>
> **Strict mode.** `build_index.py` and `run_retrieval.py` require the configured weights. Indexing loads the retriever alone for Shared Qwen. Use `--allow-fallback` only for debugging. Fallback exports carry `model_mode.valid_for_submission: false` and the suffix `*.FALLBACK_DO_NOT_SUBMIT.zip`.
>
> **PinPoint anti-leakage.** Right after downloading PinPoint, register it as evaluation-only once: `python -m src.data.pinpoint_dataset data/pinpoint`. Training then refuses that folder even after it is renamed or copied, and refuses any training corpus whose image IDs overlap it.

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
> **Traceability.** Every `pipeline_diagnostics.json` (and `stage1_meta.json` in two-phase runs) records `run_config`: the config path and its sha256 taken at the start of the run, the dataset/split, data and index dirs, `top_k`, `allow_fallback`, and the git commit with a dirty flag. Submit only outputs produced from a clean commit.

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

Check: `CIRRDataset("data/CIRR", split="val")` must load 4,181 queries over 2,297 images (test1: 4,148 / 2,315; train: 28,225 queries over 16,939 images). The baseline configs `configs/p0_stage1_only.yaml` (backbone only) and `configs/p0_native_rerank.yaml` (backbone + reranker, no DAG head) are frozen snapshots for the P0 baseline runs in `docs/experiments/`.

### External CIR data import

The default training command uses CIRR train. For the optional augmented set, follow the [external data guide](docs/research/external-cir-import.md). The FashionIQ importer selects queries and their images. `mine_fashion_cir_gallery.py` builds the gallery used by the merger. The MERIT importers also require `requests` (`python -m pip install requests`).

The current training set is `data/cirr_augmented_multi/` with **31,116 queries and 27,017 gallery images**. For the optional BGE head experiment, add `--train-data-dir data/cirr_augmented_multi --save-path checkpoints/dag_cir_augmented.pt` to Step A. Keep `--data-dir data/CIRR` for checkpoint selection on official CIRR val. To use this checkpoint for retrieval, set `retriever.dag_head.checkpoint_path` to the same path in the BGE retrieval config. Default Shared Qwen retrieval skips Step A.

To rebuild the current set, first prepare the base sources above, including both MERIT evaluation cohorts. Then run

```powershell
python scripts/import_merit_multi.py
python scripts/merge_external_cir_train.py --include-merit-multi
```

The merger keeps 2,500 FashionIQ images by default with `--include-merit-multi`, preserving every positive and hard negative and filling the remaining slots from the saved BGE rankings. The 3,878 reference-only images remain available via `reference_paths`. To reproduce the intermediate 28,517-image gallery, add `--fashion-gallery-size 4000 --output data/cirr_augmented_multi_4000` to the merge command.

#### Offline label distillation

Run `python scripts/export_cir_review.py` after the merge. Keep the older `data/cirr_augmented/corpus_train.json`, the [CIRR review export](docs/research/cir-labeling-kaggle.md), Phuc's Hybrid v2 output, the [six hard CIRR train shards](docs/experiments/2026-12-12-cirr-few-shot-checklist-retry-1080.md) and all seven `artifacts/kaggle/external-cir/source32-retry-merit/*/*/output/external-retry.zip` files available locally. The script writes a separate training manifest under `data/cirr_distill/` and restores missing positive IDs from the older train gallery. For Step A, use `--train-data-dir data/cirr_distill --save-path checkpoints/dag_cir_distill.pt` and keep `--data-dir data/CIRR` for validation. The teacher is used only through exported labels. See [ADR 0010](docs/decisions/0010-offline-label-distillation.md) for label rules and [dataset counts](docs/research/external-cir-import.md).

In `outputs/cir_review/`, join each source's `queries.jsonl` and `labels.jsonl` on `query_id`. Resolve ordered `reference_ids` via `images.jsonl` relative to that directory. The text-only `MERIT_queries.zip` contains three separate JSONL files and editing instructions. Review files contain rejected candidates and must stay separate from the filtered training manifest.

Running the merger without flags reproduces the older Kaggle review set in `data/cirr_augmented/` (29,960 queries and 23,347 gallery images). Its cached train index covers a different set of IDs. Build a matching index before retrieval on the current gallery.

This variant reuses part of the published MERIT test split for training. Only the frozen 80 MERIT holdout and 30 shoe validation queries remain evaluation sets for MERIT. Use `--plan-only` on the importer to inspect the selection before downloading images.

Optionally run `python scripts/check_merit_gallery.py` to compare visual similarity to positive images for hard negatives and unjudged items of the same category in the new gallery. The frozen BGE-VL-large diagnostic writes `artifacts/merit_multi/gallery_check.json` and does not modify the gallery.

### Run MERIT LoRA on CIRR with Shared Qwen

Use the default Shared Qwen config and a CUDA GPU with BF16 support. Extract the handoff ZIP
and point `--lora-adapter` at the directory containing `adapter_config.json` and
`adapter_model.safetensors`. The pinned Qwen model weights must be cached or downloadable.
From the project root with the normal dependencies installed, run

```powershell
python -m pip install "transformers==4.57.6" "peft==0.18.1" "qwen-vl-utils==0.0.14"
python scripts/run_retrieval.py --phase all --dataset-type cirr --split val --data-dir data/CIRR --lora-adapter adapter --output-dir outputs/merit_lora_eval
```

Use `--index-dir` to reuse a compatible Stage 1 gallery index. The reranker scores are
computed afresh. Omit `--lora-adapter` and choose a separate output directory for stock Qwen.
Only one-pass CIRR runs support these research adapters. PinPoint, fallback and separate
rerank/fuse phases are rejected. The diagnostics include both SHA-256 digests under
`lora_adapter` and the parameter count under `compliance_audit`. The experimental ZIP
is labeled `LORA_DO_NOT_SUBMIT`. See [ADR 0014](docs/decisions/0014-merit-lora-inference.md).

### MERIT pairwise LoRA for the holistic verifier (research only)

Keep the team's 18 December `CS419_CIR_train.zip` in `data/`. The loader reads the ZIP directly.
It checks the three manifests, the evaluation guard and the hashes of the MERIT images it uses.
The CPU check needs PyYAML. GPU training additionally requires a CUDA build of PyTorch and
torchvision, a native BF16 GPU, the packages below and access to the pinned Qwen weights.
Use a separate environment for this experiment.

```powershell
python scripts/train_merit_lora.py --check-only --output outputs/merit_check
python -m pip install "transformers==4.57.6" "peft==0.18.1" "qwen-vl-utils==0.0.14" pyyaml
python scripts/train_merit_lora.py --smoke --output outputs/merit_smoke
python scripts/train_merit_lora.py --output outputs/merit_full
python scripts/train_merit_lora.py --evaluate outputs/merit_full/adapter --output outputs/merit_replay
```

To evaluate the frozen 0%, 10% and 20% CIRR mixtures, follow the [MERIT holdout preparation and Kaggle commands](docs/experiments/2026-12-20-merit-holdout-bce.md#tái-lập). Use the 78-query result for comparisons because two queries in the original 80 share image pixels with training data. See the [Qwen baseline comparison](docs/experiments/2026-12-20-merit-qwen-compare.md) to replay BCE 20% and score the original reranker on the same candidates.

For the three-epoch comparison, each command starts from the same pinned base weights.

```powershell
python scripts/train_merit_lora.py --loss bce --epochs 3 --output outputs/merit_bce
python scripts/train_merit_lora.py --loss hybrid --bce-weight 0.3 --epochs 3 --output outputs/merit_hybrid
python scripts/train_merit_lora.py --loss pairwise --epochs 3 --output outputs/merit_pairwise
python scripts/train_merit_lora.py --loss hybrid --bce-weight 0.3 --epochs 3 --evaluate outputs/merit_hybrid/epoch_2/adapter --output outputs/replay_hybrid_2
```

`--loss` defaults to pairwise and `--epochs` defaults to the YAML value. Hybrid combines
the given fraction of positive/negative BCE with the remaining fraction of pairwise loss.
The training loss follows that objective. Every `history[].dev.loss` uses pairwise loss.
Intermediate snapshots live under `epoch_1/`, `epoch_2/` etc. The final snapshot is at
the run root. Repeat the original options for replay, including the total epoch count.

For the fixed-budget BCE sweep, run all four percentages explicitly. The flag enables
per-query pair sampling with independent random streams for substitution and shuffling.
Omitting the flag preserves the earlier MERIT-only sampler. At 5%, 10% and 20%, replace
78, 156 and 313 of the 1,564 training queries with nested samples from official CIRR
train. The 174 MERIT dev queries remain unchanged. Use the same flag for replay.

```powershell
foreach ($p in 0,5,10,20) {
    python scripts/train_merit_lora.py --loss bce --epochs 3 --cirr-percent $p --output "outputs/bce_mix/train/bce_mix_$p"
}
```

Alternatively, run `python kaggle/build_merit_lora.py` and open `outputs/merit_lora.ipynb`
in a fresh private GPU runtime with Internet. Attach the ZIP privately or pass
`--drive-id <file-id>` to the builder to download it in the notebook. Keep the generated
notebook private. Run the smoke cell before the final training cell.

Use a fresh output folder per run. `--config` defaults to `configs/merit_pairwise_lora.yaml`.
Save the entire run directory for replay, including `adapter/`, `split.json` and `run.json`.
The latter compares the base and adapted verifier on the identical internal MERIT dev pairs.
This is a pairwise diagnostic, independent of end-to-end retrieval. The adapter is excluded
from submission inference. See [ADR 0013](docs/decisions/0013-merit-pairwise-lora.md).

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

This example runs inference on the local CIRR `test1` split. Training – Public Test uses the CIRR `val` queries and gallery with phase IDs `cirr:val:q:<pairid>` and `cirr:img:<image_id>`. Use the official `queries.csv` and `images.csv` from the captain's Codabench download. The local CIRR loader uses raw IDs. A public-test run needs an automatic mapping for the query and gallery IDs, and `--submission-queries` checks exact query IDs without applying that mapping. Pass the flag to `--phase fuse` for a two-phase export. [Phase data and ID conventions](docs/requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

```powershell
python scripts/run_retrieval.py `
  --dataset-type cirr `
  --data-dir data/CIRR `
  --split test1 `
  --index-dir artifacts/cirr_test1_shared_qwen_index `
  --output-dir outputs/cirr_test1_submission `
  --top-k 50
```
Shared Qwen marks the ZIP `*.UNCOMMITTED_DO_NOT_SUBMIT.zip` if the Git tree is dirty or the commit is unavailable. With a clean checkout and both models loaded, the command produces the following files.
* `outputs/cirr_test1_submission/codabench_submission.zip`, containing only UTF-8 `submission.csv` at its root. The header is `input_id,image_ids` and the second column contains a JSON array of 0–50 ranked gallery IDs. `results.json` and `results.jsonl` are available alongside the ZIP for local analysis.
* `outputs/cirr_test1_submission/pipeline_diagnostics.json` (Exact parameter audit, hardware specs, offline indexing cost, average/P95 query latency, and peak RAM/VRAM).

On labeled data, diagnostics include `Overall_Score`, the harmonic mean of weighted mAP and Recall at K = 1, 5, 10, 25, 50. This score uses weights 30%, 20%, 20%, 15%, 15%, respectively.

### Optional BGE experiment on small GPUs
For BGE with a trained DAG head, separate processes can run each stage and resume reranking from cached scores. Use a BGE val index for this example.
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
* Kaggle (2xT4) in one call: `scripts/kaggle_run.py` runs stage 1, one `--phase rerank` process per GPU (GPU j scores shard `(i + j*n)/(n*k)` of `--shard i/n`), then `--phase fuse`, each as a plain `run_retrieval.py` call. T4/P100 have no bf16 tensor cores, so it refuses bf16 configs there: use `configs/p1_rerank_gate_margin_fp16.yaml`, a separate method that must first be validated against the bf16 run on CIRR val shard 0/14. Build the private upload bundle (code dataset + kernel; no data, checkpoints or secrets) and print the `kaggle` upload commands with:
  ```powershell
  python scripts/kaggle_package.py --username <kaggle-user> --name p1fp16_val_shard0of14 `
    --config configs/p1_rerank_gate_margin_fp16.yaml --split val --shard 0/14 --score-full-pool
  ```
  The packager generates `kernel/run_bge.py` with the job settings. It installs the pinned dependencies, finds the code and CIRR mirror under `/kaggle/input`, and writes results to `/kaggle/working/out/<name>`. This split-phase runner is for BGE experiments. Use the Shared Qwen notebook below for the default pipeline.
* Per-query latency in two-phase diagnostics = stage-1 time + gate-selected candidates x measured reranker time per candidate + fusion time.
* Cached files are bound to the exact stage-1 run (sha256) and configuration; scores from a fallback reranker, from another stage-1 run, or from an edited file are refused (strict mode) or flagged `FALLBACK_DO_NOT_SUBMIT`.
* PinPoint (`--dataset-type pinpoint`): tune on CIRR `val` only. `--score-full-pool` is refused, and metrics on PinPoint labels are computed only with `--final-pinpoint-eval` (post-competition analysis; recorded in the diagnostics). Until the Codabench deadline (2026-12-23) that flag scores ONE method for the whole team, only from a git checkout with a clean tree, and never with `--allow-fallback`: the method fingerprint covers the models (and the DAG-head checkpoint's contents), prompt, gate, fusion, `--top-k` and the ranking code (`src/pipeline`, `src/models`, `src/indexing`, the query normalizer, `run_retrieval.py`). The first successful non-fallback run writes it to `docs/submissions/final_pinpoint_eval_lock.json` (commit that file); the same method can be re-scored and any other method is refused at the start of the phase, so the flag cannot become a tuning loop (DR-02). After the deadline every method can be scored for the report's analysis.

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

For Kaggle, generate the self-contained notebook with `python kaggle/build_shared_qwen_notebook.py`, then import `artifacts/kaggle/shared-qwen-huy-phuc/shared-qwen-huy-phuc.ipynb`. Attach CIRR, enable GPU and Internet, and use `QUERY_LIMIT = 8` for a smoke run or `None` for the full selected shard. The notebook records the exact shared-weight audit and can combine finished shards from the same run configuration. A notebook generated from a dirty checkout still reports metrics and marks its ZIP `DO_NOT_SUBMIT`.

The gallery index stores one native 2,048-dimensional vector per image. Changes confined to the query text, query instruction, reranker or batch sizes can reuse a compatible index. The query instruction must still produce vectors in the gallery's embedding space. Changes to the gallery encoder checkpoint, precision, image preprocessing or gallery embedding representation require a matching set of gallery vectors and a matching index. When a vector transformation can be applied directly to saved vectors, the new index can be built from the transformed vectors. Huy's original index covers the same 2,297 val image IDs, but its vectors and rankings differ. Use it to reproduce his baseline and use the verified Shared Qwen index for this configuration. [Index comparison](docs/experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md#đối-chiếu-index-của-huy)

For RTX PRO 6000, the starting batches are 32 gallery images and 16 reranker pairs. Each reranker pair includes the candidate and all references for that scoring call. CPU prefetch prepares the next reranker batch during GPU scoring. Compare batch 16 and 32 for reranking on the same CIRR val queries using `runtime_performance_this_session` (P95 and peak VRAM) and `evaluation_metrics`. Use smaller batches on GPUs with less memory. The notebook's index cache is shared across batch settings. To share the exact index across Kaggle sessions or shards, attach the first run's index output and set `GALLERY_INDEX_DIR`. All sessions must use the same CIRR image paths. Shard profiling is recorded in each shard's diagnostics.

The checkpoint tensors alone occupy about 7.07 GB at 16-bit precision. For fp16 GPUs, set both model `dtype` values to `float16` in a copy of the config and build its index with that precision. CPU runs use `retriever.device: cpu` and a supported dtype. The regular phase ID and export rules apply.

#### Full CIRR benchmark on RTX PRO 6000

Run `python kaggle/build_shared_qwen_benchmark.py` to generate two private Kaggle notebooks. Run the CPU `inputs` notebook first to stage the pinned checkpoint revisions and wheels, then run the offline RTX PRO 6000 notebook with those outputs and CIRR attached. The BF16 benchmark batches 64 gallery images, 32 validation queries or 25 reranking pairs per forward. It embeds all 16,939 train images and 2,297 val images in separate indexes. It saves the 4,181 val query embeddings used for retrieval and evaluates against the val gallery using `target_hard`.

Download `cirr_shared_qwen_benchmark.zip` from the GPU notebook output. It contains the two gallery indexes and vector matrices, ordered query IDs and vectors, Stage 1 and Stage 2 rankings, metrics and profiling. The metrics CSV includes mAP and Recall at 1, 5, 10, 25 and 50 plus the overall score for cosine retrieval, verifier-only reranking and fused reranking. Stage 2 latency covers verifier and fusion after candidate retrieval. Query encoding and offline gallery indexing have their own timings. The ZIP is a development benchmark artifact.

```powershell
python kaggle/check_shared_qwen_benchmark.py path/to/cirr_shared_qwen_benchmark.zip --cirr-root data/CIRR
```

#### PinPoint on RTX PRO 6000

`python kaggle/build_pinpoint_shared_qwen.py` writes three private Kaggle notebooks:

- **`inputs`** (CPU, Internet on) stages the pinned checkpoints and wheels.
- **`gallery`** (CPU, Internet on) mirrors the PinPoint release at commit `059d6e4` and its 109,600 images into ZIP shards. The images are stored as the notebook's output on Kaggle.
- **The RTX notebook** (offline) indexes the gallery, then runs Stage 1, the verifier and fusion for all 7,635 queries.

The RTX notebook never scores labels. It saves the gallery index, the rankings and `run.json` for provenance. Use `--query-limit 20` for a smoke run. Use `--resume-from owner/slug` to reuse an earlier run's gallery index, its Stage 1 and the Stage 2 lines it already wrote.

`scripts/score_pinpoint.py` scores a finished run locally. It uses the one-method lock of `--final-pinpoint-eval` (DR-02) and refuses dirty trees, mismatched code or config, and incomplete or fallback runs. Before the deadline, only the fused ranking is scored. [Runbook](docs/handoff/pinpoint-kaggle-runbook.md)

`--config` picks the pipeline YAML (default `configs/shared_qwen_huy_phuc.yaml`, holistic verifier). `configs/shared_qwen_per_condition.yaml` turns on the clause splitter ([ADR 0012](docs/decisions/0012-clause-condition-splitter.md)). Every Stage 2 row stores the raw holistic and per-condition scores in `verifier_detail`. Pass the same YAML to `score_pinpoint.py --config`.

`python kaggle/build_cirr_condition_compare.py` writes an offline RTX notebook that runs the per-condition config on all CIRR val queries. It replays every verifier aggregation (holistic, geomean, mean, min, each with and without the holistic score) on the same candidates, and writes `metrics.json` and `summary.md` with a paired bootstrap against the holistic verifier.

```powershell
python kaggle/build_pinpoint_shared_qwen.py --query-limit 20 --slug cs419-pinpoint-shared-qwen-smoke
python kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_per_condition.yaml --slug cs419-pinpoint-per-condition
python kaggle/build_cirr_condition_compare.py
git fetch --all --prune   # the lock is also read from every committed version on every ref
python scripts/score_pinpoint.py --run-dir <run folder> --data-dir data/pinpoint --config <YAML chosen under ADR 0012, see the runbook>
```

### Grouped CIRR validation and full Top-50 control

Generate query-ID lists before inspecting scores. The generator groups queries by shared `img_set` images, keeps the same gallery for both splits, and excludes the queries in the historical `0/14` and `7/14` shards from the holdout. Set sample sizes according to the measured GPU budget.

```powershell
python scripts/make_cirr_holdout.py --data-dir data/CIRR --output-dir artifacts/cirr_grouped_val `
  --tune-count 64 --holdout-count 64
$common = @('--dataset-type', 'cirr', '--data-dir', 'data/CIRR', '--split', 'val',
            '--index-dir', 'artifacts/cirr_val_index', '--work-dir', 'artifacts/cirr_gate_work', '--top-k', '50')
$full = 'configs/bge_qwen_full_top50.yaml'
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

For the multi-reference experiment, use `configs/bge_qwen_rrf_full_top50.yaml` with a labeled, non-PinPoint multi-image dev gallery. Run the full Top-50 control on the same queries and gallery. The prototype changes which candidates enter the pool and uses the original combined-vector cosine to order that pool. Give each pool a separate `--work-dir`, because reranker caches are tied to their stage-1 candidates.

### Local export preflight

Point this example at a ZIP exported with phase IDs and at the gallery index verified against the phase's `images.csv`. Use the original `queries.csv` from the same phase. The checker compares the original `input_id` strings and verifies candidate IDs against the gallery. The private-test packaging will need to be checked against that phase's instructions when it opens.

```powershell
python scripts/check_retrieval_export.py --zip outputs/cirr_public_submission/codabench_submission.zip `
  --queries-csv artifacts/codabench_public/queries.csv --index-dir artifacts/codabench_public_index
```

### External CIR galleries and review on Kaggle

The [external CIR runbook](docs/experiments/2026-12-14-external-cir.md) reproduces the historical 23,347-image gallery in `data/cirr_augmented/`. Its frozen IDs and counts apply only to that run. `python kaggle/build_external_cir.py --stage` packages that snapshot. Build each notebook with `--job embed` or `--job mine`. Run `python kaggle/collect_external_cir.py <job> <version>` with the version returned by Kaggle. Use `--local` to verify an existing download.

| Job | Output under `artifacts/kaggle/external-cir/` |
| --- | --- |
| `embed` | `embed-v<version>/indexes/` with the merged train index and three evaluation galleries. Qwen 2B encodes only new gallery images. |
| `mine` | `mine-v<version>/judge_train.jsonl` and `judge_val.jsonl` with candidates and controls for offline Qwen 32B review. The job stops before 32B inference. |

### External Source-ID checklist retries

Run `python kaggle/external_source_retry.py build` locally after downloading the versioned `output/external-source.zip` files under `artifacts/kaggle/external-cir/source32-v1/<owner>/<slug>/`. The builder verifies available ZIPs, reports missing shards and writes private notebooks and a plan under `source32-retry-v2/`. It does not launch GPU sessions. Check current quota before launching any notebook.

Keep the original private Kaggle notebook attached as a kernel source. The retry notebook verifies the parent ZIP and checkpoint hashes before scoring. The first deployed shard also supports its embedded checkpoint.

The notebooks reuse the original calls and repair unambiguous candidate-only responses. They retry invalid responses, negative candidates in queries with a missed official target, false-positive hard negatives and mandatory visual checks marked U or Z. They reassess eligibility after 672 px before the 896 px pass. Earlier retries count toward the two-call limit. Each task uses the latest valid independent retry for the visual decision and flags conflicting evidence for review. Official labels remain intact. These outputs are for offline research only.

Save each new ZIP at `source32-retry-v2/<owner>/<slug>/output/external-retry.zip`. Run `python kaggle/external_source_retry.py verify` to replay the scheduled calls and final decisions on CPU. Check unprocessed counts before interpreting the results.

### Offline CIRR data generation on Kaggle

The workflow reuses 1,200 locked CIRR train queries. The builder reads the local backup `outputs/artifact_archive/artifacts-2026-12-09.zip` by default. On another machine, supply the original snapshot directory containing `queries.jsonl` and `manifest.json` via `--cohort`. BGE-VL-MLLM-S1 retrieves 20 candidates per query, Qwen3-VL-Reranker-8B selects a 6+2 shortlist, and Qwen3-VL 32B Source-ID Direct proposes pair labels and ranking pairs.

```powershell
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining-qwen8b --s1-batch-size 12 --rerank-batch-size 8
python kaggle/build_cir_candidate_judge.py --sourced-full
```

Run and verify S1 and Qwen8B before building 32B, or reuse the verified `artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip`. The judge builder checks the frozen ZIP checksum and writes ten shard bundles to `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-rebuild/`. Both the source-ID pass and the direct pass cap generation at 900 tokens. Completed shards produce `proposals.jsonl` and `ranking_proposals.jsonl` with `train_eligible: false` and `valid_for_submission: false`. [Runbook and data formats](docs/research/cir-labeling-kaggle.md) · [Measured results](docs/experiments/2026-12-11-cirr-candidate-judge-sources-top8-direct.md)

To stage a CIRR val candidate-review sample, run `python kaggle/build_cir_val_mining.py`. It freezes 450 queries from distinct image groups, builds the S1 index over the full val gallery, and scores 20 candidates per query with the same 8B checkpoint. The private notebook exports a 6+2 shortlist for supplemental evaluation. Keep the official CIRR labels for standard metrics. [Val run settings and artifacts](docs/experiments/2026-12-12-cirr-val-s1-rerank8b-450.md)

After verifying the val ZIP and deduplicating its review rows, run `python kaggle/build_cir_val_candidate_review.py` to stage six private Qwen 32B notebooks. Each notebook verifies 75 val queries against the frozen shortlist and exports supplemental positive proposals for review. The judge uses the official targets as controls and allows up to two checklist retries. [Val judge settings and notebook links](docs/experiments/2026-12-12-cirr-val-checklist-retry-450.md)

## 4. Launch Bonus (+20%) MVP Web App: ComposeSearch Studio

```powershell
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to test multi-image reference selection, custom image uploads, live Stage-1 vs Stage-2 `P("yes" | Q, C)` scoring breakdown, and multi-turn iterative refinement.

Open [CIRR shortlist review](http://127.0.0.1:8000/cirr-review) to browse the 1,200 locked CIRR train queries. Use `?q=30541` to open a query by ID. The page reads the verified shortlist ZIP above, local CIRR train images, and available Qwen 32B outputs under `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/`. Restart the server after adding a judge output.

The review groups candidates with identical RGB pixels within each query. It keeps the official target ID when present in a group and otherwise keeps the best reranker rank. The proposed label takes the highest priority in this order `positive > uncertain > hard_negative > negative`. The original labels and merged IDs remain available for review. Run `python -m app.cirr_review` to write the deduplicated proposals to `artifacts/cirr_review_dedup/proposals.jsonl`. [Review export format](docs/research/cir-labeling-kaggle.md#bản-rà-đã-gộp-ảnh-trùng)

Search by ID, edit text, or target image ID. The review page shows the official target, up to eight distinct shortlist candidates, and available model judgments. Manual labels, notes, and progress are stored in the current browser. Use **Xuất CSV** to save a copy of the review.
