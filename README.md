# DAG-CIR-4B: Autonomous Composed Image Retrieval System

Official repository for **CS419 — Introduction to Information Retrieval (Fall 2026)** Final Project: **Composed Image Retrieval (CIR)**.

**Public BGE100 + Qwen on RTX PRO6000, Internet OFF:** [submission runbook](docs/kaggle-public-rtx6000.md).
Reuse the measured BF16 HF stack and existing CIRR/deps/runtime Inputs; create a new public code Dataset.
Run user-side `kaggle/prepare_public_rtx6000.ps1 -Stage Test`, review/commit source, then `-Stage Package`.
The clean notebook/code pair exports a checked public submission ZIP after inference; it never uploads automatically.
Batch512 is measured; probes768/1024 select by throughput within86GiB allocated/free6GiB, without changing method.

**Current T4 priority: [BGE100 + Qwen public inference](docs/kaggle-public-bge100.md), no training/fine-tuning.**
Generate only that notebook with `python kaggle/shared/build_public_notebooks.py --experiments bge100`.
Default experiment mode records source hashes and runs with uncommitted changes; it creates no submission ZIP.
See [public T4 workflow](docs/kaggle-public-pretrained.md) and [ADR0022](docs/decisions/0022-public-pretrained-t4-submissions.md).
Generate three independent notebooks with `python kaggle/shared/build_public_notebooks.py`:
BGE+Qwen, BGE/Clipstral+Qwen, BGE/SigLIP2+Qwen; each job stays below4B including indexing.
They embed only `public-inputs.zip` from the supplied `data/cirr-public-data.zip`, reuse your attached
CIRR images, and export full-phase per-method CSV/JSON in experiment mode. Run user-side tests via
`kaggle/prepare_public_notebooks.ps1 -Experiments bge100`. Only submission mode (`--run-mode submission`)
requires a clean commit and creates separately named submission notebooks/ZIPs.
Official Codabench scores require captain upload; local CIRR diagnostics are separate.
The residual T4 workflow described below is historical; RTX Internet OFF constraints remain.

**The next two Kaggle runs have distinct goals:** [RTX6000 offline](kaggle/rtx6000_offline/README.md)
confirms BGE50 versus BGE100 + Qwen HF on all 4181 validation queries;
[T4x2 online](kaggle/t4x2_online/README.md) compares native versus regularized DAG + Qwen HF,
retaining three seeds and sharing scores across Top50 pools on two query shards.
T4 starts with a 128-query integration pilot and embeds current code; no code Dataset
or Git push is needed. Attach your existing `cirr-dataset` to T4; it reads CIRR from Input
and downloads only dependencies/model weights, with no CIRR mirror fallback.
RTX needs a new code Dataset and three existing data/deps/runtime Inputs,
with Internet OFF; Clipstral extra is unnecessary. See [next-run instructions](docs/kaggle-next-runs.md)
and [ADR0021](docs/decisions/0021-next-depth-and-residual-rerank.md).
Generate with `python kaggle/shared/build_next_notebooks.py`; the user runs tests and packaging
through `kaggle/prepare_next_runs.ps1`. These new configs have not run on GPU yet.
Previous real GPU results are reviewed:
[RTX candidate-pools pilot, 128 queries](docs/experiments/2026-12-11-candidate-pools-rtx6000-review.md)
and [T4 native/residual, 3 seeds on all 4181 validation queries](docs/experiments/2026-12-11-native-residual-t4x2-review.md).
The ensemble full-validation run remains unmeasured; no checkpoint was promoted.

Only these two notebooks are kept as active entry points. See the
[workspace layout and archived files](docs/workspace-layout.md) for historical workflows.

The historical `candidate-pools` pilot compared BGE50/RRF50/BGE100/union100 with
shared HF scores and CPU fusion replay. Its v3 code bundle and original results are retained;
see the [NewIdeas protocol](docs/research/2026-12-11-new-ideas-review.md).
The active RTX notebook now uses `EXPERIMENT='bge-depth'` and the new v4 code Dataset.
Historical generators write under `outputs/legacy_notebooks/`; use a fresh output path
for any new run. `--phase replay` only replays a completed frozen score cache.

## Key Highlights
* **Strictly Compliant (`2.566B / 4.000B` Parameters — 64.2% of Cap):** Combines open-weight `BAAI/BGE-VL-large` (`0.428B`, MIT), our trainable `DAG-CIR` Multi-Reference & Orthogonal Repulsion Head (`0.010B`, MIT), and `Qwen/Qwen3-VL-Reranker-2B` (`2.128B`, Apache-2.0), audited automatically at startup via `PipelineComplianceAuditor`.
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
│   ├── experiments/                    # One record per experiment / ablation run
│   ├── submissions/log.md              # Codabench submission log
│   ├── report/                         # Technical report checklist & disclosures
│   └── reference/                      # Original course PDF
├── configs/
│   └── default_4b_pipeline.yaml        # Hyperparameters & <= 4B model configuration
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
> **RTX 5060:** the P0 public baseline was also verified with Python 3.13.17, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, and `transformers 5.26.0`. Check `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`; a `+cpu` build cannot use the GPU. The [run record](docs/experiments/2026-12-09-public-p0-rtx5060.md) includes a separate CUDA environment setup that preserves the existing `.venv`. This verification covers the stage-1 baseline, not the Qwen reranker.
>
> **Disk:** the models need ~7 GB in the Hugging Face cache, CIRR ~12 GB and PinPoint more. If the system drive is small, point the cache at a larger drive before the first download: `setx HF_HOME "D:\hf_cache"` (then reopen the terminal).
>
> **GPU memory:** both models together need ~5 GB of VRAM. On a 6 GB laptop GPU, Windows spills to shared memory above ~4.5 GB and latency becomes unstable, so measure the latency you report on a GPU with more headroom.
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

> **Strict mode.** `build_index.py` and `run_retrieval.py` refuse to run unless the real models (and the DAG-CIR checkpoint) load, so every submission comes from the method in the report. `--allow-fallback` is for CPU debugging only: the output is flagged `model_mode.valid_for_submission: false` and the ZIP is renamed `*.FALLBACK_DO_NOT_SUBMIT.zip`.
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
  original YAML under `configs/`.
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

### Step A — Train `DAG-CIR` Head on CIRR (`train` split ONLY)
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
  --config configs/default_4b_pipeline.yaml `
  --dataset-type cirr `
  --data-dir data/CIRR `
  --split test1 `
  --output-dir artifacts/cirr_test1_index
```

### Step C — Run Autonomous Inference & Export Codabench ZIP + Diagnostics

The example uses the local CIRR `test1` split. For a public-test submission, get `cirr-public-data.zip` from [Codabench](https://www.codabench.org/competitions/18798/) with the approved captain account. Use the split and gallery that match the phase data. Add `--submission-queries <path-to-phase-queries.csv>` to the command to check the exact input IDs before inference. For a two-phase run, pass that option to `--phase fuse`.

```powershell
python scripts/run_retrieval.py `
  --config configs/default_4b_pipeline.yaml `
  --dataset-type cirr `
  --data-dir data/CIRR `
  --split test1 `
  --index-dir artifacts/cirr_test1_index `
  --output-dir outputs/cirr_test1_submission `
  --top-k 50
```
This produces:
* `outputs/cirr_test1_submission/codabench_submission.zip`, containing only UTF-8 `submission.csv` at its root. The header is `input_id,image_ids` and the second column contains a JSON array of 0–50 ranked gallery IDs. `results.json` and `results.jsonl` are available alongside the ZIP for local analysis.
* `outputs/cirr_test1_submission/pipeline_diagnostics.json` (Exact parameter audit, hardware specs, offline indexing cost, average/P95 query latency, and peak RAM/VRAM).

On labeled data, diagnostics include `Overall_Score`, the harmonic mean of weighted mAP and Recall at K = 1, 5, 10, 25, 50. This score uses weights 30%, 20%, 20%, 15%, 15%, respectively.

### Step C (alternative) — Two-phase run: small GPUs, resumable, offline tuning
Produces the same ranking as Step C, but never holds both models in VRAM (stage 1: ~0.9 GB, reranker: ~4.2 GB). The reranker phase can be interrupted and re-run: it resumes where it stopped.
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
  The kernel (`kaggle/kernel_entry.py`) installs the pinned `transformers`/`qwen-vl-utils` versions, finds the code and the CIRR mirror (`anhngzv/cirr-cir`) under `/kaggle/input`, downloads the models from Hugging Face, and writes everything to `/kaggle/working/out/<name>` (`kaggle_env.json` records the GPU, torch and transformers versions).
* Per-query latency in two-phase diagnostics = stage-1 time + gate-selected candidates x measured reranker time per candidate + fusion time.
* Cached files are bound to the exact stage-1 run (sha256) and configuration; scores from a fallback reranker, from another stage-1 run, or from an edited file are refused (strict mode) or flagged `FALLBACK_DO_NOT_SUBMIT`.
* PinPoint (`--dataset-type pinpoint`): tune on CIRR `val` only. `--score-full-pool` is refused, and metrics on PinPoint labels are computed only with `--final-pinpoint-eval` (post-competition analysis; recorded in the diagnostics). Until the Codabench deadline (2026-12-23) that flag scores ONE method for the whole team, only from a git checkout with a clean tree, and never with `--allow-fallback`: the method fingerprint covers the models (and the DAG-head checkpoint's contents), prompt, gate, fusion, `--top-k` and the ranking code (`src/pipeline`, `src/models`, `src/indexing`, the query normalizer, `run_retrieval.py`). The first successful non-fallback run writes it to `docs/submissions/final_pinpoint_eval_lock.json` (commit that file); the same method can be re-scored and any other method is refused at the start of the phase, so the flag cannot become a tuning loop (DR-02). After the deadline every method can be scored for the report's analysis.

---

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

Use the phase's original `queries.csv` and an index built from its gallery to check a full public-test export. The checker compares the original `input_id` strings and verifies candidate IDs against the gallery. The private-test packaging will need to be checked against that phase's instructions when it opens.

```powershell
python scripts/check_retrieval_export.py --zip outputs/cirr_test1_submission/codabench_submission.zip `
  --queries-csv artifacts/codabench_public/queries.csv --index-dir artifacts/cirr_test1_index
```

## 4. Offline teachers for CIRR data preparation

Offline labeling/augmentation teachers may exceed 4B parameters following the lecturer's
clarification reported by Bảo. The submitted retrieval pipeline still has a total 4B cap.
Use CIRR train only for generated training data; PinPoint is excluded from this workflow.

The former 2B auto-label runners and experimental notebooks have been retired.
The new [teacher benchmark](docs/teacher-benchmark.md) tests pinned Qwen3-VL teachers
on annotated CIRR train pairs: 8B NF4 locally, 8B FP16 across two T4s, or 32B BF16 on
the 96 GB GPU. This is a benchmark CLI, not a full pseudo-label export or training workflow.
See the [model and validation plan](docs/offline-teacher-plan.md) and
[ADR 0008](docs/decisions/0008-pinned-generative-teacher-benchmark.md).

Keep the already uploaded CIRR Dataset separate from frequently updated source:

```powershell
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_code_teacher_plan
# Only when preparing a new data upload:
python scripts/package_kaggle_components.py --component data --data-dir data/CIRR --output-dir outputs/kaggle_data_new
```

Each archive includes a SHA-256 manifest. Existing output components are never overwritten.
The code manifest explicitly records the benchmark-only entry point.
Teacher weights and compatible offline dependencies will need separate model/runtime
Datasets; the old 2B runtime does not supply the proposed large teachers.
See [Kaggle component instructions](docs/kaggle-components.md).

Historical teacher notebooks are generated on demand with
`python kaggle/build_teacher_notebooks.py` into `outputs/legacy_notebooks/`. Follow the
[two-hardware upload and execution guide](docs/kaggle-teacher-runbook.md).
The RTX path needs a separate pinned 32B snapshot and Linux dependency Dataset;
the T4 path downloads the 8B model online. Existing CIRR data is reused.

The [32B Kaggle pilot review](docs/experiments/2026-12-10-qwen32b-kaggle-result-review.md)
reports agreement with CIRR's single-target protocol. Group distractors are not independently
verified semantic negatives. Updated notebooks retain v1 by default. For an experimental
development run, set `CONFIG_NAME = 'configs/offline_teacher_benchmark_v2.yaml'`;
it keeps the same weights, seed and resolution, uses prompt v2 and allows 512 output tokens.
V2 has no validated quality gain yet. Both configurations can also be selected with
the benchmark CLI's `--config` option. Only code/notebooks need updating.

The [v2 Kaggle review](docs/experiments/2026-12-10-qwen32b-v2-kaggle-review.md)
found 49/64 protocol agreement and one malformed JSON output. Defaults remain unchanged.
An optional `configs/offline_teacher_benchmark_v2_retry.yaml` permits one validation retry,
records all attempts and total cost, and never retries valid unknowns or protocol disagreements.
The [Kaggle retry review](docs/experiments/2026-12-10-qwen32b-retry-kaggle-review.md)
found one retry, zero recoveries and unchanged 49/64 agreement. No runtime code change
or re-upload is needed after this review. Retry stays opt-in; prefer plain v2 for further
evaluation. Do not treat repeated development pilots as independent quality validation.

For the frozen 512-group independent teacher audit and memory-calibrated batches on RTX6000,
use [the group audit guide](docs/teacher-group-audit.md) and
[teacher/audit notebook generator](kaggle/build_teacher_notebooks.py).
The manifest is bundled with source; existing CIRR/model/dependency uploads are reused.
This is CIRR train protocol agreement on groups disjoint from recorded development, not semantic ground truth.

To test whether teacher data improves the student, use
[student notebook generator](kaggle/build_student_notebook.py)
and the [student ablation guide](docs/student-teacher-ablation.md). It reserves the audit groups,
mines new CIRR train candidates, accepts only valid teacher positives, and compares original/teacher
students using three paired seeds and a fixed final epoch on full CIRR val. This is a stage1 validation
experiment, not a submission or evidence of hidden-test improvement.

The [completed Kaggle review](docs/experiments/2026-12-10-student-teacher-kaggle-review.md)
found mean Overall scores of 0.57996 (original student) and 0.58168 (teacher student),
with the paired group confidence interval still including zero. Both remain below native BGE
(0.60033). Keep these as validation results; do not promote the trained head from this pilot.
The runtime checks passed, so no code re-upload or repeat of the same notebook is needed.

Update only `cirr-code` using `outputs/kaggle_student_ablation_v1/cirr_code.zip`; add the separate
`outputs/kaggle_student_assets/student_backbone.zip` Dataset (BGE only). Reuse existing CIRR,
teacher32B and teacher-deps Datasets. Select RTX PRO6000 96GB with Internet OFF.

```powershell
python scripts/prepare_student_backbone.py
python kaggle/build_student_notebook.py
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_student_ablation_v1
```

The guide documents the prepare/teacher/train CLI phases and the fixed protocol in
`configs/student_teacher_ablation.yaml`. Strict backbone loading supports an optional
`retriever.model_path` for a local BGE snapshot while retaining the configured model family.

## 5. Launch Bonus (+20%) MVP Web App: ComposeSearch Studio

```powershell
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to test multi-image reference selection, custom image uploads, live Stage-1 vs Stage-2 `P("yes" | Q, C)` scoring breakdown, and multi-turn iterative refinement.

### So sánh các backbone retrieval mới trên local

Notebook BGE + Qwen trên **toàn CIRR val**: [hướng dẫn Kaggle offline](docs/kaggle-full-val.md), dùng lại CIRR/deps/runtime. Tạo notebook bằng `python kaggle/build_full_val_notebook.py`; config riêng, không train và không export submission.

Bản sửa fullval dùng extras từ runtime để tránh thiếu `qwen_vl_utils`, tự đo mixed-query batch theo throughput/VRAM cho RTX6000 96GB. Quy tắc hiệu năng được ghi trong [rule RTX6000](.agents/rules/rtx6000-performance.md).

Bản logv3 (`outputs/kaggle_full_val_v3/cirr_code.zip`) hiển thị tiến độ qua mọi tầng subprocess ngay trong cell: calibration batch, ảnh/query/pair, ETA, throughput và VRAM. Backend vẫn HuggingFace; [đánh giá vLLM](docs/research/vllm-compatibility-2026-12-10.md) ghi điều kiện tích hợp và giới hạn dependency theo rule project.

Theo [ADR0016](docs/decisions/0016-local-vllm-and-sdk-policy.md), cho phép vLLM chạy local và SDKdependency được cài/import; cấm gọi API AI độc quyền/cloudfallback. Client inference HTTP phải validate endpointloopback qua auditor trước dùng. Auditor kiểm cấu hình, không phải network sandbox. Thay đổi policy này chưa cài vLLM hoặc thay backend.

Notebook [vLLM notebook generator](kaggle/build_vllm_notebook.py): [hướng dẫn](docs/kaggle-vllm.md). **Chưa sẵn sàng chạy trên RTX6000 của tài khoản này:** GPU bắt buộc Internet OFF nhưng bootstrap hiện cần tải packages. Cần bổ sung wheelhouse offline; T4 x2 có thể Internet ON để chuẩn bị. So32query HF/vLLM trên cùngcandidate trướcfullval; BGE vẫnHF. Adapter/code đã triển khai nhưng engineGPUvLLM chưa được chạy trong máyWindows này; chưa hứa tốcđộ/parity. Tạo notebook bằng `python kaggle/build_vllm_notebook.py`.

Bộ benchmark độc lập: [pipeline_lab/README.md](pipeline_lab/README.md). Chạy `.\pipeline_lab\run_local.ps1` trong môi trường CUDA đã có; so BGE, Clipstral, SigLIP2 và ensemble trên cùng CIRR val. Không tạo output nộp bài.
