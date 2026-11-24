# DAG-CIR-4B: Autonomous Composed Image Retrieval System

Official repository for **CS419 — Introduction to Information Retrieval (Fall 2026)** Final Project: **Composed Image Retrieval (CIR)**.

## Key Highlights
* **Strictly Compliant (`2.566B / 4.000B` Parameters — 64.2% of Cap):** Combines open-weight `BAAI/bge-vl-large` (`0.428B`, MIT), our trainable `DAG-CIR` Multi-Reference & Orthogonal Repulsion Head (`0.010B`, MIT), and `Qwen/Qwen3-VL-Reranker-2B` (`2.128B`, Apache-2.0), audited automatically at startup via `PipelineComplianceAuditor`.
* **Zero Proprietary APIs & 100% Autonomous Inference:** Strictly no external commercial APIs and no manual prompt/ranking intervention.
* **PinPoint Anti-Leakage Lock:** `DatasetSplitGuard` enforces a hard runtime lock preventing any training or fine-tuning on the PinPoint benchmark.
* **Multi-Image, Paraphrase & Hard-Negative Ready:** Natively handles `1..N` reference images, canonicalizes conversational/question queries, and suppresses reference clones & explicit hard negatives.
* **Bonus (+20%) MVP Included:** Interactive multi-turn visual search web application (**ComposeSearch Studio**) in `app/server.py`.

---

## Repository Structure

```text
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

> **Note:** For instant CPU verification before downloading multi-GB HuggingFace checkpoints, the codebase works out-of-the-box with `numpy`, `Pillow`, `PyYAML`, `fastapi`, and `uvicorn`.

---

## 2. Quick Verification & Unit Tests

```powershell
# Run compliance, metrics, and submission format unit tests
python -m unittest discover -s tests -v

# Run self-contained end-to-end verification & generate sample Codabench submission ZIP
python scripts/run_demo_check.py
```

---

## 3. Reproducing Training, Indexing & Codabench Submissions

### Step A — Train `DAG-CIR` Head on CIRR (`train` split ONLY)
```powershell
python scripts/train_dag_head.py `
  --dataset-name CIRR `
  --data-dir data/CIRR `
  --backbone BAAI/bge-vl-large `
  --epochs 10 `
  --batch-size 64 `
  --save-path checkpoints/dag_cir_best.pt
```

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
* `outputs/cirr_test1_submission/codabench_submission.zip` (`results.json` & `results.jsonl`, validated for `1 <= K <= 50`)
* `outputs/cirr_test1_submission/pipeline_diagnostics.json` (Exact parameter audit, hardware specs, offline indexing cost, average/P95 query latency, and peak RAM/VRAM).

---

## 4. Launch Bonus (+20%) MVP Web App: ComposeSearch Studio

```powershell
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to test multi-image reference selection, custom image uploads, live Stage-1 vs Stage-2 `P("yes" | Q, C)` scoring breakdown, and multi-turn iterative refinement.
