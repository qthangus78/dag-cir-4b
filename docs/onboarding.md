# Hướng dẫn đọc hiểu dự án DAG-CIR-4B

Đọc §1–2 để chọn đúng cấu hình, §3–5 để lần theo code và §6–9 để kiểm tra kết quả hoặc chạy thử.

Tra luật trong [requirements.md](requirements.md), lý do thiết kế trong [ADR](decisions/README.md), và số đo trong [nhật ký thí nghiệm](experiments/README.md). Xem [masterplan](team-masterplan.md) để hiểu kiến trúc dự kiến và ngân sách tham số. Xem [kế hoạch ba tuần](three-week-execution-plan.md) để theo dõi phân công và mốc bàn giao.

---

## Mục lục

1. [Dự án trong một trang](#1-dự-án-trong-một-trang)
2. [Lộ trình đọc](#2-lộ-trình-đọc)
3. [Một truy vấn đi qua hệ thống như thế nào](#3-một-truy-vấn-đi-qua-hệ-thống-như-thế-nào)
4. [Bản đồ code](#4-bản-đồ-code)
5. [Các lớp bảo vệ luật thi](#5-các-lớp-bảo-vệ-luật-thi)
6. [Kết quả và cách chọn cấu hình](#6-kết-quả-và-cách-chọn-cấu-hình)
7. [Việc cần làm tiếp](#7-việc-cần-làm-tiếp)
8. [Phân tích lỗi](#8-phân-tích-lỗi)
9. [Chạy thử](#9-chạy-thử)
10. [Thuật ngữ](#10-thuật-ngữ)

---

## 1. Dự án trong một trang

**Bài toán.** Composed Image Retrieval (CIR): người dùng đưa 1..N ảnh tham chiếu và một câu mô tả thay đổi ("ảnh chiếc gối trắng" + "thêm sọc đen dọc"). Hệ thống trả về tối đa 50 ID ảnh trong kho, xếp từ phù hợp nhất xuống.

**Dữ liệu.**

| Tập | Vai trò | Đặc điểm cần nhớ |
| :--- | :--- | :--- |
| CIRR | `train` để huấn luyện, `val` để đánh giá cục bộ và đối chiếu phase Training – Public Test theo Q6 | Ảnh NLVR2. Mỗi truy vấn có **1 ảnh tham chiếu** và **1 ảnh đúng** (`target_hard`). Có nhóm 6 ảnh gần giống nhau (`img_set`) dùng làm hard negative. CIRR `test1` giữ kín nhãn. |
| [FashionIQ, M-FashionIQ và MERIT](research/external-cir-import.md) | Bổ sung cho train và đánh giá riêng | 2.891 truy vấn train gồm 500 FashionIQ, 500 M-FashionIQ và 1.891 MERIT. Đánh giá riêng trên 260 truy vấn. |
| PinPoint | Private test, **chỉ chấm**, cấm train | 7.635 truy vấn và 109.600 ID ảnh trong gói phase, [109.598 ảnh đã lập index](experiments/2026-12-15-pinpoint-holistic-head.md) trong lượt ngày 15/12. Theo slide, trung bình **9,1 ảnh đúng** và **32,8 hard negative** mỗi truy vấn, **13,4% truy vấn nhiều ảnh**, **16,7% dạng câu hỏi**, 6 paraphrase mỗi truy vấn. |

Khi huấn luyện, chọn manifest theo phương pháp. Bản nhãn phát hành cho head BGE có 31.116 truy vấn. Các lượt LoRA dùng bản đóng gói riêng, với lịch lấy mẫu và nguồn nhãn ghi trong manifest của từng phiên. [Đối chiếu các bản train](research/external-cir-import.md#bản-đóng-gói-cho-lora)

**Chấm điểm.** 60% hiệu năng (chất lượng mAP@K / Recall@K với K ∈ {1, 5, 10, 25, 50} **và** hiệu quả tính toán: độ trễ, bộ nhớ). 40% báo cáo (tính mới, phân tích sâu, so baseline). +20% bonus (sản phẩm demo).

**Luật thi.** Không train trên PinPoint. Tổng tham số ≤ 4B. Chỉ model open-weight, không API đóng. Inference tự động 100%. Kết quả nộp phải đến từ đúng phương pháp trong báo cáo. Chi tiết: [requirements.md](requirements.md) §2–4.

Tra hạn chính thức trong [yêu cầu môn học §10](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian) và lịch nội bộ trong [kế hoạch ba tuần §5](three-week-execution-plan.md#5-timeline-và-mốc-ra-quyết-định).

**Shared Qwen mặc định.** [Cấu hình truy hồi](../configs/shared_qwen_huy_phuc.yaml) mã hóa tất cả ảnh tham chiếu và câu sửa đổi bằng Qwen3-VL-Embedding-2B, lấy top 50 qua FAISS FlatIP 2.048 chiều rồi chấm và trộn điểm. Qwen3-VL-Reranker-2B dùng chung bộ mã hóa ảnh và embedding token với nhánh truy hồi. Tổng đo trực tiếp là **3.536.942.080 tham số**. Cấu hình tắt DAG head và gate, chạy hai tầng cùng tiến trình với `--phase all`. [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md)

**Cấu hình cuối để nộp.** [shared_qwen_lora_v10.yaml](../configs/shared_qwen_lora_v10.yaml) là cấu hình trên cộng adapter LoRA V10 của reranker, tổng 3.571.807.232 tham số ([ADR 0024](decisions/0024-choose-lora-v10.md)). Adapter không nằm trong Git, cách đặt file ở [README](../README.md#final-configuration-lora-v10).

**Nhánh BGE-VL và DAG head.** P0/P1 tắt head để làm đối chứng. [Cấu hình huấn luyện BGE](../configs/default_4b_pipeline.yaml) bật head. Khi truy hồi nghiêm ngặt, dùng checkpoint được chỉ định và index của nhánh BGE. [Kiến trúc và ngân sách](team-masterplan.md#4-kiến-trúc-và-ngân-sách-tham-số)

**Rà nhãn offline.** S1, reranker 8B và bộ chấm 32B phục vụ tạo và rà nhãn ngoại tuyến theo ADR 0015. Bản xuất nghiên cứu giữ `train_eligible: false` và `valid_for_submission: false`. ADR 0010 mô tả cách đưa nhãn dương cuối vào bản train distillation. Xem [quy trình CIRR](research/cir-labeling-kaggle.md) và [quy trình tập ngoài](experiments/2026-12-14-external-cir.md).

---

## 2. Lộ trình đọc

1. Đọc [đặc tả yêu cầu](requirements.md) để nắm ràng buộc dữ liệu, ngân sách tham số và quy cách nộp.
2. Đọc [Shared Qwen](decisions/0008-shared-qwen-retrieval-verifier.md), [bộ tách điều kiện](decisions/0012-clause-condition-splitter.md) và [guard PinPoint](decisions/0002-strict-mode-and-eval-guard.md). Khi làm việc với ZIP, đọc thêm [ADR 0018](decisions/0018-yaml-submission-trace.md).
3. Xem [benchmark toàn bộ CIRR val](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md), [so sánh bộ tách](experiments/2026-12-15-cirr-condition-compare.md) và [tổng hợp LoRA](experiments/2026-12-20-cirr-val-lora-v5-v6-v7.md). Đọc [nhánh BGE](decisions/0001-two-stage-model-stack.md) và [đối chứng gate](experiments/2026-11-25-p1-heldout-shard7.md) khi cần tái lập P0/P1.
4. Theo [bản đồ code](#4-bản-đồ-code) và [chạy thử](#9-chạy-thử) để kiểm tra môi trường.

## 3. Một truy vấn đi qua hệ thống như thế nào

**Đường chạy mặc định.** `QueryNormalizer` chuẩn hóa câu. Retriever Qwen mã hóa danh sách ảnh theo thứ tự cùng nội dung sửa đổi. FAISS lấy tối đa 50 ứng viên. Verifier chấm tổng thể, hoặc chấm theo điều kiện khi bộ tách xác định được vai trò ảnh tường minh. Bước fusion dùng trọng số reranker 0,8 rồi xuất thứ tự ID ảnh. [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md) · [ADR 0012](decisions/0012-clause-condition-splitter.md)

Các mục bên dưới mô tả chi tiết nhánh BGE-VL dùng để tái lập P0/P1, cùng các bước dùng chung như trộn điểm và đánh giá.

### Stage 0. Chuẩn hóa câu (`QueryNormalizer.normalize`)

File: [../src/data/query_normalizer.py](../src/data/query_normalizer.py).

- Bỏ phần vỏ hội thoại ở đầu câu bằng regex, chỉ áp dụng **regex khớp đầu tiên**: "Can you make it red?" → "make it red" → "Make it red". Động từ sửa đổi (make, put, add, change) được giữ lại, chỉ động từ tìm kiếm (find, show, get) bị bỏ.
- Bỏ đuôi thừa ("on this", "please", dấu "?").
- Gắn cờ:
  - `has_negation`: có without/no/remove/not...;
  - `is_swap_or_remove`: có phủ định hoặc change/swap/replace/turn...;
  - `removed_concepts`: cụm từ sau "without", "remove"...
- Không có tham số neural. Mục tiêu: giảm `Ling. Sens.` (độ nhạy với cách diễn đạt) mà không cần model.

### Stage 1. Truy hồi nhanh (`AutonomousCIRPipeline.run_stage1`)

File: [../src/pipeline/cir_pipeline.py](../src/pipeline/cir_pipeline.py).

1. Encode câu đã chuẩn hóa bằng text tower của BGE-VL → `t`.
2. Lấy vector ảnh tham chiếu từ index nếu ảnh đó nằm trong kho, không thì encode → `r_1..r_M`.
3. Tính **truy vấn composed gốc** của BGE-VL cho **từng** ảnh tham chiếu (đúng công thức của model MMRet-CLIP):
   `q_native_i = normalize(raw_text + raw_image_i)` (dùng feature **chưa** chuẩn hóa).
4. Ghép thành một vector truy vấn `q` (`DAGCIRCombiner.compose_single`):
   - **Head tắt** (P0/P1): `q = normalize(mean_i q_native_i)`.
   - **Head bật, đã train:** head tính attention của câu lên các ảnh tham chiếu, ra vector `h` và trọng số `a_i`. Sau đó `q = normalize(w · normalize(Σ a_i q_native_i) + (1 − w) · h)`, với `w = native_blend_weight = 0.55`.
   - **Head bật, chưa train, `checkpoint_path: null`:** công thức giải tích không cần train (attention bằng tích vô hướng, cổng cố định, trừ thành phần trực giao).
5. Tìm `top-50` trên FAISS `IndexFlatIP`. Mọi vector đã chuẩn hóa L2 nên tích vô hướng chính là cosine. Ảnh tham chiếu bị loại khỏi kết quả.
6. Tính `max_ref_sims`: cosine lớn nhất giữa mỗi ứng viên và các ảnh tham chiếu (dùng cho phạt bản sao).
7. Đóng gói vào `Stage1Record` ([../src/pipeline/stages.py](../src/pipeline/stages.py)). Bản ghi này ghi được ra JSONL, nhờ đó chạy được kiểu hai pha.

**Bên trong DAG head** ([../src/models/dag_cir_head.py](../src/models/dag_cir_head.py), `DAGCIRTorchModule.forward`):

```
attention:  Q = W_q·t,  K = W_k·r_i,  V = W_v·r_i,  a = softmax(Q·K^T / √D)   (ảnh đệm bị mask)
v_agg     = normalize(0.5·mean(r) + 0.5·Σ a_i V_i)
joint     = [LN(v_agg), LN(t), LN(v_agg)⊙LN(t), LN(t) − LN(v_agg)]          (4D chiều)
g_v, g_t  = sigmoid(MLP_gate(joint)),   delta = MLP_delta(joint)
composed  = g_v·v_agg + g_t·t + 0.35·delta − β·(v_agg − (v_agg·t̂)·t̂)       (trừ thành phần trực giao)
β         = 0.22; ×1.45 nếu swap/remove (tối đa 0.42); +0.08 nếu phủ định (tối đa 0.48)
```

10.429.952 tham số (`estimate_dag_head_params`).

### Gate. Chọn số ứng viên cần rerank (`AdaptiveRerankGate.decide`)

File: [../src/models/reranker.py](../src/models/reranker.py). Luật xét **theo thứ tự**, luật nào khớp trước thì dừng:

1. Truy vấn nhiều ảnh → rerank `max_rerank_k` (50).
2. Có phủ định → 50.
3. `margin = s_1 − s_5 < margin_threshold` → 50.
4. Entropy của `softmax(s / 0.07)` trên pool `> entropy_threshold` → 50.
5. Còn lại (tự tin) → `min_rerank_k` (15).

Lý do: rerank là phần tốn thời gian nhất (khoảng 0,26 s mỗi ứng viên trên laptop), nên câu dễ chỉ rerank ít.

### Stage 2. Rerank (`CrossModalReranker._score_with_vlm`)

- Model `Qwen/Qwen3-VL-Reranker-2B` là một cross-encoder: nhìn **cùng lúc** ảnh tham chiếu, câu và ảnh ứng viên.
- Prompt **phải đúng layout chính thức**, nếu không điểm không được hiệu chỉnh (ADR 0003):
  system prompt cố định, rồi `<Instruct>: ...`, `<Query>:` [ảnh tham chiếu] câu, `\n<Document>:` [ảnh ứng viên].
- Điểm: lấy hidden state của token cuối `h`, tính `P(yes) = sigmoid(h · (W_yes − W_no))`. Biểu thức này bằng softmax hai lớp trên logit của "yes" và "no".
- Ảnh bị giới hạn `max_pixels = 262144` (256 token/ảnh; 1 token = 32×32 px). Số token thực tế phụ thuộc kích thước ảnh sau tiền xử lý.
- Chạy theo batch, padding bên trái, nên token cuối của mọi hàng nằm ở vị trí −1.

### Stage 3. Trộn điểm (`fuse_record`)

File: [../src/pipeline/stages.py](../src/pipeline/stages.py).

```
s1n   = (s1 − min) / (max − min)                       chuẩn hóa min-max trên pool
pen   = γ (+0.15 nếu swap/remove)  khi max_ref_sim > 0.965, ngược lại 0
fused = (1 − α)·s1n + α·P(yes) − pen                   với ứng viên đã rerank
fused = (1 − α)·s1n + α·(tail_prior·s1n) − pen         với ứng viên không được rerank
```

Sắp giảm dần theo `fused`, lấy top-K. Cấu hình P1: `α = 0.8`, `tail_prior = 0`.

Đây là trộn **tuyến tính** trên xác suất, không phải "log-linear" như masterplan viết.

### Đánh giá (`evaluate_predictions`)

File: [../src/evaluation/metrics.py](../src/evaluation/metrics.py).

| Độ đo | Công thức | Ghi chú |
| :--- | :--- | :--- |
| `AP@K` | `Σ_{k≤K} P@k · rel(k) / min(K, n_pos)` | `n_pos` là số ảnh đúng. Slide 7 xác nhận mẫu số mặc định trong [Q3](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) |
| `Recall@K` | `số ảnh đúng trong top K / n_pos` | Với CIRR (1 ảnh đúng), Recall@K = HitRate@K |
| `NegRecall@10` | `số ảnh âm khó trong top 10 / min(n_neg, 10)` | `n_neg` là số ảnh âm khó. Truy vấn không có âm khó nhận 0. Càng thấp càng tốt |
| `ΔmAP%` | `100 × (mAP@10_không_neg − mAP@10) / mAP@10` | Mức bị hard negative lừa |
| `Ling_Sens` | trung bình (max − min) AP@10 giữa các paraphrase | Độ nhạy với cách diễn đạt |
| `Overall_Score` | trung bình điều hòa của mAP và Recall sau khi áp dụng trọng số theo K | Điểm tổng theo Slide 7 |

`train_dag_head.py` dùng thêm độ đo riêng của CIRR: `Recall_subset@K` (xếp hạng chỉ trong `img_set`).

### Chạy một pha và hai pha

- **Một pha** (`--phase all`): nạp cả hai model, cần khoảng 5 GB VRAM. Trên GPU 6 GB của laptop, Windows tràn sang bộ nhớ chia sẻ và chậm hẳn.
- **Hai pha** (`stage1` → `rerank` → `fuse`):
  - `stage1` ghi `stage1.jsonl`, chỉ cần 0,85 GB VRAM.
  - `rerank` nạp reranker (4,2 GB), ghi điểm vào `rerank_scores.<shard>.jsonl`. Chạy tiếp được sau khi bị ngắt, chia shard được qua nhiều GPU.
  - `fuse` không dùng model, mất vài giây. Đổi gate/trộn điểm rồi chạy lại `fuse` là cách tinh chỉnh rẻ nhất.
- Hai cách cho **cùng thứ hạng**, vì đều gọi `gate_decision` và `fuse_record`. Có test kiểm chứng.

---

## 4. Bản đồ code

| Module | Thành phần chính | Điều cần hiểu |
| :--- | :--- | :--- |
| [schemas.py](../src/data/schemas.py) | `CIRQuery`, `CorpusItem`, `QueryPrediction`, `RelevanceJudgment`, `DatasetSplitGuard` | `CIRQuery.reference_ids` là list: hỗ trợ 1..N ảnh từ gốc |
| [query_normalizer.py](../src/data/query_normalizer.py) | `QueryNormalizer` | Regex tiếng Anh + một ít tiếng Việt. Chỉ thử regex tiền tố khớp đầu tiên |
| [cirr_dataset.py](../src/data/cirr_dataset.py) | `CIRRDataset` | CIRR dùng `target_hard` làm ảnh đúng, bỏ `target_soft ≥ 0.5` khỏi các nhãn âm. Tập ghép đọc danh sách ảnh đúng và đường dẫn nhiều ảnh tham chiếu từ manifest. |
| [shared_qwen.py](../src/models/shared_qwen.py) | `QwenEmbeddingBackbone` | Mã hóa chung ảnh tham chiếu và câu, kiểm tra trọng số dùng chung và chữ ký của index. |
| [pinpoint_dataset.py](../src/data/pinpoint_dataset.py) | `PinPointEvalDataset` | Đọc bản chính thức (`.parquet` + `index_signatures.txt`). Paraphrase trùng `query_id` bị thêm hậu tố `_p<n>`. `base_query_id` = cặp ảnh tham chiếu. Tự đăng ký eval-only khi nạp |
| [backbones.py](../src/models/backbones.py) | `BGEVLLargeBackbone`, `LightweightLocalVisualTextBackbone`, `build_backbone` | Hai bản sửa lỗi transformers 5: `_restore_checkpoint_weights` (remote code khởi tạo lại embedding sau khi nạp) và `_rebuild_position_ids`. Giải mã ảnh song song nhiều luồng. Backbone dự phòng dùng đặc trưng màu/sọc thủ công, chỉ để test |
| [dag_cir_head.py](../src/models/dag_cir_head.py) | `build_pytorch_dag_head`, `DAGCIRCombiner`, `effective_ortho_beta`, `blend_with_native_torch` | Cùng một công thức có hai bản (torch cho train, numpy/torch cho inference). Checkpoint lưu `backbone_model`; sai backbone bị từ chối |
| [faiss_index.py](../src/indexing/faiss_index.py) | `OfflineVectorIndex` | FlatIP chính xác, dự phòng bằng numpy. Ghi `indexing_stats` (chi phí offline, RR-06) |
| [reranker.py](../src/models/reranker.py) | `AdaptiveRerankGate`, `CrossModalReranker` | Prompt chính thức, `P(yes)` từ hiệu hai hàng của `lm_head`. Reranker dự phòng là heuristic so khớp đặc trưng |
| [stages.py](../src/pipeline/stages.py) | `Stage1Record`, `stage1_fingerprint`, `rerank_fingerprint`, `gate_decision`, `fuse_record` | Phần không dùng model, dùng chung cho mọi cách chạy |
| [cir_pipeline.py](../src/pipeline/cir_pipeline.py) | `AutonomousCIRPipeline`, `FallbackModelError` | Ráp mọi thành phần, đăng ký với auditor, phát hiện fallback, tạo diagnostics |
| [param_auditor.py](../src/models/param_auditor.py) | `PipelineComplianceAuditor` | Đếm `exact_pytorch` khi có module torch, không thì dùng số khai báo. Chặn license lạ và SDK đóng trong `sys.modules` |
| [metrics.py](../src/evaluation/metrics.py) | `evaluate_predictions` | Theo `utils/metrics.py` chính thức của PinPoint |
| [profiler.py](../src/evaluation/profiler.py) | `SystemProfiler` | Độ trễ TB/trung vị/P95, RAM/VRAM đỉnh, phần cứng |
| [losses.py](../src/training/losses.py) | `compute_hard_negative_cir_loss` | InfoNCE có hard negative trong mẫu số + hinge với hard negative + hinge chống bản sao |
| [codabench_exporter.py](../src/submission/codabench_exporter.py) | `validate_predictions`, `export_codabench_submission` | ZIP public test chứa `submission.csv` theo Slide 9. Mỗi dòng có 0–50 ID ảnh duy nhất theo thứ hạng và phải có đủ truy vấn. |
| [run_retrieval.py](../scripts/run_retrieval.py) | `phase_all/stage1/rerank/fuse`, khóa `--final-pinpoint-eval` | Kiểm tra tính toàn vẹn của cache và nguồn gốc bản xuất |
| [sweep_fusion.py](../scripts/sweep_fusion.py) | Quét grid + 2-fold + bootstrap + Pareto | Chỉ chạy trên cache CIRR |
| [train_dag_head.py](../scripts/train_dag_head.py) | Cache feature một lần, train head, chọn epoch trên CIRR val | Giữ thứ tự nhiều ảnh thật. Chỉ thêm ảnh nhiễu cho truy vấn một ảnh theo xác suất cấu hình. |
| [build_shared_qwen_notebook.py](../kaggle/build_shared_qwen_notebook.py) | Notebook mặc định trên Kaggle | Shared Qwen dùng chung trọng số giữa hai tầng trong một tiến trình. |
| [kaggle_run.py](../scripts/kaggle_run.py), [kaggle_package.py](../scripts/kaggle_package.py) | Đối chứng BGE trên Kaggle 2×T4 | Khi đóng gói, script sinh `kernel/run_bge.py`. Dùng cấu hình FP16 trên T4 và kiểm chứng với BF16. |
| [run_demo_check.py](../scripts/run_demo_check.py) | Bộ ảnh tổng hợp 22 ảnh, 4 truy vấn | Smoke test trên CPU |
| [app/server.py](../app/server.py) | FastAPI "ComposeSearch Studio" | Dùng `shared_qwen_huy_phuc.yaml` và cho phép fallback (xem §6) |

**Config.** [default_4b_pipeline.yaml](../configs/default_4b_pipeline.yaml) dành cho train DAG head và các lượt BGE có head. Các đối chứng P0, P1 và Top 50 được lưu nguyên bản trong [configs/](../configs/). Khi thay đổi thông số, tạo bản mới để giữ checksum của lượt cũ.

---

## 5. Các lớp bảo vệ luật thi

Phần lớn code không phải thuật toán mà là cơ chế bảo vệ. Cần hiểu vì sao mỗi cơ chế tồn tại, để không vô tình phá nó.

| Rủi ro | Cơ chế | Ở đâu |
| :--- | :--- | :--- |
| Train trên PinPoint (DR-02) | Guard 3 lớp: (1) token "pinpoint" trong tên/đường dẫn đã resolve; (2) file `.cs419_eval_only` trong thư mục; (3) registry hash ID ảnh trong `.cs419/`. Lớp 2–3 chỉ hiệu lực **sau khi** đã chạy `python -m src.data.pinpoint_dataset data/pinpoint` | `DatasetSplitGuard` |
| Tune trên nhãn PinPoint (DR-02) | `--score-full-pool` và `fuse --shard` bị từ chối với PinPoint. Chỉ dùng điểm để báo cáo. Xem [ADR 0016](decisions/0016-pinpoint-evaluation.md). | `run_retrieval.py`, `score_pinpoint.py` |
| Vượt 4B (CR-03) | Auditor ném lỗi khi tổng vượt trần | `PipelineComplianceAuditor` |
| Dùng API đóng (CR-02) | Kiểm tra `sys.modules` | như trên |
| Nộp kết quả từ model dự phòng (CR-06) | Script mặc định nghiêm ngặt, ném `FallbackModelError`. Với `--allow-fallback`, zip bị đổi tên `*.FALLBACK_DO_NOT_SUBMIT.zip`. Export tập con thì thành `*.SUBSET_DO_NOT_SUBMIT.zip` | `cir_pipeline.py`, `run_retrieval.py` |
| Cache trộn lẫn cấu hình (CR-06) | Fingerprint config, sha256 của `stage1.jsonl`, sha256 + số byte của file điểm, cờ `fallback` trên từng dòng, từ chối file "mồ côi" | `stages.py`, `run_retrieval.py` |
| Index khác backbone | Index ghi `backbone_model`, nạp sai thì báo lỗi | `load_gallery_index` |
| Không tái lập được (RR-10) | Diagnostics lưu đường dẫn, SHA-256 và nội dung YAML trong `run_config` | `_load_run` |

Xem [quy trình rà luật trong AGENTS.md](../AGENTS.md) để chọn rule theo phạm vi sửa, chạy `compliance-auditor` và kiểm tra trước khi nộp.

---

## 6. Kết quả và cách chọn cấu hình

| Phạm vi | Kết quả và lưu ý |
| :--- | :--- |
| Shared Qwen trên 4.181 truy vấn CIRR val | Sau trộn điểm đạt mAP@10 **64,79%** và Recall@10 **89,40%**. [Benchmark](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) |
| Holistic và tách theo mệnh đề | Đối chứng trên cùng pool CIRR val dẫn đến quyết định giữ bộ tách theo vai trò ảnh tường minh. [Đối chứng](experiments/2026-12-15-cirr-condition-compare.md) · [ADR 0012](decisions/0012-clause-condition-splitter.md) |
| BGE P0/P1 | Shard 299 truy vấn dùng head tắt. Cùng fusion, P1 giảm khoảng 57% lượt chấm và giảm 0,0100 mAP@10 so với chấm đủ top 50. Độ trễ của đối chứng này được ước tính từ cache. [Đối chứng](experiments/2026-11-25-p1-heldout-shard7.md#đối-chứng-gate-cùng-fusion) |
| LoRA V5/V6/V7 | Đọc bảng theo đúng tập và cỡ mẫu. Log CIRR ghi riêng 561 câu chọn checkpoint, 3.620 câu ngoài mẫu chọn và kết quả toàn tập. [So sánh cùng Stage 1](experiments/2026-12-20-cirr-val-lora-v5-v6-v7.md) |
| PinPoint | Lượt Shared Qwen holistic ngày 15/12 chấm cục bộ đủ 7.635 truy vấn. Tra các kết quả LoRA và baseline Stage 1 trong mục lục thí nghiệm. [Lượt holistic](experiments/2026-12-15-pinpoint-holistic-head.md) · [Mục lục](experiments/README.md) |

Dùng đúng config và backbone của index khi tái lập. Chạy web demo có thể dùng fallback. Xem trạng thái model trước khi ghi hình hoặc trích số đo.

## 7. Việc cần làm tiếp

- **Training – Public Test.** Phase này khớp CIRR `val` theo Q6. Dùng `queries.csv` và `images.csv` của phase để kiểm tra ID. [Đặc tả phase](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) · [Preflight](../README.md#local-export-preflight)
- **Private Test.** Chọn checkpoint trên CIRR, kiểm tra YAML, checkpoint, đủ truy vấn và gallery, rồi đối chiếu quy cách đóng gói còn mở ở Q1. Nhóm trưởng ghi lại mỗi lần nộp thật. [Runbook](handoff/pinpoint-kaggle-runbook.md) · [Nhật ký nộp](submissions/log.md)
- **Báo cáo.** Tách điểm cục bộ khỏi điểm Codabench và tách chi phí indexing khỏi độ trễ truy vấn. Đối chiếu manifest huấn luyện trước khi khai báo nguồn dữ liệu. [Checklist](report/README.md)

## 8. Phân tích lỗi

Dùng [750 truy vấn CIRR val đã rà ứng viên](experiments/2026-12-13-cirr-val-hard-300.md) để xem ảnh đích rơi khỏi shortlist hay bị hạ hạng sau khi chấm lại. Trong đó 300 truy vấn được chọn theo lỗi của hai baseline. Dùng `target_hard` cho điểm chuẩn toàn tập và ghi riêng phép đo trên nhãn bổ sung đã xác nhận.

Đối với nhiều ảnh tham chiếu, báo Recall@50 của Stage 1 theo số ảnh tham chiếu trước khi phân tích reranker. Dùng cùng shortlist khi so các checkpoint reranker. [Chẩn đoán Stage 1](experiments/2026-12-20-pinpoint-qwen-embedding.md)

## 9. Chạy thử

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m unittest discover -s tests -v
python scripts/run_demo_check.py
```

Smoke test dùng dữ liệu demo. Pipeline dùng model thật khi weights và môi trường phù hợp, hoặc dùng model dự phòng trên CPU khi thiếu weights. Xem `model_mode` trong `outputs/demo_verification/diagnostics.json`. Để chạy model thật hoặc tái lập BGE, dùng đúng lệnh build index và retrieval của từng nhánh. [Lệnh chạy](../README.md#3-reproducing-training-indexing--codabench-submissions)

## 10. Thuật ngữ

| Thuật ngữ | Nghĩa trong dự án |
| :--- | :--- |
| CIR | Composed Image Retrieval: tìm ảnh từ ảnh tham chiếu + câu sửa đổi |
| Reference / target | Ảnh tham chiếu (đầu vào) / ảnh đích (cần tìm) |
| Positive / hard negative | Ảnh đúng / ảnh gần đúng nhưng sai một thuộc tính |
| Corpus, gallery | Kho ảnh để tìm kiếm |
| Stage 1 / Stage 2 | Truy hồi nhanh bằng embedding / xếp hạng lại bằng VLM |
| Bi-encoder / cross-encoder | Encode truy vấn và ảnh riêng rồi so cosine / đưa cả cặp vào một model |
| Pool | Top-50 ứng viên của tầng 1 |
| Gate | Luật quyết định rerank bao nhiêu ứng viên |
| Fusion | Trộn điểm tầng 1 và tầng 2 |
| Native composed query | Truy vấn ghép sẵn của BGE-VL: `normalize(text + image)` |
| DAG head | Module 10M tham số nhóm tự thiết kế, ghép nhiều ảnh tham chiếu với câu |
| Fallback | Model dự phòng chạy trên CPU khi thiếu weights; không bao giờ được nộp |
| Strict mode | Chế độ mặc định của script: thiếu model thật thì dừng |
| Two-phase | Chạy tách stage1 / rerank / fuse để vừa GPU nhỏ, chạy tiếp được và tune offline |
| Shard `i/n` | Lấy mỗi truy vấn thứ n bắt đầu từ i; dùng để chia việc hoặc lấy tập con cố định |
| Fingerprint | Hash của phần config quyết định đầu ra; dùng để phát hiện cache lệch cấu hình |
| `exact_pytorch` / `declared_architecture` | Số tham số đếm thật từ module / lấy từ config. Báo cáo phải dùng số đếm thật |
| P0 / P1 | Cấu hình baseline (gate mặc định) / đối chứng gate chỉ dùng margin |
| ADR | Architecture Decision Record, ghi một quyết định quan trọng |
| Ling. Sens. | Độ nhạy điểm giữa các paraphrase của cùng một truy vấn |
| ΔmAP%, NegRecall@10 | Độ đo mức bị hard negative lừa (chẩn đoán, không chấm điểm) |
