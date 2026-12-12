# Hướng dẫn đọc hiểu dự án DAG-CIR-4B

- **Ngày viết:** 26/11/2026. Viết sau khi đọc toàn bộ repo: tài liệu, config, code, test và các thí nghiệm đã chạy.
- **Dành cho:** thành viên nhóm muốn hiểu mọi phần đã làm, biết còn thiếu gì và cần học gì để làm tiếp.
- **Cách đọc:** §1–2 đọc trước (khoảng 15 phút). §3–5 đọc khi ngồi cạnh code. §6–8 trước khi nhận việc. §9–11 là giáo trình tự học.

Tra luật trong [requirements.md](requirements.md), lý do thiết kế trong [ADR](decisions/README.md), và số đo trong [nhật ký thí nghiệm](experiments/README.md). Xem [masterplan](team-masterplan.md) để hiểu kiến trúc dự kiến và ngân sách tham số. Xem [kế hoạch ba tuần](three-week-execution-plan.md) để theo dõi phân công và mốc bàn giao.

---

## Mục lục

1. [Dự án trong một trang](#1-dự-án-trong-một-trang)
2. [Lộ trình đọc](#2-lộ-trình-đọc)
3. [Một truy vấn đi qua hệ thống như thế nào](#3-một-truy-vấn-đi-qua-hệ-thống-như-thế-nào)
4. [Bản đồ code](#4-bản-đồ-code)
5. [Các lớp bảo vệ luật thi](#5-các-lớp-bảo-vệ-luật-thi)
6. [Đã làm được gì, và những chỗ tài liệu lệch với thực tế](#6-đã-làm-được-gì-và-những-chỗ-tài-liệu-lệch-với-thực-tế)
7. [Việc cần làm tiếp](#7-việc-cần-làm-tiếp)
8. [Ý tưởng: đóng góp hiện có và hướng đi](#8-ý-tưởng-đóng-góp-hiện-có-và-hướng-đi)
9. [Kiến thức cần học](#9-kiến-thức-cần-học)
10. [Kỹ năng và công cụ](#10-kỹ-năng-và-công-cụ)
11. [Bài tập thực hành và câu hỏi tự kiểm tra](#11-bài-tập-thực-hành-và-câu-hỏi-tự-kiểm-tra)
12. [Thuật ngữ](#12-thuật-ngữ)

---

## 1. Dự án trong một trang

**Bài toán.** Composed Image Retrieval (CIR): người dùng đưa 1..N ảnh tham chiếu và một câu mô tả thay đổi ("ảnh chiếc gối trắng" + "thêm sọc đen dọc"). Hệ thống trả về tối đa 50 ID ảnh trong kho, xếp từ phù hợp nhất xuống.

**Dữ liệu.**

| Tập | Vai trò | Đặc điểm cần nhớ |
| :--- | :--- | :--- |
| CIRR | `train` để huấn luyện, `val` để đánh giá cục bộ và đối chiếu phase Training – Public Test theo Q6 | Ảnh NLVR2. Mỗi truy vấn có **1 ảnh tham chiếu** và **1 ảnh đúng** (`target_hard`). Có nhóm 6 ảnh gần giống nhau (`img_set`) dùng làm hard negative. CIRR `test1` giữ kín nhãn. |
| PinPoint | Private test, **chỉ chấm**, cấm train | 109.601 ảnh, trung bình **9,1 ảnh đúng** và **32,8 hard negative** mỗi truy vấn, **13,4% truy vấn 2 ảnh**, **16,7% dạng câu hỏi**, 6 paraphrase mỗi truy vấn. |

Điểm mấu chốt: train trên CIRR (một ảnh đúng, ảnh tự nhiên) nhưng bị chấm trên PinPoint (nhiều ảnh đúng, ảnh Pinterest, nhiều bẫy). Mọi quyết định thiết kế xoay quanh khoảng cách này.

**Chấm điểm.** 60% hiệu năng (chất lượng mAP@K / Recall@K với K ∈ {1, 5, 10, 25, 50} **và** hiệu quả tính toán: độ trễ, bộ nhớ). 40% báo cáo (tính mới, phân tích sâu, so baseline). +20% bonus (sản phẩm demo).

**Luật "tử hình".** Không train trên PinPoint. Tổng tham số ≤ 4B. Chỉ model open-weight, không API đóng. Inference tự động 100%. Kết quả nộp phải đến từ đúng phương pháp trong báo cáo. Chi tiết: [requirements.md](requirements.md) §2–4.

Tra hạn chính thức trong [yêu cầu môn học §10](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian) và lịch nội bộ trong [kế hoạch ba tuần §5](three-week-execution-plan.md#5-timeline-và-mốc-ra-quyết-định).

**Hệ thống hiện tại** (bản thực sự chạy được, không phải bản trong kế hoạch):

```
câu văn bản ──► Stage 0: QueryNormalizer (regex, 0 tham số)
                     │ canonical_text, cờ phủ định / swap
ảnh tham chiếu ─┐    ▼
                └► Stage 1: BGE-VL-large (0,428B) → truy vấn composed → FAISS FlatIP → top-50
                     │ (DAG head 0,010B có trong code nhưng CHƯA TRAIN, đang tắt)
                     ▼
                Gate: chọn rerank 15 hay 50 ứng viên (theo margin top1–top5, phủ định, nhiều ảnh)
                     ▼
                Stage 2: Qwen3-VL-Reranker-2B (2,128B) → P("yes" | truy vấn, ứng viên)
                     ▼
                Stage 3: trộn điểm tuyến tính + phạt bản sao ảnh tham chiếu → top-K
```

Tổng tham số đo chính xác: **2.555.148.545** (không head) hoặc **2.565.578.497** (có head), khoảng 64% trần 4B.

---

## 2. Lộ trình đọc

Đọc theo thứ tự. Thời gian là ước lượng cho người đọc kỹ.

### Bước 1. Luật và bối cảnh (khoảng 1,5 giờ)

| # | File | Đọc để biết | Ghi chú |
| :---: | :--- | :--- | :--- |
| 1 | [../AGENTS.md](../AGENTS.md) | Luật thi, lệnh chạy, cấu trúc repo, "lưu ý dễ sai" | Ngắn, đọc hết |
| 2 | [requirements.md](requirements.md) | Mọi yêu cầu có mã (FR/DR/CR/EV/SR/RR), bảng baseline PinPoint và trạng thái từng câu hỏi cần xác nhận | Đây là nguồn chuẩn. Học thuộc các mã DR-02, CR-03, CR-06, RR-05, RR-06 |
| 3 | [reference/CS419-Project-Description.pdf](reference/CS419-Project-Description.pdf) | Đề gốc 11 slide | Đối chiếu với requirements.md |
| 4 | [team-masterplan.md](team-masterplan.md) và [three-week-execution-plan.md](three-week-execution-plan.md) | Thiết kế, ngân sách tham số, phân công và lịch thí nghiệm | Xem §6 của tài liệu này để đối chiếu thiết kế với các lượt đã chạy |

### Bước 2. Quyết định và nghiên cứu (khoảng 1,5 giờ)

| # | File | Đọc để biết |
| :---: | :--- | :--- |
| 5 | [decisions/0001-two-stage-model-stack.md](decisions/0001-two-stage-model-stack.md) | Vì sao chọn BGE-VL + Qwen3-VL-Reranker |
| 6 | [decisions/0002-strict-mode-and-eval-guard.md](decisions/0002-strict-mode-and-eval-guard.md) | Chế độ nghiêm ngặt và guard PinPoint 3 lớp |
| 7 | [decisions/0003-model-integration-and-training-fixes.md](decisions/0003-model-integration-and-training-fixes.md) | **Quan trọng nhất.** Danh sách lỗi đã sửa (prompt reranker, lỗi khởi tạo lại trọng số của BGE-VL trên transformers 5, head không bao giờ được train attention...), đo VRAM/độ trễ, cách chạy hai pha |
| 8 | [research/2026-11-25-sota-review.md](research/2026-11-25-sota-review.md) | PinPoint thực sự thưởng cho điều gì, SOTA hiện tại, đề xuất P0–P3 |

### Bước 3. Kết quả thí nghiệm (khoảng 45 phút)

Đọc theo thứ tự thời gian:

1. [Spike rewriter Qwen](experiments/README.md#spike-rewriter-qwen): thử VLM 0,8B làm bộ viết lại truy vấn, **thất bại**.
2. [experiments/2026-11-25-p0-stage1-baseline-cirr-val.md](experiments/2026-11-25-p0-stage1-baseline-cirr-val.md): mốc tầng 1 trên cả CIRR val.
3. [experiments/2026-11-25-p0-rerank-cirr-val-subset.md](experiments/2026-11-25-p0-rerank-cirr-val-subset.md): reranker + quét 8.064 điểm grid trên shard 0/14.
4. [experiments/2026-11-25-p1-heldout-shard7.md](experiments/2026-11-25-p1-heldout-shard7.md): kiểm chứng cấu hình P1 trên shard chưa dùng. Đây là kết luận hiện hành.

### Bước 4. Code (khoảng 4–6 giờ)

Đọc theo đường đi của dữ liệu, không theo thứ tự thư mục:

```
src/data/schemas.py            kiểu dữ liệu + DatasetSplitGuard
src/data/query_normalizer.py   Stage 0
src/data/cirr_dataset.py       đọc CIRR, định nghĩa positive / hard negative
src/data/pinpoint_dataset.py   đọc PinPoint, đăng ký eval-only
src/models/backbones.py        BGE-VL wrapper + 2 bản sửa lỗi + backbone dự phòng
src/models/dag_cir_head.py     DAG head (torch + numpy)
src/indexing/faiss_index.py    index FlatIP
src/models/reranker.py         gate + reranker Qwen3-VL
src/pipeline/stages.py         Stage1Record, gate_decision, fuse_record, fingerprint
src/pipeline/cir_pipeline.py   AutonomousCIRPipeline: ráp mọi thứ
src/models/param_auditor.py    đếm tham số, chặn API đóng
src/evaluation/metrics.py      mAP, Recall, NegRecall, ΔmAP, Ling.Sens
src/evaluation/profiler.py     độ trễ, RAM/VRAM
src/submission/codabench_exporter.py   kiểm tra + ghi file nộp
scripts/run_retrieval.py       CLI chính (một pha / hai pha, cache, khóa PinPoint)
scripts/sweep_fusion.py        quét grid offline
src/training/losses.py + scripts/train_dag_head.py   train head
scripts/kaggle_run.py, scripts/kaggle_package.py, kaggle/kernel_entry.py   chạy trên Kaggle
scripts/run_demo_check.py, app/server.py               demo + web app bonus
tests/test_pipeline_and_metrics.py                     54 test về pipeline và cách đo
```

### Bước 5. Thực hành (khoảng 1 giờ)

Xem §11. Ít nhất chạy unit test, `run_demo_check.py`, và một lần `--phase fuse` trên cache có sẵn.

---

## 3. Một truy vấn đi qua hệ thống như thế nào

Phần này theo một truy vấn từ đầu đến cuối, kèm công thức đúng như code đang chạy.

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
   - **Head tắt** (cấu hình đang dùng): `q = normalize(mean_i q_native_i)`.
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
- Ảnh bị giới hạn `max_pixels = 262144` (256 token/ảnh; 1 token = 32×32 px). Mặc định chính thức là 1800 token, chậm gấp 3 lần.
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
| `AP@K` | `Σ_{k≤K} P@k · rel(k) / min(K, |pos|)` | Mẫu số cấu hình được (`ap_denominator`). Code PinPoint chính thức dùng `min`, chưa có TA xác nhận (Q3) |
| `Recall@K` | `|top-K ∩ pos| / |pos|` | Với CIRR (1 ảnh đúng), Recall@K = HitRate@K |
| `NegRecall@10` | `|top-10 ∩ neg| / min(|neg|, 10)` | Càng thấp càng tốt. Độ đo chẩn đoán, không chấm điểm |
| `ΔmAP%` | `(mAP@10_không_neg − mAP@10) / mAP@10` | Mức bị hard negative lừa |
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
| [cirr_dataset.py](../src/data/cirr_dataset.py) | `CIRRDataset` | Positive chỉ là `target_hard`. Ảnh `target_soft ≥ 0.5` không là positive, cũng không là negative. Hard negative = các ảnh còn lại của `img_set` |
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
| [run_retrieval.py](../scripts/run_retrieval.py) | `phase_all/stage1/rerank/fuse`, khóa `--final-pinpoint-eval` | File dài nhất (900 dòng), phần lớn là kiểm tra toàn vẹn cache |
| [sweep_fusion.py](../scripts/sweep_fusion.py) | Quét grid + 2-fold + bootstrap + Pareto | Chỉ chạy trên cache CIRR |
| [train_dag_head.py](../scripts/train_dag_head.py) | Cache feature một lần, train head, chọn epoch trên CIRR val | Augment thêm ảnh nhiễu làm tham chiếu thứ hai để attention có gradient |
| [kaggle_run.py](../scripts/kaggle_run.py), [kaggle_package.py](../scripts/kaggle_package.py), [kernel_entry.py](../kaggle/kernel_entry.py) | Chạy hai pha trên Kaggle 2×T4 | T4 không có bf16 nhanh, nên phải dùng config fp16. fp16 là phương pháp riêng, phải kiểm chứng với bf16 |
| [run_demo_check.py](../scripts/run_demo_check.py) | Bộ ảnh tổng hợp 22 ảnh, 4 truy vấn | Smoke test trên CPU |
| [app/server.py](../app/server.py) | FastAPI "ComposeSearch Studio" | Dùng `default_4b_pipeline.yaml` và cho phép fallback (xem §6) |

**Config.** [default_4b_pipeline.yaml](../configs/default_4b_pipeline.yaml) là config "đích" (có head). Các file `p0_*.yaml`, `p1_*.yaml` là ảnh chụp đóng băng cho từng thí nghiệm: **không sửa sau khi đã log**, muốn đổi thì copy ra file mới.

---

## 5. Các lớp bảo vệ luật thi

Phần lớn code không phải thuật toán mà là cơ chế bảo vệ. Cần hiểu vì sao mỗi cơ chế tồn tại, để không vô tình phá nó.

| Rủi ro | Cơ chế | Ở đâu |
| :--- | :--- | :--- |
| Train trên PinPoint (DR-02) | Guard 3 lớp: (1) token "pinpoint" trong tên/đường dẫn đã resolve; (2) file `.cs419_eval_only` trong thư mục; (3) registry hash ID ảnh trong `.cs419/`. Lớp 2–3 chỉ hiệu lực **sau khi** đã chạy `python -m src.data.pinpoint_dataset data/pinpoint` | `DatasetSplitGuard` |
| Tune trên nhãn PinPoint (DR-02) | `--score-full-pool` và `fuse --shard` bị từ chối với PinPoint. Metric PinPoint chỉ tính khi có `--final-pinpoint-eval`. Trước 23/12, cờ này chỉ dùng được cho **một** phương pháp, khóa bằng `docs/submissions/final_pinpoint_eval_lock.json` (fingerprint gồm model, prompt, gate, fusion, K và code xếp hạng) | `run_retrieval.py` |
| Vượt 4B (CR-03) | Auditor ném lỗi khi tổng vượt trần | `PipelineComplianceAuditor` |
| Dùng API đóng (CR-02) | Kiểm tra `sys.modules` | như trên |
| Nộp kết quả từ model dự phòng (CR-06) | Script mặc định nghiêm ngặt, ném `FallbackModelError`. Với `--allow-fallback`, zip bị đổi tên `*.FALLBACK_DO_NOT_SUBMIT.zip`. Export tập con thì thành `*.SUBSET_DO_NOT_SUBMIT.zip` | `cir_pipeline.py`, `run_retrieval.py` |
| Cache trộn lẫn cấu hình (CR-06) | Fingerprint config, sha256 của `stage1.jsonl`, sha256 + số byte của file điểm, cờ `fallback` trên từng dòng, từ chối file "mồ côi" | `stages.py`, `run_retrieval.py` |
| Index khác backbone | Index ghi `backbone_model`, nạp sai thì báo lỗi | `load_gallery_index` |
| Không tái lập được (RR-10) | Diagnostics ghi `run_config`: config + sha256, git commit, cờ dirty | `_run_config` |

Quy trình review: mọi thay đổi trong `src/models`, `src/training`, `src/data`, `src/pipeline`, `configs`, `scripts` phải qua subagent `compliance-auditor` ([../.claude/agents/compliance-auditor.md](../.claude/agents/compliance-auditor.md)). Trước khi nộp chạy `/prepare-submission`.

---

## 6. Đã làm được gì, và những chỗ tài liệu lệch với thực tế

### 6.1. Đã làm được

- Pipeline BGE-VL và Qwen reranker đã chạy trên GPU thật. Kiểm thử tái chạy dùng cùng cấu hình và cache để đối chiếu kết quả.
- Bộ unit test và smoke test CPU kiểm tra đường chạy fallback. Xem §11 để chạy theo trạng thái mã nguồn hiện tại.
- Workspace có dữ liệu CIRR trong `data/CIRR` và index BGE-VL cho `val`, `test1` trong `artifacts/`. Index Shared Qwen của `train` và `val` có 2.048 chiều và có metadata riêng. [Đường dẫn và nguồn index Shared Qwen](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md#đối-chiếu-index-của-huy)
- Kết quả P0/P1 trên CIRR val:

| Cấu hình | Tập | Rerank TB | R@1 | R@10 | mAP@10 | Độ trễ TB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Chỉ tầng 1 (P0 stage1) | cả val, 4.181 truy vấn | 0 | 41,95 | 82,25 | 0,5500 | 117 ms |
| Chỉ tầng 1 | shard 7/14 | 0 | 40,47 | 83,61 | 0,5467 | 157 ms |
| P0 rerank (gate mặc định) | shard 7/14 | 48,0 | 54,18 | 88,63 | 0,6543 | 12,4 s |
| **P1** (α 0,8, chỉ dùng margin 0,015) | shard 7/14 | 21,6 | 53,18 | 86,96 | 0,6459 | **5,7 s** |

- **P1 là đối chứng gate đã đo** trên shard 7/14 với mAP@10 thấp hơn P0 0,0085 và độ trễ trung bình ước tính khoảng một nửa. [Log P1](experiments/2026-11-25-p1-heldout-shard7.md)
- Reranker giúp chắc chắn: +0,108 mAP@10, CI 95% [0,072; 0,142].
- Kết quả baseline tầng 1 trên CIRR `test1` còn ở `outputs/p0_cirr_test1_stage1/results.jsonl`. Bản ZIP JSON cũ đã dọn. Phase Training – Public Test khớp `val`, gồm 4.181 truy vấn và 2.297 ảnh. [Log P0](experiments/2026-11-25-p0-stage1-baseline-cirr-val.md) · [Đối chiếu Q6](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)
- Cấu hình ứng viên Shared Qwen dùng chung bộ mã hóa ảnh và embedding token, với 3.536.942.080 tham số đo trực tiếp. Benchmark 4.181 query val đạt mAP@10 64,79% và Recall@10 89,40% sau trộn điểm. Phép đo P1 trong bảng trên dùng shard 299 query. [Benchmark Shared Qwen](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md)
- Luồng rà nhãn ngoại tuyến trên 450 query val có 3.194 ứng viên bổ sung sau khi loại ảnh trùng theo pixel. Nhãn do judge đề xuất cần rà trước khi dùng cho phép đo mở rộng. [Mining val](experiments/2026-12-12-cirr-val-s1-rerank8b-450.md) · [Checklist val](experiments/2026-12-12-cirr-val-checklist-retry-450.md)

### 6.2. Bài học rút ra từ thí nghiệm

1. **Gate mặc định gần như vô dụng trên CIRR.** Entropy trung vị 3,74 cao hơn ngưỡng 3,45, nên 91% truy vấn vẫn rerank đủ 50. Bỏ tiêu chí entropy, chỉ dùng margin 0,015, thì 81% truy vấn đi đường nhanh.
2. **Chọn tốt nhất trên chính tập tune thì lạc quan.** P1 hơn P0 +0,012 in-sample, nhưng kém −0,0085 trên shard mới. Cần held-out, 2-fold và bootstrap CI cho mọi tuyên bố.
3. **R@50 ≈ 95%**: ảnh đúng gần như luôn nằm trong pool. Dư địa nằm ở xếp hạng lại, nên reranker đáng tiền.
4. **VLM 0,8B không làm theo chỉ dẫn được** (chép placeholder, chép ví dụ). Đừng giả định model nhỏ làm được việc của GPT.
5. **Đo độ trễ phải trên GPU sạch.** Chrome, VS Code và unit test chạy song song từng làm độ trễ tăng gấp 8 lần.

### 6.3. Những chỗ tài liệu (hoặc config) lệch với thực tế

Các điểm cần đối chiếu khi chọn cấu hình để chạy:

| Tài liệu nói | Thực tế |
| :--- | :--- |
| DAG head trong thiết kế | Các lượt P0/P1 ghi ở §2 chạy với `retriever.dag_head.enabled: false`. Xem [bảng ngân sách](team-masterplan.md#bảng-ngân-sách-tham-số) để đối chiếu hai cấu hình hai tầng có và không có head. |
| README Step C dùng `configs/default_4b_pipeline.yaml` | Config bật head với `checkpoint_path: checkpoints/dag_cir_best.pt`. Chế độ nghiêm ngặt báo `FallbackModelError` khi thiếu checkpoint. Dùng config P0/P1 tương ứng khi tái lập các lượt baseline. |
| Chú thích config ghi gate giảm khoảng 55% độ trễ | Gate mặc định giảm khoảng 9% lượt chấm trên shard tune. Kết quả P1 trên shard `7/14` phụ thuộc đối chứng. Khi giữ nguyên fusion, P1 giảm khoảng 57% lượt chấm và giảm 0,0100 mAP@10 so với rerank đủ top-50. Độ trễ của phép so này được ước tính từ cache. [Log đối chứng](experiments/2026-11-25-p1-heldout-shard7.md#đối-chứng-gate-cùng-fusion) |
| Web app (`app/server.py`) | Dùng `default_4b_pipeline.yaml` và cho phép fallback, nên head chạy bản giải tích chưa train. Nếu quay video demo bằng model thật, nên chuyển sang config P1 |

### 6.4. Trạng thái repo

- Dùng `git status --short` để kiểm tra trạng thái checkout và `git log -1` để ghi commit. Bản nộp phải sinh từ commit sạch (CR-06).
- Kiểm tra các lần upload tại [nhật ký nộp Codabench](submissions/log.md). Mốc mở Private Test và các mục còn chờ xác nhận nằm trong [yêu cầu đồ án](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian).

---

## 7. Việc cần làm tiếp

Theo dõi người phụ trách và đầu ra tại [kế hoạch ba tuần §4](three-week-execution-plan.md#4-phân-công-và-bàn-giao-song-song). Lịch khóa cấu hình, nộp, viết báo cáo và tái lập nằm ở [§5](three-week-execution-plan.md#5-timeline-và-mốc-ra-quyết-định).

- **Training – Public Test.** Dùng gói từ tài khoản nhóm trưởng đã được duyệt. Theo Q6, đối chiếu trên CIRR `val` và giữ ID phase `cirr:val:q:<pairid>` và `cirr:img:<image_id>` theo `queries.csv` và `images.csv`. Sinh bản nộp từ commit sạch, kiểm ZIP và ghi lại lần nộp. [Preflight](../README.md#local-export-preflight) · [Nhật ký nộp](submissions/log.md)
- **Câu hỏi cho TA.** Ưu tiên quy cách Private Test (Q1), ngân sách model offline (Q5), điều kiện dùng nhãn do LLM đề xuất (Q7) và cách chọn kết quả leaderboard (Q9). [Bảng câu hỏi](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)
- **Chuẩn bị PinPoint.** Dự trù ổ đĩa cho 109.601 ảnh và đăng ký tập chỉ đánh giá bằng `python -m src.data.pinpoint_dataset data/pinpoint` ngay sau khi tải. Ước tính lập index khoảng 30 phút ở 60–70 ảnh/s. Với P1 ở mức 5,7 s/truy vấn, rerank 7.635 query mất khoảng 12 giờ, còn khoảng 45.000 dòng paraphrase mất khoảng 70 giờ trên laptop. Xác nhận số dòng thực tế để tính số shard và ngân sách rerank.
- **Đối chứng bổ sung.** Xem §6.3 khi chọn config và checkpoint. Có thể dùng CIRCO val và FashionIQ val để đối chiếu với CIRR. Quét lại `min_rerank_k` ∈ {15, 25, 50} trên CIRCO. Chỉ bật DAG head nếu vượt baseline trên cả CIRR val và CIRCO. Ghi kết quả của cả hai tập. [Kế hoạch đối chứng](three-week-execution-plan.md#3-thí-nghiệm-và-điều-kiện-kết-luận) · [Các hướng nghiên cứu](research/2026-11-25-sota-review.md)
- **Báo cáo và demo.** Hoàn tất khai báo license ảnh CIRR/NLVR2, người chạy thí nghiệm và người sử dụng công cụ AI. Chuẩn bị video nếu chọn nộp demo bonus. [Checklist báo cáo](report/README.md)

---

## 8. Ý tưởng: đóng góp hiện có và hướng đi

### 8.1. Bốn đóng góp trong masterplan: đánh giá thẳng thắn

| # | Đóng góp | Trạng thái | Nhận xét |
| :---: | :--- | :--- | :--- |
| 1 | Attention nhiều ảnh có điều kiện theo câu (DAG head) | Có code, chưa train, chưa đo | CIRR chỉ có 1 ảnh tham chiếu, nên augment ảnh nhiễu chỉ dạy head **bỏ qua** nhiễu, chưa dạy **ghép** hai ảnh có ích. Chưa có dữ liệu train 2 ảnh thật |
| 2 | Loss hard negative + đẩy xa phần trực giao | Có code, chưa train | Rủi ro: head 10M tham số train trên CIRR có thể kéo embedding lệch khỏi domain gốc của BGE-VL |
| 3 | Gate bất định cho rerank | **Đã đo** | Đóng góp có bằng chứng nhất: P1 giảm 54% độ trễ, độ chính xác giảm không có ý nghĩa thống kê. Đường cong Pareto từ `sweep_fusion.py` là hình rất tốt cho báo cáo |
| 4 | Trộn điểm hiệu chỉnh + phạt bản sao | Có code, đã tune α | α ≈ 0,8 ổn định giữa các fold. Phạt bản sao ít ý nghĩa với PinPoint |

### 8.2. Hướng đáng làm nhất (theo research review)

1. **Mô tả trạng thái đích bằng chữ** (target-state rewriting). Bằng chứng mạnh nhất trong bảng PinPoint: GPT-5 viết mô tả ảnh đích rồi tìm text→image đạt mAP@10 0,266, cao hơn model 7,57B. Muốn làm bản open-weight cần VLM nhỏ biết làm theo chỉ dẫn. Qwen3.5-0.8B đã thất bại; ứng viên tiếp theo là InternVL3.5-1B (kiểm tra license), hoặc thử lại trên Linux có kernel. Caption được encode bằng text tower của BGE-VL, nên không cần index mới.
2. **Truy vấn nhiều ảnh**: tăng recall tầng 1 bằng cách chạy nhiều truy vấn (từng ảnh, trung bình, caption đích) rồi gộp bằng RRF hoặc z-score, pool 100.
3. **Tăng tốc reranker**: dùng chung prefix (system + ảnh tham chiếu + câu) cho cả 50 ứng viên; độ phân giải bất đối xứng (tham chiếu cao, ứng viên thấp); dừng sớm theo khối.
4. **Chưng cất reranker vào head** (stretch): dùng điểm reranker trên tập train làm nhãn mềm, train head bằng KL listwise. Đây là cách hợp lý để đóng góp #1–2 có ý nghĩa.

Những hướng **không nên** làm (lý do trong research §4): thêm SigLIP2, đổi tầng 1 sang Qwen3-VL-Embedding-2B, LoRA reranker trên CIRR, rerank dạng lưới ảnh, gộp paraphrase của tập test.

### 8.3. Câu chuyện cho báo cáo

Một mạch kể hợp lý: "PinPoint có 4 bẫy → baseline hợp lệ mạnh nhất là CLIP-L + rerank (0,236) → nhóm dựng pipeline cùng họ dưới 4B → đóng góp đo được là gate thích nghi (Pareto độ trễ – mAP) và quy trình tune không rò rỉ → các ablation và phân tích lỗi theo loại truy vấn". Mỗi tuyên bố cần một số đo có CI.

---

## 9. Kiến thức cần học

Mỗi chủ đề ghi: mức độ (**Bắt buộc** / Nên / Nâng cao), học để hiểu phần nào của code, và tài liệu gợi ý. Tên tài liệu là các công trình chuẩn của lĩnh vực; tự tìm bản đọc được.

### 9.1. Truy hồi thông tin (nền tảng của môn)

| Chủ đề | Mức | Liên hệ code | Tài liệu |
| :--- | :---: | :--- | :--- |
| Pipeline retrieve-then-rerank; bi-encoder và cross-encoder khác nhau thế nào, vì sao bi-encoder nhanh mà cross-encoder chính xác | **Bắt buộc** | Toàn bộ kiến trúc hai tầng | Nogueira & Cho, *Passage Re-ranking with BERT* (2019); Reimers & Gurevych, *Sentence-BERT* (2019) |
| Đánh giá xếp hạng: P@k, Recall@k, AP, mAP, cắt ở K, mẫu số của AP | **Bắt buộc** | `metrics.py` | Manning, Raghavan, Schütze, *Introduction to Information Retrieval*, chương 8 |
| Kiểm định ý nghĩa thống kê: bootstrap ghép cặp, khoảng tin cậy | **Bắt buộc** | `sweep_fusion.py`, các log thí nghiệm | Sakai, *Statistical Significance Testing in Information Retrieval* (sách, 2018); Efron & Tibshirani, *An Introduction to the Bootstrap* |
| Overfit khi tune: in-sample, held-out, cross-validation, đường Pareto | **Bắt buộc** | `sweep_fusion.py` | Bất kỳ giáo trình ML nào, phần model selection |
| Hợp nhất danh sách: RRF, chuẩn hóa z-score / min-max | Nên | `fuse_record`, hướng §8.2 | Cormack et al., *Reciprocal Rank Fusion* (SIGIR 2009) |

### 9.2. Biểu diễn đa phương thức và CIR

| Chủ đề | Mức | Liên hệ code | Tài liệu |
| :--- | :---: | :--- | :--- |
| CLIP: học tương phản ảnh–văn bản, không gian embedding chung, chuẩn hóa L2 và cosine, giới hạn 77 token | **Bắt buộc** | `backbones.py` | Radford et al., *CLIP* (ICML 2021) |
| Bài toán CIR và các họ phương pháp: ghép đặc trưng (TIRG, CLIP4Cir), zero-shot (Pic2Word, LinCIR), dữ liệu tổng hợp (MagicLens, MegaPairs) | **Bắt buộc** | Bối cảnh của bảng baseline | Song et al., *A Comprehensive Survey on Composed Image Retrieval* (2025, đề bài trích); Liu et al., *CIRR* (ICCV 2021) |
| BGE-VL / MMRet: model đang dùng, cách nó tạo truy vấn composed | **Bắt buộc** | `encode_native_composed` | Zhou et al., *MegaPairs* (arXiv 2412.14475) |
| PinPoint: cách dữ liệu được tạo, 5 loại chỉ dẫn, các độ đo | **Bắt buộc** | `pinpoint_dataset.py`, `metrics.py` | Mahadev et al., *PinPoint* (CVPR 2026, arXiv 2603.04598) |
| CIR zero-shot dùng MLLM, mô tả trạng thái đích | Nên | Hướng §8.2 | ASAP-CIR, LM-CIR, SQUARE (link trong research review) |
| Bộ dữ liệu CIRCO, FashionIQ | Nên | Việc §7 mục 7 | Baldrati et al., *CIRCO* (ICCV 2023); Wu et al., *Fashion IQ* (CVPR 2021) |

### 9.3. Học sâu (để đọc và train DAG head)

| Chủ đề | Mức | Liên hệ code | Tài liệu |
| :--- | :---: | :--- | :--- |
| Scaled dot-product attention, softmax, masking | **Bắt buộc** | `aggregate_multi_refs` | Vaswani et al., *Attention Is All You Need* (2017) |
| InfoNCE, nhiệt độ, in-batch negative, false negative, hard negative | **Bắt buộc** | `losses.py` | van den Oord et al., *CPC* (2018); Robinson et al., *Contrastive Learning with Hard Negative Samples* (ICLR 2021) |
| Margin / hinge loss, triplet loss | **Bắt buộc** | `losses.py` | Schroff et al., *FaceNet* (2015) |
| Gating MLP, LayerNorm, residual, phép chiếu trực giao | Nên | `forward` của head | Đại số tuyến tính cơ bản: chiếu vector lên một hướng |
| AdamW, cosine schedule, gradient clipping, seed, cache feature khi backbone đóng băng | Nên | `train_dag_head.py` | Loshchilov & Hutter, *AdamW* (ICLR 2019) |
| Domain shift: vì sao train trên CIRR có thể làm hại trên PinPoint | Nên | Quyết định bật/tắt head | Phần "distribution shift" trong giáo trình ML |
| Knowledge distillation, listwise KL | Nâng cao | Hướng §8.2 mục 4 | Hinton et al., *Distilling the Knowledge in a Neural Network* (2015) |

### 9.4. Vision-language model và suy luận

| Chủ đề | Mức | Liên hệ code | Tài liệu |
| :--- | :---: | :--- | :--- |
| Kiến trúc VLM: vision encoder, patch (16 px), gộp 2×2 → 1 token = 32×32 px, chat template | **Bắt buộc** | `reranker.py`, `max_pixels` | Model card + paper Qwen3-VL-Embedding/Reranker (arXiv 2601.04720) |
| Reranker pointwise yes/no từ logit; vì sao `sigmoid(h·(W_yes − W_no))` bằng softmax hai lớp | **Bắt buộc** | `_score_with_vlm` | Nogueira et al., *monoT5* (2020) dùng cùng ý |
| Padding trái và lấy token cuối khi chạy batch | **Bắt buộc** | `_score_with_vlm` | Tài liệu HF transformers về batched generation |
| bf16 và fp16, VRAM, tràn bộ nhớ chia sẻ trên Windows | Nên | ADR 0003, `kaggle_run.py` | Tài liệu mixed precision của PyTorch |
| KV cache, prefix caching, vLLM | Nâng cao | Hướng tăng tốc §8.2 mục 3 | Kwon et al., *PagedAttention / vLLM* (SOSP 2023) |

### 9.5. Tìm kiếm vector

| Chủ đề | Mức | Liên hệ code | Tài liệu |
| :--- | :---: | :--- | :--- |
| Tìm chính xác (Flat) và gần đúng (HNSW, IVF, PQ); khi nào cần ANN; tính bộ nhớ (110k × 768 × 4 byte ≈ 340 MB) | **Bắt buộc** | `faiss_index.py` | Johnson et al., *Billion-scale similarity search with GPUs* (FAISS, 2017); wiki của FAISS |

### 9.6. Kỷ luật thực nghiệm và viết báo cáo

| Chủ đề | Mức | Liên hệ | Tài liệu |
| :--- | :---: | :--- | :--- |
| Thiết kế ablation: đổi một yếu tố mỗi lần, cùng tập, cùng seed | **Bắt buộc** | masterplan §5, research §5 | Đọc phần ablation của các paper CIR ở 9.2 |
| Tái lập: config đóng băng, fingerprint, commit sạch, log mọi lần chạy | **Bắt buộc** | `run_retrieval.py`, `docs/experiments/` | — |
| Báo cáo độ trễ và bộ nhớ đúng cách: tách chi phí offline, nêu phần cứng, P95 | **Bắt buộc** | `profiler.py`, RR-05, RR-06 | — |
| ADR (bối cảnh → quyết định → hệ quả) | Nên | `docs/decisions/` | Michael Nygard, *Documenting Architecture Decisions* (2011) |

---

## 10. Kỹ năng và công cụ

| Công cụ | Cần biết tới đâu | Dùng ở |
| :--- | :--- | :--- |
| Python 3.13 | `dataclass(slots=True)`, type hint, `argparse`, `pathlib`, thread pool | Toàn bộ repo |
| NumPy | Broadcasting, `argpartition`, chuẩn hóa | `backbones.py`, `faiss_index.py`, `stages.py` |
| PyTorch | `nn.Module`, `inference_mode`, `masked_fill`, `bmm`, dtype, CUDA memory stats | head, loss, profiler |
| Hugging Face `transformers` | `from_pretrained`, `trust_remote_code`, processor, chat template, cache `HF_HOME`. **Biết rằng remote code có thể hỏng theo phiên bản** (ADR 0003) | `backbones.py`, `reranker.py` |
| `faiss-cpu` | `IndexFlatIP`, `search`, `write_index` | `faiss_index.py` |
| `unittest` | Viết test có giá trị tính tay; biến `CS419_EVAL_REGISTRY` trỏ tới thư mục tạm | `tests/` |
| Kaggle CLI | Upload dataset/kernel riêng tư, chọn GPU 2×T4 | `scripts/kaggle_*.py` |
| PowerShell + git | `$env:PYTHONIOENCODING = "utf-8"` khi chuyển hướng output; commit message mệnh lệnh | AGENTS.md |
| FastAPI | Endpoint, Pydantic model | `app/server.py` |
| Claude Code trong repo | Rule tự nạp ở `.claude/rules/`, subagent `compliance-auditor`, skill `/log-experiment`, `/prepare-submission` | `.claude/` |

Lưu ý máy laptop của nhóm: GPU 6 GB. Đừng chạy test hay demo trong `.venv` khi đang có job reranker (tranh VRAM, chậm khoảng 8 lần). Tải dữ liệu lớn và cache model ra ổ D.

---

## 11. Bài tập thực hành và câu hỏi tự kiểm tra

### 11.1. Bài tập (theo thứ tự khó dần)

1. **Chạy test và smoke test** (CPU, không cần model):
   ```powershell
   python -m unittest discover -s tests -v
   python scripts/run_demo_check.py
   ```
   Mở `outputs/demo_verification/diagnostics.json`. Tìm `model_mode.fallback_components` và giải thích vì sao `valid_for_submission` là `false`.

2. **Phát lại fusion trên cache có sẵn** (không dùng GPU, vài giây). Cache tầng 1 và điểm reranker của shard 7/14 đã có trong `outputs/p0_cirr_val_rerank/work`:
   ```powershell
   $env:PYTHONIOENCODING = "utf-8"
   .\.venv\Scripts\python.exe scripts/run_retrieval.py --phase fuse --config configs/p1_rerank_gate_margin.yaml `
     --dataset-type cirr --data-dir data/CIRR --split val --work-dir outputs/p0_cirr_val_rerank/work `
     --output-dir outputs/practice_p1_shard7 --shard 7/14 --top-k 50
   ```
   So kết quả với bảng trong [log P1](experiments/2026-11-25-p1-heldout-shard7.md). Sau đó copy config P1 ra file mới trong thư mục tạm, đổi `rerank_weight_alpha` thành 0,5, chạy lại và giải thích kết quả.

3. **Đọc một test và phá nó có chủ đích**: trong `test_two_phase_matches_one_pass_and_resumes`, tìm xem test chứng minh điều gì. Thử sửa một dòng trong `stage1.jsonl` của một thư mục làm việc tạm rồi chạy `fuse` để thấy cơ chế từ chối.

4. **Tính tay một AP@10**: lấy một truy vấn trong `outputs/heldout_shard7/p1_rerank_gate_margin/results.json`, tra ảnh đúng trong `data/CIRR/captions/cap.rc2.val.json`, tính AP@10 và Recall@10, so với code.

5. **Đếm ngân sách**: viết ra bảng tham số nếu thêm một VLM 0,9B làm bộ viết lại. Còn dư bao nhiêu? Cần ADR và thay đổi những file nào?

### 11.2. Câu hỏi tự kiểm tra

Trả lời được hết là đã nắm dự án:

1. Vì sao nạp riêng hai checkpoint Qwen3-VL-Embedding-2B và Qwen3-VL-Reranker-2B vượt 4B? Cấu hình Shared Qwen chia sẻ những tham số nào?
2. Trên CIRR, vì sao `Recall@K` bằng `HitRate@K`? Trên PinPoint thì sao?
3. Ảnh `target_soft = 0.5` của CIRR được xử lý thế nào, và vì sao không coi là hard negative?
4. Vì sao attention của DAG head không bao giờ có gradient nếu chỉ train trên CIRR, và code xử lý thế nào? Cách xử lý đó còn thiếu gì?
5. Vì sao `P(yes)` chỉ được hiệu chỉnh khi prompt đúng layout chính thức?
6. Gate mặc định thất bại trên CIRR vì đâu? Ngưỡng entropy tối đa có thể là bao nhiêu với pool 50?
7. Vì sao P1 không được mô tả là "chính xác hơn P0" trong báo cáo?
8. Kể 3 cách một thành viên có thể vô tình vi phạm DR-02, và cơ chế nào chặn từng cách. Cách nào vẫn lọt?
9. Vì sao file nộp phải sinh từ commit sạch? Diagnostics ghi gì để chứng minh?
10. Nếu chuyển sang Kaggle T4, vì sao không dùng lại được điểm reranker bf16 đã tính trên laptop?
11. Độ trễ báo cáo trong chế độ hai pha được tính thế nào, và nó khác gì độ trễ chạy một pha?
12. Ước lượng thời gian chạy hết PinPoint với P1 trên laptop. Cần thông tin gì để ước lượng chính xác hơn?

---

## 12. Thuật ngữ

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
| P0 / P1 | Cấu hình baseline (gate mặc định) / cấu hình gate chỉ dùng margin, đang chọn để nộp |
| ADR | Architecture Decision Record, ghi một quyết định quan trọng |
| Ling. Sens. | Độ nhạy điểm giữa các paraphrase của cùng một truy vấn |
| ΔmAP%, NegRecall@10 | Độ đo mức bị hard negative lừa (chẩn đoán, không chấm điểm) |
