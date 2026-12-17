# Hướng dẫn đọc hiểu dự án DAG-CIR-4B

- **Cập nhật ngày 17/12/2026** cho dữ liệu MERIT, index và trạng thái chấm PinPoint.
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
| [FashionIQ, M-FashionIQ và MERIT](research/external-cir-import.md) | Bổ sung cho train và đánh giá riêng | 2.891 truy vấn train gồm 500 FashionIQ, 500 M-FashionIQ và 1.891 MERIT. Đánh giá riêng trên 260 truy vấn. |
| PinPoint | Private test, **chỉ chấm**, cấm train | 109.601 ảnh theo slide, [109.598 ảnh đã lập index](experiments/2026-12-15-pinpoint-holistic-head.md) trong lượt ngày 15/12. Theo slide, trung bình **9,1 ảnh đúng** và **32,8 hard negative** mỗi truy vấn, **13,4% truy vấn nhiều ảnh**, **16,7% dạng câu hỏi**, 6 paraphrase mỗi truy vấn. |

Bản ghép đã chốt `data/cirr_augmented_multi/` có 31.116 truy vấn và 27.017 ảnh gallery. Bản [distillation](research/external-cir-import.md#bản-distillation-với-nhãn-qwen-32b) có cùng 31.116 truy vấn và 27.577 ảnh. Cả hai bản đã thay 800 câu MERIT. Khi train head BGE, truyền `--train-data-dir data/cirr_augmented_multi` và chọn checkpoint trên CIRR val. Shared Qwen mặc định chạy trực tiếp bằng trọng số phát hành. Tách các phép đo trên tập ngoài và trên các nhóm truy vấn khó khỏi kết quả toàn bộ CIRR val.

**Chấm điểm.** 60% hiệu năng (chất lượng mAP@K / Recall@K với K ∈ {1, 5, 10, 25, 50} **và** hiệu quả tính toán: độ trễ, bộ nhớ). 40% báo cáo (tính mới, phân tích sâu, so baseline). +20% bonus (sản phẩm demo).

**Luật thi.** Không train trên PinPoint. Tổng tham số ≤ 4B. Chỉ model open-weight, không API đóng. Inference tự động 100%. Kết quả nộp phải đến từ đúng phương pháp trong báo cáo. Chi tiết: [requirements.md](requirements.md) §2–4.

Tra hạn chính thức trong [yêu cầu môn học §10](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian) và lịch nội bộ trong [kế hoạch ba tuần §5](three-week-execution-plan.md#5-timeline-và-mốc-ra-quyết-định).

**Nhánh BGE-VL và DAG-CIR.** Sơ đồ dưới mô tả các đối chứng P0/P1. Cấu hình train `default_4b_pipeline.yaml` bật head và cần checkpoint đã train.

```
câu văn bản ──► Stage 0: QueryNormalizer (regex, 0 tham số)
                     │ canonical_text, cờ phủ định / swap
ảnh tham chiếu ─┐    ▼
                └► Stage 1: BGE-VL-large (0,428B) → truy vấn composed → FAISS FlatIP → top-50
                     │ (P0/P1 tắt DAG head)
                     ▼
                Gate: chọn rerank 15 hay 50 ứng viên (theo margin top1–top5, phủ định, nhiều ảnh)
                     ▼
                Stage 2: Qwen3-VL-Reranker-2B (2,128B) → P("yes" | truy vấn, ứng viên)
                     ▼
                Stage 3: trộn điểm tuyến tính + phạt bản sao ảnh tham chiếu → top-K
```

Tổng tham số đo chính xác: **2.555.148.545** (không head) hoặc **2.565.578.497** (có head), khoảng 64% trần 4B.

**Shared Qwen mặc định.** Cấu hình [shared_qwen_huy_phuc.yaml](../configs/shared_qwen_huy_phuc.yaml) dùng Qwen3-VL-Embedding-2B cho toàn bộ ảnh tham chiếu cùng câu sửa đổi. Verifier Qwen3-VL-Reranker-2B dùng chung bộ mã hóa ảnh và embedding token với nhánh truy hồi. [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md) giải thích cách đếm 3.536.942.080 tham số. Cấu hình này tắt DAG head và gate, chấm lại đủ 50 ứng viên. Chạy cả hai tầng với `--phase all` và dùng index Shared Qwen 2.048 chiều.

**Rà nhãn offline.** S1, reranker 8B và bộ chấm 32B chỉ dùng cho nghiên cứu. Đầu ra giữ `train_eligible: false` và `valid_for_submission: false`. Xem [quy trình CIRR](research/cir-labeling-kaggle.md) và [quy trình tập ngoài](experiments/2026-12-14-external-cir.md).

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
4. [experiments/2026-11-25-p1-heldout-shard7.md](experiments/2026-11-25-p1-heldout-shard7.md): kiểm chứng cấu hình P1 trên shard chưa dùng.
5. [Benchmark Shared Qwen](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) đo trên đủ 4.181 truy vấn CIRR val.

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
kaggle/build_shared_qwen_notebook.py   dựng notebook Shared Qwen
scripts/kaggle_run.py, scripts/kaggle_package.py   đối chứng BGE trên Kaggle
scripts/run_demo_check.py, app/server.py               demo + web app bonus
tests/test_pipeline_and_metrics.py                     test về pipeline và cách đo
```

### Bước 5. Thực hành (khoảng 1 giờ)

Xem §11. Ít nhất chạy unit test, `run_demo_check.py`, và một lần `--phase fuse` trên cache có sẵn.

---

## 3. Một truy vấn đi qua hệ thống như thế nào

Phần này mô tả nhánh BGE-VL. Cách tạo truy vấn và chấm ứng viên của Shared Qwen nằm trong [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md).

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

**Config.** [default_4b_pipeline.yaml](../configs/default_4b_pipeline.yaml) dành cho train DAG head và các lượt BGE có head. Các đối chứng P0, P1, Top 50 và RRF được lưu nguyên bản trong [configs/](../configs/). Khi thay đổi thông số, tạo bản mới để giữ checksum của lượt cũ.

---

## 5. Các lớp bảo vệ luật thi

Phần lớn code không phải thuật toán mà là cơ chế bảo vệ. Cần hiểu vì sao mỗi cơ chế tồn tại, để không vô tình phá nó.

| Rủi ro | Cơ chế | Ở đâu |
| :--- | :--- | :--- |
| Train trên PinPoint (DR-02) | Guard 3 lớp: (1) token "pinpoint" trong tên/đường dẫn đã resolve; (2) file `.cs419_eval_only` trong thư mục; (3) registry hash ID ảnh trong `.cs419/`. Lớp 2–3 chỉ hiệu lực **sau khi** đã chạy `python -m src.data.pinpoint_dataset data/pinpoint` | `DatasetSplitGuard` |
| Tune trên nhãn PinPoint (DR-02) | `--score-full-pool` và `fuse --shard` bị từ chối với PinPoint. `--final-pinpoint-eval` và script chấm cục bộ kết quả từ Kaggle dùng [chung khóa](submissions/final_pinpoint_eval_lock.json) đến hết 23/12/2026. Chỉ chấm ranking sau trộn của phương pháp đã khóa. | `run_retrieval.py`, `score_pinpoint.py` |
| Vượt 4B (CR-03) | Auditor ném lỗi khi tổng vượt trần | `PipelineComplianceAuditor` |
| Dùng API đóng (CR-02) | Kiểm tra `sys.modules` | như trên |
| Nộp kết quả từ model dự phòng (CR-06) | Script mặc định nghiêm ngặt, ném `FallbackModelError`. Với `--allow-fallback`, zip bị đổi tên `*.FALLBACK_DO_NOT_SUBMIT.zip`. Export tập con thì thành `*.SUBSET_DO_NOT_SUBMIT.zip` | `cir_pipeline.py`, `run_retrieval.py` |
| Cache trộn lẫn cấu hình (CR-06) | Fingerprint config, sha256 của `stage1.jsonl`, sha256 + số byte của file điểm, cờ `fallback` trên từng dòng, từ chối file "mồ côi" | `stages.py`, `run_retrieval.py` |
| Index khác backbone | Index ghi `backbone_model`, nạp sai thì báo lỗi | `load_gallery_index` |
| Không tái lập được (RR-10) | Diagnostics ghi `run_config`: config + sha256, git commit, cờ dirty | `_run_config` |

Xem [quy trình rà luật trong AGENTS.md](../AGENTS.md) để chọn rule theo phạm vi sửa, chạy `compliance-auditor` và kiểm tra trước khi nộp.

---

## 6. Đã làm được gì, và những chỗ tài liệu lệch với thực tế

### 6.1. Đã làm được

- Pipeline BGE-VL và Qwen reranker đã chạy trên GPU thật. Kiểm thử tái chạy dùng cùng cấu hình và cache để đối chiếu kết quả.
- Bộ unit test và smoke test CPU kiểm tra đường chạy fallback. Xem §11 để chạy theo trạng thái mã nguồn hiện tại.
- Hai index BGE `val` và `test1` đã được dọn. Xem [lệnh dựng lại](../README.md#optional-bge-experiment-on-small-gpus). Hai index Shared Qwen 2.048 chiều nằm ở `artifacts/cirr_train_shared_qwen_index/` và `artifacts/cirr_val_shared_qwen_index/`. [Nguồn index Shared Qwen](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md#đối-chiếu-index-của-huy)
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
- Cấu hình Shared Qwen mặc định dùng chung bộ mã hóa ảnh và embedding token, với 3.536.942.080 tham số đo trực tiếp. Benchmark 4.181 query val đạt mAP@10 64,79% và Recall@10 89,40% sau trộn điểm. Phép đo P1 trong bảng trên dùng shard 299 query. [Benchmark Shared Qwen](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md)
- Luồng rà nhãn ngoại tuyến trên 450 query val có 3.194 ứng viên bổ sung sau khi loại ảnh trùng theo pixel. Nhãn do judge đề xuất cần rà trước khi dùng cho phép đo mở rộng. [Mining val](experiments/2026-12-12-cirr-val-s1-rerank8b-450.md) · [Checklist val](experiments/2026-12-12-cirr-val-checklist-retry-450.md)

### 6.2. Bài học rút ra từ thí nghiệm

1. **Gate P0 ít giảm số lượt chấm trên shard tune CIRR.** Entropy trung vị 3,74 cao hơn ngưỡng 3,45, nên 91% truy vấn vẫn rerank đủ 50. Bỏ tiêu chí entropy, chỉ dùng margin 0,015, thì 81% truy vấn đi đường nhanh.
2. **Chọn tốt nhất trên chính tập tune thì lạc quan.** P1 hơn P0 +0,012 in-sample, nhưng kém −0,0085 trên shard mới. Cần held-out, 2-fold và bootstrap CI cho mọi tuyên bố.
3. **R@50 ≈ 95%**: ảnh đúng gần như luôn nằm trong pool. Dư địa nằm ở xếp hạng lại, nên reranker đáng tiền.
4. **VLM 0,8B không làm theo chỉ dẫn được** (chép placeholder, chép ví dụ). Đừng giả định model nhỏ làm được việc của GPT.
5. **Đo độ trễ phải trên GPU sạch.** Chrome, VS Code và unit test chạy song song từng làm độ trễ tăng gấp 8 lần.

### 6.3. Những chỗ tài liệu (hoặc config) lệch với thực tế

Các điểm cần đối chiếu khi chọn cấu hình để chạy:

| Tài liệu nói | Thực tế |
| :--- | :--- |
| DAG head trong thiết kế | Các lượt P0/P1 ghi ở §6.1 chạy với `retriever.dag_head.enabled: false`. Xem [bảng ngân sách](team-masterplan.md#bảng-ngân-sách-tham-số-của-nhánh-bge) để đối chiếu hai cấu hình hai tầng có và không có head. |
| README Step C dùng Shared Qwen | Nếu cần tái lập BGE, chỉ định `--config` và index BGE tương ứng. Riêng `configs/default_4b_pipeline.yaml` yêu cầu checkpoint DAG head khi truy hồi nghiêm ngặt. |
| Chú thích config ghi gate giảm khoảng 55% độ trễ | Gate P0 giảm khoảng 9% lượt chấm trên shard tune. Kết quả P1 trên shard `7/14` phụ thuộc đối chứng. Khi giữ nguyên fusion, P1 giảm khoảng 57% lượt chấm và giảm 0,0100 mAP@10 so với rerank đủ top-50. Độ trễ của phép so này được ước tính từ cache. [Log đối chứng](experiments/2026-11-25-p1-heldout-shard7.md#đối-chứng-gate-cùng-fusion) |
| Web app (`app/server.py`) | Dùng Shared Qwen và cho phép fallback. Kiểm tra trạng thái model trước khi quay video demo. |

### 6.4. Trạng thái repo

- Dùng `git status --short` để kiểm tra trạng thái checkout và `git log -1` để ghi commit. Bản nộp phải sinh từ commit sạch (CR-06).
- Kiểm tra các lần upload tại [nhật ký nộp Codabench](submissions/log.md). Mốc mở Private Test và các mục còn chờ xác nhận nằm trong [yêu cầu đồ án](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian).

---

## 7. Việc cần làm tiếp

Theo dõi người phụ trách và đầu ra tại [kế hoạch ba tuần §4](three-week-execution-plan.md#4-phân-công-và-bàn-giao-song-song). Lịch khóa cấu hình, nộp, viết báo cáo và tái lập nằm ở [§5](three-week-execution-plan.md#5-timeline-và-mốc-ra-quyết-định).

- **Training – Public Test.** Dùng gói từ tài khoản nhóm trưởng đã được duyệt. Theo Q6, đối chiếu trên CIRR `val` và giữ ID phase `cirr:val:q:<pairid>` và `cirr:img:<image_id>` theo `queries.csv` và `images.csv`. Sinh bản nộp từ commit sạch, kiểm ZIP và ghi lại lần nộp. [Preflight](../README.md#local-export-preflight) · [Nhật ký nộp](submissions/log.md)
- **Câu hỏi cho TA.** Ưu tiên quy cách Private Test (Q1), ngân sách model offline (Q5), điều kiện dùng nhãn do LLM đề xuất (Q7) và cách chọn kết quả leaderboard (Q9). [Bảng câu hỏi](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)
- **PinPoint.** [Lượt holistic ngày 15/12](experiments/2026-12-15-pinpoint-holistic-head.md) đã chấm đủ 7.635 truy vấn. Giữ khóa phương pháp đến hết 23/12. Code ở `e1a758c` có fingerprint khác lượt đã chấm. Đọc [runbook](handoff/pinpoint-kaggle-runbook.md) trước khi tạo notebook mới.
- **Đối chứng bổ sung.** Đối chiếu hai lần train head trên CIRR gốc và [tập ghép](research/external-cir-import.md), cùng đo trên CIRR val. Đánh giá khả năng ghép nhiều ảnh bằng các tập MERIT được giữ riêng.
- **Báo cáo và demo.** Hoàn tất khai báo license ảnh CIRR/NLVR2, người chạy thí nghiệm và người sử dụng công cụ AI. Chuẩn bị video nếu chọn nộp demo bonus. [Checklist báo cáo](report/README.md)

---

## 8. Ý tưởng: đóng góp hiện có và hướng đi

### 8.1. Đối chứng có thể tái lập

| Thành phần | Bằng chứng và cách đọc |
| --- | --- |
| DAG head và loss | Có hỗ trợ nhiều tham chiếu và nhiều ảnh đúng. So sánh cùng backbone và gallery để đo tác động của dữ liệu MERIT. |
| Gate và trộn điểm | [P1 trên shard 7/14](experiments/2026-11-25-p1-heldout-shard7.md) giảm số ứng viên cần chấm. Phần độ trễ ước tính từ cache phải ghi rõ phương pháp. |
| Shared Qwen | [Benchmark toàn bộ val](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) có kết quả riêng cho truy hồi, verifier và trộn điểm. |

### 8.2. Phân tích lỗi

Dùng [750 truy vấn đã rà trên CIRR val](experiments/2026-12-13-cirr-val-hard-300.md) để phân tích trường hợp ảnh đích rơi khỏi Top 20 hoặc bị hạ hạng sau khi chấm lại. Trong đó 300 truy vấn được chọn theo lỗi của hai baseline. Giữ `target_hard` khi tính chỉ số chuẩn. Ghi riêng kết quả theo nhãn mở rộng nếu đã rà và xác nhận.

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
| P0 / P1 | Cấu hình baseline (gate mặc định) / đối chứng gate chỉ dùng margin |
| ADR | Architecture Decision Record, ghi một quyết định quan trọng |
| Ling. Sens. | Độ nhạy điểm giữa các paraphrase của cùng một truy vấn |
| ΔmAP%, NegRecall@10 | Độ đo mức bị hard negative lừa (chẩn đoán, không chấm điểm) |
