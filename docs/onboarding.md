# Bắt đầu với dự án CS419

Mỗi truy vấn gồm một hoặc nhiều ảnh tham chiếu và một câu mô tả thay đổi. Hệ thống trả tối đa 50 ID ảnh theo thứ tự liên quan. [Yêu cầu](requirements.md) · [Kiến trúc và ngân sách](team-masterplan.md#4-kiến-trúc-và-ngân-sách-tham-số) · [Nhật ký](experiments/README.md)

## Chọn cấu hình

**Pipeline phát triển trên Kaggle.** Validation chọn WeMM Query V2-D + Reranker LoRA V12-D, một lượt truy hồi với 80 ứng viên. [ADR chọn cặp](decisions/0037-wemm-v2d-v12d.md) · [ADR chọn số ứng viên](decisions/0038-second-round-v12d.md)

**Shared Qwen mặc định.** [Cấu hình truy hồi](../configs/shared_qwen_huy_phuc.yaml) mã hóa tất cả ảnh tham chiếu và câu sửa đổi bằng Qwen3-VL-Embedding-2B, lấy top 50 qua FAISS FlatIP 2.048 chiều rồi chấm và trộn điểm. Qwen3-VL-Reranker-2B dùng chung bộ mã hóa ảnh và embedding token với nhánh truy hồi. Tổng đo trực tiếp là **3.536.942.080 tham số**. Cấu hình tắt DAG head và gate, chạy hai tầng cùng tiến trình với `--phase all`. [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md)

**Shared Qwen với LoRA V10.** Biến thể này thêm adapter reranker V10, tổng 3.571.807.232 tham số. Adapter nằm ngoài Git. [YAML](../configs/shared_qwen_lora_v10.yaml) · [Hướng dẫn đặt adapter](../README.md#shared-qwen-with-lora-v10)

**Nhánh BGE-VL và DAG head.** P0/P1 tắt head để làm đối chứng. [Cấu hình huấn luyện BGE](../configs/default_4b_pipeline.yaml) bật head. Khi truy hồi nghiêm ngặt, dùng checkpoint được chỉ định và index của nhánh BGE. [Kiến trúc và ngân sách](team-masterplan.md#4-kiến-trúc-và-ngân-sách-tham-số)

## Chạy thử

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m unittest discover -s tests -v
python scripts/run_demo_check.py
```

Smoke test dùng dữ liệu demo. Pipeline dùng model thật khi weights và môi trường phù hợp, hoặc dùng model dự phòng trên CPU khi thiếu weights. Xem `model_mode` trong `outputs/demo_verification/diagnostics.json`. Để chạy model thật hoặc tái lập BGE, dùng đúng lệnh build index và retrieval của từng nhánh. [Lệnh chạy](../README.md#3-reproducing-training-indexing--codabench-submissions)

Sau khi tải PinPoint, chạy `python -m src.data.pinpoint_dataset data/pinpoint` để đăng ký ID ảnh cho bộ bảo vệ. Chỉ dùng PinPoint để đánh giá sau khi khóa cấu hình.

## Dữ liệu

| Tập | Vai trò | Đặc điểm cần nhớ |
| :--- | :--- | :--- |
| CIRR | `train` để huấn luyện, `val` để đánh giá cục bộ và đối chiếu phase Training – Public Test theo Q4 | Ảnh NLVR2. Mỗi truy vấn có **1 ảnh tham chiếu** và **1 ảnh đúng** (`target_hard`). Có nhóm 6 ảnh gần giống nhau (`img_set`) dùng làm hard negative. CIRR `test1` giữ kín nhãn. |
| [FashionIQ, M-FashionIQ và MERIT](research/external-cir-import.md) | Bổ sung cho train và đánh giá riêng | 2.891 truy vấn train gồm 500 FashionIQ, 500 M-FashionIQ và 1.891 MERIT. Đánh giá riêng trên 260 truy vấn. |
| PinPoint | Private test, **chỉ chấm**, cấm train | 7.635 truy vấn và 109.600 ID ảnh trong gói phase, [109.598 ảnh đã lập index](experiments/2026-12-15-cirr-condition-compare.md#chấm-toàn-câu-trên-pinpoint) trong lượt ngày 15/12. Theo slide, trung bình **9,1 ảnh đúng** và **32,8 hard negative** mỗi truy vấn, **13,4% truy vấn nhiều ảnh**, **16,7% dạng câu hỏi**, 6 paraphrase mỗi truy vấn. |

Khi huấn luyện, chọn manifest theo phương pháp. Bản nhãn phát hành cho head BGE có 31.116 truy vấn. Các lượt LoRA dùng bản đóng gói riêng, với lịch lấy mẫu và nguồn nhãn ghi trong manifest của từng phiên. [Đối chiếu các bản train](research/external-cir-import.md#bản-đóng-gói-cho-lora)

**Rà nhãn offline.** S1, reranker 8B và bộ chấm 32B phục vụ tạo và rà nhãn ngoại tuyến theo ADR 0015. Bản xuất nghiên cứu giữ `train_eligible: false` và `valid_for_submission: false`. ADR 0010 mô tả cách đưa nhãn dương cuối vào bản train distillation. Xem [quy trình CIRR](research/cir-labeling-kaggle.md) và [quy trình tập ngoài](experiments/2026-12-14-external-cir.md).

## Luồng truy hồi

**Đường chạy mặc định.** `QueryNormalizer` chuẩn hóa câu. Retriever Qwen mã hóa danh sách ảnh theo thứ tự cùng nội dung sửa đổi. FAISS lấy tối đa 50 ứng viên. Verifier chấm tổng thể, hoặc chấm theo điều kiện khi bộ tách xác định được vai trò ảnh tường minh. Bước fusion dùng trọng số reranker 0,8 rồi xuất thứ tự ID ảnh. [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md) · [ADR 0012](decisions/0012-clause-condition-splitter.md)

Khi tái lập BGE theo từng pha, `stage1` lưu ứng viên trong `stage1.jsonl`, `rerank` lưu điểm theo phần trong `rerank_scores.<shard>.jsonl` và `fuse` xếp hạng từ cache. Kiểm tra cấu hình, backbone và dấu vết của lượt chạy trước khi dùng lại cache.

## Bản đồ code

| Module | Thành phần chính | Điều cần hiểu |
| :--- | :--- | :--- |
| [schemas.py](../src/data/schemas.py) | `CIRQuery`, `CorpusItem`, `QueryPrediction`, `RelevanceJudgment`, `DatasetSplitGuard` | `CIRQuery.reference_ids` là list: hỗ trợ 1..N ảnh từ gốc |
| [query_normalizer.py](../src/data/query_normalizer.py) | `QueryNormalizer` | Regex tiếng Anh + một ít tiếng Việt. Chỉ thử regex tiền tố khớp đầu tiên |
| [cirr_dataset.py](../src/data/cirr_dataset.py) | `CIRRDataset` | CIRR dùng `target_hard` làm ảnh đúng, bỏ `target_soft ≥ 0.5` khỏi các nhãn âm. Tập ghép đọc danh sách ảnh đúng và đường dẫn nhiều ảnh tham chiếu từ manifest. |
| [shared_qwen.py](../src/models/shared_qwen.py) | `QwenEmbeddingBackbone` | Mã hóa chung ảnh tham chiếu và câu, kiểm tra trọng số dùng chung và chữ ký của index. |
| [pinpoint_dataset.py](../src/data/pinpoint_dataset.py) | `PinPointEvalDataset` | Đọc bản chính thức (`.parquet` + `index_signatures.txt`). Paraphrase trùng `query_id` bị thêm hậu tố `_p<n>`. `base_query_id` = cặp ảnh tham chiếu. Tự đăng ký eval-only khi nạp |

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
| [train_dag_head.py](../scripts/train_dag_head.py) | Cache feature một lần, train head, chọn epoch trên CIRR val | Giữ thứ tự nhiều ảnh thật. Chỉ thêm ảnh nhiễu cho truy vấn một ảnh theo xác suất cấu hình. |
| [run_demo_check.py](../scripts/run_demo_check.py) | Bộ ảnh tổng hợp 22 ảnh, 4 truy vấn | Smoke test trên CPU |
| [app/server.py](../app/server.py) | FastAPI "ComposeSearch Studio" | Dùng `shared_qwen_huy_phuc.yaml` và cho phép fallback |

## Kiểm tra trước khi báo cáo

| Rủi ro | Cơ chế | Ở đâu |
| :--- | :--- | :--- |
| Train trên PinPoint (DR-02) | Guard 3 lớp: (1) token "pinpoint" trong tên/đường dẫn đã resolve; (2) file `.cs419_eval_only` trong thư mục; (3) registry hash ID ảnh trong `.cs419/`. Lớp 2–3 chỉ hiệu lực **sau khi** đã chạy `python -m src.data.pinpoint_dataset data/pinpoint` | `DatasetSplitGuard` |
| Tune trên nhãn PinPoint (DR-02) | `--score-full-pool` và `fuse --shard` bị từ chối với PinPoint. Chỉ dùng điểm để báo cáo. Xem [ADR 0018](decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint). | `run_retrieval.py`, `score_pinpoint.py` |
| Vượt 4B (CR-03) | Auditor ném lỗi khi tổng vượt trần | `PipelineComplianceAuditor` |
| Dùng API đóng (CR-02) | Kiểm tra `sys.modules` | như trên |
| Nộp kết quả từ model dự phòng (CR-06) | Script mặc định nghiêm ngặt, ném `FallbackModelError`. Với `--allow-fallback`, zip bị đổi tên `*.FALLBACK_DO_NOT_SUBMIT.zip`. Export tập con thì thành `*.SUBSET_DO_NOT_SUBMIT.zip` | `cir_pipeline.py`, `run_retrieval.py` |
| Cache trộn lẫn cấu hình (CR-06) | Fingerprint config, sha256 của `stage1.jsonl`, sha256 + số byte của file điểm, cờ `fallback` trên từng dòng, từ chối file "mồ côi" | `stages.py`, `run_retrieval.py` |
| Index khác backbone | Index ghi `backbone_model`, nạp sai thì báo lỗi | `load_gallery_index` |
| Không tái lập được (RR-10) | Diagnostics lưu đường dẫn, SHA-256 và nội dung YAML trong `run_config` | `_load_run` |

Xem [quy trình rà luật trong AGENTS.md](../AGENTS.md) để chọn rule theo phạm vi sửa, chạy `compliance-auditor` và kiểm tra trước khi nộp.

### Đọc kết quả

| Độ đo | Công thức | Ghi chú |
| :--- | :--- | :--- |
| `AP@K` | `Σ_{k≤K} P@k · rel(k) / min(K, n_pos)` | `n_pos` là số ảnh đúng. Slide 7 xác nhận mẫu số mặc định trong [Q3](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) |
| `Recall@K` | `số ảnh đúng trong top K / n_pos` | Với CIRR (1 ảnh đúng), Recall@K = HitRate@K |
| `NegRecall@10` | `số ảnh âm khó trong top 10 / min(n_neg, 10)` | `n_neg` là số ảnh âm khó. Truy vấn không có âm khó nhận 0. Càng thấp càng tốt |
| `ΔmAP%` | `100 × (mAP@10_không_neg − mAP@10) / mAP@10` | Mức bị hard negative lừa |
| `Ling_Sens` | trung bình (max − min) AP@10 giữa các paraphrase | Độ nhạy với cách diễn đạt |
| `Overall_Score` | trung bình điều hòa của mAP và Recall sau khi áp dụng trọng số theo K | Điểm tổng theo Slide 7 |

Dùng [750 truy vấn CIRR val đã rà ứng viên](experiments/2026-12-13-cirr-val-hard-300.md) để xem ảnh đích rơi khỏi shortlist hay bị hạ hạng sau khi chấm lại. Trong đó 300 truy vấn được chọn theo lỗi của hai baseline. Dùng `target_hard` cho điểm chuẩn toàn tập và ghi riêng phép đo trên nhãn bổ sung đã xác nhận.

Đối với nhiều ảnh tham chiếu, báo Recall@50 của Stage 1 theo số ảnh tham chiếu trước khi phân tích reranker. Dùng cùng shortlist khi so các checkpoint reranker. [Chẩn đoán Stage 1](experiments/2026-12-19-reranker-lora-v7.md#qwen-embedding-trên-pinpoint)

- **Training – Public Test.** Phase này khớp CIRR `val` theo Q4. Dùng `queries.csv` và `images.csv` của phase để kiểm tra ID. [Đặc tả phase](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) · [Preflight](../README.md#local-export-preflight)
- **Private Test.** Chọn checkpoint trên CIRR, kiểm tra YAML, checkpoint, đủ truy vấn và gallery, rồi đối chiếu quy cách đóng gói còn mở ở Q1. Nhóm trưởng ghi lại mỗi lần nộp thật. [Shared Qwen trên Kaggle](../README.md#pinpoint-on-rtx-pro-6000) · [Nhật ký nộp](submissions/log.md)
- **Báo cáo.** Tách điểm cục bộ khỏi điểm Codabench và tách chi phí indexing khỏi độ trễ truy vấn. Đối chiếu manifest huấn luyện trước khi khai báo nguồn dữ liệu. [Checklist](report/README.md)
