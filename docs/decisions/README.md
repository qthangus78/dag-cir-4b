# Architecture Decision Records (ADR)

| ADR | Quyết định | Phạm vi |
| :--- | :--- | :--- |
| [0001](0001-two-stage-model-stack.md) | Thiết kế hai tầng với BGE, DAG head và Qwen reranker. | Nhánh BGE |
| [0002](0002-strict-mode-and-eval-guard.md) | Chế độ nghiêm ngặt cho model fallback và guard PinPoint ba lớp. | Đang áp dụng |
| [0003](0003-model-integration-and-training-fixes.md) | Sửa lỗi tích hợp, đồng bộ train với inference và kiểm chứng trên GPU. | Nhánh BGE |
| [0005](0005-cirr-s1-offline-review.md) | Chọn shortlist CIRR bằng S1 và Qwen8B. | Gán nhãn ngoại tuyến |
| [0007](0007-cirr-source-id-top8-direct.md) | Chấm shortlist CIRR bằng Source-ID Top 8. | Gán nhãn ngoại tuyến |
| [0008](0008-shared-qwen-retrieval-verifier.md) | Shared Qwen dùng chung trọng số, tổng 3.536.942.080 tham số. | Mặc định cho truy hồi và demo |
| [0010](0010-offline-label-distillation.md) | Lấy nhãn dương cuối của teacher vào bản distillation. | Nghiên cứu ngoại tuyến |
| [0012](0012-clause-condition-splitter.md) | Giữ `explicit-image-roles-v1`. Bộ tách theo mệnh đề có mAP@10 thấp hơn 0,27 điểm phần trăm trên [CIRR val](../experiments/2026-12-15-cirr-condition-compare.md). | Mặc định cho verifier |
| [0013](0013-reranker-lora.md) | Thiết kế và ngân sách adapter LoRA cho decoder của reranker. | Nghiên cứu LoRA |
| [0015](0015-offline-labeling-approval.md) | Phạm vi TA xác nhận cho việc gán nhãn train ngoại tuyến bằng mô hình lớn. | Đang áp dụng |
| [0016](0016-pinpoint-evaluation.md) | Chỉ chấm PinPoint cho phương pháp đã chốt, không dùng PinPoint để chọn model hay dò tham số. | Đang áp dụng |
| [0017](0017-huy-a9-lora-v7-cache.md) | Ghép Huy A9 với LoRA V7, kiểm kê tham số và xác minh cache verifier. | Nghiên cứu LoRA |
| [0018](0018-yaml-submission-trace.md) | Truy vết lượt xuất mới bằng YAML đã nạp. Git là thông tin bổ sung. | Đang áp dụng |
| [0019](0019-reranker-lora-v8.md) | LoRA rank 32, lọc nhãn và lịch train V8 có OACIRR. | Nghiên cứu |
| [0021](0021-core2b-ap10.md) | Dùng CORE 2B và trọng số thay đổi AP@10 cho loss xếp hạng. | Nghiên cứu LoRA |
| [0023](0023-reranker-lora-v10.md) | LoRA V10 học thứ tự từ danh sách top 20 của Qwen 8B trên reranker gốc. Hòa với CORE epoch 2 trên [Visual 1.212](../experiments/2026-12-24-reranker-lora-v10.md). | Đã chạy, được chọn trong ADR 0024 |
| [0024](0024-choose-lora-v10.md) | Chọn LoRA V10 chạy một lượt, không ghép thêm V9-C. Ưu tiên nhóm câu ngoài CIRR, khác quy tắc chọn ở ADR 0023. | Giữ V10 ở Stage 2 theo ADR 0027 |
| [0025](0025-embed-train-data.md) | Dữ liệu train cho embedder Stage 1: câu mới do Claude viết lại, chọn ảnh sai khó theo điểm Qwen 8B. | Đề xuất, chờ TA xác nhận nguồn câu |
| [0026](0026-rerank-100-candidates.md) | Cho V10 chấm 100 ứng viên thay vì 50. Không thêm tham số, Stage 2 chậm khoảng gấp đôi. | Đề xuất, [đã chạy đủ 7.635 câu](../experiments/2026-12-26-pinpoint-v10-d100.md) |
| [0027](0027-wemm-v10.md) | WeMM lấy 100 ứng viên, V10 chấm lại và trộn điểm. | Pipeline chính, chờ xác nhận cách tính 4B |
| [0028](0028-reranker-lora-v11.md) | LoRA V11 học danh sách 32 ảnh của Qwen 8B trên 9.749 câu, bỏ ký hiệu `[REFn]`. | Đã duyệt để train, chưa có kết quả |

Xem [hướng dẫn gán nhãn CIRR](../research/cir-labeling-kaggle.md) để chạy lại quy trình ngoại tuyến. Quy cách Public Test và công thức điểm nằm trong [đặc tả yêu cầu](../requirements.md). Chi tiết của [pilot graph](../experiments/2026-12-06-cir-labeling-pilots.md#32b-shared-graph-v4) và lượt nghiên cứu LoRA v5 nằm trong nhật ký tương ứng.

ADR 0020 và 0022 về head đối chiếu ảnh đã gỡ ngày 24/12/2026 khi nhóm dừng hướng này. Trên Visual 1.212, Overall với head chênh −0,0007 so với V8 và +0,0012 so với CORE. Không dùng lại hai số ADR này. [Số đo](../experiments/README.md#hướng-đã-dừng-log-đã-gỡ-ngày-24122026)

## Thêm ADR

Ghi quyết định quan trọng theo cấu trúc bối cảnh, quyết định và hệ quả trong [mẫu ADR](0000-template.md). Khi thay đổi một quyết định, tạo ADR mới và cập nhật trạng thái của ADR cũ để dẫn tới quyết định thay thế. Nhật ký thí nghiệm lưu lệnh, kết quả và thông tin về từng lượt chạy.
