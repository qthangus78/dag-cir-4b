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
| [0016](0016-pinpoint-evaluation.md) | Chấm phương pháp đã chọn độc lập với nhãn PinPoint. Kiểm tra điều kiện nộp riêng. | Đang áp dụng |
| [0017](0017-huy-a9-lora-v7-cache.md) | Ghép Huy A9 với LoRA V7, kiểm kê tham số và xác minh cache verifier. | Nghiên cứu LoRA |
| [0018](0018-yaml-submission-trace.md) | Truy vết lượt xuất mới bằng YAML đã nạp. Git là thông tin bổ sung. | Đang áp dụng |

Xem [hướng dẫn gán nhãn CIRR](../research/cir-labeling-kaggle.md) để chạy lại quy trình ngoại tuyến. Quy cách Public Test và công thức điểm nằm trong [đặc tả yêu cầu](../requirements.md). Chi tiết của [pilot graph](../experiments/2026-12-06-cir-labeling-pilots.md#32b-shared-graph-v4) và [lượt nghiên cứu LoRA v5](../experiments/2026-12-18-pinpoint-lora-v5.md) nằm trong nhật ký tương ứng.

## Thêm ADR

Ghi quyết định quan trọng theo cấu trúc bối cảnh, quyết định và hệ quả trong [mẫu ADR](0000-template.md). Khi thay đổi một quyết định, tạo ADR mới và cập nhật trạng thái của ADR cũ để dẫn tới quyết định thay thế. Nhật ký thí nghiệm lưu lệnh, kết quả và thông tin về từng lượt chạy.
