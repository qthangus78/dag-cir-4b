# Architecture Decision Records (ADR)

Cấu hình phát triển chính trên Kaggle là WeMM Query V2-D + Reranker LoRA V12-D. Validation chọn một lượt truy hồi và chấm lại 80 ảnh. Tổng cộng 3.987.925.824 tham số khi suy luận, gồm cả mô hình dựng chỉ mục. Nguồn câu, nhãn train do AI hỗ trợ vẫn chờ TA xác nhận trước khi nộp. [ADR chọn cặp](0037-wemm-v2d-v12d.md) · [ADR chọn số ứng viên](0038-second-round-v12d.md)

| ADR | Quyết định | Phạm vi |
| :--- | :--- | :--- |
| [0001](0001-two-stage-model-stack.md) | Thiết kế hai tầng với BGE, DAG head và Qwen reranker. | Nhánh BGE |
| [0002](0002-strict-mode-and-eval-guard.md) | Chế độ nghiêm ngặt cho model fallback và guard PinPoint ba lớp. | Đang áp dụng |
| [0003](0003-model-integration-and-training-fixes.md) | Sửa lỗi tích hợp, đồng bộ train với inference và kiểm chứng trên GPU. | Nhánh BGE |
| [0005](0005-cirr-s1-offline-review.md) | Chọn shortlist CIRR bằng S1 và Qwen8B. | Gán nhãn ngoại tuyến |
| [0007](0007-cirr-source-id-top8-direct.md) | Chấm shortlist CIRR bằng Source-ID Top 8. | Gán nhãn ngoại tuyến |
| [0008](0008-shared-qwen-retrieval-verifier.md) | Shared Qwen dùng chung trọng số, tổng 3.536.942.080 tham số. | Mặc định cho truy hồi và demo |
| [0010](0010-offline-label-distillation.md) | Lấy nhãn dương cuối của Qwen 32B vào bản distillation. | Bản distillation trước tập train chung |
| [0012](0012-clause-condition-splitter.md) | Giữ `explicit-image-roles-v1`. Bộ tách theo mệnh đề có mAP@10 thấp hơn 0,27 điểm phần trăm trên [CIRR val](../experiments/2026-12-15-cirr-condition-compare.md). | Mặc định cho verifier |
| [0013](0013-reranker-lora.md) | LoRA rank 16 trên decoder Shared Qwen, lịch train và ngân sách tham số của đợt đầu. | Đối chứng LoRA đời đầu |
| [0015](0015-offline-labeling-approval.md) | Phạm vi TA xác nhận cho việc gán nhãn train ngoại tuyến bằng mô hình lớn. | Đang áp dụng |
| [0017](0017-huy-a9-lora-v7-cache.md) | Ghép Huy A9 với LoRA V7, kiểm kê tham số và xác minh cache verifier. | Nghiên cứu LoRA |
| [0018](0018-yaml-submission-trace.md) | Truy vết lượt xuất mới bằng YAML đã nạp. Git là thông tin bổ sung. | Đang áp dụng |
| [0019](0019-reranker-lora-v8.md) | LoRA rank 32, lọc nhãn và lịch train V8 có OACIRR. | Nghiên cứu |
| [0021](0021-core2b-ap10.md) | Dùng CORE 2B và trọng số thay đổi AP@10 cho loss xếp hạng. | Nghiên cứu LoRA |
| [0023](0023-reranker-lora-v10.md) | LoRA V10 học thứ tự từ danh sách top 20 của Qwen 8B trên reranker gốc. Hòa với CORE epoch 2 trên [Visual 1.212](../experiments/2026-12-24-reranker-lora-v10.md). | Đã chạy, được chọn trong ADR 0024 |
| [0024](0024-choose-lora-v10.md) | Chọn LoRA V10 chạy một lượt, không ghép thêm V9-C. Ưu tiên nhóm câu ngoài CIRR, khác quy tắc chọn ở ADR 0023. | Nhánh Shared Qwen + V10 và mốc đối chứng WeMM + V10 |
| [0025](0025-embed-train-data.md) | Dữ liệu thử nghiệm embedder và nguồn các ngưỡng lọc theo điểm Qwen 8B. | Tái lập dữ liệu cũ; tập train hiện dùng ADR 0031 |
| [0026](0026-rerank-100-candidates.md) | Đối chứng V10 chấm 50 và 100 ứng viên, gồm điểm và độ trễ. | Mốc D100; pipeline phát triển chọn 80 ảnh theo ADR 0038 |
| [0027](0027-wemm-v10.md) | WeMM lấy 100 ứng viên, V10 chấm lại và trộn điểm. | Mốc đối chứng trước V2-D + V12-D |
| [0028](0028-reranker-lora-v11.md) | Đối chứng V11 và hai lần sửa gói dữ liệu V11-B, V11-C. | V2-D và V12-D dùng V11-C |
| [0031](0031-one-train-set.md) | Một tập train chung, nguồn nhãn dương và âm 32B, điểm 8B và nguồn câu viết lại. | Đang áp dụng |
| [0037](0037-wemm-v2d-v12d.md) | Cách train LoRA truy vấn V2-D, cân nhãn reranker V12-D và chọn cặp trên val. | Pipeline phát triển chính |
| [0038](0038-second-round-v12d.md) | V2-D + V12-D: thử chấm 70 hoặc 80 ảnh thay vì 100, và tìm hai lần với 50 + 20 ảnh. | Val chọn một lượt với 80 ảnh |

Xem [hướng dẫn gán nhãn CIRR](../research/cir-labeling-kaggle.md) để chạy lại quy trình ngoại tuyến. Quy cách Public Test và công thức điểm nằm trong [đặc tả yêu cầu](../requirements.md).

Tra [nguồn nhãn Qwen 32B](0031-one-train-set.md#nhãn-qwen-32b) và [nguồn câu MERIT theo từng lô](0031-one-train-set.md#nguồn-câu-viết-lại) tại ADR 0031. [ADR 0015](0015-offline-labeling-approval.md) ghi phạm vi TA đã xác nhận.

Các lượt [WeMM V1 với V10](../experiments/2026-12-28-wemm-query-lora.md), [V2-B](../experiments/2026-12-28-wemm-query-v2.md#v2-b) và [V2-C](../experiments/2026-12-28-wemm-query-v2.md#v2-c) nằm trong nhật ký thí nghiệm. Các số ADR 0029, 0030 và 0032–0036 đã gộp, không dùng lại.

ADR 0020 và 0022 về head đối chiếu ảnh đã gỡ ngày 24/12/2026 khi nhóm dừng hướng này. Trên Visual 1.212, Overall với head chênh −0,0007 so với V8 và +0,0012 so với CORE. Không dùng lại hai số ADR này. [Số đo](../experiments/README.md#các-nhật-ký-đã-gỡ-ngày-24122026)

## Thêm ADR

Ghi quyết định quan trọng theo cấu trúc bối cảnh, quyết định và hệ quả trong [mẫu ADR](0000-template.md). Khi thay đổi một quyết định, tạo ADR mới và cập nhật trạng thái của ADR cũ để dẫn tới quyết định thay thế. Nhật ký thí nghiệm lưu lệnh, kết quả và thông tin về từng lượt chạy.
