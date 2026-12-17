# 0006. Sinh graph bổ sung bằng Qwen3-VL 32B đã nạp

- **Trạng thái** Bị thay thế bởi [0007](0007-cirr-source-id-top8-direct.md).
- **Ngày** 2026-12-10.
- **Yêu cầu liên quan** DR-02, CR-01, CR-02, CR-03, Q5 và Q7.

## Bối cảnh

Pilot v1 dựng graph bằng Qwen3-14B trước khi chạy Qwen3-VL 32B. Lượt chấm chính chỉ cần cặp ảnh và câu modification. Graph phục vụ việc chọn câu hỏi cho lượt kiểm khi bộ rà phát hiện chi tiết có thể bị bỏ sót. [Pilot chấm ứng viên](../experiments/2026-12-06-cir-labeling-pilots.md#32b-pilot-chấm-cặp)

## Quyết định

Khóa cohort và chạy lượt chính trước. Dùng chính engine Qwen3-VL 32B đang chạy để sinh graph từ câu modification nguyên văn khi một query có cặp được chọn vào lượt kiểm graph. Mỗi query có một kết quả graph cuối với checkpoint từng pha. Dùng lại prompt, bộ kiểm v4 và phục hồi JSON của nhánh B 14B. Chỉ dùng graph đã được bộ kiểm duyệt để chọn câu hỏi ghép cặp trên ảnh. [Cấu hình chốt 14B](../experiments/2026-12-06-cir-labeling-pilots.md#graph-v4-8b-9b-và-14b)

## Hệ quả

Notebook chỉ nạp một model Qwen và ghi thời gian sinh graph riêng. Graph 32B cần đo lại độ phủ và chất lượng trên CIRR. Artifact thuộc pilot rà offline với `train_eligible: false` và `valid_for_submission: false`. Ngân sách dự thi áp dụng cho [pipeline hai tầng](../team-masterplan.md#4-kiến-trúc-và-ngân-sách-tham-số).
