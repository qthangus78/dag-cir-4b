# 0019 — LoRA V8 và nhãn train đã đối chiếu

Ngày 20/12/2026. Áp dụng cho nghiên cứu.

## Bối cảnh

V7 dùng 260 truy vấn trùng ID với Visual500. Xác suất trả lời yes trên các cặp có nhãn lệch theo hai hướng khác nhau giữa CIRR và MERIT. Chưa có đối chứng cô lập tác động của trọng số âm.

## Quyết định

Chỉ thêm một LoRA rank 32, alpha 64 ở 196 projection của decoder Stage 2. Giữ nguyên backbone và vision encoder đóng băng, khởi tạo từ Qwen gốc. Kiểm kê tensor duy nhất bằng PipelineComplianceAuditor phải khớp 3.536.942.080 + 34.865.152 = 3.571.807.232, còn 428.192.768. Từng epoch chỉ lưu trạng thái khác nhau của cùng adapter. Chỉ nạp một trạng thái tại một thời điểm.

Giữ manifest nguồn. Lọc trùng ID với val, khử trùng pixel Qwen theo query, giữ GT, bỏ xung đột MERIT khỏi loss và loại âm CIRR có soft label từ 0,5. Mỗi query có tổng trọng số dương 1. Chia đều phần bổ sung 0,6m/(m+2) cho m ảnh Qwen hoặc ảnh OACIRR bổ sung đã rà. LaSCo giữ 0,3 cho nhóm provisional. Giữ trọng số âm của V7. Chọn 0,5 cho OACIRR vì nhãn khác danh tính chưa xác nhận chắc chắn sai về ngữ nghĩa. Tính trung bình theo số âm thực tế.

## Hệ quả

Chọn checkpoint trên CIRR val 561, khóa trước khi báo cáo các tập còn lại. Không sử dụng PinPoint. Giữ `valid_for_submission: false` theo [ADR 0010](0010-offline-label-distillation.md). [Lịch và giới hạn](../experiments/2026-12-21-reranker-lora-v8.md#lịch-v8).
