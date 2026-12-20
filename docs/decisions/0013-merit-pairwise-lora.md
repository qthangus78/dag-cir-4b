# 0013. LoRA cho verifier holistic trên MERIT

- **Trạng thái** Chấp nhận để nghiên cứu ngày 18/12/2026. [Lượt một epoch](../experiments/2026-12-19-merit-pairwise-lora.md) chưa cải thiện tỷ lệ xếp đúng cặp. [So sánh ba epoch](../experiments/2026-12-19-merit-three-losses.md) ghi nhận Pairwise epoch 3 đạt 75,22% trên dev nội bộ.
- **Yêu cầu** DR-02, DR-04, CR-01 đến CR-06.

## Quyết định

Dùng riêng verifier của [Shared Qwen](0008-shared-qwen-retrieval-verifier.md) và giữ nguyên mẫu hội thoại, thứ tự ảnh, độ phân giải và phép chiếu logit yes trừ no. Chỉ học LoRA trên q_proj và v_proj của attention trong decoder ngôn ngữ. Đóng băng toàn bộ trọng số gốc, kể cả thị giác, embedding và đầu ra. Không tải retriever khi train.

Mỗi epoch lấy ngẫu nhiên một cặp cho từng truy vấn. Ảnh dương lấy từ `target_hard`, ảnh âm từ `hard_negative_ids`. Tối thiểu hóa `softplus(logit_âm - logit_dương)` trước sigmoid. Không đưa các ảnh dương bổ sung của teacher vào lấy mẫu. Việc sàng lọc âm trong bản ghép có thể đã dùng nhãn teacher theo [ADR 0010](0010-offline-label-distillation.md). Không dùng các ảnh khác làm âm.

Dùng gói ngày 18/12 với hai ảnh tham chiếu, chỉ lấy các hàng MERIT đủ nhãn và được phép train. Giữ cả nhánh MERIT mở rộng từ test công khai như [quy trình ghép](../research/external-cir-import.md). Dành một phần làm dev chẩn đoán. Gom các truy vấn có chung SHA-256 tệp ảnh vào cùng một phía, kể cả quan hệ bắc cầu. Không phát hiện được ảnh trùng nội dung nhưng mã hóa lại bằng phép so SHA-256 tệp.

## Đánh giá và giới hạn

So sánh tắt và bật adapter trên toàn bộ tích Descartes dương × âm của từng truy vấn dev. Tính trung bình trong từng truy vấn trước rồi trung bình các truy vấn, với thắng tính 1, hòa 0,5 và thua 0. Đây là kiểm tra xếp cặp. Chưa thể kết luận về mAP@10, khả năng hiệu chỉnh xác suất khi trộn điểm hoặc tác động của tỷ lệ CIRR. Cần đối chứng cùng shortlist trên CIRR val cho các kết luận về truy hồi.

Auditor đếm trực tiếp verifier và adapter, cộng dự phòng decoder riêng của Stage 1 theo [ngân sách](../team-masterplan.md). Không thay đổi pipeline nộp, không đọc PinPoint và mọi artifact của CLI có `valid_for_submission: false`. Lưu bộ chia, cấu hình và mã băm adapter để chặn đánh giá lại khi có thay đổi. Xem [kiểm tra đầu vào](../experiments/2026-12-18-merit-lora-preflight.md).
