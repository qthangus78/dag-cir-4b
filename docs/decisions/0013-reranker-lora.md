# 0013. LoRA cho decoder của reranker Shared Qwen

- **Trạng thái** Phiên nghiên cứu ngoại tuyến. Phần chờ xác nhận về nhãn được thay thế bởi [ADR 0015](0015-offline-labeling-approval.md).
- **Ngày** 17/12/2026
- **Yêu cầu liên quan** CR-01–06, DR-02, DR-04, Q5, Q7

## Bối cảnh

[Kế hoạch ban đầu](../research/2026-12-17-kaggle-reranker-lora.md) dự trù chín giờ GPU. Nhóm rút trần xuống bảy giờ, gồm khởi tạo, đánh giá và lưu kết quả. Bộ lấy mẫu có 45.000 lượt cho 31.245 ID riêng biệt.

## Quyết định

Dùng lần xuất hiện đầu tiên của mỗi ID theo thứ tự ba file, giữ nguyên nhãn của lượt đó rồi xáo trộn với seed 42. Một lượt qua 31.245 câu chia thành ba phần bằng nhau, mỗi phần chốt một checkpoint. Lịch mới giảm số lần gặp câu nhiều ảnh và câu nhiều đích. Không diễn giải kết quả như thí nghiệm ba epoch với phân phối cũ.

Giữ trọng số dùng chung theo [ADR 0008](0008-shared-qwen-retrieval-verifier.md). Chỉ gắn adapter hạng 16 vào bảy projection của mỗi lớp decoder kiểm chứng. Kiểm kê phần gốc trước khi gắn, sau đó đăng ký riêng các tham số LoRA FP32 và đối chiếu với tập tham số duy nhất của hai nhánh. Trần vẫn là 4 tỷ.

## Hệ quả

Dự kiến tăng 17.432.576 tham số lên 3.554.374.656. Ghi số đo thực vào manifest phiên GPU. Chọn adapter bằng điểm fusion trên 561 câu CIRR tune. Các câu này cũng có trong lần đánh giá đầy đủ. MERIT, FashionIQ và M-FashionIQ chỉ dùng để chẩn đoán riêng. Nhãn theo [ADR 0010](0010-offline-label-distillation.md). Phiên huấn luyện này giữ `valid_for_submission: false`. Các lượt suy luận PinPoint mới dùng adapter đã chọn tuân theo [ADR 0016](0016-pinpoint-evaluation.md).
