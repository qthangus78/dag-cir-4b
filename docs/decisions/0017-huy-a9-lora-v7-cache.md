# 0017. Ghép truy hồi Huy A9 với verifier LoRA V7

Ngày 19/12/2026. Phạm vi nghiên cứu PinPoint, theo [ADR 0016](0016-pinpoint-evaluation.md).

## Bối cảnh

Huy công bố bộ truy hồi A9 đã train trên CIRR tại commit `87c78ad`. Đợt PinPoint V7 đã lưu xác suất `p_yes` của verifier cho 381.750 cặp truy vấn–ứng viên. Thay Stage 1 có thể đưa ảnh mới vào top 50 và đổi điểm truy hồi của cả những ảnh đã có.

## Quyết định

- Dùng adapter query A9 E4 và E2 trên Qwen3-VL-Embedding-2B. Kho ảnh dùng encoder gốc. Lấy top 100 cho từng epoch, loại ảnh tham chiếu, dùng RRF trọng số 2:1 của Huy để lấy 50 ứng viên. Giữ toàn bộ ảnh tham chiếu trong mỗi truy vấn nhiều ảnh và dùng BF16 để khớp index nền PinPoint.
- Dùng verifier LoRA V7 bước 936, giữ cấu hình trộn của Shared Qwen. Sau khi xác minh nguồn, mã băm, query, ảnh tham chiếu và câu chuẩn hóa, dùng lại `p_yes` theo cặp ID truy vấn và ID ảnh. GPU chỉ chấm cặp thiếu điểm. Lưu và trộn cả điểm mới và điểm cũ ở độ chính xác sáu chữ số thập phân. Tính lại fusion trên Stage 1 A9.
- Giữ model ảnh và embedding token dùng chung theo [ADR 0008](0008-shared-qwen-retrieval-verifier.md). Kiểm kê cả hai bộ adapter A9, kể cả khi chúng được nạp lần lượt.

| Thành phần | Tham số |
| --- | ---: |
| Shared Qwen gốc | 3.536.942.080 |
| LoRA V7 | 17.432.576 |
| A9 E4 và E2 | 6.422.528 |
| **Tổng** | **3.560.797.184** |

## Hệ quả

Từ ngày 20/12, lượt mới chạy đủ có thể xuất ZIP theo [ADR 0018](0018-yaml-submission-trace.md). Đoạn dưới mô tả lượt ngày 19/12.

PinPoint chỉ được chấm sau khi đã tạo xếp hạng đầy đủ. Cache chỉ chứa đầu ra verifier đã đóng băng. Notebook ghi `valid_for_submission: false`, số cặp dùng lại, số cặp chấm mới, thời gian truy hồi và thời gian verifier riêng. Bản xuất phục vụ nghiên cứu trên cây mã có thay đổi, theo [log thí nghiệm](../experiments/2026-12-19-pinpoint-huy-a9-lora-v7.md).
