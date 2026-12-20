# 0007. Giữ Source-ID Top 8 với một lượt chấm trực tiếp

- **Trạng thái** Đã chọn cho đợt gán nhãn offline CIRR train.
- **Ngày** 2026-12-11.
- **Yêu cầu liên quan** DR-02, CR-01, CR-02, CR-03, Q5 và Q7.

## Bối cảnh

Các lượt chấm đã thử graph dựng sẵn, graph sinh khi cần, checklist theo query và chấm theo ID nguồn. Lượt Source-ID Direct là bản 32B được đưa lên Kaggle sau cùng trong đợt này. Lô Thắng 01 ghi 455/960 phản hồi qua bộ kiểm lượt đầu và 957/960 cặp có phán quyết sau lượt trực tiếp. Các số này đo độ hợp lệ và độ phủ. [Lịch sử thử nghiệm](../experiments/2026-12-06-cir-labeling-pilots.md) · [Kết quả lô](../experiments/2026-12-11-cirr-candidate-judge-sources-top8-direct.md)

## Quyết định

Giữ một entry point đóng gói Source-ID Top 8 với Qwen3-VL 32B Instruct BF16, Transformers, batch 8 và giới hạn ảnh 672 px. Lượt đầu dùng trích đoạn đã khóa và ID nguồn. Lượt trực tiếp chạy một lần cho từng cặp có phản hồi lỗi hoặc chưa quyết định. Lượt Direct thay cho [pilot sinh graph khi chấm](../experiments/2026-12-06-cir-labeling-pilots.md#32b-shared-graph-v4). Builder dùng lại shortlist 6+2 và ZIP pilot v4 đã xác minh, trong đó có trích đoạn graph dùng cho năm query. [ADR shortlist](0005-cirr-s1-offline-review.md)

## Hệ quả

Giữ bundle gốc để tiếp tục bằng checkpoint đúng `run_id`. Nội dung module của bundle build mới tạo dấu vân tay mới. Mô hình đếm được 33.357.390.064 tham số, chỉ dùng cho gán nhãn nghiên cứu offline. Dữ liệu đầu ra giữ `train_eligible: false` và `valid_for_submission: false`. [Runbook](../research/cir-labeling-kaggle.md) · [Q5 và Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)
