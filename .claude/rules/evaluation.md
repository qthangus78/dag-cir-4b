---
paths:
  - "src/evaluation/**/*.py"
  - "tests/**/*.py"
---

# Luật cho đánh giá và profiling

- Độ đo chính thức: mAP@K và Recall@K với K ∈ {1, 5, 10, 25, 50} (EV-04). `NegRecall@10` và `Ling. Sens.` là độ đo chẩn đoán của bài báo PinPoint, dùng cho báo cáo, không dùng để chấm.
- Mẫu số của mAP@K (`min(K, |positives|)` hay `|positives|`) chưa được xác nhận (§11 Q3). Giữ nó cấu hình được, và đừng âm thầm đổi hành vi hiện tại.
- Báo cáo phải nêu:
  - RAM/VRAM đỉnh;
  - độ trễ trung bình (và P95) mỗi truy vấn;
  - phần cứng và thiết lập khi đo;
  - chi phí indexing offline, báo cáo **tách riêng** (RR-05, RR-06).

  Thay đổi `SystemProfiler` phải giữ đủ các trường này.
- Mọi thay đổi metric cần có unit test với giá trị tính tay trong `tests/`.
- Test không được ghi vào registry thật trong repo: đặt biến môi trường `CS419_EVAL_REGISTRY` trỏ tới thư mục tạm (xem `setUp` trong `tests/test_pipeline_and_metrics.py`).
