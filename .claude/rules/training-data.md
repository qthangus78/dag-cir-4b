---
paths:
  - "src/training/**/*.py"
  - "src/data/**/*.py"
  - "scripts/train*.py"
  - "scripts/sweep*.py"
  - "scripts/prepare_*train*.py"
  - "scripts/pick_embed_images.py"
---

# Luật cho training và dữ liệu

- PinPoint chỉ dùng để đánh giá (DR-02). Không dùng query, qrels hoặc corpus PinPoint để tạo batch train, tính loss, chọn model hay dò siêu tham số. Cho phép chạy suy luận và chấm các phương pháp đã xác định độc lập với nhãn PinPoint. Chấm điểm tách khỏi kiểm tra điều kiện nộp theo [ADR 0018](../../docs/decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint).
- Với script train hoặc loader có chế độ `for_training`, gọi `DatasetSplitGuard.assert_trainable(name, path)` trước khi đọc dữ liệu, rồi gọi `DatasetSplitGuard.assert_no_eval_overlap(name, image_ids)` sau khi nạp corpus.
- Giữ nguyên các lớp bảo vệ của `DatasetSplitGuard`, gồm token, marker, ngưỡng `MAX_OVERLAP = 0`. Để `PinPointTrainingViolationError` chặn training khi phát hiện vi phạm.
- Loader chỉ đánh giá cho bộ test ẩn mới phải gọi `DatasetSplitGuard.register_eval_only(root, image_ids)` theo `PinPointEvalDataset`.
- Khi thêm dataset ngoài, xác nhận dataset công khai và license cho phép nghiên cứu học thuật. Khai báo tên, URL, license và mục đích sử dụng trong `docs/report/README.md` cùng thay đổi đó.
- Dùng toàn bộ 1.403 truy vấn của `data/cir/val/` (gallery 62.434 ảnh) để chọn checkpoint cho mọi mô hình được train hoặc fine-tune trong dự án. Chấm các checkpoint của cùng mô hình trên cùng gallery và cấu hình đánh giá. Khi so sánh checkpoint reranker, giữ cố định shortlist đầu vào. Ghi điểm trên 1.403 truy vấn là điểm validation dùng để chọn checkpoint. Không so điểm này với các log cũ đo trên tập nhỏ hơn, vì truy vấn và gallery khác nhau. Muốn so với model cũ thì chấm lại model đó trên cùng tập.
- Mọi mã train đọc câu, nhãn và điểm 8B qua `src/data/cir_train.py` (`data/cir/train/`). Không mở tệp nhãn khác. Nhãn mới phải được thêm vào các dòng của `data/cir/train/` trước khi dựng gói train. Xem [ADR 0031](../../docs/decisions/0031-one-train-set.md).
- Script train dùng `build_backbone(..., allow_fallback=False)`.
