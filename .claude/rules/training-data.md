---
paths:
  - "src/training/**/*.py"
  - "src/data/**/*.py"
  - "scripts/train_dag_head.py"
---

# Luật cho training và dữ liệu

- PinPoint chỉ dùng để đánh giá (DR-02). Không đường code nào được tạo batch train, loss, điểm validation dùng để chọn model, hay dò hyperparameter từ query, qrels hoặc corpus của PinPoint.
- Mọi script train hoặc loader có chế độ `for_training` mới phải:
  1. gọi `DatasetSplitGuard.assert_trainable(name, path)` **trước khi** đọc bất kỳ file nào;
  2. gọi `DatasetSplitGuard.assert_no_eval_overlap(name, image_ids)` **sau khi** nạp corpus.
- Không được nới lỏng `DatasetSplitGuard` (token, marker, ngưỡng `MIN_OVERLAP` / `MAX_OVERLAP_RATIO`), và không được bắt rồi bỏ qua `PinPointTrainingViolationError`.
- Loader chỉ-đánh-giá mới (cho bộ test ẩn khác) phải gọi `DatasetSplitGuard.register_eval_only(root, image_ids)` giống `PinPointEvalDataset`.
- Thêm dataset ngoài: xác nhận nó công khai và license cho phép dùng nghiên cứu học thuật, rồi thêm một dòng (tên, URL, license, dùng vào việc gì) vào bảng dataset ngoài trong `docs/report/README.md` **trong cùng thay đổi**.
- Dùng toàn bộ 1.212 truy vấn của `visual_1212`, gồm 152 truy vấn i-CIR, để chọn checkpoint cho mọi mô hình được train hoặc fine-tune trong dự án. Chấm các checkpoint của cùng mô hình trên cùng gallery và cấu hình đánh giá. Khi so sánh checkpoint reranker, giữ cố định shortlist đầu vào. Ghi điểm trên 1.212 truy vấn là điểm validation dùng để chọn checkpoint.
- Script train không bao giờ chạy trên backbone fallback (`build_backbone(..., allow_fallback=False)`).
