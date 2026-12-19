# Luật cho training và dữ liệu

- PinPoint chỉ dùng để đánh giá (DR-02). Không dùng query, qrels hoặc corpus PinPoint để tạo batch train, tính loss, chọn model hay dò siêu tham số. Cho phép chạy suy luận và chấm các phương pháp đã xác định độc lập với nhãn PinPoint. Chấm điểm tách khỏi kiểm tra điều kiện nộp theo [ADR 0016](../../docs/decisions/0016-pinpoint-evaluation.md).
- Với script train hoặc loader có chế độ `for_training`, gọi `DatasetSplitGuard.assert_trainable(name, path)` trước khi đọc dữ liệu, rồi gọi `DatasetSplitGuard.assert_no_eval_overlap(name, image_ids)` sau khi nạp corpus.
- Giữ nguyên các lớp bảo vệ của `DatasetSplitGuard`, gồm token, marker, ngưỡng `MIN_OVERLAP` và `MAX_OVERLAP_RATIO`. Để `PinPointTrainingViolationError` chặn training khi phát hiện vi phạm.
- Loader chỉ đánh giá cho bộ test ẩn mới phải gọi `DatasetSplitGuard.register_eval_only(root, image_ids)` theo `PinPointEvalDataset`.
- Khi thêm dataset ngoài, xác nhận dataset công khai và license cho phép nghiên cứu học thuật. Khai báo tên, URL, license và mục đích sử dụng trong `docs/report/README.md` cùng thay đổi đó.
- Dùng CIRR `val` để chọn model và tinh chỉnh. CIRR `test1` chưa có nhãn công khai.
- Script train dùng `build_backbone(..., allow_fallback=False)`.
