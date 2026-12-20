---
paths:
  - "src/submission/**/*.py"
  - "scripts/run_retrieval.py"
---

# Luật cho submission

- Output mỗi truy vấn: 1 ≤ K ≤ 50 ID ảnh không trùng nhau, xếp giảm dần theo độ liên quan (FR-02, FR-03). `validate_predictions` phải tiếp tục kiểm tra điều này.
- Inference hoàn toàn tự động (CR-04, CR-05): không `input()`, không ghi đè theo từng truy vấn, không sửa tay file kết quả.
- `run_retrieval.py` mặc định chạy nghiêm ngặt. Khi chạy với `--allow-fallback`, zip phải mang hậu tố `.FALLBACK_DO_NOT_SUBMIT.zip`. Không được bỏ cơ chế này.
- Định dạng Codabench chính thức chưa được xác nhận (§11 Q1). Đừng đổi schema output theo phỏng đoán. Hãy hỏi người dùng định dạng trên trang cuộc thi Codabench.
- Mỗi lần nộp thật đều ghi vào `docs/submissions/log.md`, kèm YAML, SHA-256 và commit nếu có. Áp dụng [ADR 0018](../../docs/decisions/0018-yaml-submission-trace.md) cho cả hai phase.
