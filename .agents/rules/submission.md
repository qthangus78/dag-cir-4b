---
paths:
  - "src/submission/**/*.py"
  - "scripts/run_retrieval.py"
  - "scripts/check_retrieval_export.py"
---

# Luật cho inference và submission

- Mỗi truy vấn có 1–50 ID ảnh duy nhất, theo thứ tự giảm dần về độ liên quan (FR-02, FR-03). Giữ kiểm tra trong `validate_predictions` và bảo toàn thứ tự xếp hạng khi export.
- Inference chạy hoàn toàn tự động (CR-04, CR-05). Cấm `input()`, ghi đè theo từng truy vấn và sửa tay kết quả.
- `run_retrieval.py` mặc định chạy nghiêm ngặt. Giữ cờ `model_mode.valid_for_submission: false` và hậu tố `.FALLBACK_DO_NOT_SUBMIT.zip` khi dùng fallback. Giữ cờ và nhãn `DO_NOT_SUBMIT` cho export tập con.
- Training – Public Test dùng ZIP có `submission.csv` ở thư mục gốc (Slide 9). Đối chiếu cách đóng gói Private Test với hướng dẫn của phase. Xem Q1 về định dạng và Q4 về ID trong `docs/requirements.md`. Dùng `scripts/check_retrieval_export.py` để kiểm tra ZIP theo định dạng hiện tại của repo.
- Cả hai phase truy vết pipeline theo [ADR 0018](../../docs/decisions/0018-yaml-submission-trace.md). Đối chiếu đường dẫn, SHA-256 và bản YAML đã nạp trong `run_config` với phương pháp trong báo cáo (CR-06). Cho phép pipeline đã train hoặc fine-tune hợp lệ. Git và bản chụp mã là thông tin bổ sung. Chỉ nộp bản xuất đầy đủ có `valid_for_submission: true`, giữ nguyên cờ của artifact cũ. Dùng tài khoản nhóm trưởng (SR-04) và ghi mỗi lần upload thật vào `docs/submissions/log.md`.
