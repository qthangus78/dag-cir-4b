# Luật cho inference và submission

- Mỗi truy vấn có 1–50 ID ảnh duy nhất, theo thứ tự giảm dần về độ liên quan (FR-02, FR-03). Giữ kiểm tra trong `validate_predictions` và bảo toàn thứ tự xếp hạng khi export.
- Inference chạy hoàn toàn tự động (CR-04, CR-05). Cấm `input()`, ghi đè theo từng truy vấn và sửa tay kết quả.
- `run_retrieval.py` mặc định chạy nghiêm ngặt. Giữ cờ `model_mode.valid_for_submission: false` và hậu tố `.FALLBACK_DO_NOT_SUBMIT.zip` khi dùng fallback. Giữ cờ và nhãn `DO_NOT_SUBMIT` cho export tập con.
- Đối chiếu quy cách phase chính thức ở Codabench với Q1 trong `docs/requirements.md` trước khi đổi schema. Dùng `scripts/check_retrieval_export.py` để kiểm tra ZIP theo định dạng hiện tại của repo.
- Chỉ nộp kết quả truy vết được về commit sạch và phương pháp ghi trong báo cáo (CR-06). Dùng tài khoản nhóm trưởng (SR-04) và ghi mỗi lần upload thật vào `docs/submissions/log.md`.
