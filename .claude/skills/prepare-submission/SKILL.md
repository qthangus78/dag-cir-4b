---
name: prepare-submission
description: Checklist trước khi nộp Codabench. Kiểm tra tuân thủ luật, kiểm tra file submission và ghi nhật ký nộp. Chạy trước khi upload lên Codabench.
argument-hint: "[output-dir]"
disable-model-invocation: true
---

Chuẩn bị submission trong `$ARGUMENTS` (mặc định là thư mục `outputs/*/` mới nhất) để nộp Codabench. Dừng ở bước đầu tiên thất bại và báo lại.

1. **Test**: chạy `python -m unittest discover -s tests`. Phải qua hết.
2. **Tuân thủ luật**: giao cho subagent `compliance-auditor`. Có `FAIL` là dừng.
3. **Model thật, không phải fallback**: mở `pipeline_diagnostics.json` trong thư mục output.
   - `model_mode.valid_for_submission` phải là `true`.
   - Mọi thành phần trong `compliance_audit` phải có `counted_mode: exact_pytorch`.
   - Tổng tham số ≤ 4.000.000.000.
   - Tên zip không được chứa `FALLBACK_DO_NOT_SUBMIT`.
4. **Định dạng**:
   - Nạp file kết quả. Mỗi truy vấn phải có 1–50 ID không trùng, và số truy vấn phải khớp với split.
   - So bố cục file với định dạng đã ghi ở `docs/requirements.md` §11 Q1. Nếu Q1 chưa có câu trả lời, bảo người dùng xác nhận định dạng trên trang Codabench trước.
5. **Commit sạch**: `git status --porcelain` phải rỗng, để submission ứng với đúng một commit (CR-06).
6. **Ghi nhật ký**: thêm một dòng vào `docs/submissions/log.md` (ngày, commit, config, thư mục output, split, ghi chú). Để trống cột điểm cho người dùng điền.
7. Báo người dùng đường dẫn zip cần upload. Chỉ tài khoản nhóm trưởng được nộp (SR-04). Không tự upload bất cứ thứ gì.
