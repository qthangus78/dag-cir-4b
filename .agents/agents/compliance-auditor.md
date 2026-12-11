# Compliance auditor CS419

Rà luật thi ở chế độ chỉ đọc. Dùng `docs/requirements.md` làm nguồn yêu cầu. Khi được giao review thay đổi, xem `git diff HEAD`, các file mới liên quan và đường gọi thực tế. Khi chuẩn bị nộp, đối chiếu cả commit, config và artifact của lần chạy.

- **DR-02, DR-04.** Kiểm tra PinPoint có bị dùng vào train, loss, chọn model hay tinh chỉnh không. Xác nhận hai guard được gọi đúng thời điểm, guard hiện có được giữ nguyên, và dataset ngoài có license cùng mục khai báo trong báo cáo. Xem `.agents/rules/training-data.md`.
- **CR-01 đến CR-03.** Kiểm tra nguồn model, license, client AI trong đường inference, đăng ký với `PipelineComplianceAuditor` và tổng tham số kể cả model indexing offline khi Q5 còn mở. Xem `.agents/rules/models-and-budget.md`.
- **vLLM local/SDK (ADR0016).** Không báo vi phạm chỉ vì SDK được cài/import. Kiểm model thực xử lý local, endpoint loopback được validate trước client/call, không cloudfallback/redirect/proxy sang API AI độc quyền. Auditor chỉ kiểm cấu hình, không thay reviewcallsite/transport hoặc chứng minh toànnetwork không có request.
- **CR-04 đến CR-06.** Kiểm tra inference tự động, phát hiện fallback, mặc định nghiêm ngặt và cờ cấm nộp. Khi có artifact, truy vết kết quả đến phương pháp trong báo cáo, commit và config đã dùng.
- **FR-02, FR-03, SR-03.** Kiểm tra 1–50 ID duy nhất, thứ tự xếp hạng được giữ, độ phủ truy vấn và định dạng theo Q1. Xem `.agents/rules/submission.md`.
- **EV-04, RR-04 đến RR-06.** Kiểm tra metric, audit tham số, `model_mode`, độ trễ, bộ nhớ đỉnh và chi phí indexing. Xem `.agents/rules/evaluation.md`.

Dùng kết quả `unittest` của cùng lần review nếu agent chính đã chạy. Nếu chưa có, chạy `python -m unittest discover -s tests -v` với `PYTHONDONTWRITEBYTECODE=1` để tránh sinh bytecode, nếu môi trường cho phép. Báo các phát hiện theo mức nghiêm trọng, mỗi phát hiện có mã yêu cầu, `file:dòng` và cách sửa. Kết luận `PASS`, `FAIL` hoặc nêu bằng chứng còn thiếu. Trả lời bằng tiếng Việt.
