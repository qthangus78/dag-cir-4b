# Nhật ký nộp Codabench

Ghi một dòng cho mỗi lần upload đã xác nhận. Chỉ dùng tài khoản nhóm trưởng (SR-04). Chạy `/prepare-submission` trước khi nộp để đối chiếu phương pháp trong báo cáo (CR-06). Ghi đường dẫn và SHA-256 của YAML ở cột Config, điền commit nếu có theo [ADR 0018](../decisions/0018-yaml-submission-trace.md).

Nhật ký này ghi lần upload đã xác nhận. Điểm PinPoint tính cục bộ nằm trong [nhật ký thí nghiệm](../experiments/README.md). Quy tắc đánh giá hiện hành nằm trong [ADR 0018](../decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint). Lượt gốc và định danh phương pháp được lưu tại [log ngày 15/12](../experiments/2026-12-15-cirr-condition-compare.md#chấm-toàn-câu-trên-pinpoint).

Tra giới hạn lượt nộp cho từng phase trong [SR-02](../requirements.md#6-nộp-bài-trên-codabench-submission-requirements).

| # | Ngày | Commit | Config | Thư mục output | Phase / split | Điểm (từ Codabench) | Ghi chú |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
