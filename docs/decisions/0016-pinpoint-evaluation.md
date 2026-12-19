# 0016. Tách chấm điểm PinPoint khỏi kiểm tra kết quả nộp

Ngày 18/12/2026. Thay thế quy ước nội bộ khóa một phương pháp cho các lượt chạy mới.

## Cơ sở

Slide 5 và DR-02 cấm huấn luyện trên PinPoint. EV-03 nói về thời điểm ban tổ chức công bố điểm. Nhóm từng tự giới hạn việc chấm cục bộ đến ngày 23/12. [Tệp khóa ngày 15/12](../submissions/final_pinpoint_eval_lock.json) chỉ còn giá trị lịch sử.

## Quyết định

- Cho phép suy luận và tính điểm trên PinPoint cho các phương pháp đã xác định độc lập với nhãn PinPoint. Không giới hạn số phương pháp hay ngày chấm cục bộ. Giới hạn nộp của Codabench vẫn áp dụng.
- Chọn mô hình, checkpoint, prompt, ngưỡng và trọng số trên CIRR. Cấm dùng PinPoint để train, fine-tune, chọn phương pháp hay dò tham số. Mặc định chỉ suy luận. Việc chấm đọc ranking đã tạo và không thay đổi thứ tự ảnh.
- Với Kaggle, chỉ xuất kết quả nộp cho lượt đầy đủ từ commit sạch, dùng đúng mô hình, qua kiểm kê tham số và kiểm tra ranking. Bật chấm điểm không ảnh hưởng điều kiện này. Điểm cục bộ và điểm Codabench phải ghi riêng.
- Trước khi nộp, đối chiếu phương pháp với báo cáo theo CR-06, kiểm tra đúng ID truy vấn và gallery, quy cách đóng gói của phase và ZIP theo [quy trình nộp](../../.agents/skills/prepare-submission/SKILL.md). Chỉ nhóm trưởng tải lên.

## Phạm vi áp dụng

Giữ nguyên metadata và điểm các lượt cũ. Không sửa cờ `valid_for_submission: false` để nộp kết quả cũ. Khi cần bản nộp, tạo lượt suy luận mới từ mã đã commit và giữ phương pháp đã chọn trên CIRR.
