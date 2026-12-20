# 0016. Tách chấm điểm PinPoint khỏi kiểm tra kết quả nộp

Ngày 18/12/2026. Thay thế quy ước khóa một phương pháp và giới hạn của [lượt nghiên cứu LoRA v5](../experiments/2026-12-18-pinpoint-lora-v5.md) cho các lượt chạy mới. Từ ngày 20/12, [ADR 0018](0018-yaml-submission-trace.md) thay điều kiện về commit và bản chụp mã bằng truy vết YAML.

## Cơ sở

Slide 5 và DR-02 cấm huấn luyện trên PinPoint. EV-03 nói về thời điểm ban tổ chức công bố điểm. Nhóm từng tự giới hạn việc chấm cục bộ đến ngày 23/12 và dành riêng lượt LoRA v5 ngày 18/12 cho nghiên cứu. Đây là hai quyết định nội bộ. Tệp khóa ngày 15/12 chỉ còn giá trị lịch sử.

## Quyết định

- Cho phép suy luận và tính điểm trên PinPoint cho các phương pháp đã xác định độc lập với nhãn PinPoint. Không giới hạn số phương pháp hay ngày chấm cục bộ. Giới hạn nộp của Codabench vẫn áp dụng.
- Chọn mô hình, checkpoint, prompt, ngưỡng và trọng số trên CIRR. Cấm dùng PinPoint để train, fine-tune, chọn phương pháp hay dò tham số. Mặc định chỉ suy luận. Việc chấm đọc ranking đã tạo và không thay đổi thứ tự ảnh.
- Bản xuất cần đủ truy vấn, dùng đúng mô hình, đạt kiểm kê tham số, qua kiểm tra ranking và được đánh dấu hợp lệ khi tạo. Bật chấm điểm không ảnh hưởng điều kiện này. Điểm cục bộ và điểm Codabench phải ghi riêng.
- Trước khi nộp, đối chiếu phương pháp với báo cáo theo CR-06, kiểm tra đúng ID truy vấn và gallery, quy cách đóng gói của phase và ZIP theo [quy trình nộp](../../.agents/skills/prepare-submission/SKILL.md). Chỉ nhóm trưởng tải lên.

## Phạm vi áp dụng

Trong giai đoạn 18–19/12, nhóm dùng commit sạch hoặc bản chụp đầy đủ mã thực thi để truy vết. Bản chụp ghi commit nền, trạng thái Git, hash mã nguồn, cấu hình và checkpoint.

Giữ nguyên metadata và điểm các lượt cũ. Artifact đã được đánh dấu `valid_for_submission: false` giữ trạng thái đó. Muốn dùng cùng adapter cho bài nộp, tạo lượt suy luận mới theo quy trình trên và giữ checkpoint đã chọn trên CIRR.
