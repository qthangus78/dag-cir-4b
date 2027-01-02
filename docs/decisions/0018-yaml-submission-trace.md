# 0018. Truy vết bài nộp theo YAML của pipeline

Ngày 20/12/2026. Áp dụng cho lượt xuất mới của cả Public Test và Private Test. Quy trình này thay yêu cầu lưu commit hoặc bản chụp mã và giới hạn nghiên cứu của [ADR 0017](0017-huy-a9-lora-v7-cache.md) cho lượt mới.

## Đánh giá PinPoint

Chỉ đánh giá những phương pháp đã xác định độc lập với nhãn PinPoint. Chọn checkpoint và tham số trên validation. Điểm PinPoint cục bộ chỉ để báo cáo. Việc chấm điểm tách riêng khỏi kiểm tra điều kiện xuất và nộp bài.

## Quyết định

CR-06 yêu cầu phương pháp và mô hình sinh kết quả khớp báo cáo. Nhóm dùng YAML đã nạp để truy vết. Git chỉ là thông tin bổ sung. Cây mã có thay đổi, thiếu commit hoặc thiếu bản chụp mã đều không chặn xuất ZIP.

- Mở `pipeline_diagnostics.json` cạnh ZIP và tìm `run_config.config_path`, `config_sha256` và `config_yaml`. SHA-256 tính trên đúng byte đã nạp. Khi file gốc thay đổi, dùng nội dung đã lưu để đối chiếu. Notebook có thể chuẩn hóa xuống dòng sang LF khi đóng gói.
- Khi train DAG, checkpoint và báo cáo validation lưu `training_config`. Với LoRA, manifest huấn luyện mới lưu `training_yamls`. Đối chiếu cấu hình thực tế và định danh adapter trong lượt suy luận vì nhiều checkpoint có thể dùng chung YAML nền. Checkpoint, dữ liệu gán nhãn và từng shard là đầu vào trung gian. Chỉ xếp hạng cuối đủ truy vấn mới dùng để nộp.
- Duy trì kiểm tra tương thích khi nạp checkpoint, index và cache. Giữ chế độ nghiêm ngặt, kiểm kê model mở và giới hạn 4B, kiểm tra tập truy vấn và gallery theo phase. Cấm train, fine-tune hoặc chọn tham số trên PinPoint. Điểm đánh giá không quyết định quyền xuất.
- Ánh xạ ID theo [Q4](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) khi CLI nhận `--submission-queries` hoặc khi notebook xuất ZIP cho phase. Giữ nguyên thứ tự ảnh và dùng ID gốc để chấm cục bộ. Q1 về quy cách đóng gói Private Test còn mở.
- Giữ nguyên artifact lịch sử. Nếu bản xuất cũ bị đánh dấu cấm nộp, tạo bản xuất mới bằng pipeline đã chọn. Không sửa cờ hoặc đổi tên ZIP cũ. Chỉ nhóm trưởng upload sau khi đối chiếu quy cách phase và phương pháp trong báo cáo.
