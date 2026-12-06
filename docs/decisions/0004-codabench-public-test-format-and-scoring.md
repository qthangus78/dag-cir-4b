# 0004. Định dạng nộp public test và cách tính điểm Codabench

- **Trạng thái:** Đã chấp nhận
- **Ngày:** 2026-12-06
- **Yêu cầu liên quan:** FR-02, FR-03, EV-04, EV-05, SR-03

## Bối cảnh

Slide 7 và 9 của [đề bài cập nhật](../reference/CS419-Project-Description.pdf) chốt cách tính điểm và định dạng nộp ở phase Training – Public Test. Slide 5 quy định hệ thống truy hồi trả 1–50 ID. Slide 9 cho phép `[]` trong hàng CSV khi danh sách ảnh trống.

## Quyết định

- Pipeline tìm tối đa 50 ảnh và vẫn đặt `top_k` tối thiểu là 1. Bộ xuất và kiểm tra CSV chấp nhận 0–50 ID, giữ nguyên thứ tự xếp hạng, yêu cầu đủ truy vấn và từ chối ID trùng. Dùng mảng JSON chuỗi trong cột `image_ids` để bảo toàn ID và dùng `[]` cho hàng trống.
- ZIP public test chứa `submission.csv` ở gốc. Đối chiếu `input_id` dạng chuỗi với `queries.csv` của phase và đối chiếu ID ảnh với gallery tương ứng trước khi nộp.
- `Overall_Score` lấy trung bình điều hòa của mAP và Recall sau khi gán trọng số theo Slide 7. Bộ chấm tính truy vấn thiếu dự đoán là 0. Với thí nghiệm trên tập con CIRR, bộ chấm chỉ nhận nhãn của tập con đã chọn.

## Hệ quả

- Kết quả JSON và JSONL vẫn dùng được trong công cụ phân tích nội bộ. Kết quả `Composite_Score` cũ trong nhật ký dùng công thức khác với `Overall_Score`.
- Quy cách đóng gói Private Test và việc đối chiếu ID theo phase được theo dõi trong Q1 và Q6 của [đặc tả yêu cầu](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta).
