# 0015. Cho phép dùng mô hình lớn để gán nhãn train ngoại tuyến

- **Trạng thái** Đã chấp nhận
- **Ngày ghi nhận** 2026-12-18
- **Yêu cầu liên quan** DR-02–05, CR-01–03, CR-06, [Q5 và Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

## Bối cảnh

Ngày 18/12/2026, thành viên nhóm thông báo TA đã xác nhận cho phép dùng mô hình lớn để gán nhãn. Quyết định này cập nhật phần chờ xác nhận về nhãn trong [ADR 0010](0010-offline-label-distillation.md) và [ADR 0013](0013-reranker-lora.md).

## Quyết định

Nhóm được dùng nhãn train do mô hình lớn như Qwen3-VL-32B-Instruct tạo ngoại tuyến. Giới hạn 4B vẫn áp dụng cho pipeline cuối. Teacher chỉ xuất nhãn, không tham gia lập chỉ mục hay truy hồi của hệ thống dự thi. Tiếp tục dùng mô hình mở có license phù hợp, lưu nguồn dữ liệu, phiên bản teacher và cách tạo nhãn. Không dùng PinPoint để tạo nhãn train, chọn checkpoint hay dò tham số.

Xác nhận này chỉ giải đáp phần gán nhãn. Các trường hợp khác của Q5 và Q7, bao gồm mô hình lập chỉ mục cho hệ thống dự thi và việc sinh lại câu truy vấn, chưa được xác nhận trong thông báo này.

## Hệ quả

Nhóm có thể tiếp tục huấn luyện từ LoRA v5 mà không cần bỏ adapter chỉ vì nguồn nhãn Qwen 32B. Giữ nguyên các cờ lịch sử và [báo cáo nghiên cứu v5](../experiments/2026-12-18-pinpoint-lora-v5.md). Khi chuẩn bị nộp, kiểm tra nguồn dữ liệu, ngân sách tham số, phương pháp trong báo cáo và trạng thái của lần xuất chính thức. Không nộp kết quả có `valid_for_submission: false`.
