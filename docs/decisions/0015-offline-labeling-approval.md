# 0015. Cho phép dùng mô hình lớn để gán nhãn train ngoại tuyến

- **Trạng thái:** Đã chấp nhận
- **Ngày ghi nhận:** 2026-12-18
- **Yêu cầu liên quan:** DR-02–05, CR-01–03, CR-06

Ngày 18/12/2026, thành viên nhóm báo lại rằng TA cho phép dùng mô hình lớn như Qwen3-VL-32B-Instruct để gán nhãn train ngoại tuyến. Teacher 32B chỉ tham gia bước tạo nhãn. Nhóm dùng mô hình mở có giấy phép phù hợp và lưu nguồn dữ liệu, phiên bản teacher và cách tạo nhãn. Giới hạn 4B vẫn áp dụng cho pipeline dự thi, gồm cả lập chỉ mục và truy hồi. Cấm dùng PinPoint để tạo nhãn train, chọn checkpoint hay dò tham số.

Ghi nhận này giải đáp phần gán nhãn trong ADR 0010 và 0013. Cách đếm của nhóm nằm trong [ADR 0027](0027-wemm-v10.md#ngân-sách-suy-luận). Nguồn câu viết lại và nhãn có công cụ AI hỗ trợ cần được xác nhận riêng trước khi nộp. [ADR 0010](0010-offline-label-distillation.md) · [ADR 0013](0013-reranker-lora.md) · [Khai báo nguồn](../report/README.md#nguồn-nhãn-và-câu-viết-lại)

Các bản xuất nghiên cứu giữ cờ lịch sử. Bản xuất để nộp phải qua quy trình kiểm tra và truy vết theo [ADR 0018](0018-yaml-submission-trace.md#quyết-định).
