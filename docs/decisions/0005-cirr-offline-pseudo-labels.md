# ADR 0005 — Chuẩn bị nhãn CIRR train bằng teacher offline

- **Ngày:** 09/12/2026
- **Trạng thái:** Bị thay thế phần teacher/bộ chạy bởi [0007](0007-unrestricted-offline-teachers.md); nội dung dưới giữ làm lịch sử

## Bối cảnh

Bảo xác nhận giảng viên cho dùng công cụ/model để tự động xử lý dữ liệu với giới hạn model 4B; không dùng PinPoint để train hoặc test. Máy local có RTX 5060 8 GB; Kaggle RTX PRO 6000 96 GB không bật Internet. Gán nhãn thủ công toàn bộ không phù hợp quy mô. Chú thích CIRR không bao phủ toàn gallery nên ảnh chưa có nhãn không mặc nhiên là negative.

## Quyết định

Dùng đúng BGE-VL-large (MIT) và Qwen3-VL-Reranker-2B (Apache-2.0) đã tích hợp; không thêm model neural mới. Kiểm tổng tham số cả hai bằng auditor dù nạp khác tiến trình. Dùng CIRR train chính thức, các guard hiện hữu và nhãn gốc. PinPoint không tham gia quy trình. Lưu tách nhãn gốc, điểm teacher và pseudo-label; giữ ambiguous/unknown và trọng số nhỏ cho pseudo-label.

Chia nhóm ảnh trước khi chọn pilot; chọn ngưỡng trên calibration, báo kiểm chứng trên audit, chỉ xuất dữ liệu train. Không tự thay đổi ngưỡng theo audit. Bộ chạy chưa fine-tune và chưa đưa nhãn bổ sung vào trainer. Sinh paraphrase/nhiều reference là công việc tiếp theo, không thuộc pilot này.

Đóng gói train-only, snapshot model đầy đủ, mã nguồn allowlist và wheel Linux. Notebook chạy hoàn toàn offline trên stack CUDA Kaggle có sẵn; kiểm kernel thực trước khi xử lý. Mọi artifact chuẩn bị nhãn mang cờ không dùng nộp.

## Hệ quả và giới hạn

Không cần gán nhãn thủ công hàng nghìn ảnh để bắt đầu pilot. Không có ngưỡng khi mẫu quá ít. Precision trên cặp có nhãn CIRR không thay thế kiểm chứng độc lập cho pseudo-label ở gallery. Cần so sánh student train với/không nhãn bổ sung trên CIRR val trước khi kết luận. Tổng ngân sách pipeline cuối không đổi; phạm vi tính các teacher khác trong Q5 vẫn chưa được giải quyết bằng quyết định này.
