# ADR 0010 — Retry có giới hạn khi teacher trả output không hợp lệ

- **Ngày:** 10/12/2026
- **Trạng thái:** Giữ opt-in; [đã đo trên Kaggle](../experiments/2026-12-10-qwen32b-retry-kaggle-review.md), retry1 không khôi phục lỗi trong pilot; không promote mặc định

## Bối cảnh

Kết quả v2 chỉ khớp49/64 protocol và có một JSON lỗi cú pháp ở99token, không phải token truncation. Không có bằng chứng cần đổi model hoặc prompt ngữ nghĩa lần nữa dựa trên tập development này.

## Quyết định

Giữ nguyên v1/v2 và mặc định0 retry. Thêm config riêng cho phép1 retry khi parser/validator thất bại. Dùng cùng ảnh/câu sửa và lời nhắc JSON chung; không lộ ground truth hoặc chọn câu trả lời khớp nhãn. Valid unknown hoặc phán đoán bất đồng protocol không kích hoạt retry. Hết budget giữ unknown.

Ghi lại tất cả attempt, lỗi đầu/cuối, token tổng và số lần khôi phục; latency/VRAM bao gồm retry. Không quảng bá tính năng thành tăng accuracy hoặc semantic verification. Không regex-repair JSON để đổi nghĩa, không nâng cấp output cũ. Bằng chứng v2 ở [log](../experiments/2026-12-10-qwen32b-v2-kaggle-review.md).

## Hệ quả

Chỉ thay code/config; không đổi dataset, model, pipeline cuối hoặc cap4B. Teacher chỉ CIRR train, không dùng PinPoint và không tạo nhãn train/submission mới. Cần đo riêng cấu hình retry trên GPU trước khi kết luận hiệu quả; unit test chỉ xác nhận logic, lịch sử và việc không dùng nhãn chuẩn.
