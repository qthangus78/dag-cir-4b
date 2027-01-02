# 0010. Dùng toàn bộ nhãn dương cuối của Qwen 32B cho distillation ngoại tuyến

- **Trạng thái:** Hồ sơ của bản distillation ngày 15/12/2026. Tập train chung và quy tắc dùng nhãn âm mới theo [ADR 0031](0031-one-train-set.md).
- **Yêu cầu liên quan** DR-02, DR-04, CR-01 đến CR-03, CR-06.

## Bối cảnh

[ADR 0007](0007-cirr-source-id-top8-direct.md) lưu đề xuất gốc để rà. Nhóm chấp nhận dùng toàn bộ phán quyết dương cuối cùng của teacher trên tập train. Một số phán quyết dương bị bước hậu xử lý chuyển thành `uncertain` hoặc giữ nhãn âm phát hành. Vì vậy phải đọc phán quyết trước bước này.

## Quyết định

Chạy `python scripts/export_cir_review.py` để tạo `data/cirr_distill/` từ tập ghép và các kết quả đã có. Giữ nguyên tệp nguồn. Bản train có `train_eligible: true`, `valid_for_submission: false` và lưu SHA-256 các đầu vào. Qwen3-VL-32B-Instruct chỉ cung cấp nhãn đã xuất. Không nạp teacher để train student, lập chỉ mục hay truy hồi.

- Giữ tất cả query. Mỗi cặp dùng phán quyết cuối `visual_label`. Giữ mọi ID dương kể cả khi có `manual_review`, kể cả ảnh cùng pixel mang ID khác. Mọi `target_hard` đều dương, cả khi teacher chấm âm, chưa rõ hoặc chưa chấm. Chỉ ghi đè trong bản train và bảng tra cứu. Giữ nguyên lịch sử gốc.
- CIRR đợt đầu lấy phán quyết cuối trong `judgment_history` của từng ID, kể cả `duplicates`, từ `artifacts/cirr_review_dedup/proposals.jsonl`. Bù 42 cặp thiếu phán quyết bằng Hybrid v2 của Phúc sau khi kiểm checksum, cặp, ảnh và câu. Đợt hai lấy `proposals.jsonl` từ [sáu lô 1.080 query train](../experiments/2026-12-12-cirr-train-label-review.md#kiểm-tra-trên-1080-truy-vấn-khó). Tách riêng 750 query val.
- Dữ liệu ngoài lấy `final_labels.jsonl` của [bảy phiên retry](../experiments/2026-12-14-external-cir.md#checklist-retry-v2), chỉ lấy dòng train khớp ID, câu và thứ tự tham chiếu. 1.156 query MERIT bổ sung từ test công khai chỉ dùng nhãn phát hành. Giữ riêng hai holdout. Khôi phục các ID dương còn thiếu từ gallery train `data/cirr_augmented/` vào bản distillation.
- Bản xuất này chỉ lấy nhãn dương từ Qwen. CIRR dùng `img_set.members` trừ tham chiếu và toàn bộ ảnh dương. Quy tắc này có thể đưa ảnh có `target_soft = 0.5` vào âm khó. Hai bộ FashionIQ để trống. MERIT dùng âm khó phát hành còn lại sau khi bỏ ảnh dương và tham chiếu.

## Hệ quả

Trong bảng tra cứu, `target_hard` là danh sách đích phát hành, kể cả khi chỉ có một đích. `multiple_positive` là hợp của danh sách này với `qwen32b_positive`. `teacher_additions` chỉ đếm phần dương mới ngoài đích phát hành. `target_negative_overridden` ghi ID đích bị chấm âm. Khi xuất bản train, `multiple_positive` và `hard_negative` lần lượt ánh xạ sang `positive_ids` và `hard_negative_ids` của loader. Mỗi cặp dương tạo một mẫu, nên truy vấn nhiều đích có trọng số lớn hơn theo số cặp. Lệnh train mặc định dùng tối đa bốn âm khó mỗi mẫu.

Phạm vi sử dụng nhãn train ngoại tuyến được cập nhật trong [ADR 0015](0015-offline-labeling-approval.md). Giữ bản nhãn phát hành để đối chứng. Chưa dùng checkpoint distillation để nộp. Đánh giá chuẩn vẫn theo CIRR val gốc.
