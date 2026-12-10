# ADR0012 — So cặp student với positive teacher trên CIRR val

- **Trạng thái:** chấp nhận cho pilot, chưa chứng minh hiệu quả.
- **Ngày:** 2026-12-10.

## Bối cảnh

Teacher32B đã audit512 nhóm: protocol agreement78,22%, positive precision84,41%,43 output lỗi giữ unknown. Những con số đó không chứng minh nhãn semantic sạch hoặc student cải thiện. User yêu cầu notebook kiểm tác động lên student trước khi gán nhãn rộng hơn.

## Quyết định

Giữ BGE-VL-large frozen và DAG head hiện có, chỉ stage1/một reference. Không đổi kiến trúc hoặc model inference cuối; stage1 được đăng ký exact parameters qua auditor≤4B. Teacher32B chỉ gán nhãn offline theo ADR0007, không đưa vào cache inference/student parameter budget. Không dùng PinPoint.

Giữ nguyên reserve của audit; loại component train có ảnh byte-identical với val. Tự mine candidate chưa gán nhãn ngoài reference/group/target/soft và gán bằng teacher v2. Chỉ bổ sung positive JSON nhất quán với weight0.25, không đổi target gốc và không tạo semantic negative từ group distractor/teacher negative. Hai nhánh dùng cùng full-gallery soft-target contrastive objective, cùng dữ liệu gốc, seed/init/batch/steps/8 epoch; thay đổi duy nhất là auxiliary positive distribution và mask alias của auxiliary positive ở nhánh teacher.

Đánh giá full CIRR val tại epoch cuối cố định, so3 seed và bootstrap theo nhóm ảnh trên primary Overall_Score; báo thêm mAP/Recall mọi K theo shared evaluator và subset recall. Không chọn best epoch riêng cho mỗi nhánh, không tăng số lượt thử để có kết quả thắng. Đây là validation experiment, chưa phải kết luận test ẩn hoặc tối ưu cho nhiều reference. Lưu source snapshot, hash dữ liệu/method/cache và raw teacher để truy vết.

## Hệ quả

Phần train còn lại nhỏ hơn toàn CIRR; kết luận chỉ áp dụng cấu hình/pilot đã đo. Nếu ít/không có positive mới thì chưa kiểm đủ giả thuyết, không được nói teacher kém nói chung. Full-gallery denominator vẫn là giả định contrastive và có thể chứa false negatives; pilot này không giải quyết hoàn toàn thiếu nhãn. Nếu đạt tăng nhất quán trên val, vẫn cần đánh giá pipeline cuối và ghi rõ validation selection trong báo cáo trước khi dùng checkpoint cho submission.

Hướng dẫn và artifact: [student-teacher-ablation.md](../student-teacher-ablation.md).

## Kết quả pilot ngày10/12

[Review Kaggle3 seed](../experiments/2026-12-10-student-teacher-kaggle-review.md): teacher−original Overall khoảng+0,00172, nhưng CI95% theo nhóm chứa0; cả hai student thấp hơn BGE native. Chưa đạt điều kiện chứng minh cải thiện. Giữ nguyên protocol làm bằng chứng, không promote checkpoint hoặc thay mặc định inference theo pilot này. Không thay ngân sách/model cuối; không cần sửa runtime hay chạy lại cùng cấu hình.
