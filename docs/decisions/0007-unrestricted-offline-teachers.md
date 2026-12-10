# ADR 0007 — Teacher không giới hạn tham số cho xử lý dữ liệu offline

- **Ngày:** 09/12/2026
- **Trạng thái:** Chấp nhận phạm vi; model cụ thể đang đề xuất
- **Thay thế:** Giới hạn 4B cho teacher và bộ chạy pilot gán nhãn trong ADR 0005. Giữ tách data/code/weights của ADR 0006; thay cách đóng runtime cứng cho pilot cũ.

## Bối cảnh

Bảo cập nhật rằng giảng viên cho dùng model bất kỳ, không giới hạn tham số **trong lúc xử lý dữ liệu**. Pilot trước dùng BGE + Qwen reranker 2B vì cách hiểu hạn chế hơn. Không có thay đổi cho yêu cầu không train trên PinPoint hoặc giới hạn pipeline nộp bài.

## Quyết định

Teacher lớn hơn 4B chỉ tạo nhãn/augmentation từ CIRR train trước training. Giữ model open-weight/license mở cho tái lập. Không dùng PinPoint trong workflow này. Teacher không tham gia serving, query embedding hoặc reranking lúc nộp. Model indexing cho pipeline cuối vẫn tính ngân sách khi phần Q5 tương ứng chưa xác nhận.

Không tăng/bỏ giới hạn `PipelineComplianceAuditor`. Teacher sẽ cần manifest riêng ghi model/revision/license/phạm vi `offline_data_preparation`; chưa triển khai runner/manifest teacher trong thay đổi này. Final pipeline và config model hiện tại giữ nguyên.

Đề xuất Qwen3-VL-32B-Instruct teacher chính, InternVL3.5-38B reviewer độc lập và Qwen3.5-27B để so sánh. Chưa có kết quả thí nghiệm xác nhận lựa chọn. Chạy từng model trên GPU 96 GB, đo bộ nhớ/chất lượng/tương thích offline trước full run. Xem [kế hoạch](../offline-teacher-plan.md).

Theo yêu cầu dọn code, bỏ config, runner, notebook và test chỉ phục vụ pilot gán nhãn 2B. Giữ tiện ích độc lập model, data/code packager, test guards, loader và đường inference nộp bài. Giữ thí nghiệm/kết quả cũ làm lịch sử; bundle cũ không dùng với source mới.

## Hệ quả

Weights cần nhiều dung lượng hơn và Dataset model riêng; Dataset CIRR hiện có vẫn dùng được. Chưa có runner teacher lớn sẵn chạy sau đợt dọn. Mọi khẳng định tăng chất lượng/điểm cần pilot, audit và ablation student trên CIRR val, không suy ra từ số tham số.
