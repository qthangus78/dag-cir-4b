# ADR 0008 — Benchmark teacher sinh nhãn Qwen3-VL theo phần cứng

- **Ngày:** 09/12/2026
- **Trạng thái:** Chấp nhận triển khai benchmark; chưa chốt teacher full
- **Liên quan:** ADR 0007, không thay bộ model inference hoặc ngân sách cuối

## Bối cảnh

Bảo cho phép thử trên RTX 5060 8 GB local và chọn model cho Kaggle T4 x2 hoặc RTX PRO 6000 96 GB. Local không thể kiểm chứng trực tiếp chất lượng hoặc tốc độ bản 32B BF16. Cần đo bằng nhãn gốc thay vì suy từ số tham số hay mức dùng VRAM.

## Quyết định

Tạo bộ benchmark riêng cho xử lý dữ liệu: Qwen3-VL-8B-Instruct NF4 ở local, cùng 8B FP16 chia layer qua hai T4, và Qwen3-VL-32B-Instruct BF16 trên RTX 6000. Chỉ dùng hai repo chính thức Apache-2.0, khóa revision; Qwen3.5-27B và InternVL3.5-38B vẫn là ứng viên chưa triển khai adapter. Các profile và giới hạn tài nguyên ở `configs/offline_teacher_benchmark.yaml`.

Teacher được kê khai trong config và `run_config.json` với scope `offline_data_preparation`, nguồn số tham số là metadata safetensors, không gọi số phần tử NF4 đã đóng gói là số tham số kiến trúc. Teacher không nạp qua `AutonomousCIRPipeline`; không sửa hoặc nâng giới hạn `PipelineComplianceAuditor` của pipeline cuối.

Chỉ benchmark CIRR train, gọi cả hai guard hiện có. Mỗi query chọn một target gốc và một negative đã xác nhận, loại trường hợp không có nhãn đủ; không đưa nhãn, ID hoặc group vào input model. Đầu ra JSON sai/không nhất quán được giữ unknown, không tạo negative giả. Lưu prediction từng cặp, provenance, lỗi schema, độ phủ, precision/recall trên nhãn đã biết và hiệu năng. Chưa export pseudo-label train, chưa sinh multi-reference hoặc fine-tune.

Tải weights bằng bước chuẩn bị riêng có Internet. Lưu SHA-256 từng file và identity trong `teacher_snapshot.json`; benchmark xác minh snapshot rồi nạp offline. Cấm tự thay model, dtype hoặc offload CPU/disk khi profile không vừa. Hai T4 dùng device map, không coi 2x16 GB là một GPU 32 GB.

## Hệ quả

NF4 chỉ là cấu hình khả thi để thử local; không suy chất lượng 32B BF16 từ 8B NF4. Precision trên cặp cân bằng, có nhãn, không đại diện gallery chưa gán nhãn. Không chọn threshold từ pilot này để tự động xuất dữ liệu full. Model/wheel tải local tách khỏi requirements của inference và khỏi ZIP code. Kết quả thực ở log thí nghiệm; nếu lỗi/OOM phải báo lỗi thật, không fallback.
