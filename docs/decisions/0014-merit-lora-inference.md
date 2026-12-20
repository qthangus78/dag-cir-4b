# 0014 — Nạp LoRA MERIT khi chạy Shared Qwen trên CIRR

Ngày 20/12/2026. Chấp nhận cho nghiên cứu theo [ADR 0013](0013-merit-pairwise-lora.md).

Huy cần đánh giá checkpoint với pipeline chính. [Kết quả CIRR](../experiments/2026-12-20-bce-cirr-val.md) và [MERIT](../experiments/2026-12-20-merit-qwen-compare.md) cho thấy hiệu quả khác nhau giữa hai tập. Giữ Qwen gốc mặc định. Bật adapter cục bộ bằng [tham số CLI](../../README.md#run-merit-lora-on-cirr-with-shared-qwen) trong một tiến trình để hai stage dùng chung trọng số.

Sau khi gắn và kiểm đếm phần dùng chung, PEFT chỉ bổ sung LoRA cho q_proj và v_proj của decoder ngôn ngữ Stage 2. Auditor đếm riêng tham số mới trước khi chạy. Với BCE 0% epoch 3, tổng là 3.536.942.080 + 1.605.632 = 3.538.547.712. Ghi mã băm cấu hình và trọng số vào diagnostics. Có thể tái sử dụng index Stage 1 tương thích. Stage 2 luôn chấm lại.

Chỉ dùng với CIRR, cấm fallback, đánh dấu ZIP nghiên cứu và `valid_for_submission=false`. Không sửa khóa PinPoint. Thay đổi mã pipeline làm thay đổi fingerprint mã xếp hạng, kể cả khi chạy mặc định. Giữ lại commit và artifact lịch sử để đối chiếu.
